#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "heston/core/rng.hpp"
#include "heston/core/types.hpp"
#include "heston/simulation/stepper.hpp"
#include "heston/simulation/parallel.hpp"

namespace heston {

    //Średnia i błąd standardowy liczone na bieżąco algorytmem Welforda

    class RunningStats {

    private:
        std::size_t count_{ 0 };
        double mean_{ 0.0 };
        double sum_sq_dev_{ 0.0 };

    public:
        void add(double x) noexcept {
            ++count_;
            const double delta = x - mean_;
            const double mean_change = delta / static_cast<double>(count_);
            mean_ += mean_change;

            //To samo co delta * (x - mean_), ale w tej postaci zaokrąglenia nie dadzą ujemnej wariancji

            sum_sq_dev_ += delta * mean_change * static_cast<double>(count_ - 1);
        }

        //Dołącza wyniki policzone osobno, na przykład na innym wątku. Średnia jest ważona liczbą wartości, a różnica obu średnich też powiększa wariancję

        void merge(const RunningStats& other) noexcept {
            if (other.count_ == 0) {
                return;
            }
            const double n = static_cast<double>(count_);
            const double other_n = static_cast<double>(other.count_);
            const double other_weight = other_n / (n + other_n);
            const double delta = other.mean_ - mean_;
            count_ += other.count_;
            mean_ += delta * other_weight;
            sum_sq_dev_ += other.sum_sq_dev_ + delta * delta * n * other_weight;
        }

        [[nodiscard]] std::size_t count() const noexcept { return count_; }
        [[nodiscard]] double mean() const noexcept { return mean_; }

        //Dla mniej niż dwóch wartości wariancji z próby nie da się policzyć

        [[nodiscard]] double std_error() const noexcept {
            if (count_ < 2) {
                return 0.0;
            }
            const double n = static_cast<double>(count_);
            return std::sqrt(sum_sq_dev_ / (n - 1.0) / n);
        }
    };

    //Przy małych paczkach za dużo czasu zajmuje przygotowanie strumieni losowych, a przy dużych część wątków nie ma co liczyć. 1024 leży pomiędzy, tam gdzie czas prawie nie zależy od rozmiaru, co pokazuje docs/scaling.svg. Rozmiar jest stały, bo od niego zależy, które liczby losowe trafią do której ścieżki
    
    inline constexpr std::size_t kPathsPerBatch = 1024;

    namespace detail {

        //Wspólna część wszystkich wycen, czyli średnia z niezależnych ścieżek. Funkcja simulate_path(rng) symuluje jedną ścieżkę i zwraca zdyskontowaną wypłatę

        template <typename SimulatePath>
        [[nodiscard]] McResult monte_carlo_price(std::size_t num_paths, std::uint64_t seed, std::size_t num_threads, const SimulatePath& simulate_path) {
            if (num_paths < 2) {
                throw std::invalid_argument("monte_carlo_price: num_paths must be >= 2");
            }
            if (num_threads == 0) {
                throw std::invalid_argument("monte_carlo_price: num_threads must be > 0");
            }

            const auto run_batch = [&](std::size_t batch, Xoshiro256pp rng) {

                //Ostatnia paczka może być krótsza

                const std::size_t batch_paths = std::min(kPathsPerBatch, num_paths - batch * kPathsPerBatch);
                RunningStats stats;
                for (std::size_t path = 0; path < batch_paths; ++path) {
                    stats.add(simulate_path(rng));
                }
                return stats;
                };

            //Liczba paczek to num_paths / kPathsPerBatch zaokrąglone w górę. Łączę je zawsze w tej samej kolejności, bo od niej zależą zaokrąglenia

            const std::size_t num_batches = (num_paths - 1) / kPathsPerBatch + 1;
            const auto batches = run_batches(num_batches, num_threads, seed, run_batch);
            RunningStats total;
            for (const RunningStats& stats : batches) {
                total.merge(stats);
            }

            return { .price = total.mean(), .std_error = total.std_error(), .num_paths = num_paths };
        }

    }

    //Cena opcji europejskiej metodą Monte Carlo. Schemat dyskretyzacji jest parametrem szablonu, więc ta sama pętla posłuży też dla kolejnych schematów

    template <HestonStepper Stepper>
    [[nodiscard]] McResult heston_mc_price(
        const HestonParams& model,
        const MarketParams& market,
        const EuropeanOptionSpec& option,
        std::size_t num_steps,
        std::size_t num_paths,
        std::uint64_t seed,
        std::size_t num_threads = default_num_threads()
    ) {
        if (num_steps == 0) {
            throw std::invalid_argument("heston_mc_price: num_steps must be > 0");
        }

        const Stepper stepper(model, market, option.maturity() / static_cast<double>(num_steps));
        const double discount = std::exp(-market.r() * option.maturity());
        const PathState start{ .log_s = std::log(market.s0()), .v = model.v0() };

        return detail::monte_carlo_price(num_paths, seed, num_threads, [&](Xoshiro256pp& rng) {
            PathState state = start;
            for (std::size_t i = 0; i < num_steps; ++i) {
                stepper.step(state, rng);
            }
            return discount * option.payoff(std::exp(state.log_s));
            });
    }

    //Cena opcji azjatyckiej metodą Monte Carlo. Liczba dat należy do umowy, a liczba kroków między nimi steps_per_date tylko do metody numerycznej, dlatego podaję je osobno

    template <HestonStepper Stepper>
    [[nodiscard]] McResult heston_mc_asian_price(
        const HestonParams& model,
        const MarketParams& market,
        const AsianOptionSpec& asian,
        std::size_t steps_per_date,
        std::size_t num_paths,
        std::uint64_t seed,
        std::size_t num_threads = default_num_threads()
    ) {
        if (steps_per_date == 0) {
            throw std::invalid_argument("heston_mc_asian_price: steps_per_date must be > 0");
        }

        const double num_dates = static_cast<double>(asian.num_dates());
        const Stepper stepper(model, market, asian.maturity() / num_dates / static_cast<double>(steps_per_date));
        const double discount = std::exp(-market.r() * asian.maturity());
        const PathState start{ .log_s = std::log(market.s0()), .v = model.v0() };
        const bool is_geometric = asian.average() == AverageType::Geometric;

        return detail::monte_carlo_price(num_paths, seed, num_threads, [&](Xoshiro256pp& rng) {
            PathState state = start;
            double sum = 0.0;
            for (std::size_t date = 0; date < asian.num_dates(); ++date) {
                for (std::size_t i = 0; i < steps_per_date; ++i) {
                    stepper.step(state, rng);
                }

                //Średnia geometryczna to exp ze średniej logarytmów

                sum += is_geometric ? state.log_s : std::exp(state.log_s);
            }
            const double mean = sum / num_dates;
            return discount * asian.payoff(is_geometric ? std::exp(mean) : mean);
            });
    }

}