#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <concepts>
#include <algorithm>

#include "heston/core/rng.hpp"
#include "heston/core/types.hpp"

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
            mean_ += delta / static_cast<double>(count_);
            sum_sq_dev_ += delta * (x - mean_);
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

    //Warunki, które musi spełniać schemat, żeby działał w pętli Monte Carlo czyli konstruktor (model, rynek, krok) i funkcja step zmieniająca stan ścieżki. Dzięki temu przy pomyłce kompilator od razu powie czego brakuje

    template <typename T>
    concept HestonStepper =
        std::constructible_from<T, const HestonParams&, const MarketParams&, double>&&
        requires(const T& stepper, PathState& state, Xoshiro256pp& rng) {
            { stepper.step(state, rng) } -> std::same_as<void>;
    };


    //Cena opcji europejskiej metodą Monte Carlo. Schemat dyskretyzacji jest parametrem szablonu, więc ta sama pętla posłuży też dla kolejnych schematów

    template <HestonStepper Stepper>
    [[nodiscard]] McResult mc_european_price(
        const HestonParams& model,
        const MarketParams& market,
        const OptionSpec& option,
        std::size_t num_steps,
        std::size_t num_paths,
        std::uint64_t seed
    ) {
        if (num_steps == 0) {
            throw std::invalid_argument("Monte Carlo number of steps must be > 0");
        }
        if (num_paths < 2) {
            throw std::invalid_argument("Monte Carlo number of paths must be >= 2");
        }

        const Stepper stepper(model, market, option.maturity() / static_cast<double>(num_steps));
        const double discount = std::exp(-market.r() * option.maturity());
        const double sign = (option.type() == OptionType::Call) ? 1.0 : -1.0;
        const PathState start{ .log_s = std::log(market.s0()), .v = model.v0() };

        Xoshiro256pp rng(seed);
        RunningStats stats;

        for (std::size_t path = 0; path < num_paths; ++path) {
            PathState state = start;
            for (std::size_t i = 0; i < num_steps; ++i) {
                stepper.step(state, rng);
            }
            const double payoff = std::max(sign * (std::exp(state.log_s) - option.strike()), 0.0);
            stats.add(discount * payoff);
        }

        return { .price = stats.mean(), .std_error = stats.std_error(), .num_paths = num_paths };
    }

}