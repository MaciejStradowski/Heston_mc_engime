#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "heston/analytic/heston_cos_pricer.hpp"
#include "heston/core/rng.hpp"
#include "heston/core/types.hpp"
#include "heston/simulation/aes_stepper.hpp"
#include "heston/simulation/euler_stepper.hpp"
#include "heston/simulation/heston_mc_pricer.hpp"
#include "heston/simulation/milstein_stepper.hpp"
#include "heston/simulation/qe_stepper.hpp"
#include "heston/simulation/stepper.hpp"

//Program porównuje schematy na dwa sposoby. Najpierw mierzy błąd dyskretyzacji względem ceny COS dla coraz większej liczby kroków, a potem liczy, ile czasu potrzebuje każdy schemat, żeby osiągnąć zadaną dokładność. Wykresy z zapisanych plików CSV rysuje docs/convergence.tex

namespace {

    constexpr std::uint64_t kSeed = 2026;

    //Liczba strumieni losowych jest stała, dzięki temu błędy wychodzą takie same niezależnie od liczby wątków komputera

    constexpr std::size_t kNumStreams = 64;

    //Liczba kroków jest podwajana 6 razy, począwszy od min_steps. Dokładności też jest 7, bo docs/convergence.tex czyta po 7 wierszy na schemat

    constexpr std::size_t kNumGrids = 7;
    constexpr std::array<double, kNumGrids> kTargetErrors{ 0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.02 };

    const heston::MarketParams kMarket({ .s0 = 100.0 });

    struct Regime {
        std::string name;
        heston::HestonParams model;
        heston::OptionSpec option;
        std::size_t min_steps;
        std::size_t num_paths;
        double control_weight;  //waga zmiennej kontrolnej, dobrana krótką próbną symulacją
    };

    struct Measurement {
        std::size_t num_steps{};
        double bias{};
        double std_error{};
        double payoff_std_dev{};
        double path_seconds{};
    };

    //Czas jednej ścieżki na jednym wątku. Inne programy mogą pomiar tylko wydłużyć, dlatego biorę najszybszy z pięciu

    template <heston::HestonStepper Stepper>
    double measure_path_seconds(const Regime& regime, std::size_t num_steps) {
        const std::size_t num_paths = regime.num_paths / 400;
        double best = std::numeric_limits<double>::infinity();
        for (int repeat = 0; repeat < 5; ++repeat) {
            const auto begin = std::chrono::steady_clock::now();
            const auto result = heston::heston_mc_price<Stepper>(regime.model, kMarket, regime.option, num_steps, num_paths, kSeed, 1);
            const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - begin;
            best = std::min(best, elapsed.count() / static_cast<double>(result.num_paths));
        }
        return best;
    }

    //Błąd schematu dla jednej liczby kroków, ścieżki są podzielone na strumienie, które wątki biorą po kolei

    template <heston::HestonStepper Stepper>
    Measurement measure(const Regime& regime, std::size_t num_steps, double cos_price) {
        const Stepper stepper(regime.model, kMarket, regime.option.maturity() / static_cast<double>(num_steps));
        const heston::PathState start{ .log_s = std::log(kMarket.s0()), .v = regime.model.v0() };
        const std::size_t paths_per_stream = regime.num_paths / kNumStreams;

        std::vector<heston::Xoshiro256pp> streams{ heston::Xoshiro256pp(kSeed) };
        while (streams.size() < kNumStreams) {
            streams.push_back(streams.back().jumped());
        }

        std::array<heston::RunningStats, kNumStreams> payoffs;
        std::array<heston::RunningStats, kNumStreams> controlled_payoffs;
        std::atomic<std::size_t> next_stream{ 0 };

        const auto worker = [&] {
            for (std::size_t i = next_stream++; i < kNumStreams; i = next_stream++) {
                heston::Xoshiro256pp rng = streams[i];
                heston::RunningStats payoff_stats;
                heston::RunningStats controlled_stats;

                for (std::size_t path = 0; path < paths_per_stream; ++path) {
                    heston::PathState state = start;
                    for (std::size_t k = 0; k < num_steps; ++k) {
                        stepper.step(state, rng);
                    }
                    const double spot = std::exp(state.log_s);
                    const double payoff = regime.option.payoff(spot);
                    payoff_stats.add(payoff);

                    //Zmienna kontrolna, bez stóp procentowych każdy schemat ma dokładnie E[S(T)] = S(0), więc odejmuję składnik o średniej zero. Wynik się nie zmienia, a szum maleje, bo wypłata i S(T) są skorelowane

                    controlled_stats.add(payoff - regime.control_weight * (spot - kMarket.s0()));
                }
                payoffs[i] = payoff_stats;
                controlled_payoffs[i] = controlled_stats;
            }
            };

        {
            std::vector<std::jthread> threads;

            //Jeden wątek zostawiam wolny, żeby komputer nie zamulał podczas liczenia

            const unsigned num_threads = std::max(2u, std::thread::hardware_concurrency()) - 1;
            {
                std::vector<std::jthread> threads;
                for (unsigned t = 0; t < num_threads; ++t) {
                    threads.emplace_back(worker);
                }
            }
        }

        //Strumienie są niezależne i równej długości, więc wynik to średnia ze średnich, a kwadraty błędów standardowych się dodają

        constexpr double n = static_cast<double>(kNumStreams);
        double mean = 0.0;
        double squared_error = 0.0;
        double payoff_squared_error = 0.0;
        for (std::size_t i = 0; i < kNumStreams; ++i) {
            mean += controlled_payoffs[i].mean() / n;
            squared_error += controlled_payoffs[i].std_error() * controlled_payoffs[i].std_error() / (n * n);
            payoff_squared_error += payoffs[i].std_error() * payoffs[i].std_error() / (n * n);
        }

        return {
            .num_steps = num_steps,
            .bias = mean - cos_price,
            .std_error = std::sqrt(squared_error),
            .payoff_std_dev = std::sqrt(payoff_squared_error * static_cast<double>(paths_per_stream) * n),
            .path_seconds = measure_path_seconds<Stepper>(regime, num_steps)
        };
    }

    //Najkrótszy czas, w którym błąd średniokwadratowy sqrt(bias^2 + SE^2) spada do target. Dla każdej liczby kroków wiadomo, ile ścieżek do tego potrzeba, a wybieram najtańszą z nich. Gdy sam błąd schematu jest za duży, wynikiem jest nieskończoność

    double cheapest_seconds(const std::vector<Measurement>& measurements, double target) {
        double best = std::numeric_limits<double>::infinity();
        for (const Measurement& m : measurements) {
            if (std::abs(m.bias) < target) {
                const double num_paths = m.payoff_std_dev * m.payoff_std_dev / (target * target - m.bias * m.bias);
                best = std::min(best, num_paths * m.path_seconds);
            }
        }
        return best;
    }

    template <heston::HestonStepper Stepper>
    void run_scheme(const Regime& regime, const std::string& scheme, std::ofstream& bias_csv, std::ofstream& time_csv) {
        const double cos_price = heston::heston_cos_price(regime.model, kMarket, regime.option);
        std::vector<Measurement> measurements;
        std::cout << "| " << scheme << " |";

        for (std::size_t grid = 0; grid < kNumGrids; ++grid) {
            const Measurement m = measure<Stepper>(regime, regime.min_steps << grid, cos_price);
            measurements.push_back(m);
            bias_csv << regime.name << ',' << scheme << ',' << m.num_steps << ',' << cos_price << ',' << m.bias << ',' << m.std_error << '\n';

            //Gwiazdka oznacza błąd, którego nie da się odróżnić od zera

            const bool is_noise = std::abs(m.bias) < 3.0 * m.std_error;
            std::cout << ' ' << m.bias << (is_noise ? "* |" : " |") << std::flush;
        }
        std::cout << '\n';

        for (const double target : kTargetErrors) {
            time_csv << regime.name << ',' << scheme << ',' << target << ',' << cheapest_seconds(measurements, target) << '\n';
        }
    }

}

int main() {
    const Regime regimes[] = {
        {
            .name = "mild",
            .model = heston::HestonParams({ .kappa = 2.0, .v_bar = 0.04, .gamma = 0.3, .rho = -0.5, .v0 = 0.04 }),
            .option = heston::OptionSpec({ .strike = 100.0, .maturity = 1.0 }),
            .min_steps = 1,
            .num_paths = 32'000'000,
            .control_weight = 0.5
        },
        {
            .name = "stress",
            .model = heston::HestonParams({ .kappa = 0.5, .v_bar = 0.04, .gamma = 1.0, .rho = -0.9, .v0 = 0.04 }),
            .option = heston::OptionSpec({ .strike = 100.0, .maturity = 10.0 }),
            .min_steps = 10,
            .num_paths = 8'000'000,
            .control_weight = 0.3
        }
    };

    std::ofstream bias_csv("convergence_bias.csv");
    std::ofstream time_csv("convergence_time.csv");
    bias_csv << std::setprecision(10) << "regime,scheme,num_steps,cos_price,bias,std_error\n";
    time_csv << std::setprecision(10) << "regime,scheme,target_error,seconds\n";

    //Tabele błędów wypisuję w formacie Markdown

    std::cout << std::fixed << std::setprecision(4);
    for (const Regime& regime : regimes) {
        std::cout << "\nBias, " << regime.name << " (* below 3 standard errors)\n\n| Steps |";
        for (std::size_t grid = 0; grid < kNumGrids; ++grid) {
            std::cout << ' ' << (regime.min_steps << grid) << " |";
        }
        std::cout << "\n|---|---|---|---|---|---|---|---|\n";

        run_scheme<heston::EulerStepper>(regime, "Euler", bias_csv, time_csv);
        run_scheme<heston::MilsteinStepper>(regime, "Milstein", bias_csv, time_csv);
        run_scheme<heston::AesStepper>(regime, "AES", bias_csv, time_csv);
        run_scheme<heston::QeStepper>(regime, "QE-M", bias_csv, time_csv);
    }

    return 0;
}