#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <thread>
#include <vector>

#include "heston/core/rng.hpp"
#include "heston/core/types.hpp"
#include "heston/simulation/aes_stepper.hpp"
#include "heston/simulation/euler_stepper.hpp"
#include "heston/simulation/heston_mc_pricer.hpp"
#include "heston/simulation/milstein_stepper.hpp"
#include "heston/simulation/parallel.hpp"
#include "heston/simulation/qe_stepper.hpp"
#include "heston/simulation/stepper.hpp"

//Program mierzy, ile razy szybciej liczy się cena na wielu wątkach niż na jednym. Najpierw zmienia liczbę wątków, a potem rozmiar paczki. Wykresy z zapisanych plików CSV rysuje docs/scaling.tex

namespace {

    //Oba pomiary dotyczą tej samej ceny, dzięki temu można je ze sobą porównać

    constexpr std::uint64_t kSeed = 2026;
    constexpr std::size_t kNumSteps = 50;
    constexpr std::size_t kNumPaths = 100'000;

    const heston::HestonParams kModel({ .kappa = 2.0, .v_bar = 0.04, .gamma = 0.3, .rho = -0.5, .v0 = 0.04 });
    const heston::MarketParams kMarket({ .s0 = 100.0 });
    const heston::EuropeanOptionSpec kOption({ .strike = 100.0, .maturity = 1.0 });

    //Inne programy mogą pomiar tylko wydłużyć, dlatego powtarzam go przez sekundę, co najmniej pięć razy, i biorę najszybszy. Cenę zapisuję do zmiennej volatile, żeby kompilator nie pominął obliczeń, których wyniku nikt nie czyta

    template <typename Price>
    double fastest_seconds(const Price& price) {
        double best = std::numeric_limits<double>::infinity();
        double total = 0.0;
        for (int repeat = 0; repeat < 5 || total < 1.0; ++repeat) {
            const auto begin = std::chrono::steady_clock::now();
            [[maybe_unused]] volatile double result = price();
            const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - begin;
            best = std::min(best, elapsed.count());
            total += elapsed.count();
        }
        return best;
    }

    template <heston::HestonStepper Stepper>
    double pricer_seconds(std::size_t num_threads) {
        return fastest_seconds([&] {
            return heston::heston_mc_price<Stepper>(kModel, kMarket, kOption, kNumSteps, kNumPaths, kSeed, num_threads).price;
            });
    }

    //Przyspieszenie t(1) / t(p) dla p = 1, 2, ..., max_threads

    template <heston::HestonStepper Stepper>
    std::vector<double> thread_speedups(std::size_t max_threads) {
        const double single = pricer_seconds<Stepper>(1);
        std::vector<double> speedups{ 1.0 };
        for (std::size_t p = 2; p <= max_threads; ++p) {
            speedups.push_back(single / pricer_seconds<Stepper>(p));
        }
        return speedups;
    }

    //W heston_mc_price rozmiar paczki jest stały, dlatego tutaj powtarzam tę samą pętlę z rozmiarem podanym jako argument

    double batch_seconds(std::size_t paths_per_batch) {
        const heston::QeStepper stepper(kModel, kMarket, kOption.maturity() / static_cast<double>(kNumSteps));
        const heston::PathState start{ .log_s = std::log(kMarket.s0()), .v = kModel.v0() };

        const auto run_batch = [&](std::size_t batch, heston::Xoshiro256pp rng) {
            const std::size_t batch_paths = std::min(paths_per_batch, kNumPaths - batch * paths_per_batch);
            heston::RunningStats stats;
            for (std::size_t path = 0; path < batch_paths; ++path) {
                heston::PathState state = start;
                for (std::size_t i = 0; i < kNumSteps; ++i) {
                    stepper.step(state, rng);
                }
                stats.add(kOption.payoff(std::exp(state.log_s)));
            }
            return stats;
            };

        const std::size_t num_batches = (kNumPaths - 1) / paths_per_batch + 1;
        return fastest_seconds([&] {
            heston::RunningStats total;
            for (const heston::RunningStats& stats : heston::run_batches(num_batches, heston::default_num_threads(), kSeed, run_batch)) {
                total.merge(stats);
            }
            return total.mean();
            });
    }

}

int main() {
    std::ofstream threads_csv("scaling_threads.csv");
    std::ofstream batches_csv("scaling_batches.csv");

    //Tabele wypisuję w formacie Markdown

    std::cout << std::fixed << std::setprecision(2);

    const std::size_t max_threads = std::max(1u, std::thread::hardware_concurrency());
    const auto euler = thread_speedups<heston::EulerStepper>(max_threads);
    const auto milstein = thread_speedups<heston::MilsteinStepper>(max_threads);
    const auto aes = thread_speedups<heston::AesStepper>(max_threads);
    const auto qe = thread_speedups<heston::QeStepper>(max_threads);

    threads_csv << "num_threads,Euler,Milstein,AES,QE-M\n";
    std::cout << "\nSpeedup by number of threads\n\n| Threads | Euler | Milstein | AES | QE-M |\n|---|---|---|---|---|\n";
    for (std::size_t i = 0; i < max_threads; ++i) {
        threads_csv << i + 1 << ',' << euler[i] << ',' << milstein[i] << ',' << aes[i] << ',' << qe[i] << '\n';
        std::cout << "| " << i + 1 << " | " << euler[i] << " | " << milstein[i] << " | " << aes[i] << " | " << qe[i] << " |\n";
    }

    const std::size_t num_threads = heston::default_num_threads();
    const double single = pricer_seconds<heston::QeStepper>(1);

    batches_csv << "paths_per_batch,num_threads,speedup\n";
    std::cout << "\nQE-M speedup on " << num_threads << " threads by batch size\n\n| Paths per batch | Speedup |\n|---|---|\n";
    for (std::size_t paths_per_batch = 1; paths_per_batch <= 65'536; paths_per_batch *= 4) {
        const double speedup = single / batch_seconds(paths_per_batch);
        batches_csv << paths_per_batch << ',' << num_threads << ',' << speedup << '\n';
        std::cout << "| " << paths_per_batch << " | " << speedup << " |\n";
    }

    return 0;
}