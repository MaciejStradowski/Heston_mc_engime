#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>

#include "heston/core/types.hpp"
#include "heston/simulation/aes_stepper.hpp"
#include "heston/simulation/euler_stepper.hpp"
#include "heston/simulation/heston_mc_pricer.hpp"
#include "heston/simulation/milstein_stepper.hpp"
#include "heston/simulation/parallel.hpp"
#include "heston/simulation/qe_stepper.hpp"
#include "heston/simulation/stepper.hpp"

//Program mierzy czas wyceny tej samej opcji azjatyckiej co comparison.py, na jednym wątku i na wielu. Oba programy wypisują wiersze tej samej tabeli w formacie Markdown

namespace {

    const heston::HestonParams kModel({ .kappa = 2.0, .v_bar = 0.04, .gamma = 0.3, .rho = -0.5, .v0 = 0.04 });
    const heston::MarketParams kMarket({ .s0 = 100.0 });
    const heston::AsianOptionSpec kOption({ .strike = 100.0, .maturity = 1.0, .num_dates = 12 });

    struct Measurement {
        double seconds{};
        double price{};
    };

    //Inne programy mogą pomiar tylko wydłużyć, dlatego powtarzam go dziesięć razy i biorę najszybszy

    template <heston::HestonStepper Stepper>
    Measurement measure(std::size_t num_threads) {
        Measurement result{ .seconds = std::numeric_limits<double>::infinity() };
        for (int repeat = 0; repeat < 10; ++repeat) {
            const auto begin = std::chrono::steady_clock::now();
            result.price = heston::heston_mc_asian_price<Stepper>(kModel, kMarket, kOption, 4, 100'000, 2026, num_threads).price;
            const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - begin;
            result.seconds = std::min(result.seconds, elapsed.count());
        }
        return result;
    }

    void print_rows(const std::string& version, std::size_t num_threads) {
        const std::array results{
            measure<heston::EulerStepper>(num_threads),
            measure<heston::MilsteinStepper>(num_threads),
            measure<heston::AesStepper>(num_threads),
            measure<heston::QeStepper>(num_threads)
        };

        std::cout << "| " << version << ", time [s] |";
        for (const Measurement& result : results) {
            std::cout << ' ' << result.seconds << " |";
        }
        std::cout << "\n| " << version << ", price |";
        for (const Measurement& result : results) {
            std::cout << ' ' << result.price << " |";
        }
        std::cout << '\n';
    }

}

int main() {
    const std::size_t num_threads = heston::default_num_threads();
    std::cout << std::fixed << std::setprecision(4);
    print_rows("C++, 1 thread", 1);
    print_rows("C++, " + std::to_string(num_threads) + " threads", num_threads);
    return 0;
}