#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>

#include "heston/analytic/heston_cos_pricer.hpp"
#include "heston/core/types.hpp"
#include "heston/simulation/aes_stepper.hpp"
#include "heston/simulation/euler_stepper.hpp"
#include "heston/simulation/heston_mc_pricer.hpp"
#include "heston/simulation/milstein_stepper.hpp"
#include "heston/simulation/qe_stepper.hpp"
#include "heston/simulation/stepper.hpp"

//Program pokazuje całą bibliotekę na przykładzie. Opcję europejską wycenia każdym schematem i porównuje z dokładną ceną z metody COS, a opcję azjatycką, dla której takiej ceny nie ma, tylko symulacją

namespace {

    //Jeden krok na miesiąc, średnia w opcji azjatyckiej też jest liczona z cen na koniec każdego miesiąca

    constexpr std::size_t kMonthsPerYear = 12;
    constexpr std::size_t kNumPaths = 1'000'000;
    constexpr std::uint64_t kSeed = 17;

    const heston::MarketParams kMarket({ .s0 = 100.0 });

    template <heston::HestonStepper Stepper>
    void print_row(const std::string& scheme, const heston::HestonParams& model, std::size_t years, double cos_price) {
        const double maturity = static_cast<double>(years);
        const std::size_t num_months = years * kMonthsPerYear;
        const heston::EuropeanOptionSpec european({ .strike = 100.0, .maturity = maturity });
        const heston::AsianOptionSpec asian({ .strike = 100.0, .maturity = maturity, .num_dates = num_months });

        const auto european_result = heston::heston_mc_price<Stepper>(model, kMarket, european, num_months, kNumPaths, kSeed);
        const auto asian_result = heston::heston_mc_asian_price<Stepper>(model, kMarket, asian, 1, kNumPaths, kSeed);

        std::cout << std::left << std::setw(10) << scheme << std::right
            << std::setw(10) << european_result.price
            << std::setw(12) << european_result.std_error
            << std::setw(14) << std::showpos << european_result.price - cos_price << std::noshowpos
            << std::setw(10) << asian_result.price
            << std::setw(12) << asian_result.std_error << '\n';
    }

    void print_table(const std::string& name, const heston::HestonParams& model, std::size_t years) {
        const heston::EuropeanOptionSpec european({ .strike = 100.0, .maturity = static_cast<double>(years) });
        const double cos_price = heston::heston_cos_price(model, kMarket, european);

        std::cout << '\n' << name << ", T = " << years << ", exact European price (COS): " << cos_price << "\n\n"
            << "Scheme      European  Std. error  Error vs COS     Asian  Std. error\n";
        print_row<heston::EulerStepper>("Euler", model, years, cos_price);
        print_row<heston::MilsteinStepper>("Milstein", model, years, cos_price);
        print_row<heston::AesStepper>("AES", model, years, cos_price);
        print_row<heston::QeStepper>("QE-M", model, years, cos_price);
    }

}

int main() {
    std::cout << std::fixed << std::setprecision(4)
        << "Heston call prices, S0 = K = 100, one time step per month, " << kNumPaths << " paths\n";

    print_table("Mild parameters", heston::HestonParams({ .kappa = 2.0, .v_bar = 0.04, .gamma = 0.3, .rho = -0.5, .v0 = 0.04 }), 1);
    print_table("Andersen stress test", heston::HestonParams({ .kappa = 0.5, .v_bar = 0.04, .gamma = 1.0, .rho = -0.9, .v0 = 0.04 }), 10);
    return 0;
}