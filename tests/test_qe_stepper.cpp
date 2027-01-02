#include "heston/analytic/heston_cos_pricer.hpp"
#include "heston/simulation/heston_mc_pricer.hpp"
#include "heston/simulation/qe_stepper.hpp"
#include "test_helpers.hpp"

TEST_CASE("QE-M: moments of a single step", "[simulation]") {
    constexpr double dt = 0.25;

    //Dla pierwszego zestawu działa gałąź wykładnicza, a dla dwóch pozostałych kwadratowa

    const heston::HestonParams models[] = {
        test::kAndersen,
        heston::HestonParams({ .kappa = 0.0, .v_bar = 0.04, .gamma = 1.0, .rho = -0.9, .v0 = 0.5 }),
        heston::HestonParams({ .kappa = 2.0, .v_bar = 0.04, .gamma = 0.3, .rho = 0.5, .v0 = 0.09 })
    };

    for (const auto& model : models) {
        test::require_step_moments<heston::QeStepper>(model, dt, test::cir_step_moments(model, dt));
    }
}

TEST_CASE("QE-M: matches COS in the Andersen stress test", "[simulation]") {

    //Euler przy tym samym kroku i cenie wykonania 100 myli się o około 2, a tutaj błąd ma się zmieścić w błędzie statystycznym

    for (const double strike : { 100.0, 140.0 }) {
        const heston::EuropeanOptionSpec option({ .strike = strike, .maturity = 10.0 });
        const auto result = heston::heston_mc_price<heston::QeStepper>(test::kAndersen, test::kNoRates, option, 40, 40'000, 11);
        CAPTURE(strike);
        test::require_price(result, heston::heston_cos_price(test::kAndersen, test::kNoRates, option));
    }
}