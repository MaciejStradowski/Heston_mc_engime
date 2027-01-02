#include <cmath>

#include "heston/analytic/heston_cos_pricer.hpp"
#include "heston/simulation/aes_stepper.hpp"
#include "heston/simulation/euler_stepper.hpp"
#include "heston/simulation/heston_mc_pricer.hpp"
#include "test_helpers.hpp"

TEST_CASE("AES: moments of a single step", "[simulation]") {
    constexpr double dt = 0.25;

    //Liczba stopni swobody decyduje o sposobie losowania, kolejno delta = 0.08, 0 i 3.56

    const heston::HestonParams models[] = {
        test::kAndersen,
        heston::HestonParams({ .kappa = 0.0, .v_bar = 0.04, .gamma = 1.0, .rho = -0.9, .v0 = 0.5 }),
        heston::HestonParams({ .kappa = 2.0, .v_bar = 0.04, .gamma = 0.3, .rho = 0.5, .v0 = 0.09 })
    };

    for (const auto& model : models) {
        test::require_step_moments<heston::AesStepper>(model, dt, test::cir_step_moments(model, dt));
    }
}

TEST_CASE("AES: smaller bias than Euler in the Andersen stress test", "[simulation]") {
    const heston::EuropeanOptionSpec option({ .strike = 100.0, .maturity = 10.0 });
    const double expected = heston::heston_cos_price(test::kAndersen, test::kNoRates, option);
    const auto euler = heston::heston_mc_price<heston::EulerStepper>(test::kAndersen, test::kNoRates, option, 40, 20'000, 11);
    const auto aes = heston::heston_mc_price<heston::AesStepper>(test::kAndersen, test::kNoRates, option, 40, 20'000, 11);

    CAPTURE(euler.price, aes.price, expected);
    REQUIRE(std::abs(aes.price - expected) < 0.5 * std::abs(euler.price - expected));
}