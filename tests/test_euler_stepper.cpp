#include <cmath>

#include "heston/analytic/black_scholes.hpp"
#include "heston/analytic/heston_cos_pricer.hpp"
#include "heston/simulation/euler_stepper.hpp"
#include "heston/simulation/heston_mc_pricer.hpp"
#include "test_helpers.hpp"

using Catch::Matchers::WithinAbs;

TEST_CASE("Euler: moments of a single step", "[simulation]") {
    const heston::HestonParams model({ .kappa = 2.0, .v_bar = 0.04, .gamma = 0.3, .rho = -0.5, .v0 = 0.09 });
    constexpr double dt = 0.25;
    test::require_step_moments<heston::EulerStepper>(model, dt, {
        .mean_v = 0.09 + 2.0 * (0.04 - 0.09) * dt,
        .var_v = 0.3 * 0.3 * 0.09 * dt,
        .var_log_s = 0.09 * dt,
        .covariance = -0.5 * 0.3 * 0.09 * dt
        });
}

TEST_CASE("Euler: negative variance is truncated only inside the formulas", "[simulation]") {
    constexpr double dt = 0.25;
    const heston::EulerStepper stepper(test::kMild, test::kWithRates, dt);
    heston::Xoshiro256pp rng(3);
    heston::PathState state{ .log_s = 0.0, .v = -0.01 };
    stepper.step(state, rng);

    //Dla v < 0 nie ma losowości, a samo v wraca w górę od -0.01, a nie od zera

    REQUIRE_THAT(state.log_s, WithinAbs(0.03 * dt, 1e-15));
    REQUIRE_THAT(state.v, WithinAbs(-0.01 + 2.0 * 0.04 * dt, 1e-15));
}

TEST_CASE("Euler: matches Black-Scholes for constant variance", "[simulation]") {

    //Przy stałej wariancji schemat nie ma błędu dyskretyzacji, zostaje tylko błąd statystyczny

    const heston::HestonParams model({ .kappa = 2.0, .v_bar = 0.04, .gamma = 0.0, .rho = -0.5, .v0 = 0.04 });
    const heston::EuropeanOptionSpec option({ .strike = 105.0, .maturity = 1.0 });
    const auto result = heston::heston_mc_price<heston::EulerStepper>(model, test::kWithRates, option, 4, 100'000, 2026);
    test::require_price(result, heston::black_scholes_price(test::kWithRates, option, 0.2));
}

TEST_CASE("Euler: bias decreases with the time step", "[simulation]") {

    //Duży błąd w stress teście to cecha schematu, a nie błąd w kodzie, ale musi maleć razem z krokiem

    const heston::EuropeanOptionSpec option({ .strike = 100.0, .maturity = 10.0 });
    const double expected = heston::heston_cos_price(test::kAndersen, test::kNoRates, option);
    const auto coarse = heston::heston_mc_price<heston::EulerStepper>(test::kAndersen, test::kNoRates, option, 10, 20'000, 11);
    const auto fine = heston::heston_mc_price<heston::EulerStepper>(test::kAndersen, test::kNoRates, option, 80, 20'000, 11);

    CAPTURE(coarse.price, fine.price, expected);
    REQUIRE(coarse.price - expected > 10.0 * coarse.std_error);
    REQUIRE(std::abs(fine.price - expected) < 0.5 * (coarse.price - expected));
}