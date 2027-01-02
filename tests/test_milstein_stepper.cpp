#include <cmath>
#include <cstdint>

#include "heston/analytic/heston_cos_pricer.hpp"
#include "heston/core/distributions.hpp"
#include "heston/simulation/euler_stepper.hpp"
#include "heston/simulation/heston_mc_pricer.hpp"
#include "heston/simulation/milstein_stepper.hpp"
#include "test_helpers.hpp"

using Catch::Matchers::WithinAbs;

TEST_CASE("Milstein: moments of a single step", "[simulation]") {
    const heston::HestonParams model({ .kappa = 2.0, .v_bar = 0.04, .gamma = 0.6, .rho = -0.5, .v0 = 0.09 });
    constexpr double dt = 0.25;

    //Poprawka ma średnią zero, więc względem Eulera zmienia tylko wariancję v

    test::require_step_moments<heston::MilsteinStepper>(model, dt, {
        .mean_v = 0.09 + 2.0 * (0.04 - 0.09) * dt,
        .var_v = 0.6 * 0.6 * 0.09 * dt + std::pow(0.6, 4) * dt * dt / 8.0,
        .var_log_s = 0.09 * dt,
        .covariance = -0.5 * 0.6 * 0.09 * dt
        });
}

TEST_CASE("Milstein: differs from Euler only by the correction", "[simulation]") {
    constexpr double dt = 1.0 / 32.0;
    const heston::EulerStepper euler(test::kAndersen, test::kWithRates, dt);
    const heston::MilsteinStepper milstein(test::kAndersen, test::kWithRates, dt);

    //Dla v <= 0 poprawka ma zniknąć i oba schematy mają dać to samo

    for (const double v : { 0.04, 0.5, 0.0, -0.01 }) {
        for (std::uint64_t seed = 1; seed <= 20; ++seed) {
            heston::Xoshiro256pp rng_euler(seed);
            heston::Xoshiro256pp rng_milstein(seed);
            heston::Xoshiro256pp rng_z(seed);
            heston::PathState state_euler{ .log_s = 0.0, .v = v };
            heston::PathState state_milstein{ .log_s = 0.0, .v = v };
            euler.step(state_euler, rng_euler);
            milstein.step(state_milstein, rng_milstein);

            const double z_v = heston::sample_normal(rng_z);
            const double correction = (v > 0.0) ? 0.25 * dt * (z_v * z_v - 1.0) : 0.0;
            CAPTURE(v, seed);
            REQUIRE(state_milstein.log_s == state_euler.log_s);
            REQUIRE_THAT(state_milstein.v - state_euler.v, WithinAbs(correction, 1e-14));
        }
    }
}

TEST_CASE("Milstein: smaller bias than Euler in the Andersen stress test", "[simulation]") {
    const heston::EuropeanOptionSpec option({ .strike = 100.0, .maturity = 10.0 });
    const double expected = heston::heston_cos_price(test::kAndersen, test::kNoRates, option);
    const auto euler = heston::heston_mc_price<heston::EulerStepper>(test::kAndersen, test::kNoRates, option, 40, 20'000, 11);
    const auto milstein = heston::heston_mc_price<heston::MilsteinStepper>(test::kAndersen, test::kNoRates, option, 40, 20'000, 11);

    CAPTURE(euler.price, milstein.price, expected);
    REQUIRE(std::abs(milstein.price - expected) < 0.5 * std::abs(euler.price - expected));
}