#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <cstdint>

#include "heston/simulation/milstein_stepper.hpp"
#include "heston/analytic/black_scholes.hpp"
#include "heston/analytic/cos_pricer.hpp"
#include "heston/simulation/euler_stepper.hpp"
#include "heston/simulation/mc_pricer.hpp"
#include "heston/simulation/aes_stepper.hpp"
#include "heston/simulation/qe_stepper.hpp"

using Catch::Matchers::WithinAbs;


//Sprawdzane już przy kompilacji, schematy muszą pasować do pętli Monte Carlo

static_assert(heston::HestonStepper<heston::EulerStepper>);
static_assert(heston::HestonStepper<heston::MilsteinStepper>);
static_assert(!heston::HestonStepper<heston::RunningStats>);
static_assert(heston::HestonStepper<heston::AesStepper>);
static_assert(heston::HestonStepper<heston::QeStepper>);

TEST_CASE("RunningStats: mean and standard error", "[simulation]") {
    heston::RunningStats stats;
    REQUIRE(stats.std_error() == 0.0);

    for (const double x : { 1.0, 2.0, 3.0, 4.0 }) {
        stats.add(x);
    }

    //Wariancja z próby to 5/3, więc błąd standardowy to sqrt(5/3 / 4)

    REQUIRE(stats.count() == 4);
    REQUIRE_THAT(stats.mean(), WithinAbs(2.5, 1e-15));
    REQUIRE_THAT(stats.std_error(), WithinAbs(std::sqrt(5.0 / 12.0), 1e-15));
}

TEST_CASE("Euler: matches Black-Scholes for constant variance", "[simulation]") {

    //Dla gamma = 0 i v0 = v_bar wariancja jest stała, więc schemat nie ma błędu dyskretyzacji i zostaje tylko błąd statystyczny

    const heston::HestonParams model({
        .kappa = 2.0, .v_bar = 0.04, .gamma = 0.0, .rho = -0.5, .v0 = 0.04
        });
    const heston::MarketParams market({ .s0 = 100.0, .r = 0.05, .q = 0.02 });

    for (const auto type : { heston::OptionType::Call, heston::OptionType::Put }) {
        const heston::OptionSpec option({ .strike = 105.0, .maturity = 1.0, .type = type });
        const auto result = heston::mc_european_price<heston::EulerStepper>(model, market, option, 4, 100'000, 2026);
        const double expected = heston::black_scholes_price(market, option, 0.2);
        CAPTURE(result.price, result.std_error, expected);
        REQUIRE(result.num_paths == 100'000);
        REQUIRE_THAT(result.price, WithinAbs(expected, 4.0 * result.std_error));
    }
}

TEST_CASE("Euler: matches COS in the mild regime", "[simulation]") {
    const heston::HestonParams mild({
        .kappa = 2.0, .v_bar = 0.04, .gamma = 0.3, .rho = -0.5, .v0 = 0.04
        });
    const heston::MarketParams market({ .s0 = 100.0 });

    //Skrajne ceny wykonania są potrzebne, bo to na nich najlepiej widać korelację ceny i wariancji

    for (const double strike : { 80.0, 100.0, 130.0 }) {
        const heston::OptionSpec option({ .strike = strike, .maturity = 1.0 });
        const auto result = heston::mc_european_price<heston::EulerStepper>(mild, market, option, 32, 40'000, 7);
        const double expected = heston::heston_cos_price(mild, market, option);
        CAPTURE(strike, result.price, result.std_error, expected);
        REQUIRE_THAT(result.price, WithinAbs(expected, 4.0 * result.std_error));
    }
}

TEST_CASE("Euler: discretization bias in the Andersen stress test", "[simulation]") {

    //Przy mocno naruszonym warunku Fellera Euler ma duży błąd dyskretyzacji. Nie jest to błąd w kodzie, tylko cecha schematu, dlatego sprawdzam czy maleje razem z krokiem

    const heston::HestonParams andersen({
        .kappa = 0.5, .v_bar = 0.04, .gamma = 1.0, .rho = -0.9, .v0 = 0.04
        });
    const heston::MarketParams market({ .s0 = 100.0 });
    const heston::OptionSpec option({ .strike = 100.0, .maturity = 10.0 });
    const double expected = heston::heston_cos_price(andersen, market, option);

    const auto coarse = heston::mc_european_price<heston::EulerStepper>(andersen, market, option, 10, 20'000, 11);
    const auto fine = heston::mc_european_price<heston::EulerStepper>(andersen, market, option, 80, 20'000, 11);
    const double coarse_bias = coarse.price - expected;
    const double fine_bias = fine.price - expected;

    CAPTURE(coarse_bias, fine_bias, fine.std_error);
    REQUIRE(coarse_bias > 10.0 * coarse.std_error);
    REQUIRE(std::abs(fine_bias) < 0.5 * coarse_bias);
}

TEST_CASE("Euler: martingale property and mean variance", "[simulation]") {
    const heston::HestonParams model({
        .kappa = 2.0, .v_bar = 0.04, .gamma = 0.3, .rho = -0.5, .v0 = 0.09
        });
    const heston::MarketParams market({ .s0 = 100.0, .r = 0.05, .q = 0.02 });
    constexpr int num_steps = 32;
    constexpr double maturity = 1.0;
    constexpr double dt = maturity / num_steps;

    const heston::EulerStepper stepper(model, market, dt);
    heston::Xoshiro256pp rng(5);
    heston::RunningStats discounted_spot;
    heston::RunningStats variance;

    for (int path = 0; path < 40'000; ++path) {
        heston::PathState state{ .log_s = std::log(100.0), .v = 0.09 };
        for (int i = 0; i < num_steps; ++i) {
            stepper.step(state, rng);
        }
        discounted_spot.add(std::exp(state.log_s - 0.03 * maturity));
        variance.add(state.v);
    }

    REQUIRE_THAT(discounted_spot.mean(), WithinAbs(100.0, 4.0 * discounted_spot.std_error()));

    //Test martyngałowy nie wykryje błędu w wariancji, dlatego sprawdzam ją osobno. W schemacie Eulera zamiast exp(-kappa T) pojawia się (1 - kappa dt)^n

    const double expected_variance = 0.04 + 0.05 * std::pow(1.0 - 2.0 * dt, num_steps);
    REQUIRE_THAT(variance.mean(), WithinAbs(expected_variance, 4.0 * variance.std_error()));
}

TEST_CASE("Monte Carlo: reproducibility and validation", "[simulation]") {
    const heston::HestonParams model({
        .kappa = 0.5, .v_bar = 0.04, .gamma = 1.0, .rho = -0.9, .v0 = 0.04
        });
    const heston::MarketParams market({ .s0 = 100.0 });
    const heston::OptionSpec option({ .strike = 100.0, .maturity = 1.0 });

    //To samo ziarno musi dać dokładnie ten sam wynik, a inne ziarno inny

    const auto first = heston::mc_european_price<heston::EulerStepper>(model, market, option, 10, 1'000, 1);
    const auto second = heston::mc_european_price<heston::EulerStepper>(model, market, option, 10, 1'000, 1);
    const auto other = heston::mc_european_price<heston::EulerStepper>(model, market, option, 10, 1'000, 2);
    REQUIRE(first.price == second.price);
    REQUIRE(first.std_error == second.std_error);
    REQUIRE(first.price != other.price);

    const double nan = std::numeric_limits<double>::quiet_NaN();
    REQUIRE_THROWS_AS(heston::EulerStepper(model, market, 0.0), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::EulerStepper(model, market, -0.1), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::EulerStepper(model, market, nan), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::mc_european_price<heston::EulerStepper>(model, market, option, 0, 1'000, 1), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::mc_european_price<heston::EulerStepper>(model, market, option, 10, 1, 1), std::invalid_argument);
}

TEST_CASE("Milstein: single step differs from Euler only by the correction", "[simulation]") {
    const heston::HestonParams model({
        .kappa = 0.5, .v_bar = 0.04, .gamma = 1.0, .rho = -0.9, .v0 = 0.04
        });
    const heston::MarketParams market({ .s0 = 100.0, .r = 0.05, .q = 0.02 });
    constexpr double dt = 1.0 / 32.0;
    const heston::EulerStepper euler(model, market, dt);
    const heston::MilsteinStepper milstein(model, market, dt);

    //Dla v <= 0 poprawka ma zniknąć i oba schematy mają dać to samo

    for (const double v : { 0.04, 0.5, 0.0, -0.01 }) {
        for (std::uint64_t seed = 1; seed <= 100; ++seed) {
            heston::Xoshiro256pp rng_euler(seed);
            heston::Xoshiro256pp rng_milstein(seed);
            heston::Xoshiro256pp rng_z(seed);
            heston::PathState state_euler{ .log_s = 0.0, .v = v };
            heston::PathState state_milstein{ .log_s = 0.0, .v = v };
            euler.step(state_euler, rng_euler);
            milstein.step(state_milstein, rng_milstein);

            const double z_v = heston::sample_normal(rng_z);
            const double correction = (v > 0.0) ? 0.25 * dt * (z_v * z_v - 1.0) : 0.0;
            CAPTURE(v, seed, z_v);
            REQUIRE(state_milstein.log_s == state_euler.log_s);
            REQUIRE_THAT(state_milstein.v - state_euler.v, WithinAbs(correction, 1e-14));
        }
    }
}

TEST_CASE("Milstein: matches COS in the mild regime", "[simulation]") {
    const heston::HestonParams mild({
        .kappa = 2.0, .v_bar = 0.04, .gamma = 0.3, .rho = -0.5, .v0 = 0.04
        });
    const heston::MarketParams market({ .s0 = 100.0 });

    for (const double strike : { 80.0, 100.0, 130.0 }) {
        const heston::OptionSpec option({ .strike = strike, .maturity = 1.0 });
        const auto result = heston::mc_european_price<heston::MilsteinStepper>(mild, market, option, 32, 40'000, 7);
        const double expected = heston::heston_cos_price(mild, market, option);
        CAPTURE(strike, result.price, result.std_error, expected);
        REQUIRE_THAT(result.price, WithinAbs(expected, 4.0 * result.std_error));
    }
}

TEST_CASE("Milstein: smaller bias than Euler in the Andersen stress test", "[simulation]") {
    const heston::HestonParams andersen({
        .kappa = 0.5, .v_bar = 0.04, .gamma = 1.0, .rho = -0.9, .v0 = 0.04
        });
    const heston::MarketParams market({ .s0 = 100.0 });
    const heston::OptionSpec option({ .strike = 100.0, .maturity = 10.0 });
    const double expected = heston::heston_cos_price(andersen, market, option);

    const auto euler = heston::mc_european_price<heston::EulerStepper>(andersen, market, option, 40, 20'000, 11);
    const auto milstein = heston::mc_european_price<heston::MilsteinStepper>(andersen, market, option, 40, 20'000, 11);
    const double euler_bias = euler.price - expected;
    const double milstein_bias = milstein.price - expected;

    CAPTURE(euler_bias, milstein_bias, milstein.std_error);
    REQUIRE(std::abs(milstein_bias) < 0.5 * euler_bias);
}

TEST_CASE("Milstein: validation", "[simulation]") {
    const heston::HestonParams model({
        .kappa = 0.5, .v_bar = 0.04, .gamma = 1.0, .rho = -0.9, .v0 = 0.04
        });
    const heston::MarketParams market({ .s0 = 100.0 });
    const double nan = std::numeric_limits<double>::quiet_NaN();
    REQUIRE_THROWS_AS(heston::MilsteinStepper(model, market, 0.0), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::MilsteinStepper(model, market, -0.1), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::MilsteinStepper(model, market, nan), std::invalid_argument);
}

TEST_CASE("AES: exact moments of the variance and log-price increment", "[simulation]") {
    const heston::MarketParams market({ .s0 = 100.0, .r = 0.05, .q = 0.02 });
    constexpr double dt = 0.25;
    constexpr double gamma = 1.0;
    constexpr double v_bar = 0.04;
    constexpr double rho = -0.9;
    constexpr int num_samples = 50'000;

    for (const double kappa : { 0.0, 0.5 }) {
        for (const double v : { 0.04, 0.5 }) {
            const heston::HestonParams model({
                .kappa = kappa, .v_bar = v_bar, .gamma = gamma, .rho = rho, .v0 = v
                });
            const heston::AesStepper stepper(model, market, dt);

            //Dokładna średnia i wariancja procesu CIR po czasie dt, dla kappa = 0 biorę granicę

            const double decay = std::exp(-kappa * dt);
            const double integrated_decay = (kappa > 0.0) ? (1.0 - decay) / kappa : dt;
            const double mean = v_bar + (v - v_bar) * decay;
            const double variance = gamma * gamma * integrated_decay * (v * decay + 0.5 * v_bar * (1.0 - decay));

            heston::Xoshiro256pp rng(17);
            heston::RunningStats v_mean;
            heston::RunningStats v_variance;
            heston::RunningStats growth;
            heston::RunningStats residual_stats;
            heston::RunningStats covariance;
            int num_negative = 0;

            for (int i = 0; i < num_samples; ++i) {
                heston::PathState state{ .log_s = 0.0, .v = v };
                stepper.step(state, rng);
                num_negative += (state.v < 0.0);
                v_mean.add(state.v);
                v_variance.add((state.v - mean) * (state.v - mean));
                growth.add(std::exp(state.log_s));

                //Odejmuję od logarytmu ceny wszystko co wynika z wariancji, reszta ma być z nią nieskorelowana

                const double integrated_v = 0.5 * dt * (v + state.v);
                const double integral = (state.v - v - kappa * v_bar * dt + kappa * integrated_v) / gamma;
                const double residual = state.log_s + 0.5 * integrated_v - rho * integral;
                residual_stats.add(residual);
                covariance.add(residual * (state.v - mean));
            }

            const double residual_variance = residual_stats.std_error() * residual_stats.std_error() * num_samples;
            const double expected_residual_variance = (1.0 - rho * rho) * 0.5 * dt * (v + mean);

            CAPTURE(kappa, v);
            REQUIRE(num_negative == 0);
            REQUIRE_THAT(v_mean.mean(), WithinAbs(mean, 4.0 * v_mean.std_error()));
            REQUIRE_THAT(v_variance.mean(), WithinAbs(variance, 4.0 * v_variance.std_error()));
            REQUIRE_THAT(growth.mean(), WithinAbs(std::exp(0.03 * dt), 4.0 * growth.std_error()));
            REQUIRE_THAT(residual_variance, WithinAbs(expected_residual_variance, 0.05 * expected_residual_variance));
            REQUIRE_THAT(covariance.mean(), WithinAbs(0.0, 4.0 * covariance.std_error()));
        }
    }
}

TEST_CASE("AES: matches COS in the mild regime", "[simulation]") {
    const heston::HestonParams mild({
        .kappa = 2.0, .v_bar = 0.04, .gamma = 0.3, .rho = -0.5, .v0 = 0.04
        });
    const heston::MarketParams market({ .s0 = 100.0 });

    for (const double strike : { 80.0, 100.0, 130.0 }) {
        const heston::OptionSpec option({ .strike = strike, .maturity = 1.0 });
        const auto result = heston::mc_european_price<heston::AesStepper>(mild, market, option, 32, 40'000, 7);
        const double expected = heston::heston_cos_price(mild, market, option);
        CAPTURE(strike, result.price, result.std_error, expected);
        REQUIRE_THAT(result.price, WithinAbs(expected, 4.0 * result.std_error));
    }
}

TEST_CASE("AES: smaller bias than Euler in the Andersen stress test", "[simulation]") {
    const heston::HestonParams andersen({
        .kappa = 0.5, .v_bar = 0.04, .gamma = 1.0, .rho = -0.9, .v0 = 0.04
        });
    const heston::MarketParams market({ .s0 = 100.0 });
    const heston::OptionSpec option({ .strike = 100.0, .maturity = 10.0 });
    const double expected = heston::heston_cos_price(andersen, market, option);

    const auto euler = heston::mc_european_price<heston::EulerStepper>(andersen, market, option, 40, 20'000, 11);
    const auto aes = heston::mc_european_price<heston::AesStepper>(andersen, market, option, 40, 20'000, 11);
    const double euler_bias = euler.price - expected;
    const double aes_bias = aes.price - expected;

    CAPTURE(euler_bias, aes_bias, aes.std_error);
    REQUIRE(std::abs(aes_bias) < 0.5 * euler_bias);
}

TEST_CASE("AES: edge cases and validation", "[simulation]") {
    const heston::HestonParams model({
        .kappa = 0.5, .v_bar = 0.04, .gamma = 1.0, .rho = -0.9, .v0 = 0.04
        });
    const heston::HestonParams zero_gamma({
        .kappa = 0.5, .v_bar = 0.04, .gamma = 0.0, .rho = -0.9, .v0 = 0.04
        });
    const heston::MarketParams market({ .s0 = 100.0 });
    const double nan = std::numeric_limits<double>::quiet_NaN();
    REQUIRE_THROWS_AS(heston::AesStepper(model, market, 0.0), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::AesStepper(model, market, -0.1), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::AesStepper(model, market, nan), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::AesStepper(zero_gamma, market, 0.1), std::invalid_argument);

    //Przy dodatniej korelacji i ogromnym kroku poprawka martyngałowa nie istnieje, wynik i tak musi być skończony

    const heston::HestonParams positive_rho({
        .kappa = 4.0, .v_bar = 0.04, .gamma = 2.0, .rho = 0.9, .v0 = 0.04
        });
    heston::Xoshiro256pp rng(3);
    heston::PathState state{ .log_s = 0.0, .v = 0.04 };
    heston::AesStepper(positive_rho, market, 5.0).step(state, rng);
    REQUIRE(std::isfinite(state.log_s));
    REQUIRE(std::isfinite(state.v));
}

TEST_CASE("QE-M: exact moments and martingale property in a single step", "[simulation]") {
    const heston::MarketParams market({ .s0 = 100.0, .r = 0.05, .q = 0.02 });
    constexpr double dt = 1.0 / 32.0;
    constexpr double gamma = 1.0;
    constexpr double v_bar = 0.04;
    constexpr double rho = -0.9;
    constexpr int num_samples = 50'000;

    for (const double kappa : { 0.0, 0.5 }) {

        //Dla v = 0.04 działa gałąź kwadratowa, a dla v = 0.01 wykładnicza

        for (const double v : { 0.04, 0.01 }) {
            const heston::HestonParams model({
                .kappa = kappa, .v_bar = v_bar, .gamma = gamma, .rho = rho, .v0 = v
                });
            const heston::QeStepper stepper(model, market, dt);

            const double decay = std::exp(-kappa * dt);
            const double integrated_decay = (kappa > 0.0) ? (1.0 - decay) / kappa : dt;
            const double mean = v_bar + (v - v_bar) * decay;
            const double variance = gamma * gamma * integrated_decay * (v * decay + 0.5 * v_bar * (1.0 - decay));

            heston::Xoshiro256pp rng(17);
            heston::RunningStats v_mean;
            heston::RunningStats v_variance;
            heston::RunningStats growth;
            heston::RunningStats residual_stats;
            heston::RunningStats covariance;
            int num_negative = 0;

            for (int i = 0; i < num_samples; ++i) {
                heston::PathState state{ .log_s = 0.0, .v = v };
                stepper.step(state, rng);
                num_negative += (state.v < 0.0);
                v_mean.add(state.v);
                v_variance.add((state.v - mean) * (state.v - mean));
                growth.add(std::exp(state.log_s));

                //Tak jak w AES odejmuję od logarytmu ceny wszystko co wynika z wariancji, reszta ma być z nią nieskorelowana

                const double integrated_v = 0.5 * dt * (v + state.v);
                const double integral = (state.v - v - kappa * v_bar * dt + kappa * integrated_v) / gamma;
                const double residual = state.log_s + 0.5 * integrated_v - rho * integral;
                residual_stats.add(residual);
                covariance.add(residual * (state.v - mean));
            }

            const double residual_variance = residual_stats.std_error() * residual_stats.std_error() * num_samples;
            const double expected_residual_variance = (1.0 - rho * rho) * 0.5 * dt * (v + mean);

            CAPTURE(kappa, v);
            REQUIRE(num_negative == 0);
            REQUIRE_THAT(v_mean.mean(), WithinAbs(mean, 4.0 * v_mean.std_error()));
            REQUIRE_THAT(v_variance.mean(), WithinAbs(variance, 4.0 * v_variance.std_error()));
            REQUIRE_THAT(growth.mean(), WithinAbs(std::exp(0.03 * dt), 4.0 * growth.std_error()));
            REQUIRE_THAT(residual_variance, WithinAbs(expected_residual_variance, 0.05 * expected_residual_variance));
            REQUIRE_THAT(covariance.mean(), WithinAbs(0.0, 4.0 * covariance.std_error()));
        }
    }
}

TEST_CASE("QE-M: matches COS in the mild regime", "[simulation]") {
    const heston::HestonParams mild({
        .kappa = 2.0, .v_bar = 0.04, .gamma = 0.3, .rho = -0.5, .v0 = 0.04
        });
    const heston::MarketParams market({ .s0 = 100.0 });

    for (const double strike : { 80.0, 100.0, 130.0 }) {
        const heston::OptionSpec option({ .strike = strike, .maturity = 1.0 });
        const auto result = heston::mc_european_price<heston::QeStepper>(mild, market, option, 32, 40'000, 7);
        const double expected = heston::heston_cos_price(mild, market, option);
        CAPTURE(strike, result.price, result.std_error, expected);
        REQUIRE_THAT(result.price, WithinAbs(expected, 4.0 * result.std_error));
    }
}

TEST_CASE("QE-M: matches COS in the Andersen stress test", "[simulation]") {
    const heston::HestonParams andersen({
        .kappa = 0.5, .v_bar = 0.04, .gamma = 1.0, .rho = -0.9, .v0 = 0.04
        });
    const heston::MarketParams market({ .s0 = 100.0 });

    //Euler przy tym samym kroku myli się o około 2, a tutaj błąd ma się zmieścić w błędzie statystycznym

    for (const double strike : { 100.0, 140.0 }) {
        const heston::OptionSpec option({ .strike = strike, .maturity = 10.0 });
        const auto result = heston::mc_european_price<heston::QeStepper>(andersen, market, option, 40, 40'000, 11);
        const double expected = heston::heston_cos_price(andersen, market, option);
        CAPTURE(strike, result.price, result.std_error, expected);
        REQUIRE_THAT(result.price, WithinAbs(expected, 4.0 * result.std_error));
    }
}

TEST_CASE("QE-M: edge cases and validation", "[simulation]") {
    const heston::MarketParams market({ .s0 = 100.0 });
    heston::Xoshiro256pp rng(3);

    //Dla kappa = 0 i v = 0 wariancja zostaje w zerze, a cena się nie zmienia

    const heston::HestonParams absorbed({
        .kappa = 0.0, .v_bar = 0.04, .gamma = 1.0, .rho = -0.9, .v0 = 0.0
        });
    heston::PathState state{ .log_s = 1.0, .v = 0.0 };
    heston::QeStepper(absorbed, market, 0.1).step(state, rng);
    REQUIRE(state.v == 0.0);
    REQUIRE(state.log_s == 1.0);

    //Tak samo dla wariancji tak małej, że kwadrat jej średniej zaokrągla się do zera

    const heston::HestonParams zero_v_bar({
        .kappa = 2.0, .v_bar = 0.0, .gamma = 0.3, .rho = -0.7, .v0 = 1e-170
        });
    state = { .log_s = 1.0, .v = 1e-170 };
    heston::QeStepper(zero_v_bar, market, 0.1).step(state, rng);
    REQUIRE(state.v == 0.0);
    REQUIRE(state.log_s == 1.0);

    //Przy dodatniej korelacji i ogromnym kroku poprawka martyngałowa nie istnieje, wynik i tak musi być skończony

    const heston::HestonParams positive_rho({
        .kappa = 4.0, .v_bar = 0.04, .gamma = 2.0, .rho = 0.9, .v0 = 0.04
        });
    const heston::QeStepper large_step(positive_rho, market, 5.0);
    bool all_finite = true;
    for (int i = 0; i < 1'000; ++i) {
        state = { .log_s = 0.0, .v = 0.04 };
        large_step.step(state, rng);
        all_finite = all_finite && std::isfinite(state.log_s) && std::isfinite(state.v);
    }
    REQUIRE(all_finite);

    const heston::HestonParams zero_gamma({
        .kappa = 0.5, .v_bar = 0.04, .gamma = 0.0, .rho = -0.9, .v0 = 0.04
        });
    const double nan = std::numeric_limits<double>::quiet_NaN();
    REQUIRE_THROWS_AS(heston::QeStepper(absorbed, market, 0.0), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::QeStepper(absorbed, market, -0.1), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::QeStepper(absorbed, market, nan), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::QeStepper(zero_gamma, market, 0.1), std::invalid_argument);
}


TEST_CASE("AES and QE-M: small gamma and v0 different from v_bar", "[simulation]") {
    const heston::MarketParams market({ .s0 = 100.0 });
    const heston::OptionSpec option({ .strike = 100.0, .maturity = 1.0 });

    //We wzorach dzielę przez gamma, więc dla małej gammy widać każdy błąd w przybliżeniu całki z wariancji

    for (const double gamma : { 0.1, 0.001, 1e-6 }) {
        const heston::HestonParams model({
            .kappa = 2.0, .v_bar = 0.04, .gamma = gamma, .rho = -0.7, .v0 = 0.09
            });
        const double expected = heston::heston_cos_price(model, market, option);
        const auto aes = heston::mc_european_price<heston::AesStepper>(model, market, option, 16, 40'000, 7);
        const auto qe = heston::mc_european_price<heston::QeStepper>(model, market, option, 16, 40'000, 7);
        CAPTURE(gamma, expected, aes.price, qe.price);
        REQUIRE_THAT(aes.price, WithinAbs(expected, 4.0 * aes.std_error));
        REQUIRE_THAT(qe.price, WithinAbs(expected, 4.0 * qe.std_error));
    }
}