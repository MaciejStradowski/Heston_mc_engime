#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>

#include "heston/analytic/heston_cf.hpp"

using Catch::Matchers::WithinAbs;

namespace {

    //Niezależne sprawdzenie wzoru poprze porównanie wyniku dla metody Rungego-Kutty 4 rzędu

    std::complex<double> numerical_char_function(
        const heston::HestonParams& model,
        const heston::MarketParams& market,
        double maturity,
        double u
    ) {
        using Complex = std::complex<double>;

        const Complex iu(0.0, u);
        const Complex beta = model.kappa() - model.rho() * model.gamma() * iu;
        const double gamma2 = model.gamma() * model.gamma();

        const auto f = [&](Complex b) {
            return -0.5 * (u * u + iu) - beta * b + 0.5 * gamma2 * b * b;
            };

        constexpr int steps = 20'000;
        const double h = maturity / steps;
        Complex b = 0.0;
        Complex b_integral = 0.0;

        for (int i = 0; i < steps; ++i) {
            const Complex b1 = b;
            const Complex b2 = b + 0.5 * h * f(b1);
            const Complex b3 = b + 0.5 * h * f(b2);
            const Complex b4 = b + h * f(b3);
            b_integral += h / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4);
            b += h / 6.0 * (f(b1) + 2.0 * f(b2) + 2.0 * f(b3) + f(b4));
        }

        const Complex drift = iu * (market.r() - market.q()) * maturity;
        return std::exp(drift + b * model.v0() + model.kappa() * model.v_bar() * b_integral);
    }

}

TEST_CASE("Heston CF: closed form matches numerical Riccati solution", "[analytic]") {
    const heston::MarketParams market({ .s0 = 100.0, .r = 0.03, .q = 0.01 });

    struct CfCase {
        heston::HestonParamsInput params;
        double maturity;
    };

    const CfCase cases[] = {
        { { .kappa = 2.0, .v_bar = 0.04, .gamma = 0.3,  .rho = -0.5, .v0 = 0.04 }, 1.0 },  // zachowany warunek Fellera
        { { .kappa = 0.5, .v_bar = 0.04, .gamma = 1.0,  .rho = -0.9, .v0 = 0.04 }, 10.0 }, // stress test Andersena
        { { .kappa = 1.5, .v_bar = 0.09, .gamma = 0.6,  .rho = 0.4,  .v0 = 0.02 }, 2.0 },  // v0 różne od v_bar i dodatnie rho
        { { .kappa = 0.0, .v_bar = 0.04, .gamma = 0.5,  .rho = -0.7, .v0 = 0.04 }, 1.0 },  // brak powrotu do średniej
        { { .kappa = 2.0, .v_bar = 0.04, .gamma = 1e-6, .rho = -0.5, .v0 = 0.09 }, 1.0 }   // bardzo mała gamma
    };

    for (const auto& c : cases) {
        const heston::HestonParams model(c.params);
        for (const double u : { 0.1, 1.0, 5.0, 20.0 }) {
            const auto actual = heston::heston_char_function(model, market, c.maturity, u);
            const auto expected = numerical_char_function(model, market, c.maturity, u);
            CAPTURE(c.params.kappa, c.params.gamma, u);
            REQUIRE_THAT(std::abs(actual - expected), WithinAbs(0.0, 1e-10));
        }
    }
}

TEST_CASE("Heston CF: normalization and martingale property", "[analytic]") {
    const heston::HestonParams model({
        .kappa = 0.5, .v_bar = 0.04, .gamma = 1.0, .rho = -0.9, .v0 = 0.04
        });
    const heston::MarketParams market({ .s0 = 100.0, .r = 0.03, .q = 0.01 });
    constexpr double maturity = 10.0;

    REQUIRE(heston::heston_char_function(model, market, maturity, 0.0) == 1.0);

    //Dla u = -i dostajemy E[S(T) / S(0)], co musi być równe exp((r - q)T)

    const std::complex<double> minus_i(0.0, -1.0);
    const auto forward = heston::heston_char_function(model, market, maturity, minus_i);
    REQUIRE_THAT(forward.real(), WithinAbs(std::exp(0.02 * maturity), 1e-12));
    REQUIRE_THAT(forward.imag(), WithinAbs(0.0, 1e-12));

    //Moduł funkcji charakterystycznej nigdy nie przekracza 1

    for (const double u : { 0.5, 3.0, 50.0 }) {
        REQUIRE(std::abs(heston::heston_char_function(model, market, maturity, u)) <= 1.0);
    }
}

TEST_CASE("Heston CF: deterministic variance and validation", "[analytic]") {
    const heston::HestonParams model({
        .kappa = 2.0, .v_bar = 0.04, .gamma = 0.0, .rho = -0.5, .v0 = 0.09
        });
    const heston::MarketParams market({ .s0 = 100.0, .r = 0.03, .q = 0.01 });

    //Dla gamma = 0 logarytm ceny ma rozkład normalny o średniej (r - q)T - w / 2 i wariancji w

    const double w = 0.04 + 0.05 * (1.0 - std::exp(-2.0)) / 2.0;
    REQUIRE_THAT(heston::integrated_variance(model, 1.0), WithinAbs(w, 1e-15));

    constexpr double u = 3.0;
    const std::complex<double> exponent(-0.5 * u * u * w, u * (0.02 - 0.5 * w));
    const auto actual = heston::heston_char_function(model, market, 1.0, u);
    REQUIRE_THAT(std::abs(actual - std::exp(exponent)), WithinAbs(0.0, 1e-14));

    const double nan = std::numeric_limits<double>::quiet_NaN();
    REQUIRE_THROWS_AS(heston::heston_char_function(model, market, 0.0, u), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::heston_char_function(model, market, nan, u), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::integrated_variance(model, -1.0), std::invalid_argument);

    const heston::HestonParams tiny_kappa({
    .kappa = 1e-20, .v_bar = 0.04, .gamma = 0.0, .rho = -0.5, .v0 = 0.09
        });
    REQUIRE_THAT(heston::integrated_variance(tiny_kappa, 1.0), WithinAbs(0.09, 1e-15));

}