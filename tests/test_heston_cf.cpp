#include <cmath>
#include <complex>
#include <stdexcept>

#include "heston/analytic/heston_cf.hpp"
#include "test_helpers.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using Complex = std::complex<double>;

namespace {

    //Ta sama funkcja policzona inną drogą, równanie Riccatiego rozwiązuję numerycznie metodą Rungego-Kutty 4 rzędu

    Complex numerical_char_function(const heston::HestonParams& model, const heston::MarketParams& market, double maturity, double u) {
        const Complex iu(0.0, u);
        const Complex beta = model.kappa() - model.rho() * model.gamma() * iu;
        const double gamma2 = model.gamma() * model.gamma();

        const auto f = [&](Complex b) {
            return -0.5 * (u * u + iu) - beta * b + 0.5 * gamma2 * b * b;
            };

        constexpr int num_steps = 20'000;
        const double h = maturity / num_steps;
        Complex b = 0.0;
        Complex b_integral = 0.0;

        for (int i = 0; i < num_steps; ++i) {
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

TEST_CASE("Heston CF: integrated variance", "[analytic]") {
    const heston::HestonParams model({ .kappa = 2.0, .v_bar = 0.04, .gamma = 0.3, .rho = -0.5, .v0 = 0.09 });
    REQUIRE_THAT(heston::integrated_variance(model, 1.0), WithinAbs(0.04 + 0.05 * (1.0 - std::exp(-2.0)) / 2.0, 1e-15));

    //Bez powrotu do średniej oczekiwana wariancja cały czas wynosi v0

    for (const double kappa : { 0.0, 1e-20 }) {
        const heston::HestonParams no_reversion({ .kappa = kappa, .v_bar = 0.04, .gamma = 0.3, .rho = -0.5, .v0 = 0.09 });
        CAPTURE(kappa);
        REQUIRE_THAT(heston::integrated_variance(no_reversion, 2.0), WithinAbs(0.18, 1e-15));
    }
}

TEST_CASE("Heston CF: matches the numerical Riccati solution", "[analytic]") {
    struct Case {
        heston::HestonParams model;
        double maturity;
    };

    const Case cases[] = {
        { test::kMild, 1.0 },
        { test::kAndersen, 10.0 },

        //Dodatnie rho i v0 różne od v_bar

        { heston::HestonParams({ .kappa = 1.5, .v_bar = 0.09, .gamma = 0.6, .rho = 0.4, .v0 = 0.02 }), 2.0 },

        //Brak powrotu do średniej

        { heston::HestonParams({ .kappa = 0.0, .v_bar = 0.04, .gamma = 0.5, .rho = -0.7, .v0 = 0.04 }), 1.0 },

        //Najmniejsza dozwolona gamma i gamma równa zero

        { heston::HestonParams({ .kappa = 2.0, .v_bar = 0.04, .gamma = 1e-6, .rho = -0.5, .v0 = 0.09 }), 1.0 },
        { heston::HestonParams({ .kappa = 2.0, .v_bar = 0.04, .gamma = 0.0, .rho = -0.5, .v0 = 0.09 }), 1.0 }
    };

    for (const auto& c : cases) {
        for (const double u : { 0.1, 1.0, 5.0, 20.0 }) {
            const Complex actual = heston::heston_char_function(c.model, test::kWithRates, c.maturity, u);
            const Complex expected = numerical_char_function(c.model, test::kWithRates, c.maturity, u);
            CAPTURE(c.model.kappa(), c.model.gamma(), u);
            REQUIRE_THAT(std::abs(actual - expected), WithinAbs(0.0, 1e-10));
        }
    }
}

TEST_CASE("Heston CF: normalization and martingale property", "[analytic]") {
    const heston::HestonParams no_reversion({ .kappa = 0.0, .v_bar = 0.04, .gamma = 0.5, .rho = -0.7, .v0 = 0.04 });

    for (const auto& model : { test::kMild, test::kAndersen, no_reversion }) {
        constexpr double maturity = 10.0;
        CAPTURE(model.kappa(), model.gamma());
        REQUIRE(heston::heston_char_function(model, test::kWithRates, maturity, 0.0) == 1.0);

        //Dla u = -i dostaję E[S(T) / S(0)], co musi być równe exp((r - q) * T)

        const Complex forward = heston::heston_char_function(model, test::kWithRates, maturity, Complex(0.0, -1.0));
        REQUIRE_THAT(forward.real(), WithinRel(std::exp(0.03 * maturity), 1e-12));
        REQUIRE_THAT(forward.imag(), WithinAbs(0.0, 1e-12));
    }
}

TEST_CASE("Heston CF: rejects invalid input", "[analytic]") {
    for (const double bad : { 0.0, -1.0, test::kNaN, test::kInf }) {
        CAPTURE(bad);
        REQUIRE_THROWS_AS(heston::heston_char_function(test::kMild, test::kNoRates, bad, 1.0), std::invalid_argument);
        REQUIRE_THROWS_AS(heston::integrated_variance(test::kMild, bad), std::invalid_argument);
    }
}