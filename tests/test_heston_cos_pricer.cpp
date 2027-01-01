#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <algorithm>

#include "heston/analytic/black_scholes.hpp"
#include "heston/analytic/heston_cos_pricer.hpp"

using Catch::Matchers::WithinAbs;

TEST_CASE("COS: matches Black-Scholes for deterministic variance", "[analytic]") {

    //Dla gamma = 0 cena Hestona to dokładnie Black-Scholes ze średnią wariancją z całego okresu

    const heston::HestonParams model({
        .kappa = 2.0, .v_bar = 0.04, .gamma = 0.0, .rho = -0.5, .v0 = 0.09
        });
    const heston::MarketParams market({ .s0 = 100.0, .r = 0.03, .q = 0.01 });
    constexpr double maturity = 1.5;
    const double volatility = std::sqrt(heston::integrated_variance(model, maturity) / maturity);

    //Skrajne ceny wykonania sprawdzają też sytuację, gdy zero leży poza przedziałem [a, b]

    for (const double strike : { 0.01, 60.0, 100.0, 140.0, 1e6 }) {
        for (const auto type : { heston::OptionType::Call, heston::OptionType::Put }) {
            const heston::OptionSpec option({ .strike = strike, .maturity = maturity, .type = type });
            const double expected = heston::black_scholes_price(market, option, volatility);
            CAPTURE(strike, expected);
            REQUIRE_THAT(heston::heston_cos_price(model, market, option), WithinAbs(expected, 1e-8));
        }
    }
}

TEST_CASE("COS: reference prices from literature", "[analytic]") {
    const heston::MarketParams market({ .s0 = 100.0 });

    //Parametry z naruszonym warunkiem Fellera

    const heston::HestonParams fang_oosterlee({
        .kappa = 1.5768, .v_bar = 0.0398, .gamma = 0.5751, .rho = -0.5711, .v0 = 0.0175
        });
    const heston::OptionSpec one_year({ .strike = 100.0, .maturity = 1.0 });
    const heston::OptionSpec ten_years({ .strike = 100.0, .maturity = 10.0 });
    REQUIRE_THAT(heston::heston_cos_price(fang_oosterlee, market, one_year), WithinAbs(5.785155450, 1e-7));
    REQUIRE_THAT(heston::heston_cos_price(fang_oosterlee, market, ten_years), WithinAbs(22.318945791, 1e-7));

    //Stress test Andersena, delta = 0.08

    const heston::HestonParams andersen({
        .kappa = 0.5, .v_bar = 0.04, .gamma = 1.0, .rho = -0.9, .v0 = 0.04
        });
    const heston::OptionSpec atm({ .strike = 100.0, .maturity = 10.0 });
    const heston::OptionSpec otm({ .strike = 140.0, .maturity = 10.0 });
    REQUIRE_THAT(heston::heston_cos_price(andersen, market, atm), WithinAbs(13.085, 1e-3));
    REQUIRE_THAT(heston::heston_cos_price(andersen, market, otm), WithinAbs(0.296, 1e-3));

    const heston::HestonParams mild({
        .kappa = 2.0, .v_bar = 0.04, .gamma = 0.3, .rho = -0.5, .v0 = 0.04
        });
    REQUIRE_THAT(heston::heston_cos_price(mild, market, one_year), WithinAbs(7.666562118, 1e-8));
}

TEST_CASE("COS: stable with respect to number of terms and range", "[analytic]") {

    //Zbyt wąski przedział daje wynik stabilny względem num_terms, ale zły

    const heston::HestonParams andersen({
        .kappa = 0.5, .v_bar = 0.04, .gamma = 1.0, .rho = -0.9, .v0 = 0.04
        });
    const heston::MarketParams market({ .s0 = 100.0 });

    for (const double strike : { 60.0, 100.0, 140.0 }) {
        const heston::OptionSpec option({ .strike = strike, .maturity = 10.0 });
        const double price = heston::heston_cos_price(andersen, market, option);
        const double finer = heston::heston_cos_price(andersen, market, option, 16'384, 50.0);
        CAPTURE(strike, price, finer);
        REQUIRE_THAT(price, WithinAbs(finer, 1e-4));
    }
}

TEST_CASE("COS: zero variance and validation", "[analytic]") {
    const heston::MarketParams market({ .s0 = 100.0, .r = 0.05 });
    const heston::OptionSpec call({ .strike = 90.0, .maturity = 1.0 });

    //v0 = 0 i brak powrotu do średniej, czyli wariancja nigdy nie ruszy z zera

    const heston::HestonParams no_variance({
        .kappa = 0.0, .v_bar = 0.04, .gamma = 0.5, .rho = -0.5, .v0 = 0.0
        });
    REQUIRE_THAT(heston::heston_cos_price(no_variance, market, call),
        WithinAbs(100.0 - 90.0 * std::exp(-0.05), 1e-12));

    const heston::HestonParams model({
        .kappa = 2.0, .v_bar = 0.04, .gamma = 0.3, .rho = -0.5, .v0 = 0.04
        });
    const double nan = std::numeric_limits<double>::quiet_NaN();
    REQUIRE_THROWS_AS(heston::heston_cos_price(model, market, call, 0), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::heston_cos_price(model, market, call, 256, 0.0), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::heston_cos_price(model, market, call, 256, nan), std::invalid_argument);
}


TEST_CASE("COS: no-arbitrage bounds and tiny variance", "[analytic]") {
    const heston::MarketParams market({ .s0 = 100.0 });
    const heston::HestonParams andersen({
        .kappa = 0.5, .v_bar = 0.04, .gamma = 1.0, .rho = -0.9, .v0 = 0.04
        });

    for (const double strike : { 1.0, 1'000.0, 10'000.0 }) {
        const heston::OptionSpec call({ .strike = strike, .maturity = 10.0 });
        const heston::OptionSpec put({ .strike = strike, .maturity = 10.0, .type = heston::OptionType::Put });
        CAPTURE(strike);
        REQUIRE(heston::heston_cos_price(andersen, market, call) >= std::max(100.0 - strike, 0.0));
        REQUIRE(heston::heston_cos_price(andersen, market, put) >= std::max(strike - 100.0, 0.0));
    }

    //Przy prawie zerowej wariancji zostaje sama zdyskontowana wypłata

    const heston::OptionSpec option({ .strike = 90.0, .maturity = 1.0 });
    for (const double v0 : { 1e-100, 1e-30, 1e-18 }) {
        const heston::HestonParams tiny_variance({
            .kappa = 0.0, .v_bar = 0.04, .gamma = 1.0, .rho = -0.7, .v0 = v0
            });
        CAPTURE(v0);
        REQUIRE(heston::heston_cos_price(tiny_variance, market, option) == 10.0);
    }
}