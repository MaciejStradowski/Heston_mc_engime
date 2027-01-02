#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "heston/analytic/black_scholes.hpp"
#include "heston/analytic/heston_cos_pricer.hpp"
#include "test_helpers.hpp"

using Catch::Matchers::WithinAbs;

TEST_CASE("COS: reference prices from literature", "[analytic]") {
    const heston::HestonParams fang_oosterlee({ .kappa = 1.5768, .v_bar = 0.0398, .gamma = 0.5751, .rho = -0.5711, .v0 = 0.0175 });

    struct Case {
        heston::HestonParams model;
        double strike;
        double maturity;
        double price;
        double tolerance;
    };

    //Tolerancja wynika z tego, z iloma cyframi podano cenę

    const Case cases[] = {
        { fang_oosterlee,  100.0, 1.0,  5.785155450,  1e-7 },
        { fang_oosterlee,  100.0, 10.0, 22.318945791, 1e-7 },
        { test::kAndersen, 100.0, 10.0, 13.085,       1e-3 },
        { test::kAndersen, 140.0, 10.0, 0.296,        1e-3 }
    };

    for (const auto& c : cases) {
        const heston::EuropeanOptionSpec option({ .strike = c.strike, .maturity = c.maturity });
        CAPTURE(c.strike, c.maturity);
        REQUIRE_THAT(heston::heston_cos_price(c.model, test::kNoRates, option), WithinAbs(c.price, c.tolerance));
    }
}

TEST_CASE("COS: matches Black-Scholes for deterministic variance", "[analytic]") {
    const heston::HestonParams model({ .kappa = 2.0, .v_bar = 0.0016, .gamma = 0.0, .rho = -0.5, .v0 = 0.0036 });
    constexpr double maturity = 1.5;
    const double volatility = std::sqrt(heston::integrated_variance(model, maturity) / maturity);

    //Przy skrajnych cenach wykonania zero leży poza przedziałem [a, b]

    for (const double strike : { 1.0, 90.0, 100.0, 110.0, 1e4 }) {
        for (const auto type : { heston::OptionType::Call, heston::OptionType::Put }) {
            const heston::EuropeanOptionSpec option({ .strike = strike, .maturity = maturity, .type = type });
            const double expected = heston::black_scholes_price(test::kWithRates, option, volatility);
            CAPTURE(strike, option.sign());
            REQUIRE_THAT(heston::heston_cos_price(model, test::kWithRates, option), WithinAbs(expected, 1e-8));
        }
    }
}

TEST_CASE("COS: rates and dividends only discount the spot and the strike", "[analytic]") {
    constexpr double maturity = 2.0;
    const double spot_pv = 100.0 * std::exp(-0.02 * maturity);
    const heston::MarketParams discounted_market({ .s0 = spot_pv });

    //Cena z r i q musi być taka sama jak na rynku bez stóp, ale ze zdyskontowaną ceną instrumentu i wykonania

    for (const double strike : { 80.0, 100.0, 130.0 }) {
        for (const auto type : { heston::OptionType::Call, heston::OptionType::Put }) {
            const heston::EuropeanOptionSpec option({ .strike = strike, .maturity = maturity, .type = type });
            const heston::EuropeanOptionSpec discounted({ .strike = strike * std::exp(-0.05 * maturity), .maturity = maturity, .type = type });
            CAPTURE(strike, option.sign());
            REQUIRE_THAT(heston::heston_cos_price(test::kMild, test::kWithRates, option),
                WithinAbs(heston::heston_cos_price(test::kMild, discounted_market, discounted), 1e-9));
        }
    }
}

TEST_CASE("COS: does not depend on the number of terms and the range", "[analytic]") {
    for (const double strike : { 60.0, 100.0, 140.0 }) {
        const heston::EuropeanOptionSpec option({ .strike = strike, .maturity = 10.0 });
        const double price = heston::heston_cos_price(test::kAndersen, test::kNoRates, option);
        const double finer = heston::heston_cos_price(test::kAndersen, test::kNoRates, option, 16'384, 50.0);
        CAPTURE(strike);
        REQUIRE_THAT(price, WithinAbs(finer, 1e-4));
    }
}

TEST_CASE("COS: price is never below the no-arbitrage bound", "[analytic]") {
    for (const double strike : { 1.0, 1'000.0, 10'000.0 }) {
        const heston::EuropeanOptionSpec call({ .strike = strike, .maturity = 10.0 });
        const heston::EuropeanOptionSpec put({ .strike = strike, .maturity = 10.0, .type = heston::OptionType::Put });
        CAPTURE(strike);
        REQUIRE(heston::heston_cos_price(test::kAndersen, test::kNoRates, call) >= std::max(100.0 - strike, 0.0));
        REQUIRE(heston::heston_cos_price(test::kAndersen, test::kNoRates, put) >= std::max(strike - 100.0, 0.0));
    }

    //Gdy wariancja jest zerem albo prawie zerem, cena jest równa tej granicy

    const heston::EuropeanOptionSpec option({ .strike = 90.0, .maturity = 1.0 });
    for (const double v0 : { 0.0, 1e-100, 1e-30, 1e-18 }) {
        const heston::HestonParams model({ .kappa = 0.0, .v_bar = 0.04, .gamma = 1.0, .rho = -0.7, .v0 = v0 });
        CAPTURE(v0);
        REQUIRE(heston::heston_cos_price(model, test::kNoRates, option) == 10.0);
    }
}

TEST_CASE("COS: rejects invalid input", "[analytic]") {
    const heston::EuropeanOptionSpec option({ .strike = 100.0, .maturity = 1.0 });
    REQUIRE_THROWS_AS(heston::heston_cos_price(test::kMild, test::kNoRates, option, 0), std::invalid_argument);
    for (const double bad : { 0.0, -1.0, test::kNaN, test::kInf }) {
        CAPTURE(bad);
        REQUIRE_THROWS_AS(heston::heston_cos_price(test::kMild, test::kNoRates, option, 256, bad), std::invalid_argument);
    }
}