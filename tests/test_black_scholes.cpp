#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "heston/analytic/black_scholes.hpp"

using Catch::Matchers::WithinAbs;

TEST_CASE("Black-Scholes: known reference prices", "[analytic]") {
    const heston::MarketParams market({ .s0 = 100.0, .r = 0.05 });

    const heston::OptionSpec call({ .strike = 100.0, .maturity = 1.0 });
    const heston::OptionSpec put({ .strike = 100.0, .maturity = 1.0, .type = heston::OptionType::Put });

    REQUIRE_THAT(heston::black_scholes_price(market, call, 0.2), WithinAbs(10.450583572185565, 1e-10));
    REQUIRE_THAT(heston::black_scholes_price(market, put, 0.2), WithinAbs(5.573526022256971, 1e-10));
}

TEST_CASE("Black-Scholes: put-call parity with dividend yield", "[analytic]") {
    const heston::MarketParams market({ .s0 = 100.0, .r = 0.03, .q = 0.02 });
    constexpr double maturity = 2.0;

    for (const double strike : { 50.0, 90.0, 100.0, 110.0, 200.0 }) {
        const heston::OptionSpec call({ .strike = strike, .maturity = maturity });
        const heston::OptionSpec put({ .strike = strike, .maturity = maturity, .type = heston::OptionType::Put });

        const double expected = 100.0 * std::exp(-0.02 * maturity) - strike * std::exp(-0.03 * maturity);
        const double actual = heston::black_scholes_price(market, call, 0.25)
            - heston::black_scholes_price(market, put, 0.25);
        REQUIRE_THAT(actual, WithinAbs(expected, 1e-10));
    }
}

TEST_CASE("Black-Scholes: zero volatility and validation", "[analytic]") {
    const heston::MarketParams market({ .s0 = 100.0, .r = 0.05 });
    const heston::OptionSpec call({ .strike = 90.0, .maturity = 1.0 });
    const heston::OptionSpec put({ .strike = 90.0, .maturity = 1.0, .type = heston::OptionType::Put });

    REQUIRE_THAT(heston::black_scholes_price(market, call, 0.0), WithinAbs(100.0 - 90.0 * std::exp(-0.05), 1e-12));
    REQUIRE(heston::black_scholes_price(market, put, 0.0) == 0.0);

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    REQUIRE_THROWS_AS(heston::black_scholes_price(market, call, -0.1), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::black_scholes_price(market, call, nan), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::black_scholes_price(market, call, inf), std::invalid_argument);
}