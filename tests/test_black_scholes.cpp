#include <cmath>
#include <stdexcept>

#include "heston/analytic/black_scholes.hpp"
#include "test_helpers.hpp"

using Catch::Matchers::WithinAbs;

TEST_CASE("Black-Scholes: reference prices", "[analytic]") {
    const heston::MarketParams market({ .s0 = 100.0, .r = 0.05 });
    const heston::EuropeanOptionSpec call({ .strike = 100.0, .maturity = 1.0 });
    const heston::EuropeanOptionSpec put({ .strike = 100.0, .maturity = 1.0, .type = heston::OptionType::Put });
    REQUIRE_THAT(heston::black_scholes_price(market, call, 0.2), WithinAbs(10.450583572185565, 1e-10));
    REQUIRE_THAT(heston::black_scholes_price(market, put, 0.2), WithinAbs(5.573526022256971, 1e-10));

    //Przykład z dywidendą z książki Hulla, podany z dokładnością do dwóch miejsc

    const heston::MarketParams index({ .s0 = 930.0, .r = 0.08, .q = 0.03 });
    const heston::EuropeanOptionSpec index_call({ .strike = 900.0, .maturity = 2.0 / 12.0 });
    REQUIRE_THAT(heston::black_scholes_price(index, index_call, 0.2), WithinAbs(51.83, 0.005));
}

TEST_CASE("Black-Scholes: put-call parity", "[analytic]") {
    constexpr double maturity = 2.0;
    const double spot_pv = 100.0 * std::exp(-0.02 * maturity);

    for (const double strike : { 50.0, 90.0, 100.0, 110.0, 200.0 }) {
        const heston::EuropeanOptionSpec call({ .strike = strike, .maturity = maturity });
        const heston::EuropeanOptionSpec put({ .strike = strike, .maturity = maturity, .type = heston::OptionType::Put });
        const double difference = heston::black_scholes_price(test::kWithRates, call, 0.25)
            - heston::black_scholes_price(test::kWithRates, put, 0.25);
        CAPTURE(strike);
        REQUIRE_THAT(difference, WithinAbs(spot_pv - strike * std::exp(-0.05 * maturity), 1e-10));
    }
}

TEST_CASE("Black-Scholes: zero volatility gives the discounted payoff", "[analytic]") {
    const heston::EuropeanOptionSpec call({ .strike = 90.0, .maturity = 1.0 });
    const heston::EuropeanOptionSpec put({ .strike = 90.0, .maturity = 1.0, .type = heston::OptionType::Put });
    const double expected = 100.0 * std::exp(-0.02) - 90.0 * std::exp(-0.05);

    //Bardzo mała zmienność liczy się już zwykłym wzorem i musi dać to samo

    for (const double volatility : { 0.0, 1e-8 }) {
        CAPTURE(volatility);
        REQUIRE_THAT(heston::black_scholes_price(test::kWithRates, call, volatility), WithinAbs(expected, 1e-12));
        REQUIRE(heston::black_scholes_price(test::kWithRates, put, volatility) == 0.0);
    }

    //Gdy cena wykonania jest równa cenie forward, zwykły wzór dałby 0 / 0

    const heston::EuropeanOptionSpec at_the_money({ .strike = 100.0, .maturity = 1.0 });
    REQUIRE(heston::black_scholes_price(test::kNoRates, at_the_money, 0.0) == 0.0);
}

TEST_CASE("Black-Scholes: rejects invalid input", "[analytic]") {
    const heston::EuropeanOptionSpec call({ .strike = 100.0, .maturity = 1.0 });
    for (const double bad : { -0.1, test::kNaN, test::kInf }) {
        CAPTURE(bad);
        REQUIRE_THROWS_AS(heston::black_scholes_price(test::kNoRates, call, bad), std::invalid_argument);
    }
}