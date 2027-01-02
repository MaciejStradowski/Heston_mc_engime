#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "heston/analytic/black_scholes.hpp"
#include "heston/analytic/black_scholes_asian.hpp"
#include "heston/core/distributions.hpp"
#include "test_helpers.hpp"

using Catch::Matchers::WithinAbs;

TEST_CASE("Black-Scholes Asian: one date gives the Black-Scholes price", "[analytic]") {
    for (const auto type : { heston::OptionType::Call, heston::OptionType::Put }) {
        const heston::EuropeanOptionSpec european({ .strike = 105.0, .maturity = 2.0, .type = type });
        const heston::AsianOptionSpec asian({ .strike = 105.0, .maturity = 2.0, .type = type, .num_dates = 1, .average = heston::AverageType::Geometric });
        REQUIRE_THAT(heston::black_scholes_asian_price(test::kWithRates, asian, 0.3),
            WithinAbs(heston::black_scholes_price(test::kWithRates, european, 0.3), 1e-12));
    }
}

TEST_CASE("Black-Scholes Asian: matches moments summed over the dates", "[analytic]") {
    constexpr double maturity = 1.5;
    constexpr double strike = 95.0;
    constexpr double volatility = 0.25;

    for (const std::size_t num_dates : { 2, 12, 250 }) {

        //Średnia i wariancja logarytmu średniej policzone wprost z definicji, cov(W(s), W(t)) = min(s, t)

        const double n = static_cast<double>(num_dates);
        double mean = std::log(100.0);
        double variance = 0.0;
        for (std::size_t i = 1; i <= num_dates; ++i) {
            const double t = maturity * static_cast<double>(i) / n;
            mean += (0.05 - 0.02 - 0.5 * volatility * volatility) * t / n;
            for (std::size_t j = 1; j <= num_dates; ++j) {
                variance += volatility * volatility * std::min(t, maturity * static_cast<double>(j) / n) / (n * n);
            }
        }

        const double std_dev = std::sqrt(variance);
        const double d2 = (mean - std::log(strike)) / std_dev;
        const double expected = std::exp(-0.05 * maturity)
            * (std::exp(mean + 0.5 * variance) * heston::normal_cdf(d2 + std_dev) - strike * heston::normal_cdf(d2));

        const heston::AsianOptionSpec asian({ .strike = strike, .maturity = maturity, .num_dates = num_dates, .average = heston::AverageType::Geometric });
        CAPTURE(num_dates);
        REQUIRE_THAT(heston::black_scholes_asian_price(test::kWithRates, asian, volatility), WithinAbs(expected, 1e-10));
    }
}

TEST_CASE("Black-Scholes Asian: rejects invalid input", "[analytic]") {
    const heston::AsianOptionSpec geometric({ .strike = 100.0, .maturity = 1.0, .num_dates = 12, .average = heston::AverageType::Geometric });
    const heston::AsianOptionSpec arithmetic({ .strike = 100.0, .maturity = 1.0, .num_dates = 12 });
    for (const double bad : { -0.1, test::kNaN, test::kInf }) {
        CAPTURE(bad);
        REQUIRE_THROWS_AS(heston::black_scholes_asian_price(test::kNoRates, geometric, bad), std::invalid_argument);
    }
    REQUIRE_THROWS_AS(heston::black_scholes_asian_price(test::kNoRates, arithmetic, 0.2), std::invalid_argument);
}