#pragma once

#include <cmath>
#include <stdexcept>

#include "heston/analytic/black_scholes.hpp"
#include "heston/core/types.hpp"

namespace heston {

    //Cena opcji azjatyckiej ze średnią geometryczną w modelu Blacka-Scholesa. Logarytm takiej średniej jest średnią zmiennych o łącznym rozkładzie normalnym, więc sama średnia ma rozkład logarytmicznie normalny, tak jak cena końcowa w opcji europejskiej. Wystarczy więc zwykły wzór z inną zmiennością i inną stopą dywidendy

    [[nodiscard]] inline double black_scholes_asian_price(
        const MarketParams& market,
        const AsianOptionSpec& asian,
        double volatility
    ) {
        if (asian.average() != AverageType::Geometric) {
            throw std::invalid_argument("black_scholes_asian_price: average must be Geometric");
        }
        if (!std::isfinite(volatility) || volatility < 0.0) {
            throw std::invalid_argument("black_scholes_asian_price: volatility must be finite and >= 0");
        }

        //Wariancja logarytmu średniej podzielona przez T, wynika z sumy min(t_i, t_j) po wszystkich parach dat

        const double n = static_cast<double>(asian.num_dates());
        const double variance = volatility * volatility * (n + 1.0) * (2.0 * n + 1.0) / (6.0 * n * n);

        //Średnia rośnie w tempie growth, czyli E[G] = S(0) * exp(growth * T), a dywidendę dobieram tak, żeby cena końcowa rosła tak samo

        const double growth = (market.r() - market.q() - 0.5 * volatility * volatility) * (n + 1.0) / (2.0 * n) + 0.5 * variance;
        const MarketParams average_market({ .s0 = market.s0(), .r = market.r(), .q = market.r() - growth });
        const EuropeanOptionSpec european({ .strike = asian.strike(), .maturity = asian.maturity(), .type = asian.type() });
        return black_scholes_price(average_market, european, std::sqrt(variance));
    }

}