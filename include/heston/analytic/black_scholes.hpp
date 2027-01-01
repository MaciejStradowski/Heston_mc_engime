#pragma once

#include <cmath>
#include <stdexcept>
#include <algorithm>

#include "heston/core/types.hpp"
#include "heston/core/distributions.hpp"

namespace heston {


    //Cena opcji europejskiej w modelu Blacka-Scholesa z ciągłą stopą dywidendy q

    [[nodiscard]] inline double black_scholes_price(
        const MarketParams& market,
        const OptionSpec& option,
        double volatility
    ) {
        if (!std::isfinite(volatility) || volatility < 0.0) {
            throw std::invalid_argument("Black-Scholes volatility must be finite and >= 0");
        }

        //Zdyskontowane czyli cena instrumentu S0 * exp(-qT) i cena wykonania K * exp(-rT)

        const double spot_pv = market.s0() * std::exp(-market.q() * option.maturity());
        const double strike_pv = option.strike() * std::exp(-market.r() * option.maturity());
        const double sign = (option.type() == OptionType::Call) ? 1.0 : -1.0;
        const double std_dev = volatility * std::sqrt(option.maturity());

        //Pozbywając się losowości upraszcza się do zdyskontowania wypłaty z ceny forward

        if (std_dev == 0.0) {
            return std::max(sign * (spot_pv - strike_pv), 0.0);
        }

        const double d1 = std::log(spot_pv / strike_pv) / std_dev + 0.5 * std_dev;
        const double d2 = d1 - std_dev;
        return sign * (spot_pv * normal_cdf(sign * d1) - strike_pv * normal_cdf(sign * d2));
    }

}