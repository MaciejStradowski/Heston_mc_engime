#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <stdexcept>

#include "heston/analytic/heston_cf.hpp"
#include "heston/core/types.hpp"

namespace heston {

    namespace detail {

        //Współczynnik V_k wypłaty put, czyli całka z K(1 - e^y) razy cosinus po przedziale [a, c]. Dla y = ln(S(T) / K) opcja put jest wykonywana gdy y < 0, więc zwykle c = 0

        [[nodiscard]] inline double cos_put_coefficient(double u, double a, double b, double c, double strike) noexcept {
            const double angle = u * (c - a);
            const double chi = (std::exp(c) * (std::cos(angle) + u * std::sin(angle)) - std::exp(a)) / (1.0 + u * u);
            const double psi = (u == 0.0) ? (c - a) : std::sin(angle) / u;
            return 2.0 * strike / (b - a) * (psi - chi);
        }

    }

    //Cena opcji europejskiej w modelu Hestona metodą COS

    [[nodiscard]] inline double heston_cos_price(
        const HestonParams& model,
        const MarketParams& market,
        const OptionSpec& option,
        std::size_t num_terms = 4096,
        double range_width = 30.0
    ) {
        if (num_terms == 0) {
            throw std::invalid_argument("COS number of terms must be > 0");
        }
        if (!std::isfinite(range_width) || range_width <= 0.0) {
            throw std::invalid_argument("COS range width must be finite and > 0");
        }

        const double maturity = option.maturity();
        const double strike = option.strike();
        const double spot_pv = market.s0() * std::exp(-market.q() * maturity);
        const double strike_pv = strike * std::exp(-market.r() * maturity);
        const double variance = integrated_variance(model, maturity);

        //Przy braku arbitrażu cena nie może być niższa od tej wartości

        const double sign = (option.type() == OptionType::Call) ? 1.0 : -1.0;
        const double lower_bound = std::max(sign * (spot_pv - strike_pv), 0.0);

        //Dla prawie zerowej wariancji cena jest równa tej granicy, a szereg poniżej traciłby dokładność

        constexpr double kMinVariance = 1e-15;
        if (variance < kMinVariance) {
            return lower_bound;
        }

        //Przedział [a, b] to średnia y plus minus range_width odchyleń standardowych. Dla małego h moduł funkcji charakterystycznej to w przybliżeniu exp(-c2 h^2 / 2), więc wariancję c2 mogę odczytać z niej zamiast wpisywać długi wzór

        const double h = 0.01 / std::sqrt(variance);
        const double c2 = -2.0 * std::log(std::abs(heston_char_function(model, market, maturity, h))) / (h * h);
        const double x = std::log(market.s0() / strike);
        const double center = x + (market.r() - market.q()) * maturity - 0.5 * variance;
        const double a = center - range_width * std::sqrt(c2);
        const double b = center + range_width * std::sqrt(c2);

        //Put jest wykonywany dla y < 0, ale gdy zero leży poza [a, b] to granica całkowania musi zostać w przedziale

        const double c = std::clamp(0.0, a, b);

        double sum = 0.0;
        for (std::size_t k = 0; k < num_terms; ++k) {
            const double u = static_cast<double>(k) * std::numbers::pi / (b - a);
            const std::complex<double> phase = std::polar(1.0, u * (x - a));
            const double density = (heston_char_function(model, market, maturity, u) * phase).real();

            //Pierwszy wyraz szeregu cosinusów bierzemy z wagą 1/2

            const double weight = (k == 0) ? 0.5 : 1.0;
            sum += weight * density * detail::cos_put_coefficient(u, a, b, c, strike);
        }

        const double put = std::exp(-market.r() * maturity) * sum;

        //Call liczę z parytetu call-put, ponieważ jego wypłata rośnie wykładniczo i wzmacniałaby błędy na końcu przedziału

        const double price = (option.type() == OptionType::Call) ? put + spot_pv - strike_pv : put;

        //Daleko poza ceną błąd szeregu może być większy od samej ceny, dlatego pilnuję dolnej granicy

        return std::max(price, lower_bound);

    }

}