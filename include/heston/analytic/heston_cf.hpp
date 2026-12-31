#pragma once

#include <cmath>
#include <complex>
#include <stdexcept>
#include "heston/core/types.hpp"

namespace heston {

    namespace detail {

        //Logarytm wykorzystujemy zespolony, ponieważ biblioteka standardowa ma tylko dla rzeczywistych, a zwykły log traci dokładność gdy jest blisko zera

        [[nodiscard]] inline std::complex<double> complex_log1p(std::complex<double> z) noexcept {
            const double x = z.real();
            const double y = z.imag();
            const double log_abs = 0.5 * std::log1p(2.0 * x + x * x + y * y);
            const double angle = std::atan2(y, 1.0 + x);
            return { log_abs, angle };
        }

    }

    //Średnia wariancja zebrana na całym okresie [0, T], czyli całka z E[v(t)]. Dla gammy równej zero jest to dokładnie \sigma^2 T ze wzoru Blacka-Scholesa

    [[nodiscard]] inline double integrated_variance(const HestonParams& model, double maturity) {
        if (!std::isfinite(maturity) || maturity <= 0.0) {
            throw std::invalid_argument("Integrated variance maturity must be finite and > 0");
        }

        //Bez powrotu do średniej oczekiwana wariancja cały czas wynosi v0, a wzór poniżej wymagałby dzielenia przez zero

        if (model.kappa() == 0.0) {
            return model.v0() * maturity;
        }

        const double decay = std::exp(-model.kappa() * maturity);
        return model.v_bar() * maturity + (model.v0() - model.v_bar()) * (1.0 - decay) / model.kappa();
    }

    //Funkcja charakterystyczna E[exp(iuX)] dla X = ln(S(T) / S(0))

    [[nodiscard]] inline std::complex<double> heston_char_function(
        const HestonParams& model,
        const MarketParams& market,
        double maturity,
        std::complex<double> u
    ) {
        using Complex = std::complex<double>;

        if (!std::isfinite(maturity) || maturity <= 0.0) {
            throw std::invalid_argument("Characteristic function maturity must be finite and > 0");
        }

        //Z definicji E[exp(0)] = 1, sprawdzam to osobno, bo dla kappa = 0 wzór ogólny dałby tutaj 0 / 0

        if (u == 0.0) {
            return 1.0;
        }

        const Complex iu = Complex(0.0, 1.0) * u;
        const Complex drift = iu * (market.r() - market.q()) * maturity;

        //Gdy gamma jest zerem to wariancja nie jest losowa i X ma rozkład normalny. Używam progu zamiast is_deterministic_variance(), ponieważ dla skrajnie małej gammy jej kwadrat zaokrągla się do zera i poniżej powstałoby 0 / 0

        constexpr double kMinGamma = 1e-10;
        if (model.gamma() < kMinGamma) {
            return std::exp(drift - 0.5 * (u * u + iu) * integrated_variance(model, maturity));
        }

        //Funkcja charakterystyczna ma postać exp(drift + B v0 + \kappa \bar{v} * całka z B), gdzie B spełnia równanie Riccatiego. Poniżej jest jego jawne rozwiązanie

        const double gamma2 = model.gamma() * model.gamma();
        const Complex beta = model.kappa() - model.rho() * model.gamma() * iu;
        const Complex d = std::sqrt(beta * beta + gamma2 * (u * u + iu));

        //Granica B dla T dążącego do nieskończoności. W książkach jest to (beta - d) / \gamma^2, ale dla małej gammy odejmowalibyśmy prawie równe liczby, dlatego używam równoważnej postaci

        const Complex b_limit = -(u * u + iu) / (beta + d);
        const Complex g = gamma2 * b_limit / (beta + d);

        //Zapis z exp(-dT) zamiast exp(dT) jest ważny dla długich T, ponieważ wtedy logarytm zespolony nie przeskakuje na inną gałąź

        const Complex decay = std::exp(-d * maturity);
        const Complex b = b_limit * (1.0 - decay) / (1.0 - g * decay);

        const Complex log_term = detail::complex_log1p(g * (1.0 - decay) / (1.0 - g));
        const Complex b_integral = b_limit * maturity - 2.0 * log_term / gamma2;

        return std::exp(drift + b * model.v0() + model.kappa() * model.v_bar() * b_integral);
    }

}