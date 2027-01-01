#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <numbers>
#include "heston/core/rng.hpp"

namespace heston {

    //Rozkład jednostajny na przedziale otwartym (0, 1)

    [[nodiscard]] inline double sample_uniform_01(Xoshiro256pp& rng) noexcept {
        constexpr double kInv2Pow52 = 0x1.0p-52;
        return (static_cast<double>(rng.next_u64() >> 12) + 0.5) * kInv2Pow52;
    }

    //Miejsce do tworzenia silników wewnętrznych losowania dla poszczególnych rozkładów

    namespace detail {

        template <std::size_t N>
        [[nodiscard]] constexpr double eval_poly(double x, const std::array<double, N>& c) noexcept {
            double acc = c[N - 1];
            for (std::size_t i = N - 1; i > 0; --i) {
                acc = acc * x + c[i - 1];
            }
            return acc;
        }

        //Algorytm Wichury AS 241 (PPND16): odwrotna dystrybuanta N(0, 1) dla p z przedziału (0, 1)

        [[nodiscard]] inline double normal_inv_cdf_unchecked(double p) noexcept {

            //Obszar centralny: |p - 0.5| <= 0.425

            static constexpr std::array<double, 8> kA = {
                3.3871328727963666080e0,
                1.3314166789178437745e+2,
                1.9715909503065514427e+3,
                1.3731693765509461125e+4,
                4.5921953931549871457e+4,
                6.7265770927008700853e+4,
                3.3430575583588128105e+4,
                2.5090809287301226727e+3
            };
            static constexpr std::array<double, 8> kB = {
                1.0,
                4.2313330701600911252e+1,
                6.8718700749205790830e+2,
                5.3941960214247511077e+3,
                2.1213794301586595867e+4,
                3.9307895800092710610e+4,
                2.8729085735721942674e+4,
                5.2264952788528545610e+3
            };

            //Obszar pośredni: sqrt(-ln(min(p, 1 - p))) <= 5.0

            static constexpr std::array<double, 8> kC = {
                1.42343711074968357734e0,
                4.63033784615654529590e0,
                5.76949722146069140550e0,
                3.64784832476320460504e0,
                1.27045825245236838258e0,
                2.41780725177450611770e-1,
                2.27238449892691845833e-2,
                7.74545014278341407640e-4
            };
            static constexpr std::array<double, 8> kD = {
                1.0,
                2.05319162663775882187e0,
                1.67638483018380384940e0,
                6.89767334985100004550e-1,
                1.48103976427480074590e-1,
                1.51986665636164571966e-2,
                5.47593808499534494600e-4,
                1.05075007164441684324e-9
            };

            //Obszar dalekiego ogona: sqrt(-ln(min(p, 1 - p))) > 5.0

            static constexpr std::array<double, 8> kE = {
                6.65790464350110377720e0,
                5.46378491116411436990e0,
                1.78482653991729133580e0,
                2.96560571828504891230e-1,
                2.65321895265761230930e-2,
                1.24266094738807843860e-3,
                2.71155556874348757815e-5,
                2.01033439929228813265e-7
            };
            static constexpr std::array<double, 8> kF = {
                1.0,
                5.99832206555887937690e-1,
                1.36929880922735805310e-1,
                1.48753612908506148525e-2,
                7.86869131145613259100e-4,
                1.84631831751005468180e-5,
                1.42151175831644588870e-7,
                2.04426310338993978564e-15
            };

            const double q = p - 0.5;
            if (std::abs(q) <= 0.425) {
                const double r = 0.180625 - q * q;
                return q * eval_poly(r, kA) / eval_poly(r, kB);
            }

            double r = (q < 0.0) ? p : (1.0 - p);
            r = std::sqrt(-std::log(r));

            double result = 0.0;
            if (r <= 5.0) {
                r -= 1.6;
                result = eval_poly(r, kC) / eval_poly(r, kD);
            }
            else {
                r -= 5.0;
                result = eval_poly(r, kE) / eval_poly(r, kF);
            }

            return (q < 0.0) ? -result : result;
        }

        //Rozkład Poissona w zależności od parametru podzielę na różne algorytmy będące szybsze niż ogólne metody

        //Algorytm Knutha dla Poissona przy 0 < lambda < 10

        [[nodiscard]] inline std::uint64_t sample_poisson_knuth(Xoshiro256pp& rng, double lambda) noexcept {
            const double limit = std::exp(-lambda);
            std::uint64_t k = 0;
            double prod = 1.0;

            do {
                ++k;
                prod *= sample_uniform_01(rng);
            } while (prod > limit);

            return k - 1;
        }

        //Algorytm PTRS Hörmanna dla Poissona przy lambda >= 10 (czas O(1))

        [[nodiscard]] inline std::uint64_t sample_poisson_ptrs(Xoshiro256pp& rng, double lambda) noexcept {
            const double sqrt_lambda = std::sqrt(lambda);
            const double log_lambda = std::log(lambda);
            const double b = 0.931 + 2.53 * sqrt_lambda;
            const double a = -0.059 + 0.02483 * b;
            const double inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
            const double log_inv_alpha = std::log(inv_alpha);
            const double v_r = 0.9277 - 3.6224 / (b - 2.0);

            for (;;) {
                const double u = sample_uniform_01(rng) - 0.5;
                const double v = sample_uniform_01(rng);
                const double us = 0.5 - std::abs(u);
                const double k_real = std::floor((2.0 * a / us + b) * u + lambda + 0.43);

                if (k_real >= 0.0 && us >= 0.07 && v <= v_r) {
                    return static_cast<std::uint64_t>(k_real);
                }
                if (k_real < 0.0 || (us < 0.013 && v > us)) {
                    continue;
                }
                if (std::log(v) + log_inv_alpha - std::log(a / (us * us) + b)
                    <= -lambda + k_real * log_lambda - std::lgamma(k_real + 1.0)) {
                    return static_cast<std::uint64_t>(k_real);
                }
            }
        }

        //Rozkład Gamma zamiast napisać dla w pełni ogólnych parametrów, co dałoby przejrzystość kod, skupię się na przypadku szczególnym, alpha>0 beta=1, który pojawi się w schemacie AES

        [[nodiscard]] inline double sample_gamma_unit(Xoshiro256pp& rng, double alpha) noexcept {

            //Dla alpha = 0.5 to połowa kwadratu zmiennej N(0, 1), a dla alpha = 1 rozkład wykładniczy Exp(1)

            if (alpha == 0.5) {
                const double z = normal_inv_cdf_unchecked(sample_uniform_01(rng));
                return 0.5 * z * z;
            }
            if (alpha == 1.0) {
                return -std::log(sample_uniform_01(rng));
            }

            const bool is_small = (alpha < 1.0);
            const double shape = is_small ? (alpha + 1.0) : alpha;
            const double d = shape - (1.0 / 3.0);
            const double c = 1.0 / std::sqrt(9.0 * d);

            double y = 0.0;
            for (;;) {
                double x = 0.0;
                double v = 0.0;
                do {
                    x = normal_inv_cdf_unchecked(sample_uniform_01(rng));
                    v = 1.0 + c * x;
                } while (v <= 0.0);

                v = v * v * v;
                const double u = sample_uniform_01(rng);
                const double x2 = x * x;

                if (u < 1.0 - 0.0331 * x2 * x2
                    || std::log(u) < 0.5 * x2 + d * (1.0 - v + std::log(v))) {
                    y = d * v;
                    break;
                }
            }

            if (is_small) {
                return std::exp(std::log(y) + std::log(sample_uniform_01(rng)) / alpha);
            }
            return y;
        }

    }

    //Dystrybuanta rozkładu normalnego Phi(x)

    [[nodiscard]] inline double normal_cdf(double x) noexcept {
        return 0.5 * std::erfc(-x / std::numbers::sqrt2);
    }

    //Odwrotna dystrybuanta standardowego rozkładu normalnego Phi^{-1}(p) dla p w (0, 1)

    [[nodiscard]] inline double normal_inv_cdf(double p) {
        if (!std::isfinite(p) || p <= 0.0 || p >= 1.0) {
            throw std::invalid_argument("normal_inv_cdf: p must be in (0, 1)");
        }
        return detail::normal_inv_cdf_unchecked(p);
    }

    //Standardowy rozkład normalny N(0, 1) metodą odwrotnej dystrybuanty

    [[nodiscard]] inline double sample_normal(Xoshiro256pp& rng) noexcept {
        return detail::normal_inv_cdf_unchecked(sample_uniform_01(rng));
    }

    //Rozkład Poissona

    [[nodiscard]] inline std::uint64_t sample_poisson(Xoshiro256pp& rng, double lambda) {

        //Dla większych lambda błędy zaokrągleń w PTRS psują rozkład

        constexpr double kMaxLambda = 1e13;
        if (!std::isfinite(lambda) || lambda < 0.0 || lambda > kMaxLambda) {
            throw std::invalid_argument("sample_poisson: lambda must be in [0, 1e13]");
        }
        if (lambda == 0.0) {
            return 0ULL;
        }
        if (lambda < 10.0) {
            return detail::sample_poisson_knuth(rng, lambda);
        }
        return detail::sample_poisson_ptrs(rng, lambda);
    }

    //Zwykły rozkład chi-kwadrat dla dowolnych rzeczywistych stopni swobody

    [[nodiscard]] inline double sample_chi_squared(Xoshiro256pp& rng, double dof) {
        if (!std::isfinite(dof) || dof < 0.0) {
            throw std::invalid_argument("sample_chi_squared: dof must be finite and >= 0");
        }
        if (dof == 0.0) {
            return 0.0;
        }
        return 2.0 * detail::sample_gamma_unit(rng, 0.5 * dof);
    }

    //Niecentralny rozkład chi-kwadrat dla dowolnych rzeczywistych stopni swobody

    [[nodiscard]] inline double sample_noncentral_chi_squared(
        Xoshiro256pp& rng,
        double dof,
        double noncentrality
    ) {
        if (!std::isfinite(dof) || dof < 0.0) {
            throw std::invalid_argument("sample_noncentral_chi_squared: dof must be finite and >= 0");
        }
        if (!std::isfinite(noncentrality) || noncentrality < 0.0) {
            throw std::invalid_argument("sample_noncentral_chi_squared: noncentrality must be finite and >= 0");
        }
        if (noncentrality == 0.0) {
            return sample_chi_squared(rng, dof);
        }

        if (dof == 1.0) {
            const double z = sample_normal(rng) + std::sqrt(noncentrality);
            return z * z;
        }
        if (dof > 1.0) {
            const double z = sample_normal(rng) + std::sqrt(noncentrality);
            return z * z + 2.0 * detail::sample_gamma_unit(rng, 0.5 * (dof - 1.0));
        }

        const std::uint64_t n = sample_poisson(rng, 0.5 * noncentrality);
        return sample_chi_squared(rng, dof + 2.0 * static_cast<double>(n));
    }

}