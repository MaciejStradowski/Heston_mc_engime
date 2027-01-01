#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <algorithm>
#include <vector>

#include "heston/core/distributions.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

TEST_CASE("Distributions: sample_uniform_01 open bounds (0, 1) and moments", "[distributions]") {
    heston::Xoshiro256pp rng(2026);
    constexpr std::size_t n = 200'000;

    double sum = 0.0;
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double u = heston::sample_uniform_01(rng);
        REQUIRE(u > 0.0);
        REQUIRE(u < 1.0);

        sum += u;
        sum_sq += u * u;
    }

    const double mean = sum / static_cast<double>(n);
    const double var = sum_sq / static_cast<double>(n) - mean * mean;

    REQUIRE_THAT(mean, WithinAbs(0.5, 5e-3));
    REQUIRE_THAT(var, WithinAbs(1.0 / 12.0, 5e-3));
}

TEST_CASE("Distributions: normal_inv_cdf accuracy across all three AS 241 regions", "[distributions]") {
    const auto normal_cdf = [](double x) {
        return 0.5 * std::erfc(-x / std::numbers::sqrt2);
        };

    REQUIRE(heston::normal_inv_cdf(0.5) == 0.0);

    // Odwrócenie dystrybuanty Phi(Phi^{-1}(p)) == p we wszystkich 3 gałęziach AS 241

    const double probs[] = {
        1e-20, 1e-14, 1e-8, 1e-4, 0.01, 0.075, 0.1, 0.25, 0.4
    };

    for (const double p : probs) {
        const double z = heston::normal_inv_cdf(p);
        REQUIRE(z < 0.0);
        REQUIRE_THAT(normal_cdf(z), WithinRel(p, 1e-12));
    }

    // Dokładna symetria na ułamkach dwójkowych p = 2^{-k} (1.0 - p bez błędu zaokrąglenia w double), pokrywająca wszystkie 3 obszary: środek (k=2,3), pośredni (k=4,10,27) i daleki ogon (k=45,52)
    
    const int dyadic_exponents[] = { 2, 3, 4, 10, 27, 45, 52 };
    for (const int k : dyadic_exponents) {
        const double p = std::ldexp(1.0, -k);
        REQUIRE(heston::normal_inv_cdf(1.0 - p) == -heston::normal_inv_cdf(p));
    }

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    REQUIRE_THROWS_AS(heston::normal_inv_cdf(0.0), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::normal_inv_cdf(1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::normal_inv_cdf(-0.1), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::normal_inv_cdf(1.1), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::normal_inv_cdf(nan), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::normal_inv_cdf(inf), std::invalid_argument);
}

TEST_CASE("Distributions: sample_normal empirical moments", "[distributions]") {
    heston::Xoshiro256pp rng(777);
    constexpr std::size_t n = 200'000;

    double sum = 0.0;
    double sum_sq = 0.0;
    double sum_fourth = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double z = heston::sample_normal(rng);
        REQUIRE(std::isfinite(z));
        sum += z;
        const double z2 = z * z;
        sum_sq += z2;
        sum_fourth += z2 * z2;
    }

    const double mean = sum / static_cast<double>(n);
    const double var = sum_sq / static_cast<double>(n) - mean * mean;
    const double fourth_moment = sum_fourth / static_cast<double>(n);

    REQUIRE_THAT(mean, WithinAbs(0.0, 1.5e-2));
    REQUIRE_THAT(var, WithinAbs(1.0, 2e-2));
    REQUIRE_THAT(fourth_moment, WithinAbs(3.0, 0.15));
}

TEST_CASE("Distributions: Poisson across Knuth and PTRS branches", "[distributions]") {
    heston::Xoshiro256pp rng(202);

    REQUIRE(heston::sample_poisson(rng, 0.0) == 0ULL);

    struct PoissonCase {
        double lambda;
        std::size_t n;
        double mean_tol;
        double var_tol;
    };

    const PoissonCase cases[] = {
        { 3.5,    200'000, 0.03, 0.09 },  // Knuth (lambda < 10)
        { 10.0,   200'000, 0.05, 0.25 },  // granica przełączenia na PTRS
        { 5000.0, 100'000, 1.8,  180.0 }  // duży parametr typowy dla schematu AES
    };

    for (const auto& c : cases) {
        double sum = 0.0;
        double sum_sq = 0.0;
        for (std::size_t i = 0; i < c.n; ++i) {
            const double k = static_cast<double>(heston::sample_poisson(rng, c.lambda));
            sum += k;
            sum_sq += k * k;
        }
        const double mean = sum / static_cast<double>(c.n);
        const double var = sum_sq / static_cast<double>(c.n) - mean * mean;

        REQUIRE_THAT(mean, WithinAbs(c.lambda, c.mean_tol));
        REQUIRE_THAT(var, WithinAbs(c.lambda, c.var_tol));
    }

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    REQUIRE_THROWS_AS(heston::sample_poisson(rng, -1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::sample_poisson(rng, nan), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::sample_poisson(rng, inf), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::sample_poisson(rng, 1e14), std::invalid_argument);
}

TEST_CASE("Distributions: central chi-squared covering all internal Gamma branches", "[distributions]") {
    heston::Xoshiro256pp rng(101);
    constexpr std::size_t n = 200'000;

    REQUIRE(heston::sample_chi_squared(rng, 0.0) == 0.0);

    struct Chi2Case {
        double dof;
        double mean_tol;
        double var_tol;
    };

    const Chi2Case cases[] = {
        { 0.7, 0.02,  0.10 }, // alpha = 0.35 -> redukcja logarytmiczna (alpha < 1)
        { 1.0, 0.025, 0.12 }, // alpha = 0.50 -> szybka ścieżka 0.5 * Z^2
        { 2.0, 0.035, 0.18 }, // alpha = 1.00 -> szybka ścieżka Exp(1)
        { 9.0, 0.07,  0.50 }  // alpha = 4.50 -> Marsaglia-Tsang (alpha > 1)
    };

    for (const auto& c : cases) {
        double sum = 0.0;
        double sum_sq = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double x = heston::sample_chi_squared(rng, c.dof);
            REQUIRE(x >= 0.0);
            REQUIRE(std::isfinite(x));
            sum += x;
            sum_sq += x * x;
        }
        const double mean = sum / static_cast<double>(n);
        const double var = sum_sq / static_cast<double>(n) - mean * mean;

        REQUIRE_THAT(mean, WithinAbs(c.dof, c.mean_tol));
        REQUIRE_THAT(var, WithinAbs(2.0 * c.dof, c.var_tol));
    }

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    REQUIRE_THROWS_AS(heston::sample_chi_squared(rng, -0.5), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::sample_chi_squared(rng, nan), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::sample_chi_squared(rng, inf), std::invalid_argument);
}

namespace {

    //Dystrybuanta rozkładu Gamma(alpha, 1): szereg dla regularyzowanej niepełnej funkcji gamma P(alpha, x)

    double gamma_unit_cdf(double alpha, double x) {
        if (x <= 0.0) {
            return 0.0;
        }
        double term = 1.0 / alpha;
        double sum = term;
        for (int k = 1; k < 10'000; ++k) {
            term *= x / (alpha + k);
            sum += term;
            if (term < 1e-16 * sum) {
                break;
            }
        }
        return sum * std::exp(alpha * std::log(x) - x - std::lgamma(alpha));
    }

}

TEST_CASE("Distributions: central chi-squared matches exact CDF (Kolmogorov-Smirnov)", "[distributions]") {
    constexpr std::size_t n = 200'000;

    //Wartość krytyczna testu KS dla poziomu istotności ok. 0.1%

    constexpr double ks_critical = 1.95;

    const double dofs[] = {
        0.08, // alpha = 0.04 -> silnie naruszony Feller (stress test Andersena)
        0.7,  // alpha = 0.35 -> redukcja logarytmiczna (alpha < 1)
        1.0,  // alpha = 0.50 -> szybka ścieżka 0.5 * Z^2
        2.0,  // alpha = 1.00 -> szybka ścieżka Exp(1)
        2.2,  // alpha = 1.10 -> Marsaglia-Tsang, gdzie krok odrzucania ma duże znaczenie
        9.0   // alpha = 4.50 -> Marsaglia-Tsang
    };

    std::vector<double> sample(n);
    for (const double dof : dofs) {
        heston::Xoshiro256pp rng(606);
        for (double& x : sample) {
            x = heston::sample_chi_squared(rng, dof);
        }
        std::sort(sample.begin(), sample.end());

        double d_max = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double cdf = gamma_unit_cdf(0.5 * dof, 0.5 * sample[i]);
            const double below = static_cast<double>(i) / static_cast<double>(n);
            const double above = static_cast<double>(i + 1) / static_cast<double>(n);
            d_max = std::max({ d_max, cdf - below, above - cdf });
        }

        CAPTURE(dof, d_max);
        CHECK(std::sqrt(static_cast<double>(n)) * d_max < ks_critical);
    }
}

TEST_CASE("Distributions: exact non-central chi-squared across all dof regimes", "[distributions]") {
    constexpr std::size_t n = 200'000;

    //Przypadek noncentrality == 0 redukuje się dokładnie do centralnego chi^2

    {
        heston::Xoshiro256pp rng_nc(303);
        heston::Xoshiro256pp rng_c(303);
        for (int i = 0; i < 50; ++i) {
            REQUIRE(heston::sample_noncentral_chi_squared(rng_nc, 4.0, 0.0)
                == heston::sample_chi_squared(rng_c, 4.0));
        }
        REQUIRE(heston::sample_noncentral_chi_squared(rng_nc, 0.0, 0.0) == 0.0);
    }

    //Granica dof == 0: dokładny atom w zerze o prawdopodobieństwie exp(-lambda / 2)

    {
        heston::Xoshiro256pp rng(404);
        constexpr double lambda = 2.0;
        std::size_t zeros = 0;
        double sum = 0.0;
        double sum_sq = 0.0;

        for (std::size_t i = 0; i < n; ++i) {
            const double x = heston::sample_noncentral_chi_squared(rng, 0.0, lambda);
            REQUIRE(x >= 0.0);
            if (x == 0.0) {
                ++zeros;
            }
            sum += x;
            sum_sq += x * x;
        }

        const double p_zero = static_cast<double>(zeros) / static_cast<double>(n);
        const double mean = sum / static_cast<double>(n);
        const double var = sum_sq / static_cast<double>(n) - mean * mean;

        REQUIRE_THAT(p_zero, WithinAbs(std::exp(-0.5 * lambda), 1e-2));
        REQUIRE_THAT(mean, WithinAbs(lambda, 0.05));
        REQUIRE_THAT(var, WithinAbs(4.0 * lambda, 0.38));
    }

    //Wszystkie reżimy dof > 0

    struct NcChi2Case {
        double dof;
        double noncentrality;
        double mean_tol;
        double var_tol;
    };

    const NcChi2Case cases[] = {
        { 0.5, 4.0,  0.07,  0.60 }, // naruszony Feller, 0.5 * lambda = 2.0  -> Knuth
        { 0.5, 25.0, 0.18,  2.70 }, // naruszony Feller, 0.5 * lambda = 12.5 -> PTRS
        { 1.0, 9.0,  0.11,  1.20 }, // dokładna gałąź dof == 1: (Z + sqrt(lambda))^2
        { 2.0, 6.0,  0.09,  0.90 }, // granica Fellera: dof > 1 + szybka ścieżka alpha == 0.5
        { 3.0, 6.0,  0.095, 0.95 }, // dof > 1 + szybka ścieżka alpha == 1.0
        { 3.5, 12.0, 0.13,  1.60 }  // dof > 1 + ogólny Marsaglia-Tsang (alpha == 1.25)
    };

    heston::Xoshiro256pp rng(505);
    for (const auto& c : cases) {
        double sum = 0.0;
        double sum_sq = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double x = heston::sample_noncentral_chi_squared(rng, c.dof, c.noncentrality);
            REQUIRE(x >= 0.0);
            REQUIRE(std::isfinite(x));
            sum += x;
            sum_sq += x * x;
        }

        const double expected_mean = c.dof + c.noncentrality;
        const double expected_var = 2.0 * (c.dof + 2.0 * c.noncentrality);
        const double mean = sum / static_cast<double>(n);
        const double var = sum_sq / static_cast<double>(n) - mean * mean;

        REQUIRE_THAT(mean, WithinAbs(expected_mean, c.mean_tol));
        REQUIRE_THAT(var, WithinAbs(expected_var, c.var_tol));
    }

    //Walidacja błędnych parametrów

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    REQUIRE_THROWS_AS(heston::sample_noncentral_chi_squared(rng, -0.1, 1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::sample_noncentral_chi_squared(rng, 1.0, -0.1), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::sample_noncentral_chi_squared(rng, nan, 1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::sample_noncentral_chi_squared(rng, 1.0, inf), std::invalid_argument);
}