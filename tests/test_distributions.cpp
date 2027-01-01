#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "heston/core/distributions.hpp"
#include "test_helpers.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using test::kInf;
using test::kNaN;

namespace {

    template <typename Sampler>
    std::vector<double> draw_sample(Sampler sampler) {
        heston::Xoshiro256pp rng(2026);
        std::vector<double> sample(100'000);
        for (double& x : sample) {
            x = static_cast<double>(sampler(rng));
        }
        return sample;
    }

    void require_moments(const std::vector<double>& sample, double mean, double variance) {
        heston::RunningStats values;
        heston::RunningStats squares;
        for (const double x : sample) {
            values.add(x);
            squares.add((x - mean) * (x - mean));
        }
        test::require_mean(values, mean);
        test::require_mean(squares, variance);
    }

    //Każdy rozkład sprawdzam na dwa sposoby. Test Kołmogorowa-Smirnowa porównuje całą dystrybuantę, ale słabo widzi ogony, a na nie czuła jest wariancja. Największa odległość dystrybuanty z próby od dokładnej, pomnożona przez sqrt(n), dla poprawnego generatora przekracza 1.95 raz na tysiąc prób

    template <typename Sampler, typename Cdf>
    void require_distribution(Sampler sampler, Cdf cdf, double mean, double variance) {
        std::vector<double> sample = draw_sample(sampler);
        require_moments(sample, mean, variance);
        std::sort(sample.begin(), sample.end());

        const std::size_t n = sample.size();
        double max_distance = 0.0;
        for (std::size_t i = 0; i < n; ++i) {

            //W rozkładzie dyskretnym wartości się powtarzają, wtedy liczy się dopiero ostatnia z równych

            if (i + 1 < n && sample[i + 1] == sample[i]) {
                continue;
            }
            const double empirical = static_cast<double>(i + 1) / static_cast<double>(n);
            max_distance = std::max(max_distance, std::abs(cdf(sample[i]) - empirical));
        }

        REQUIRE(std::sqrt(static_cast<double>(n)) * max_distance < 1.95);
    }

    double poisson_cdf(double x, double lambda) {
        double sum = 0.0;
        for (double k = 0.0; k <= x; k += 1.0) {
            sum += std::exp(k * std::log(lambda) - lambda - std::lgamma(k + 1.0));
        }
        return sum;
    }

    //Dystrybuanta rozkładu Gamma(alpha, 1) z szeregu potęgowego, dla alpha = 0 cała masa jest w zerze

    double gamma_cdf(double x, double alpha) {
        if (alpha == 0.0) {
            return 1.0;
        }
        double term = std::pow(x, alpha) * std::exp(-x) / std::tgamma(alpha + 1.0);
        double sum = term;
        for (double k = 1.0; term > 1e-17 * sum; k += 1.0) {
            term *= x / (alpha + k);
            sum += term;
        }
        return sum;
    }

    //Niecentralny chi-kwadrat to mieszanka zwykłych o dof + 2j stopniach swobody, gdzie j ma rozkład Poissona

    double chi_squared_cdf(double x, double dof, double noncentrality) {
        const double alpha = 0.5 * dof;
        double weight = std::exp(-0.5 * noncentrality);
        double cdf = gamma_cdf(0.5 * x, alpha);
        double step = std::pow(0.5 * x, alpha) * std::exp(-0.5 * x) / std::tgamma(alpha + 1.0);

        double sum = weight * cdf;
        for (double j = 1.0; j <= 100.0; j += 1.0) {
            cdf -= step;
            step *= 0.5 * x / (alpha + j);
            weight *= 0.5 * noncentrality / j;
            sum += weight * cdf;
        }
        return sum;
    }

}

TEST_CASE("Distributions: uniform on (0, 1)", "[distributions]") {
    require_distribution([](auto& rng) { return heston::sample_uniform_01(rng); }, [](double x) { return x; }, 0.5, 1.0 / 12.0);
}

TEST_CASE("Distributions: normal CDF and its inverse", "[distributions]") {

    //Wartości z tablic

    REQUIRE(heston::normal_cdf(0.0) == 0.5);
    REQUIRE_THAT(heston::normal_cdf(-1.0), WithinRel(0.15865525393145707, 1e-14));
    REQUIRE_THAT(heston::normal_cdf(-10.0), WithinRel(7.619853024160527e-24, 1e-12));
    REQUIRE(heston::normal_inv_cdf(0.5) == 0.0);
    REQUIRE_THAT(heston::normal_inv_cdf(0.975), WithinRel(1.959963984540054, 1e-14));

    //Algorytm ma trzy obszary z osobnymi współczynnikami, te prawdopodobieństwa pokrywają każdy z nich

    for (const double p : { 1e-300, 1e-100, 1e-20, 1e-14, 1e-8, 1e-4, 0.01, 0.074, 0.076, 0.1, 0.25, 0.4, 0.49 }) {
        CAPTURE(p);
        REQUIRE_THAT(heston::normal_cdf(heston::normal_inv_cdf(p)), WithinRel(p, 1e-12));
    }

    //Symetria, dla potęg dwójki 1 - p nie ma błędu zaokrąglenia

    for (const int k : { 2, 3, 4, 10, 27, 45, 52 }) {
        const double p = std::ldexp(1.0, -k);
        CAPTURE(k);
        REQUIRE(heston::normal_inv_cdf(1.0 - p) == -heston::normal_inv_cdf(p));
    }
}

TEST_CASE("Distributions: normal", "[distributions]") {
    require_distribution([](auto& rng) { return heston::sample_normal(rng); }, heston::normal_cdf, 0.0, 1.0);
}

TEST_CASE("Distributions: Poisson", "[distributions]") {

    //Poniżej 10 działa algorytm Knutha, a od 10 PTRS

    for (const double lambda : { 0.5, 3.5, 9.9, 10.0, 30.0, 5'000.0 }) {
        CAPTURE(lambda);
        require_distribution(
            [lambda](auto& rng) { return heston::sample_poisson(rng, lambda); },
            [lambda](double x) { return poisson_cdf(x, lambda); },
            lambda,
            lambda
        );
    }

    heston::Xoshiro256pp rng(1);
    REQUIRE(heston::sample_poisson(rng, 0.0) == 0);
}

TEST_CASE("Distributions: central chi-squared", "[distributions]") {
    const double dofs[] = {
        0.08, //stress test Andersena
        0.7,  //dof < 2, losowanie przez większy kształt i potęgę
        1.0,  //kwadrat zmiennej normalnej
        2.0,  //rozkład wykładniczy
        2.2,  //Marsaglia-Tsang, tutaj najczęściej odrzuca propozycje
        9.0   //Marsaglia-Tsang
    };

    for (const double dof : dofs) {
        CAPTURE(dof);
        require_distribution(
            [dof](auto& rng) { return heston::sample_chi_squared(rng, dof); },
            [dof](double x) { return chi_squared_cdf(x, dof, 0.0); },
            dof,
            2.0 * dof
        );
    }

    heston::Xoshiro256pp rng(1);
    REQUIRE(heston::sample_chi_squared(rng, 0.0) == 0.0);
}

TEST_CASE("Distributions: noncentral chi-squared", "[distributions]") {
    struct Case {
        double dof;
        double noncentrality;
    };

    const Case cases[] = {
        { 0.0,  2.0 },  //dodatnie prawdopodobieństwo zera
        { 0.08, 3.0 },  //dof < 1, mieszanka z algorytmem Knutha
        { 0.5,  25.0 }, //dof < 1, mieszanka z algorytmem PTRS
        { 1.0,  9.0 },  //dof = 1
        { 2.0,  6.0 },  //dof > 1, granica Fellera
        { 3.5,  12.0 }  //dof > 1
    };

    for (const auto& c : cases) {
        CAPTURE(c.dof, c.noncentrality);
        require_distribution(
            [c](auto& rng) { return heston::sample_noncentral_chi_squared(rng, c.dof, c.noncentrality); },
            [c](double x) { return chi_squared_cdf(x, c.dof, c.noncentrality); },
            c.dof + c.noncentrality,
            2.0 * (c.dof + 2.0 * c.noncentrality)
        );
    }

    //Dla małego kroku w AES niecentralność jest bardzo duża, tam wystarczy średnia i wariancja

    for (const double dof : { 0.08, 3.5 }) {
        constexpr double noncentrality = 5'000.0;
        CAPTURE(dof);
        require_moments(
            draw_sample([dof](auto& rng) { return heston::sample_noncentral_chi_squared(rng, dof, noncentrality); }),
            dof + noncentrality,
            2.0 * (dof + 2.0 * noncentrality)
        );
    }

    //Bez niecentralności to zwykły chi-kwadrat

    heston::Xoshiro256pp rng(1);
    heston::Xoshiro256pp same(1);
    REQUIRE(heston::sample_noncentral_chi_squared(rng, 4.0, 0.0) == heston::sample_chi_squared(same, 4.0));
}

TEST_CASE("Distributions: reject invalid input", "[distributions]") {
    heston::Xoshiro256pp rng(1);

    for (const double bad : { 0.0, 1.0, -0.1, 1.1, kNaN, kInf }) {
        CAPTURE(bad);
        REQUIRE_THROWS_AS(heston::normal_inv_cdf(bad), std::invalid_argument);
    }
    for (const double bad : { -0.1, kNaN, kInf }) {
        CAPTURE(bad);
        REQUIRE_THROWS_AS(heston::sample_poisson(rng, bad), std::invalid_argument);
        REQUIRE_THROWS_AS(heston::sample_chi_squared(rng, bad), std::invalid_argument);
        REQUIRE_THROWS_AS(heston::sample_noncentral_chi_squared(rng, bad, 1.0), std::invalid_argument);
        REQUIRE_THROWS_AS(heston::sample_noncentral_chi_squared(rng, 1.0, bad), std::invalid_argument);
    }

    //Powyżej tej granicy zaokrąglenia psują rozkład Poissona

    REQUIRE_THROWS_AS(heston::sample_poisson(rng, 1e14), std::invalid_argument);
}