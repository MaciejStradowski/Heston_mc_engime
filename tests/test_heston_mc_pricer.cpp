#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <catch2/generators/catch_generators.hpp>

#include "heston/analytic/black_scholes.hpp"
#include "heston/simulation/euler_stepper.hpp"
#include "heston/simulation/heston_mc_pricer.hpp"
#include "test_helpers.hpp"
#include "heston/simulation/qe_stepper.hpp"
#include "heston/analytic/black_scholes_asian.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

namespace {

    //Schemat bez losowości, w każdym kroku logarytm ceny rośnie o dt. Dzięki niemu wynik samej pętli można policzyć na kartce, a licznik pokazuje, ile kroków naprawdę wykonała

    class FixedStepper {

    private:
        double dt_;

    public:
        static inline std::atomic<std::size_t> num_calls{ 0 };

        FixedStepper(const heston::HestonParams&, const heston::MarketParams&, double dt) : dt_(dt) {}

        void step(heston::PathState& state, heston::Xoshiro256pp&) const noexcept {
            state.log_s += dt_;
            ++num_calls;
        }
    };

}

TEST_CASE("RunningStats: mean and standard error", "[simulation]") {
    heston::RunningStats stats;
    REQUIRE(stats.std_error() == 0.0);
    stats.add(1.0);
    REQUIRE(stats.std_error() == 0.0);

    for (const double x : { 2.0, 3.0, 4.0 }) {
        stats.add(x);
    }

    //Wariancja z próby to 5/3, więc błąd standardowy to sqrt(5/3 / 4)

    REQUIRE(stats.count() == 4);
    REQUIRE_THAT(stats.mean(), WithinAbs(2.5, 1e-15));
    REQUIRE_THAT(stats.std_error(), WithinAbs(std::sqrt(5.0 / 12.0), 1e-15));
}

TEST_CASE("RunningStats: merge", "[simulation]") {
    heston::RunningStats all;
    heston::RunningStats merged;

    //Części mają różne długości i różne średnie, dwie są puste. Po połączeniu mają dać to samo, co liczenie wszystkich wartości naraz

    for (const int size : { 0, 1, 7, 0, 500 }) {
        heston::RunningStats part;
        for (int i = 0; i < size; ++i) {
            const double x = size + 0.1 * i;
            all.add(x);
            part.add(x);
        }
        merged.merge(part);
        REQUIRE(merged.count() == all.count());
        REQUIRE_THAT(merged.mean(), WithinRel(all.mean(), 1e-13));
        REQUIRE_THAT(merged.std_error(), WithinRel(all.std_error(), 1e-13));
    }
}

TEST_CASE("Monte Carlo: loop without randomness", "[simulation]") {
    constexpr double maturity = 0.5;
    const heston::EuropeanOptionSpec call({ .strike = 90.0, .maturity = maturity });

    //Mniej niż jedna paczka, dokładnie jedna i dwie pełne z jedną ścieżką w trzeciej

    const auto num_paths = GENERATE(std::size_t{ 10 }, heston::kPathsPerBatch, 2 * heston::kPathsPerBatch + 1);
    FixedStepper::num_calls = 0;
    const auto result = heston::heston_mc_price<FixedStepper>(test::kMild, test::kWithRates, call, 8, num_paths, 1);

    //Po wszystkich krokach S(T) = S(0) * exp(T), zostaje wypłata i dyskontowanie

    REQUIRE_THAT(result.price, WithinRel(std::exp(-0.05 * maturity) * (100.0 * std::exp(maturity) - 90.0), 1e-13));
    REQUIRE_THAT(result.std_error, WithinAbs(0.0, 1e-12));
    REQUIRE(result.num_paths == num_paths);
    REQUIRE(FixedStepper::num_calls == 8 * num_paths);
}

TEST_CASE("Monte Carlo: the number of threads does not change the result", "[simulation]") {
    const heston::EuropeanOptionSpec option({ .strike = 100.0, .maturity = 1.0 });
    const auto price = [&](std::size_t num_threads) {
        return heston::heston_mc_price<heston::QeStepper>(test::kMild, test::kNoRates, option, 4, 50'000, 1, num_threads);
        };

    //Porównuję bez tolerancji, wynik ma być identyczny co do bitu

    const auto single = price(1);
    for (const std::size_t num_threads : { 2, 3, 8 }) {
        REQUIRE(price(num_threads).price == single.price);
        REQUIRE(price(num_threads).std_error == single.std_error);
    }

}

TEST_CASE("Monte Carlo: the same seed gives the same result", "[simulation]") {
    const heston::EuropeanOptionSpec option({ .strike = 100.0, .maturity = 1.0 });
    const auto price = [&](std::uint64_t seed) {
        return heston::heston_mc_price<heston::EulerStepper>(test::kMild, test::kNoRates, option, 10, 1'000, seed);
        };

    REQUIRE(price(1).price == price(1).price);
    REQUIRE(price(1).std_error == price(1).std_error);
    REQUIRE(price(1).price != price(2).price);
}

TEST_CASE("Monte Carlo: standard error describes the real error", "[simulation]") {
    const heston::HestonParams constant_variance({ .kappa = 0.0, .v_bar = 0.04, .gamma = 0.0, .rho = 0.0, .v0 = 0.04 });
    const heston::EuropeanOptionSpec option({ .strike = 100.0, .maturity = 1.0 });
    const double expected = heston::black_scholes_price(test::kWithRates, option, 0.2);

    //Błąd podzielony przez błąd standardowy ma w przybliżeniu rozkład N(0, 1), więc średnia jego kwadratu to 1

    heston::RunningStats squared_error;
    for (std::uint64_t seed = 1; seed <= 500; ++seed) {
        const auto result = heston::heston_mc_price<heston::EulerStepper>(constant_variance, test::kWithRates, option, 1, 1'000, seed);
        const double z = (result.price - expected) / result.std_error;
        squared_error.add(z * z);
    }
    test::require_mean(squared_error, 1.0);
}

TEST_CASE("Monte Carlo: rejects invalid input", "[simulation]") {
    const heston::EuropeanOptionSpec option({ .strike = 100.0, .maturity = 1.0 });
    REQUIRE_THROWS_AS(heston::heston_mc_price<heston::EulerStepper>(test::kMild, test::kNoRates, option, 0, 1'000, 1), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::heston_mc_price<heston::EulerStepper>(test::kMild, test::kNoRates, option, 10, 1, 1), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::heston_mc_price<heston::EulerStepper>(test::kMild, test::kNoRates, option, 10, 1'000, 1, 0), std::invalid_argument);
}


TEST_CASE("Asian Monte Carlo: loop without randomness", "[simulation]") {
    const auto average_price = [](heston::AverageType average) {
        const heston::AsianOptionSpec asian({ .strike = 90.0, .maturity = 0.5, .num_dates = 4, .average = average });
        const auto result = heston::heston_mc_asian_price<FixedStepper>(test::kMild, test::kWithRates, asian, 3, 10, 1);
        return result.price * std::exp(0.05 * 0.5) + 90.0;
        };

    //Cena w chwili t wynosi 100 * exp(t), a daty to 1/8, 2/8, 3/8 i 4/8. Średnia geometryczna to cena w średniej z tych dat, czyli w 5/16

    FixedStepper::num_calls = 0;
    REQUIRE_THAT(average_price(heston::AverageType::Arithmetic),
        WithinRel(25.0 * (std::exp(0.125) + std::exp(0.25) + std::exp(0.375) + std::exp(0.5)), 1e-13));
    REQUIRE(FixedStepper::num_calls == 4 * 3 * 10);
    REQUIRE_THAT(average_price(heston::AverageType::Geometric), WithinRel(100.0 * std::exp(0.3125), 1e-13));
}

TEST_CASE("Asian Monte Carlo: one date gives the European price", "[simulation]") {
    const heston::EuropeanOptionSpec european({ .strike = 100.0, .maturity = 1.0 });
    const heston::AsianOptionSpec asian({ .strike = 100.0, .maturity = 1.0, .num_dates = 1 });
    const auto expected = heston::heston_mc_price<heston::QeStepper>(test::kMild, test::kWithRates, european, 8, 5'000, 1);
    const auto result = heston::heston_mc_asian_price<heston::QeStepper>(test::kMild, test::kWithRates, asian, 8, 5'000, 1);

    //Te same liczby losowe i ta sama wypłata, więc wynik ma być identyczny co do bitu

    REQUIRE(result.price == expected.price);
    REQUIRE(result.std_error == expected.std_error);
}

TEST_CASE("Asian Monte Carlo: geometric average matches the exact price for constant variance", "[simulation]") {
    const heston::HestonParams model({ .kappa = 2.0, .v_bar = 0.04, .gamma = 0.0, .rho = -0.5, .v0 = 0.04 });
    for (const auto type : { heston::OptionType::Call, heston::OptionType::Put }) {
        const heston::AsianOptionSpec asian({ .strike = 105.0, .maturity = 1.0, .type = type, .num_dates = 12, .average = heston::AverageType::Geometric });
        const auto result = heston::heston_mc_asian_price<heston::EulerStepper>(model, test::kWithRates, asian, 2, 100'000, 2026);
        test::require_price(result, heston::black_scholes_asian_price(test::kWithRates, asian, 0.2));
    }
}

TEST_CASE("Asian Monte Carlo: arithmetic average has the exact mean", "[simulation]") {

    //Przy cenie wykonania bliskiej zera wypłata to po prostu średnia, a jej wartość oczekiwana to średnia cen forward, także w modelu Hestonawinget install Python.Python.3.13

    constexpr double strike = 1e-6;
    const heston::AsianOptionSpec asian({ .strike = strike, .maturity = 1.0, .num_dates = 12 });
    double mean_forward = 0.0;
    for (int i = 1; i <= 12; ++i) {
        mean_forward += 100.0 * std::exp(0.03 * i / 12.0) / 12.0;
    }

    const auto result = heston::heston_mc_asian_price<heston::QeStepper>(test::kAndersen, test::kWithRates, asian, 2, 50'000, 2026);
    test::require_price(result, std::exp(-0.05) * (mean_forward - strike));
}

TEST_CASE("Asian Monte Carlo: rejects invalid input", "[simulation]") {
    const heston::AsianOptionSpec asian({ .strike = 100.0, .maturity = 1.0, .num_dates = 12 });
    REQUIRE_THROWS_AS(heston::heston_mc_asian_price<heston::EulerStepper>(test::kMild, test::kNoRates, asian, 0, 1'000, 1), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::heston_mc_asian_price<heston::EulerStepper>(test::kMild, test::kNoRates, asian, 1, 1, 1), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::heston_mc_asian_price<heston::EulerStepper>(test::kMild, test::kNoRates, asian, 1, 1'000, 1, 0), std::invalid_argument);
}