#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstddef>
#include <random>

#include "heston/core/rng.hpp"

using Catch::Matchers::WithinAbs;

//Weryfikacja zgodności z konceptem C++20 w czasie kompilacji

static_assert(std::uniform_random_bit_generator<heston::Xoshiro256pp>);

TEST_CASE("Xoshiro256pp: determinism, reseeding and zero seed", "[rng]") {
    heston::Xoshiro256pp rng1(42);
    heston::Xoshiro256pp rng2(42);
    heston::Xoshiro256pp rng3(43);

    bool differs_from_other_seed = false;
    for (int i = 0; i < 100; ++i) {
        const auto a = rng1.next_u64();
        const auto b = rng2.next_u64();
        const auto c = rng3.next_u64();
        REQUIRE(a == b);
        if (a != c) {
            differs_from_other_seed = true;
        }
    }
    REQUIRE(differs_from_other_seed);

    //Ponowne zasianie (seed) musi odtworzyć ciąg i wyczyścić bufor spare_ z normal()

    (void)rng1.normal();
    rng1.seed(42);
    heston::Xoshiro256pp fresh(42);
    for (int i = 0; i < 20; ++i) {
        REQUIRE(rng1.normal() == fresh.normal());
    }

    //Ziarno 0 nie może powodować degeneracji do ciągu zer

    heston::Xoshiro256pp zero_seed(0);
    bool has_nonzero = false;
    for (int i = 0; i < 16; ++i) {
        if (zero_seed.next_u64() != 0ULL) {
            has_nonzero = true;
        }
    }
    REQUIRE(has_nonzero);
}

TEST_CASE("Xoshiro256pp: jump and jumped create distinct streams and clear cache", "[rng]") {
    heston::Xoshiro256pp base(12345);
    heston::Xoshiro256pp ref(12345);

    //jumped() nie może modyfikować oryginału

    heston::Xoshiro256pp jumped = base.jumped();
    REQUIRE(base.next_u64() == ref.next_u64());

    //Oryginał i skok generują różne ciągi

    heston::Xoshiro256pp a(12345);
    heston::Xoshiro256pp b = a.jumped();
    REQUIRE(a.next_u64() != b.next_u64());

    //jump() w miejscu i jumped() dają identyczny stan docelowy

    heston::Xoshiro256pp in_place(999);
    heston::Xoshiro256pp copied = in_place.jumped();
    in_place.jump();
    for (int i = 0; i < 20; ++i) {
        REQUIRE(in_place.next_u64() == copied.next_u64());
    }

    //jump() musi wyczyścić bufor spare_ z metody normal()

    heston::Xoshiro256pp with_cache(999);
    (void)with_cache.normal();
    heston::Xoshiro256pp clean_ref = with_cache;
    (void)clean_ref.normal();

    with_cache.jump();
    clean_ref.jump();
    for (int i = 0; i < 20; ++i) {
        REQUIRE(with_cache.normal() == clean_ref.normal());
    }
}

TEST_CASE("Xoshiro256pp: uniform bounds and empirical moments", "[rng]") {
    heston::Xoshiro256pp rng(2026);
    constexpr std::size_t n = 200'000;

    double sum = 0.0;
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double u0 = rng.uniform01();
        REQUIRE(u0 >= 0.0);
        REQUIRE(u0 < 1.0);

        const double u_open = rng.uniform_open01();
        REQUIRE(u_open > 0.0);
        REQUIRE(u_open < 1.0);

        sum += u_open;
        sum_sq += u_open * u_open;
    }

    const double mean = sum / static_cast<double>(n);
    const double var = sum_sq / static_cast<double>(n) - mean * mean;

    REQUIRE_THAT(mean, WithinAbs(0.5, 5e-3));
    REQUIRE_THAT(var, WithinAbs(1.0 / 12.0, 5e-3));
}

TEST_CASE("Xoshiro256pp: standard normal moments and STL distributions", "[rng]") {
    heston::Xoshiro256pp rng(777);
    constexpr std::size_t n = 200'000;

    double sum = 0.0;
    double sum_sq = 0.0;
    double sum_fourth = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double z = rng.normal();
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

    //Współpraca ze standardowymi rozkładami STL potrzebnymi później pod CIR/AES

    std::gamma_distribution<double> gamma_dist(2.0, 1.5); 
    std::poisson_distribution<int> poisson_dist(4.0); 

    constexpr std::size_t m = 50'000;
    double g_sum = 0.0;
    double p_sum = 0.0;
    for (std::size_t i = 0; i < m; ++i) {
        g_sum += gamma_dist(rng);
        p_sum += static_cast<double>(poisson_dist(rng));
    }

    REQUIRE_THAT(g_sum / static_cast<double>(m), WithinAbs(3.0, 6e-2));
    REQUIRE_THAT(p_sum / static_cast<double>(m), WithinAbs(4.0, 6e-2));
}