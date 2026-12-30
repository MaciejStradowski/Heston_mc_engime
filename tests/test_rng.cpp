#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cstddef>
#include <random>

#include "heston/core/rng.hpp"

using Catch::Matchers::WithinAbs;

//Weryfikacja zgodności z konceptem C++20 i rozmiaru stanu w czasie kompilacji

static_assert(std::uniform_random_bit_generator<heston::Xoshiro256pp>);
static_assert(sizeof(heston::Xoshiro256pp) == 32);

TEST_CASE("Xoshiro256pp: determinism, reseeding, operator() and zero seed", "[rng]") {
    heston::Xoshiro256pp rng1(42);
    heston::Xoshiro256pp rng2(42);
    heston::Xoshiro256pp rng3(43);

    REQUIRE(rng1 == rng2);
    REQUIRE(rng1 != rng3);

    bool differs_from_other_seed = false;
    for (int i = 0; i < 100; ++i) {
        const auto a = rng1.next_u64();
        const auto b = rng2();
        const auto c = rng3.next_u64();
        REQUIRE(a == b);
        if (a != c) {
            differs_from_other_seed = true;
        }
    }
    REQUIRE(differs_from_other_seed);

    //Ponowne zasianie (seed) musi odtworzyć identyczny stan początkowy

    rng1.seed(42);
    heston::Xoshiro256pp fresh(42);
    REQUIRE(rng1 == fresh);
    for (int i = 0; i < 20; ++i) {
        REQUIRE(rng1.next_u64() == fresh.next_u64());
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

TEST_CASE("Xoshiro256pp: jump and jumped create distinct streams", "[rng]") {
    heston::Xoshiro256pp base(12345);
    heston::Xoshiro256pp ref(12345);

    //jumped() nie może modyfikować oryginału
    heston::Xoshiro256pp jumped = base.jumped();
    REQUIRE(base == ref);
    REQUIRE(base.next_u64() == ref.next_u64());

    //Oryginał i skok generują różne stany i różne ciągi

    heston::Xoshiro256pp a(12345);
    heston::Xoshiro256pp b = a.jumped();
    REQUIRE(a != b);
    REQUIRE(a.next_u64() != b.next_u64());

    //jump() w miejscu i jumped() dają identyczny stan docelowy

    heston::Xoshiro256pp in_place(999);
    heston::Xoshiro256pp copied = in_place.jumped();
    in_place.jump();
    REQUIRE(in_place == copied);
    for (int i = 0; i < 20; ++i) {
        REQUIRE(in_place.next_u64() == copied.next_u64());
    }
}

TEST_CASE("Xoshiro256pp: STL distribution compatibility", "[rng]") {
    heston::Xoshiro256pp rng(777);

    //Współpraca z interfejsem <random> z biblioteki standardowej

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