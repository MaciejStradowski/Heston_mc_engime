#include <cstdint>
#include <random>

#include "heston/core/rng.hpp"
#include "test_helpers.hpp"

//Sprawdzane już przy kompilacji, generator ma działać też z rozkładami z biblioteki standardowej

static_assert(std::uniform_random_bit_generator<heston::Xoshiro256pp>);

TEST_CASE("Xoshiro256pp: matches the reference implementation", "[rng]") {

    //Wartości policzone osobnym programem według opisu autorów algorytmu, a skok jako 2^128 zwykłych kroków

    const std::uint64_t expected[] = { 15021278609987233951ULL, 5881210131331364753ULL, 18149643915985481100ULL, 12933668939759105464ULL };
    const std::uint64_t expected_after_jump[] = { 13886555598616206053ULL, 6751983904886340403ULL, 635420893945114766ULL, 15945997345469317965ULL };

    heston::Xoshiro256pp rng(42);
    heston::Xoshiro256pp jumped = rng.jumped();
    for (const auto value : expected) {
        REQUIRE(rng.next_u64() == value);
    }
    for (const auto value : expected_after_jump) {
        REQUIRE(jumped.next_u64() == value);
    }
}

TEST_CASE("Xoshiro256pp: the seed determines the whole stream", "[rng]") {
    heston::Xoshiro256pp rng(42);
    heston::Xoshiro256pp same(42);
    REQUIRE(rng == same);
    REQUIRE(rng != heston::Xoshiro256pp(43));

    //operator() i next_u64 to ten sam ciąg

    for (int i = 0; i < 100; ++i) {
        REQUIRE(rng.next_u64() == same());
    }

    //Ponowne ustawienie ziarna wraca na początek ciągu

    rng.seed(42);
    REQUIRE(rng == heston::Xoshiro256pp(42));
}

TEST_CASE("Xoshiro256pp: jump and jumped", "[rng]") {
    heston::Xoshiro256pp rng(42);
    const heston::Xoshiro256pp jumped = rng.jumped();

    //jumped zwraca nowy generator, a jump przesuwa ten sam

    REQUIRE(rng == heston::Xoshiro256pp(42));
    rng.jump();
    REQUIRE(rng == jumped);
}