#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>

#include "heston/core/rng.hpp"
#include "heston/simulation/parallel.hpp"

TEST_CASE("run_batches: every batch gets its own stream", "[simulation]") {
    struct Batch {
        std::size_t index{};
        std::uint64_t first_number{};
    };
    const auto run_batch = [](std::size_t batch, heston::Xoshiro256pp rng) {
        return Batch{ .index = batch, .first_number = rng.next_u64() };
        };

    //Paczka i ma strumień przesunięty i razy, a wyniki wracają po kolei, także gdy wątków jest więcej niż paczek

    for (const std::size_t num_threads : { 1, 4, 200 }) {
        const auto batches = heston::run_batches(100, num_threads, 7, run_batch);
        REQUIRE(batches.size() == 100);

        heston::Xoshiro256pp stream(7);
        for (std::size_t i = 0; i < batches.size(); ++i) {
            REQUIRE(batches[i].index == i);
            REQUIRE(batches[i].first_number == heston::Xoshiro256pp(stream).next_u64());
            stream.jump();
        }
    }
}

TEST_CASE("default_num_threads: at least one thread", "[simulation]") {
    REQUIRE(heston::default_num_threads() >= 1);
}