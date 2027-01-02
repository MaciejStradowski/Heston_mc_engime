#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <type_traits>
#include <vector>

#include "heston/core/rng.hpp"

namespace heston {

    //Jeden wątek zostawiam wolny, żeby komputer nie zwalniał podczas liczenia. Gdy liczby wątków nie da się ustalić, hardware_concurrency zwraca 0, wtedy liczę na jednym

    [[nodiscard]] inline std::size_t default_num_threads() noexcept {
        return std::max(2u, std::thread::hardware_concurrency()) - 1;
    }

    //Wywołuje run_batch(batch, rng) dla każdej paczki i zwraca wyniki w kolejności paczek. Strumień losowy należy do paczki, a nie do wątku, dlatego wyniki nie zależą od liczby wątków. run_batch nie może rzucać wyjątków, bo taki wyjątek na osobnym wątku kończy cały program

    template <typename RunBatch>
    [[nodiscard]] auto run_batches(std::size_t num_batches, std::size_t num_threads, std::uint64_t seed, const RunBatch& run_batch) {
        std::vector<Xoshiro256pp> streams;
        streams.reserve(num_batches);
        Xoshiro256pp stream(seed);
        for (std::size_t batch = 0; batch < num_batches; ++batch) {
            streams.push_back(stream);
            stream.jump();
        }

        std::vector<std::invoke_result_t<const RunBatch&, std::size_t, Xoshiro256pp>> results(num_batches);
        std::atomic<std::size_t> next_batch{ 0 };

        //Każdy wątek bierze kolejną wolną paczkę, aż się skończą

        const auto worker = [&] {
            for (std::size_t batch = next_batch++; batch < num_batches; batch = next_batch++) {
                results[batch] = run_batch(batch, streams[batch]);
            }
            };

        //Obecny wątek też liczy, więc dodatkowych jest o jeden mniej. Na końcu tego bloku czeka, aż wszystkie skończą

        {
            std::vector<std::jthread> threads;
            for (std::size_t t = 1; t < std::min(num_threads, num_batches); ++t) {
                threads.emplace_back(worker);
            }
            worker();
        }
        return results;
    }

}