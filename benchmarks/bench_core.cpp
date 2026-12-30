#include <benchmark/benchmark.h>

#include "heston/core/distributions.hpp"
#include "heston/core/rng.hpp"

namespace {

    void BM_Xoshiro256pp(benchmark::State& state) {
        heston::Xoshiro256pp rng(42);
        for (auto _ : state) {
            auto val = rng.next_u64();
            benchmark::DoNotOptimize(val);
        }
    }

    void BM_Uniform01(benchmark::State& state) {
        heston::Xoshiro256pp rng(42);
        for (auto _ : state) {
            double u = heston::sample_uniform_01(rng);
            benchmark::DoNotOptimize(u);
        }
    }

    void BM_Normal(benchmark::State& state) {
        heston::Xoshiro256pp rng(42);
        for (auto _ : state) {
            double z = heston::sample_normal(rng);
            benchmark::DoNotOptimize(z);
        }
    }

    void BM_Poisson(benchmark::State& state, double lambda) {
        heston::Xoshiro256pp rng(42);
        for (auto _ : state) {
            auto k = heston::sample_poisson(rng, lambda);
            benchmark::DoNotOptimize(k);
        }
    }

    void BM_NoncentralChi2(benchmark::State& state, double dof, double nc) {
        heston::Xoshiro256pp rng(42);
        for (auto _ : state) {
            double x = heston::sample_noncentral_chi_squared(rng, dof, nc);
            benchmark::DoNotOptimize(x);
        }
    }

    BENCHMARK(BM_Xoshiro256pp);
    BENCHMARK(BM_Uniform01);
    BENCHMARK(BM_Normal);

    BENCHMARK_CAPTURE(BM_Poisson, knuth, 3.5);
    BENCHMARK_CAPTURE(BM_Poisson, ptrs, 250.0);

    BENCHMARK_CAPTURE(BM_NoncentralChi2, sub1_knuth, 0.5, 4.0);
    BENCHMARK_CAPTURE(BM_NoncentralChi2, sub1_ptrs, 0.5, 500.0);
    BENCHMARK_CAPTURE(BM_NoncentralChi2, dof1, 1.0, 10.0);
    BENCHMARK_CAPTURE(BM_NoncentralChi2, feller, 2.0, 10.0);
    BENCHMARK_CAPTURE(BM_NoncentralChi2, above1, 3.5, 10.0);

} // namespace