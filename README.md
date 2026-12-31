# Heston-mc-engine

Multi-threaded C++20 Monte Carlo engine for pricing path-dependent equity options under the Heston stochastic volatility model.

Built as a performance-oriented C++ implementation and numerical study based mostly on *Mathematical Modeling and Computation in Finance* (Oosterlee & Grzelak, 2019) and Andersen's Quadratic Exponential (QE) discretization framework (2008).

## Motivation & Mathematical Formulation

Under the risk-neutral measure $\mathbb{Q}$, the asset price $S_t$ and its instantaneous variance $v_t$ follow:

$$
\begin{aligned}
dS_t &= (r - q) S_t\,dt + \sqrt{v_t}\,S_t\,dW_t^S, \\
dv_t &= \kappa(\bar{v} - v_t)\,dt + \gamma\sqrt{v_t}\,dW_t^v, \qquad d\langle W^S, W^v \rangle_t = \rho\,dt.
\end{aligned}
$$

Here $r$ is the continuously compounded risk-free rate and $q$ is the continuous dividend yield (default $q = 0$). In realistic equity markets, calibrated parameters routinely violate the Feller condition ($2\kappa\bar{v} < \gamma^2$), causing naive Euler discretizations to produce negative variances and substantial pricing bias. The goal of this repository is to implement, verify, and benchmark accurate discretization schemes (**Euler Full Truncation**, **Milstein**, **QE-M**, and **Almost Exact Simulation**) in clean, cache-conscious C++20.

## Engineering Principles

- **Cache-friendly SoA batching:** Paths are simulated in `alignas(64)` Structure-of-Arrays batches sized for L1/L2 cache rather than allocating full path matrices in RAM. Path-dependent payoffs update running accumulators on the fly.
- **Zero-overhead abstractions:** Discretization steppers and payoff accumulators are composed via C++20 `concepts` (static polymorphism)—no `virtual` calls or heap allocations inside simulation loops.
- **Portable, lock-free multithreading:** Uses standard C++20 `std::jthread` (avoiding MSVC's legacy OpenMP 2.0 limitations) with disjoint `Xoshiro256++` streams initialized via `jump()` and per-thread Welford accumulation.
- **Strict IEEE 754 semantics:** Compiled with full optimizations (`/O2` / `-O3`) without `/fp:fast` or `-ffast-math` so `NaN`/`Inf` handling and numerical edge cases remain predictable.
- **Cross-platform CMake build:** Designed to build cleanly under both MSVC (Visual Studio) and GCC/Clang (Linux / WSL2).

## Validation Protocol

Every discretization scheme is tested against an internal semi-analytical **COS method** pricer (Oosterlee & Grzelak, Ch. 6 & 8) across two standard regimes:

1. **Mild regime (Feller satisfied):** $v_0 = \bar{v} = 0.04,\ \kappa = 2.0,\ \gamma = 0.3,\ \rho = -0.5,\ T = 1.0$ ($\delta \approx 3.56$).
2. **Andersen stress-test (Feller violated):** $v_0 = \bar{v} = 0.04,\ \kappa = 0.5,\ \gamma = 1.0,\ \rho = -0.9,\ T = 10.0$ ($\delta = 0.08$).
3. **Martingale & determinism checks:** Verifying $\left|e^{-(r-q)T}\hat{\mathbb{E}}[S_T] - S_0\right| < 3\,\text{SE}$, where $\text{SE}$ is the standard error of the discounted estimator $e^{-(r-q)T}\hat{\mathbb{E}}[S_T]$, and bit-exact reproducibility for a fixed seed and thread count.

## Roadmap

- [x] **Phase 1 — Foundation:** CMake setup (`CMakePresets.json`), Catch2 + Google Benchmark integration, `Xoshiro256++` RNG, Gamma/Poisson/exact non-central $\chi'^2$ samplers.
- [x] **Phase 2 — Reference Oracle:** Semi-analytical COS pricer for European Heston options, validated against the Black–Scholes limit, published reference prices and a numerical Riccati solution of the characteristic function.
- [ ] **Phase 3 — Discretization Schemes:** Single-threaded `HestonStepper` implementations for Euler FT, Milstein, AES, and QE-M with convergence plots vs. COS.
- [ ] **Phase 4 — Exotics & Variance Reduction:** Asian, Barrier, and Lookback path accumulators; antithetic variates and COS-based control variates.
- [ ] **Phase 5 — Concurrency & Benchmarks:** `std::jthread` batch parallelization, thread scaling benchmarks, and throughput comparison against reference Python code.

## Build & Test

Requires a C++20 compiler (MSVC 19.38+ / Visual Studio 2022, GCC 13+, or Clang 17+) and CMake 3.22+.

**Windows (Visual Studio / MSVC multi-config):**
```powershell
cmake -B build
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

**Linux / WSL2 (GCC or Clang):**
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## References

1. C. W. Oosterlee, L. A. Grzelak, *Mathematical Modeling and Computation in Finance*, World Scientific, 2019 (Chapters 6, 8, 9).
2. L. Andersen, *Simple and Efficient Simulation of the Heston Stochastic Volatility Model*, Journal of Computational Finance, 2008.
3. F. Fang, C. W. Oosterlee, *A Novel Pricing Method for European Options Based on Fourier-Cosine Series Expansions*, SIAM Journal on Scientific Computing, 2008.