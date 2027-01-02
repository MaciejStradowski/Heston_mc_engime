# Heston Monte Carlo Engine

[![Tests](https://github.com/MaciejStradowski/Heston_mc_engine/actions/workflows/tests.yml/badge.svg)](https://github.com/MaciejStradowski/Heston_mc_engine/actions/workflows/tests.yml)
![C++20](https://img.shields.io/badge/C%2B%2B-20-blue)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

In the Heston model the volatility of an asset is itself a random process. This makes the model more realistic than Black–Scholes, but also harder to simulate. We know that the variance cannot be negative, and when we try simple discretisation methods, they tend not to respect it.

I wrote this project to understand the mathematics of the model by following it all the way from the stochastic differential equations to a number. I came across the topic while reading *Mathematical Modeling and Computation in Finance* by Oosterlee and Grzelak [1], which is also the main reference for this project. The question that came to my mind was how the equations should be discretised so that the simulated price is close to the true one. It turned out that for European options the true price can be computed from the characteristic function, so the error of a simulation can be measured and not only estimated. I use this to compare four ways of discretising the equations, and then apply them to Asian options. These are path-dependent, and for the arithmetic average no closed formula is known, so simulation is really needed.

In the literature each way of discretising the equations is referred to as a scheme, and the choice matters a lot. In [one of my tests](#how-large-is-the-error), a ten-year call option simulated with monthly steps, the simplest scheme gives a price 5.5% too high, while the two best ones are within 0.3% of the exact price.

The model is also demanding numerically. Formulas that are correct on paper can fail on a computer. While writing the code I often had to consider that, when a parameter is close to zero, they may divide by almost nothing or subtract two nearly equal numbers, and the result loses its accuracy without any warning. A large part of the work was therefore to find such places, rewrite the formulas so that they remain stable, and test the edge cases rigorously, so that the program does not confidently return a price that is far from the truth. The most important cases are described in the [numerical remarks](#numerical-remarks).

Another aspect of Monte Carlo simulation is that it needs millions of random paths to give reliable results, so speed matters as well. I chose C++20 because it gives control over the details of the computation and makes it easy to use many processor threads. To check whether this was worth it, I wrote the same simulation in Python. With seven threads the C++ engine is 6 to 7 times faster than NumPy and over 200 times faster than a plain Python loop, as shown in the section on [speed](#speed).

## The model

In the Black–Scholes model the volatility is a constant, and everything else follows from that assumption. In the Heston model the variance follows its own stochastic equation. Under the risk-neutral measure the price $`S_t`$ and its variance $`v_t`$ satisfy

```math
\begin{aligned}
dS_t &= (r - q)\,S_t\,dt + \sqrt{v_t}\,S_t\,dW_t^S, \\
dv_t &= \kappa(\bar v - v_t)\,dt + \gamma\sqrt{v_t}\,dW_t^v, \qquad dW_t^S\,dW_t^v = \rho\,dt.
\end{aligned}
```

The first equation looks just like in Black–Scholes, only with $`\sqrt{v_t}`$ in place of the constant. Everything new is in the second one. The variance is pulled towards its long-term mean $`\bar v`$ at the rate $`\kappa`$, and $`\gamma`$ says how strongly it fluctuates on the way. The two Brownian motions are correlated, and when $`\rho`$ is negative, volatility tends to rise when the price falls, which is what we usually observe for stocks. If we take $`\gamma = 0`$ and $`v_0 = \bar v`$, the variance never moves and we are back in the Black–Scholes model. I use this fact many times to test the code.

Since the variance appears under a square root, the first thing I wanted to know was whether it can reach zero. It turns out that the answer depends on a single number,

```math
\delta = \frac{4\kappa\bar v}{\gamma^2}.
```

If $`\delta \ge 2`$, which is known as the Feller condition, the variance started from a positive value never reaches zero. If $`\delta < 2`$, it does, and this is where the simulation becomes difficult. This number will come back several times.

## The exact price

As mentioned at the beginning, for European options, which are the core of this project, we can actually compute the exact price. To do this we need to know something about the distribution of $`\ln S_T`$. Its density has no simple form, but its characteristic function does, and this is enough:

```math
\varphi(u) = \mathbb{E}\left[e^{iu\ln(S_T/S_0)}\right] = \exp\left(iu(r-q)T + B(T)\,v_0 + \kappa\bar v\int_0^T B(s)\,ds\right).
```

The whole difficulty is now hidden in the function $`B`$, which solves the Riccati equation

```math
B' = \tfrac12\gamma^2 B^2 - (\kappa - iu\rho\gamma)B - \tfrac12(u^2 + iu), \qquad B(0) = 0.
```

In this way two stochastic equations are reduced to one ordinary equation, and this one can be solved explicitly.

What remains is to get from $`\varphi`$ to a price. I use the COS method [3], because it is based on a simple observation. If we expand the density in a cosine series on an interval $`[a, b]`$, the coefficients of the series can be read directly from $`\varphi`$, so the density itself is never needed, and neither is numerical integration:

```math
V_0 \approx e^{-rT}\sum_{k=0}^{N-1}{}^{'}\,\mathrm{Re}\left\{\varphi\left(\frac{k\pi}{b-a}\right)e^{ik\pi\frac{x-a}{b-a}}\right\}V_k, \qquad x = \ln\frac{S_0}{K}.
```

Here $`V_k`$ are the cosine coefficients of the payoff, known in closed form, and the prime means that the first term is taken with weight one half. The formula is applied only to the put. Its payoff is bounded, while the payoff of the call grows exponentially in $`\ln S_T`$ and would magnify the error at the end of the interval. The price of the call then follows from put–call parity.

Strictly speaking, this is still an approximation, because the series and the interval are finite. Its error is, however, far smaller than the error of any simulation in this project, so from now on I call the result the exact price.

## Discretisation

We can now return to the main question. A computer cannot follow the variance continuously, it can only move from $`t`$ to $`t + \Delta t`$. Before approximating anything, I wanted to see how far we can get with exact formulas.

The integral of the variance over one step appears everywhere, so let us denote it by $`I_t = \int_t^{t+\Delta t} v_s\,ds`$. We split $`W^S`$ into a part driven by $`W^v`$ and an independent one. The integral with respect to $`W^v`$ looks like a problem, but the same integral appears in the equation for the variance, so we can calculate it from there and substitute it. This gives

```math
\ln\frac{S_{t+\Delta t}}{S_t} = (r-q)\Delta t - \tfrac12 I_t + \frac{\rho}{\gamma}\left(v_{t+\Delta t} - v_t - \kappa\bar v\,\Delta t + \kappa I_t\right) + \sqrt{(1-\rho^2)\,I_t}\;Z,
```

where $`Z`$ is standard normal and independent of the variance. Nothing has been approximated yet. If we knew $`v_{t+\Delta t}`$ and $`I_t`$, we could draw the price without any error.

The first of them is not a problem, because the distribution of the variance after a step is known. It is a scaled non-central chi-squared distribution, and $`\delta`$ comes back as its number of degrees of freedom:

```math
v_{t+\Delta t} \mid v_t \;\sim\; c\,\chi'^2_{\delta}\left(\frac{e^{-\kappa\Delta t}}{c}\,v_t\right), \qquad c = \frac{\gamma^2\left(1 - e^{-\kappa\Delta t}\right)}{4\kappa}.
```

The integral $`I_t`$ is harder, because it depends on the whole path of the variance between the two dates, and this is where an approximation is needed. The four schemes differ in how much of the above they use.

**Euler** uses none of it. It is the first idea that comes to mind: over a short step we treat the coefficients as constant and replace both equations, the first one written for $`\ln S_t`$, by normal increments. A normal variable can be arbitrarily negative, so the variance can fall below zero. To keep the square root defined, $`v_t`$ is replaced in the formulas by $`v_t^+ = \max(v_t, 0)`$, which is called full truncation:

```math
v_{t+\Delta t} = v_t + \kappa(\bar v - v_t^+)\Delta t + \gamma\sqrt{v_t^+\Delta t}\;Z_v.
```

**Milstein** tries to improve this by taking one more term of the Itô–Taylor expansion of the variance, $`\tfrac14\gamma^2\Delta t\,(Z_v^2 - 1)`$. The term is left out when $`v_t \le 0`$, because the truncated diffusion coefficient is then constant and its derivative is zero. The variance can still become negative.

**AES**, the almost exact simulation [1], goes the other way and uses everything we know. The variance is drawn from its true distribution, so it is never negative, and the price from the exact formula. The only approximation is the integral, for which we take the trapezoidal rule, $`I_t \approx \tfrac12\Delta t\,(v_t + v_{t+\Delta t})`$.

**QE-M** [2] starts from the remark that drawing from the chi-squared distribution is expensive. It is replaced by a simpler one with the same mean $`m`$ and variance $`s^2`$. When $`s^2/m^2 \le 1.5`$, it is the square of a normal variable, $`a(b + Z_v)^2`$. Otherwise, which typically means that the variance is close to zero, it is a mixture of an atom at zero and an exponential distribution. The integral is treated in the same way as in AES.

There is one more detail. The discounted price, with dividends reinvested, should be a martingale, but once the integral is approximated, this is no longer exactly true. In AES and QE-M it can be repaired by a correction of the drift, which is known in closed form (it fails to exist only for $`\rho > 0`$ and a very large step). Euler and Milstein do not need it.

## How large is the error

I use two sets of parameters. In both of them $`S_0 = K = 100`$ and $`r = q = 0`$, so that the error comes only from the simulation of the variance and its effect on the price.

| | κ | v̄ | γ | ρ | v₀ | T | δ |
|---|---|---|---|---|---|---|---|
| Mild | 2 | 0.04 | 0.3 | −0.5 | 0.04 | 1 | 3.56 |
| Andersen's test [2] | 0.5 | 0.04 | 1 | −0.9 | 0.04 | 10 | 0.08 |

The mild set is my own choice of an easy case: the Feller condition holds and the variance stays close to its mean. All the schemes work here, and with 16 or more steps each of them is within 0.01 of the exact price 7.6666.

The second set is one of the test cases from Andersen's paper [2], in which the QE scheme was introduced. In both sets the variance starts at 0.04, which is a volatility of 20%, and returns to the same mean. The second one is harder for three reasons:

- **The variance often comes close to zero.** Here $`\gamma`$ is large and $`\kappa`$ is small, so $`\delta`$ is far below 2. In the long run about 70% of the distribution of the variance lies below 0.0001, and the mean of 0.04 comes from rare, large values. A normal increment describes this very badly. In a single monthly step started from 0.04, Euler's scheme gives a negative variance with probability 24%, against 1% for the mild set.
- **The maturity is long.** The errors of single steps have ten years to accumulate.
- **The correlation is strong.** With $`\rho = -0.9`$ an error in the variance passes almost directly to the price.

The chart shows how the price of the option changes with the number of time steps. A good scheme reaches the dashed line, which is the exact price, after only a few steps.

![Call price against the number of time steps for four schemes](docs/convergence_price.svg)

*Left: the mild parameters. Right: Andersen's test.*

The table shows, for Andersen's test, the difference between the simulated price and the exact one, 13.0847, for a growing number of time steps:

| Steps | 10 | 20 | 40 | 80 | 160 | 320 | 640 |
|---|---|---|---|---|---|---|---|
| Euler | 6.381 | 3.717 | 2.046 | 1.057 | 0.526 | 0.260 | 0.127 |
| Milstein | 1.884 | 0.824 | 0.117 | −0.062 | −0.091 | −0.080 | −0.057 |
| AES | −0.230 | −0.062 | −0.023 | −0.005 | 0.005 | −0.003 | −0.001 |
| QE-M | 0.225 | 0.123 | 0.016 | −0.009 | −0.008 | −0.001 | −0.006 |

Each value comes from 8 million paths and has a standard error of about 0.003. Only for Euler and Milstein with few steps it is larger, up to 0.007 and 0.016.

From about 40 steps on, the error of Euler's scheme halves when the number of steps doubles, as one expects from a method of order one. It starts so high, however, that even 640 steps are not enough. Milstein is better, but its error changes sign and then decreases slowly. For AES and QE-M with 80 or more steps the error is below 0.01, less than 0.1% of the price.

This also shows why a confidence interval alone is not a proof of accuracy. With monthly steps and a million paths Euler gives 13.81 ± 0.03, an interval which looks convincing and does not contain the true price. More paths would only make it narrower around the wrong value.

![Absolute error against the number of time steps for four schemes](docs/convergence_bias.svg)

*The same errors on a logarithmic scale. Values below three standard errors are not drawn.*

## Asian options

The payoff of an Asian option depends on the average price over $`n`$ dates, and for the arithmetic average there is no closed formula. The simulation is the only source of the price here, so it is important that its error was first measured on European options. In Andersen's test, with monthly steps and averaging, a million paths give

| | Euler | Milstein | AES | QE-M |
|---|---|---|---|---|
| Asian call | 8.647 | 7.900 | 7.714 | 7.709 |
| Standard error | 0.009 | 0.010 | 0.008 | 0.008 |

AES and QE-M agree with each other, and Euler is again too high, by about 12%.

One case can be checked exactly. If the variance is a constant $`\sigma^2`$ and the average is geometric, its logarithm has a normal distribution with variance

```math
\sigma^2 T\,\frac{(n+1)(2n+1)}{6n^2},
```

and the option has a formula of the Black–Scholes type. The simulation reproduces it.

## Numerical remarks

Some formulas that are correct on paper fail in floating-point arithmetic.

- The characteristic function contains a complex logarithm. Written with $`e^{dT}`$, as in Heston's original paper, it can jump to another branch for long maturities. The equivalent form with $`e^{-dT}`$ does not have this problem.
- For small $`\gamma`$ the usual solution of the Riccati equation subtracts two nearly equal numbers and divides the result by $`\gamma^2`$. I rewrote it so that the price tends smoothly to the Black–Scholes price.
- When $`\delta`$ is close to zero, the tails of $`\ln S_T`$ become heavy and the interval $`[a, b]`$ has to be wide. With the default settings the error of the COS price stays below $`10^{-6}S_0`$ as long as $`\delta > 0.04`$.

## How the results are checked

Each part is compared with something known independently:

- the characteristic function with a numerical solution of the Riccati equation,
- the COS price with the values published in [2] and [3], and with Black–Scholes when the variance is not random,
- the random samples with their exact distribution functions (Kolmogorov–Smirnov test),
- one step of each scheme with the theoretical moments and the martingale property,
- the simulated European prices with the COS price, where a difference of at most 4 standard errors is accepted,
- the standard error with the actual spread of 500 independent simulations.

These checks are written as almost 90 automatic tests, run after every push on Windows and Linux.

## Speed

Time in seconds needed to price an Asian option with 100,000 paths and 48 time steps (Intel Core i7-9700F, 8 cores, Python 3.12, NumPy 2.5):

| | Euler | Milstein | AES | QE-M |
|---|---|---|---|---|
| Python, plain loop | 5.57 | 6.42 | 9.49 | 7.85 |
| Python, NumPy | 0.123 | 0.142 | 0.267 | 0.239 |
| C++, 1 thread | 0.142 | 0.144 | 0.284 | 0.213 |
| C++, 7 threads | 0.021 | 0.022 | 0.042 | 0.032 |

A single C++ thread is about as fast as NumPy. The advantage comes from the threads: with seven of them C++ is 6 to 7 times faster than NumPy and over 200 times faster than a plain Python loop.

Paths are independent, so they are easy to divide between threads. They are grouped in batches of 1,024, and every batch has its own stream of random numbers. The result therefore does not depend on the number of threads, down to the last bit.

![Speedup by number of threads and by batch size](docs/scaling.svg)

Still, the mathematics gains more than the hardware. To reach a root mean square error of 0.2 in Andersen's test, QE-M needs about 24 times less time than Euler.

## Building and running

CMake 3.22 or newer and a C++20 compiler are needed. The code uses only the standard library, and the first build downloads Catch2 and Google Benchmark for the tests and measurements.

Windows (Visual Studio):

```powershell
cmake -B build
cmake --build build --config Release --parallel
ctest --test-dir build -C Release
build\Release\heston_cli.exe
```

Linux:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build
./build/heston_cli
```

`heston_cli` prints the prices of a European and an Asian option for all the schemes and both sets of parameters. The errors in the table and charts come from `heston_convergence`, and the times from `heston_scaling`, `heston_comparison` and `benchmarks/comparison.py`.

The engine can also be used as a header-only library in a C++20 project (CMake target `heston_core`):

```cpp
#include <iostream>

#include "heston/analytic/heston_cos_pricer.hpp"
#include "heston/simulation/heston_mc_pricer.hpp"
#include "heston/simulation/qe_stepper.hpp"

int main() {
    const heston::HestonParams model({
        .kappa = 0.5, .v_bar = 0.04, .gamma = 1.0, .rho = -0.9, .v0 = 0.04
    });
    const heston::MarketParams market({ .s0 = 100.0 });
    const heston::EuropeanOptionSpec option({ .strike = 100.0, .maturity = 10.0 });

    // 120 time steps, 1,000,000 paths, seed 1

    const auto simulated = heston::heston_mc_price<heston::QeStepper>(
        model, market, option, 120, 1'000'000, 1);

    std::cout << "Exact price: " << heston::heston_cos_price(model, market, option) << '\n'
        << "Simulation:  " << simulated.price << " +/- " << simulated.ci95_half_width() << '\n';
}
```

```
Exact price: 13.0847
Simulation:  13.0631 +/- 0.0261071
```

The formulas are in `include/heston/analytic`, the schemes in `include/heston/simulation`, and the random number generator and distributions in `include/heston/core`. Comments in the code are in Polish.

## References

1. C. W. Oosterlee, L. A. Grzelak, *Mathematical Modeling and Computation in Finance*, World Scientific, 2019. The main source, chapters 6, 8 and 9.
2. L. Andersen, *Simple and Efficient Simulation of the Heston Stochastic Volatility Model*, Journal of Computational Finance 11(3), 2008. The QE-M scheme and the second set of parameters.
3. F. Fang, C. W. Oosterlee, *A Novel Pricing Method for European Options Based on Fourier-Cosine Series Expansions*, SIAM Journal on Scientific Computing 31(2), 2008. The COS method.