import math
import random
import time

import numpy as np

# Program mierzy czas wyceny tej samej opcji azjatyckiej co comparison.cpp, najpierw zwykłą pętlą, a potem na tablicach NumPy. Schematy, parametry oraz liczba ścieżek i kroków są takie same

KAPPA, V_BAR, GAMMA, RHO, V0 = 2.0, 0.04, 0.3, -0.5, 0.04
S0, STRIKE, MATURITY = 100.0, 100.0, 1.0
NUM_DATES, STEPS_PER_DATE, NUM_PATHS = 12, 4, 100_000

# Tablice NumPy liczę w porcjach, bo mniejsze mieszczą się w pamięci podręcznej procesora

CHUNK_PATHS = 4_000
RNG = np.random.default_rng(2026)

# Stałe liczone raz, tak jak w konstruktorach w C++. Dla tych parametrów poprawka martyngałowa zawsze istnieje, więc pomijam przypadki bez niej

DT = MATURITY / (NUM_DATES * STEPS_PER_DATE)
RHO_PERP = math.sqrt(1.0 - RHO * RHO)
DECAY = math.exp(-KAPPA * DT)
INTEGRATED_DECAY = (1.0 - DECAY) / KAPPA
K1 = 0.5 * DT * (KAPPA * RHO / GAMMA - 0.5) - RHO / GAMMA
K2 = 0.5 * DT * (KAPPA * RHO / GAMMA - 0.5) + RHO / GAMMA
K3 = 0.5 * DT * (1.0 - RHO * RHO)
A = K2 + 0.5 * K3

AES_DOF = 4.0 * KAPPA * V_BAR / GAMMA**2
AES_SCALE = 0.25 * GAMMA**2 * INTEGRATED_DECAY
AES_K0 = 0.5 * AES_DOF * math.log(1.0 - 2.0 * A * AES_SCALE)
AES_K1 = -0.5 * K3 - A * DECAY / (1.0 - 2.0 * A * AES_SCALE)

QE_SLOPE = GAMMA**2 * DECAY * INTEGRATED_DECAY
QE_CONST = 0.5 * V_BAR * GAMMA**2 * KAPPA * INTEGRATED_DECAY**2
QE_THRESHOLD = 1.5


# Jeden krok jednej ścieżki

def euler_step(log_s, v):
    z_v = random.gauss(0.0, 1.0)
    z_s = RHO * z_v + RHO_PERP * random.gauss(0.0, 1.0)
    v_plus = max(v, 0.0)
    diffusion = math.sqrt(v_plus * DT)
    log_s += diffusion * z_s - 0.5 * v_plus * DT
    v += KAPPA * DT * (V_BAR - v_plus) + GAMMA * diffusion * z_v
    return log_s, v


def milstein_step(log_s, v):
    z_v = random.gauss(0.0, 1.0)
    z_s = RHO * z_v + RHO_PERP * random.gauss(0.0, 1.0)
    v_plus = max(v, 0.0)
    diffusion = math.sqrt(v_plus * DT)
    correction = 0.25 * GAMMA**2 * DT * (z_v * z_v - 1.0) if v > 0.0 else 0.0
    log_s += diffusion * z_s - 0.5 * v_plus * DT
    v += KAPPA * DT * (V_BAR - v_plus) + GAMMA * diffusion * z_v + correction
    return log_s, v


def aes_step(log_s, v):
    root = random.gauss(0.0, 1.0) + math.sqrt(DECAY / AES_SCALE * v)
    v_next = AES_SCALE * (root * root + 2.0 * random.gammavariate(0.5 * (AES_DOF - 1.0), 1.0))
    log_s += AES_K0 + AES_K1 * v + K2 * v_next + math.sqrt(K3 * (v + v_next)) * random.gauss(0.0, 1.0)
    return log_s, v_next


def qe_step(log_s, v):
    mean = V_BAR + (v - V_BAR) * DECAY
    psi = (QE_SLOPE * v + QE_CONST) / (mean * mean)
    k0 = -(K1 + 0.5 * K3) * v
    if psi <= QE_THRESHOLD:
        b2 = 2.0 / psi - 1.0 + math.sqrt(2.0 / psi * (2.0 / psi - 1.0))
        a = mean / (1.0 + b2)
        v_next = a * (math.sqrt(b2) + random.gauss(0.0, 1.0)) ** 2
        denominator = 1.0 - 2.0 * A * a
        k0 += 0.5 * math.log(denominator) - A * b2 * a / denominator
    else:
        p = (psi - 1.0) / (psi + 1.0)
        beta = (1.0 - p) / mean
        u = random.random()
        v_next = 0.0 if u <= p else math.log((1.0 - p) / (1.0 - u)) / beta
        k0 -= math.log(p + beta * (1.0 - p) / (beta - A))
    log_s += k0 + K1 * v + K2 * v_next + math.sqrt(K3 * (v + v_next)) * random.gauss(0.0, 1.0)
    return log_s, v_next


# Te same kroki, ale log_s i v są tablicami z wartościami dla wielu ścieżek naraz

def euler_step_numpy(log_s, v):
    z_v = RNG.standard_normal(v.size)
    z_s = RHO * z_v + RHO_PERP * RNG.standard_normal(v.size)
    v_plus = np.maximum(v, 0.0)
    diffusion = np.sqrt(v_plus * DT)
    log_s += diffusion * z_s - 0.5 * v_plus * DT
    v += KAPPA * DT * (V_BAR - v_plus) + GAMMA * diffusion * z_v
    return log_s, v


def milstein_step_numpy(log_s, v):
    z_v = RNG.standard_normal(v.size)
    z_s = RHO * z_v + RHO_PERP * RNG.standard_normal(v.size)
    v_plus = np.maximum(v, 0.0)
    diffusion = np.sqrt(v_plus * DT)
    correction = 0.25 * GAMMA**2 * DT * (z_v * z_v - 1.0) * (v > 0.0)
    log_s += diffusion * z_s - 0.5 * v_plus * DT
    v += KAPPA * DT * (V_BAR - v_plus) + GAMMA * diffusion * z_v + correction
    return log_s, v


def aes_step_numpy(log_s, v):
    v_next = AES_SCALE * RNG.noncentral_chisquare(AES_DOF, DECAY / AES_SCALE * v)
    log_s += AES_K0 + AES_K1 * v + K2 * v_next + np.sqrt(K3 * (v + v_next)) * RNG.standard_normal(v.size)
    return log_s, v_next


def qe_step_numpy(log_s, v):
    mean = V_BAR + (v - V_BAR) * DECAY
    psi = (QE_SLOPE * v + QE_CONST) / (mean * mean)
    k0 = -(K1 + 0.5 * K3) * v

    # Pierwszą gałąź liczę dla wszystkich ścieżek, a potem poprawiam te, które należą do drugiej. Minimum chroni przed pierwiastkiem z liczby ujemnej

    two_over_psi = 2.0 / np.minimum(psi, QE_THRESHOLD)
    b2 = two_over_psi - 1.0 + np.sqrt(two_over_psi * (two_over_psi - 1.0))
    a = mean / (1.0 + b2)
    v_next = a * (np.sqrt(b2) + RNG.standard_normal(v.size)) ** 2
    denominator = 1.0 - 2.0 * A * a
    correction = 0.5 * np.log(denominator) - A * b2 * a / denominator

    second = np.flatnonzero(psi > QE_THRESHOLD)
    p = (psi[second] - 1.0) / (psi[second] + 1.0)
    beta = (1.0 - p) / mean[second]
    u = RNG.random(second.size)
    v_next[second] = np.maximum(np.log((1.0 - p) / (1.0 - u)), 0.0) / beta
    correction[second] = -np.log(p + beta * (1.0 - p) / (beta - A))

    log_s += k0 + correction + K1 * v + K2 * v_next + np.sqrt(K3 * (v + v_next)) * RNG.standard_normal(v.size)
    return log_s, v_next


def loop_price(step):
    total = 0.0
    for _ in range(NUM_PATHS):
        log_s = math.log(S0)
        v = V0
        price_sum = 0.0
        for _ in range(NUM_DATES):
            for _ in range(STEPS_PER_DATE):
                log_s, v = step(log_s, v)
            price_sum += math.exp(log_s)
        total += max(price_sum / NUM_DATES - STRIKE, 0.0)
    return total / NUM_PATHS


def numpy_price(step):
    total = 0.0
    for _ in range(NUM_PATHS // CHUNK_PATHS):
        log_s = np.full(CHUNK_PATHS, math.log(S0))
        v = np.full(CHUNK_PATHS, V0)
        price_sum = np.zeros(CHUNK_PATHS)
        for _ in range(NUM_DATES):
            for _ in range(STEPS_PER_DATE):
                log_s, v = step(log_s, v)
            price_sum += np.exp(log_s)
        total += np.maximum(price_sum / NUM_DATES - STRIKE, 0.0).sum()
    return total / NUM_PATHS


# Tak samo jak w C++ biorę najszybszy z kilku pomiarów, a zwykłą pętlę mierzę raz, bo trwa kilka sekund

def print_rows(version, price_function, steps, repeats):
    times = []
    prices = []
    for step in steps:
        best = math.inf
        for _ in range(repeats):
            begin = time.perf_counter()
            price = price_function(step)
            best = min(best, time.perf_counter() - begin)
        times.append(f"{best:.4f}")
        prices.append(f"{price:.4f}")
    print(f"| {version}, time [s] | {' | '.join(times)} |")
    print(f"| {version}, price | {' | '.join(prices)} |")


if __name__ == "__main__":
    random.seed(2026)
    print("| Version | Euler | Milstein | AES | QE-M |\n|---|---|---|---|---|")
    print_rows("Python loop", loop_price, [euler_step, milstein_step, aes_step, qe_step], 1)
    print_rows("NumPy", numpy_price, [euler_step_numpy, milstein_step_numpy, aes_step_numpy, qe_step_numpy], 10)