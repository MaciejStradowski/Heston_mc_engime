#pragma once

#include <cmath>
#include <concepts>
#include <stdexcept>

#include "heston/core/rng.hpp"
#include "heston/core/types.hpp"

namespace heston {

    //Stan pojedynczej ścieżki w Monte Carlo, cenę przechowuję w logarytmie

    struct PathState {
        double log_s{};
        double v{};
    };

    //Warunki, które musi spełniać schemat, żeby działał w pętli Monte Carlo, czyli funkcja step zmieniająca stan ścieżki i konstruktor (model, rynek, krok)

    template <typename T>
    concept HestonStepper = requires(const T & stepper, PathState & state, Xoshiro256pp & rng) {
        requires std::constructible_from<T, const HestonParams&, const MarketParams&, double>;
    { stepper.step(state, rng) } -> std::same_as<void>;
    };

    namespace detail {

        //Każdy schemat ma te same wymagania co do kroku, więc sprawdzam je w jednym miejscu

        inline void validate_dt(double dt) {
            if (!std::isfinite(dt) || dt <= 0.0) {
                throw std::invalid_argument("HestonStepper: dt must be finite and > 0");
            }
        }

    }

}