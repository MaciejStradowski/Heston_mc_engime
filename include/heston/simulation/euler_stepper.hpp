#pragma once

#include <cmath>
#include <stdexcept>
#include <algorithm>

#include "heston/core/distributions.hpp"
#include "heston/core/types.hpp"

namespace heston {

    //Schemat Eulera w wersji Truncated, używam max(v, 0), ale samo v może chwilowo zejść poniżej zera, bo ucinanie go do zera zawyżałoby średnią wariancję

    class EulerStepper {

    private:
        HestonParams model_;
        double dt_;
        double sqrt_dt_;
        double drift_;
        double rho_perp_;

    public:
        EulerStepper(const HestonParams& model, const MarketParams& market, double dt)
            : model_(model),
            dt_(dt),
            sqrt_dt_(std::sqrt(dt)),
            drift_(market.r() - market.q()),
            rho_perp_(std::sqrt(1.0 - model.rho() * model.rho())) {
            if (!std::isfinite(dt) || dt <= 0.0) {
                throw std::invalid_argument("EulerStepper: dt must be finite and > 0");
            }
        }

        void step(PathState& state, Xoshiro256pp& rng) const noexcept {

            //Cena i wariancja są skorelowane, więc z dwóch niezależnych losowań buduję parę o korelacji rho

            const double z_v = sample_normal(rng);
            const double z_perp = sample_normal(rng);
            const double z_s = model_.rho() * z_v + rho_perp_ * z_perp;

            const double v_plus = std::max(state.v, 0.0);
            const double diffusion = std::sqrt(v_plus) * sqrt_dt_;

            //Składnik -v / 2 to poprawka Ito, bez niej średnia cena byłaby zawyżona

            state.log_s += (drift_ - 0.5 * v_plus) * dt_ + diffusion * z_s;
            state.v += model_.kappa() * (model_.v_bar() - v_plus) * dt_ + model_.gamma() * diffusion * z_v;
        }
    };

}