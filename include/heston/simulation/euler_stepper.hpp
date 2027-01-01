#pragma once

#include <algorithm>
#include <cmath>

#include "heston/core/distributions.hpp"
#include "heston/core/types.hpp"
#include "heston/simulation/stepper.hpp"

namespace heston {

    //Schemat Eulera w wersji Full Truncation, we wzorach używam max(v, 0), ale samo v może chwilowo zejść poniżej zera, bo ucinanie go do zera zawyżałoby średnią wariancję

    class EulerStepper {

    private:
        double dt_;
        double sqrt_dt_;
        double drift_;
        double kappa_dt_;
        double v_bar_;
        double gamma_;
        double rho_;
        double rho_perp_;

    public:
        EulerStepper(const HestonParams& model, const MarketParams& market, double dt) {
            detail::validate_dt(dt);

            dt_ = dt;
            sqrt_dt_ = std::sqrt(dt);
            drift_ = (market.r() - market.q()) * dt;
            kappa_dt_ = model.kappa() * dt;
            v_bar_ = model.v_bar();
            gamma_ = model.gamma();
            rho_ = model.rho();
            rho_perp_ = std::sqrt(1.0 - rho_ * rho_);
        }

        void step(PathState& state, Xoshiro256pp& rng) const noexcept {

            //Cena i wariancja są skorelowane, więc z dwóch niezależnych losowań buduję parę o korelacji rho

            const double z_v = sample_normal(rng);
            const double z_perp = sample_normal(rng);
            const double z_s = rho_ * z_v + rho_perp_ * z_perp;

            const double v_plus = std::max(state.v, 0.0);
            const double diffusion = std::sqrt(v_plus) * sqrt_dt_;

            //Składnik -v / 2 to poprawka Ito, bez niej średnia cena byłaby zawyżona

            state.log_s += drift_ - 0.5 * v_plus * dt_ + diffusion * z_s;
            state.v += kappa_dt_ * (v_bar_ - v_plus) + gamma_ * diffusion * z_v;
        }
    };

}