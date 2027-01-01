#pragma once

#include <cmath>
#include <stdexcept>
#include <algorithm>

#include "heston/core/distributions.hpp"
#include "heston/core/types.hpp"

namespace heston {

    //Schemat Milsteina dla wariancji, od Eulera różni się jednym składnikiem gamma^2 * dt * (Z^2 - 1) / 4

    class MilsteinStepper {

    private:
        HestonParams model_;
        double dt_;
        double sqrt_dt_;
        double drift_;
        double rho_perp_;
        double correction_;

    public:
        MilsteinStepper(const HestonParams& model, const MarketParams& market, double dt)
            : model_(model),
            dt_(dt),
            sqrt_dt_(std::sqrt(dt)),
            drift_(market.r() - market.q()),
            rho_perp_(std::sqrt(1.0 - model.rho() * model.rho())),
            correction_(0.25 * model.gamma() * model.gamma() * dt) {
            if (!std::isfinite(dt) || dt <= 0.0) {
                throw std::invalid_argument("MilsteinStepper: dt must be finite and > 0");
            }
        }

        void step(PathState& state, Xoshiro256pp& rng) const noexcept {
            const double z_v = sample_normal(rng);
            const double z_perp = sample_normal(rng);
            const double z_s = model_.rho() * z_v + rho_perp_ * z_perp;

            const double v_plus = std::max(state.v, 0.0);
            const double diffusion = std::sqrt(v_plus) * sqrt_dt_;

            state.log_s += (drift_ - 0.5 * v_plus) * dt_ + diffusion * z_s;

            //Poprawka używa tego samego z_v co składnik losowy, bo oba pochodzą z tego samego przyrostu ruchu Browna. Dla v <= 0 współczynnik gamma * sqrt(max(v, 0)) jest stale zerem, więc jego pochodna też jest zerem i poprawka znika, bez tego błąd byłby większy niż w Eulerze

            const double correction = (state.v > 0.0) ? correction_ * (z_v * z_v - 1.0) : 0.0;
            state.v += model_.kappa() * (model_.v_bar() - v_plus) * dt_ + model_.gamma() * diffusion * z_v + correction;
        }
    };

}