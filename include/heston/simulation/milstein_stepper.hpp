#pragma once

#include <algorithm>
#include <cmath>

#include "heston/core/distributions.hpp"
#include "heston/core/types.hpp"
#include "heston/simulation/stepper.hpp"

namespace heston {

    //Schemat Milsteina dla wariancji, od Eulera różni się jednym składnikiem gamma^2 * dt * (Z^2 - 1) / 4

    class MilsteinStepper {

    private:
        double dt_;
        double sqrt_dt_;
        double drift_;
        double kappa_dt_;
        double v_bar_;
        double gamma_;
        double rho_;
        double rho_perp_;
        double correction_scale_;

    public:
        MilsteinStepper(const HestonParams& model, const MarketParams& market, double dt) {
            detail::validate_dt(dt);

            dt_ = dt;
            sqrt_dt_ = std::sqrt(dt);
            drift_ = (market.r() - market.q()) * dt;
            kappa_dt_ = model.kappa() * dt;
            v_bar_ = model.v_bar();
            gamma_ = model.gamma();
            rho_ = model.rho();
            rho_perp_ = std::sqrt(1.0 - rho_ * rho_);
            correction_scale_ = 0.25 * gamma_ * gamma_ * dt;
        }

        void step(PathState& state, Xoshiro256pp& rng) const noexcept {
            const double z_v = sample_normal(rng);
            const double z_perp = sample_normal(rng);
            const double z_s = rho_ * z_v + rho_perp_ * z_perp;

            const double v_plus = std::max(state.v, 0.0);
            const double diffusion = std::sqrt(v_plus) * sqrt_dt_;

            state.log_s += drift_ - 0.5 * v_plus * dt_ + diffusion * z_s;

            //Poprawka używa tego samego z_v co składnik losowy, bo oba pochodzą z tego samego przyrostu ruchu Browna. Dla v <= 0 współczynnik gamma * sqrt(max(v, 0)) jest stale zerem, więc jego pochodna też jest zerem i poprawka znika, bez tego błąd byłby większy niż w Eulerze

            const double correction = (state.v > 0.0) ? correction_scale_ * (z_v * z_v - 1.0) : 0.0;
            state.v += kappa_dt_ * (v_bar_ - v_plus) + gamma_ * diffusion * z_v + correction;
        }
    };

}