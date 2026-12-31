#pragma once

#include <cmath>
#include <stdexcept>

#include "heston/core/distributions.hpp"
#include "heston/core/types.hpp"

namespace heston {

    //Schemat AES losuję wariancję z jej dokładnego rozkładu, a przybliża tylko całkę z wariancji po kroku, biorąc v * dt

    class AesStepper {

    private:
        double dof_;
        double scale_;
        double noncentrality_factor_;
        double k0_;
        double k1_;
        double k2_;
        double k3_;

    public:
        AesStepper(const HestonParams& model, const MarketParams& market, double dt) {
            if (!std::isfinite(dt) || dt <= 0.0) {
                throw std::invalid_argument("AesStepper: dt must be finite and > 0");
            }

            //We wzorach dzielę przez gamma, więc gdy cir_dof nie istnieje (gamma równa lub bardzo bliska zera), tego schematu nie da się użyć

            const auto dof = model.cir_dof();
            if (!dof) {
                throw std::invalid_argument("AesStepper: gamma is too close to 0");
            }

            const double kappa = model.kappa();
            const double gamma = model.gamma();
            const double rho = model.rho();

            //Wariancja po kroku to scale * chi^2(dof, noncentrality_factor * v)

            const double integrated_decay = (kappa > 0.0) ? -std::expm1(-kappa * dt) / kappa : dt;
            dof_ = *dof;
            scale_ = 0.25 * gamma * gamma * integrated_decay;
            noncentrality_factor_ = std::exp(-kappa * dt) / scale_;

            k0_ = (market.r() - market.q() - rho * kappa * model.v_bar() / gamma) * dt;
            k1_ = (rho * kappa / gamma - 0.5) * dt - rho / gamma;
            k2_ = rho / gamma;
            k3_ = (1.0 - rho * rho) * dt;
        }

        void step(PathState& state, Xoshiro256pp& rng) const {
            const double v_next = scale_ * sample_noncentral_chi_squared(rng, dof_, noncentrality_factor_ * state.v);
            const double z_perp = sample_normal(rng);

            //Korelacja z wariancją siedzi w składniku k2 * v_next, dlatego tutaj wystarczy niezależne z_perp

            state.log_s += k0_ + k1_ * state.v + k2_ * v_next + std::sqrt(k3_ * state.v) * z_perp;
            state.v = v_next;
        }
    };

}