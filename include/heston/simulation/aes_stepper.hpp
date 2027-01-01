#pragma once

#include <cmath>
#include <stdexcept>

#include "heston/core/distributions.hpp"
#include "heston/core/types.hpp"
#include "heston/simulation/stepper.hpp"

namespace heston {

    //Schemat AES losuje wariancję z jej dokładnego rozkładu, a przybliża tylko całkę z wariancji po kroku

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
            detail::validate_dt(dt);

            //We wzorach dzielę przez gamma, więc gdy cir_dof nie istnieje (gamma równa lub bardzo bliska zera), tego schematu nie da się użyć

            const auto dof = model.cir_dof();
            if (!dof) {
                throw std::invalid_argument("AesStepper: gamma is too close to 0");
            }

            const double kappa = model.kappa();
            const double gamma = model.gamma();
            const double rho = model.rho();

            //Wariancja po kroku to scale * chi^2(dof, noncentrality_factor * v)

            const double decay = std::exp(-kappa * dt);
            const double integrated_decay = model.integrated_decay(dt);
            dof_ = *dof;
            scale_ = 0.25 * gamma * gamma * integrated_decay;
            noncentrality_factor_ = decay / scale_;

            const double drift = (market.r() - market.q()) * dt;
            k2_ = 0.5 * dt * (kappa * rho / gamma - 0.5) + rho / gamma;
            k3_ = 0.5 * dt * (1.0 - rho * rho);

            //Poprawka martyngałowa bierze się z E[exp(A * v_next)], dla tego rozkładu jest ona liniowa względem v, więc od razu wliczam ją w k0 i k1

            const double a_coeff = k2_ + 0.5 * k3_;
            const double denominator = 1.0 - 2.0 * a_coeff * scale_;
            if (denominator > 0.0) {
                k0_ = drift + 0.5 * dof_ * std::log1p(-2.0 * a_coeff * scale_);
                k1_ = -0.5 * k3_ - a_coeff * decay / denominator;
            }
            else {

                //Dla rho > 0 i bardzo dużego kroku ta wartość jest nieskończona, wtedy zostają współczynniki bez poprawki

                k0_ = drift - rho * kappa * model.v_bar() * dt / gamma;
                k1_ = 0.5 * dt * (kappa * rho / gamma - 0.5) - rho / gamma;
            }
        }

        void step(PathState& state, Xoshiro256pp& rng) const {
            const double v = state.v;
            const double v_next = scale_ * sample_noncentral_chi_squared(rng, dof_, noncentrality_factor_ * v);
            const double z_perp = sample_normal(rng);

            //Korelacja z wariancją siedzi w składniku k2 * v_next, dlatego tutaj wystarczy niezależne z_perp

            state.log_s += k0_ + k1_ * v + k2_ * v_next + std::sqrt(k3_ * (v + v_next)) * z_perp;
            state.v = v_next;
        }
    };

}