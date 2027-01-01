#pragma once

#include <cmath>
#include <stdexcept>

#include "heston/core/distributions.hpp"
#include "heston/core/types.hpp"

namespace heston {

    //Schemat QE-M Andersena, żeby było szybciej to wariancję losuję z prostszego rozkładu, który ma tę samą średnią i wariancję co dokładny, a całkę z wariancji po kroku przybliżam średnią z obu jego końców

    class QeStepper {

    private:

        //Obie gałęzie działają dla psi między 1 a 2, próg 1.5 proponuje Andersen

        static constexpr double kPsiThreshold = 1.5;

        double v_bar_;
        double decay_;
        double variance_slope_;
        double variance_const_;
        double drift_;
        double k0_;
        double k1_;
        double k2_;
        double k3_;
        double a_coeff_;

    public:
        QeStepper(const HestonParams& model, const MarketParams& market, double dt) {
            if (!std::isfinite(dt) || dt <= 0.0) {
                throw std::invalid_argument("QeStepper: dt must be finite and > 0");
            }

            //Tak samo jak w AES dzielę przez gamma, więc nie może ona być zerem

            if (!model.cir_dof()) {
                throw std::invalid_argument("QeStepper: gamma is too close to 0");
            }

            const double kappa = model.kappa();
            const double gamma = model.gamma();
            const double rho = model.rho();

            //Wariancja v po kroku jest liniowa względem obecnego v, czyli s^2 = variance_slope * v + variance_const

            const double integrated_decay = (kappa > 0.0) ? -std::expm1(-kappa * dt) / kappa : dt;
            v_bar_ = model.v_bar();
            decay_ = std::exp(-kappa * dt);
            variance_slope_ = gamma * gamma * decay_ * integrated_decay;
            variance_const_ = 0.5 * v_bar_ * gamma * gamma * kappa * integrated_decay * integrated_decay;

            drift_ = (market.r() - market.q()) * dt;
            k0_ = -rho * kappa * v_bar_ * dt / gamma;
            k1_ = 0.5 * dt * (kappa * rho / gamma - 0.5) - rho / gamma;
            k2_ = 0.5 * dt * (kappa * rho / gamma - 0.5) + rho / gamma;
            k3_ = 0.5 * dt * (1.0 - rho * rho);
            a_coeff_ = k2_ + 0.5 * k3_;
        }

        void step(PathState& state, Xoshiro256pp& rng) const noexcept {
            const double v = state.v;
            const double mean = v_bar_ + (v - v_bar_) * decay_;

            double v_next = 0.0;
            double k0 = -(k1_ + 0.5 * k3_) * v;

            //Średnia równa zero, lub kwadrat zaokrąglający się do zera oznacza, że wariancja już na zawsze zostaje w zerze

            if (mean * mean > 0.0) {
                const double psi = (variance_slope_ * v + variance_const_) / (mean * mean);

                //Poprawka martyngałowa bierze się z E[exp(A * v_next)]. Dla rho > 0 i bardzo dużego kroku ta wartość może być nieskończona, wtedy zostaje zwykłe k0 bez poprawki

                if (psi <= kPsiThreshold) {
                    const double two_over_psi = 2.0 / psi;
                    const double b2 = two_over_psi - 1.0 + std::sqrt(two_over_psi * (two_over_psi - 1.0));
                    const double a = mean / (1.0 + b2);
                    const double root = std::sqrt(b2) + sample_normal(rng);
                    v_next = a * root * root;

                    const double denominator = 1.0 - 2.0 * a_coeff_ * a;
                    k0 = (denominator > 0.0)
                        ? k0 - a_coeff_ * b2 * a / denominator + 0.5 * std::log(denominator)
                        : k0_;
                }
                else {
                    const double p = (psi - 1.0) / (psi + 1.0);
                    const double beta = (1.0 - p) / mean;
                    const double u = sample_uniform_01(rng);
                    v_next = (u <= p) ? 0.0 : std::log((1.0 - p) / (1.0 - u)) / beta;

                    k0 = (a_coeff_ < beta)
                        ? k0 - std::log(p + beta * (1.0 - p) / (beta - a_coeff_))
                        : k0_;
                }
            }

            const double z_perp = sample_normal(rng);
            state.log_s += drift_ + k0 + k1_ * v + k2_ * v_next + std::sqrt(k3_ * (v + v_next)) * z_perp;
            state.v = v_next;
        }
    };

}