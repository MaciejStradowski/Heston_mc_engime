#pragma once

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "heston/core/rng.hpp"
#include "heston/core/types.hpp"
#include "heston/simulation/heston_mc_pricer.hpp"
#include "heston/simulation/stepper.hpp"

namespace test {

    inline constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    inline constexpr double kInf = std::numeric_limits<double>::infinity();

    //Dwa zestawy parametrów, na których sprawdzam cały projekt. W łagodnym warunek Fellera jest spełniony, a w stress teście Andersena mocno naruszony

    inline const heston::HestonParams kMild({ .kappa = 2.0, .v_bar = 0.04, .gamma = 0.3, .rho = -0.5, .v0 = 0.04 });
    inline const heston::HestonParams kAndersen({ .kappa = 0.5, .v_bar = 0.04, .gamma = 1.0, .rho = -0.9, .v0 = 0.04 });

    //Rynek bez stóp procentowych i rynek, na którym stopa i dywidenda są różne od zera

    inline const heston::MarketParams kNoRates({ .s0 = 100.0 });
    inline const heston::MarketParams kWithRates({ .s0 = 100.0, .r = 0.05, .q = 0.02 });

    //Wynik losowy porównuję zawsze tak samo, może się różnić od dokładnego najwyżej o 4 błędy standardowe. Dla rozkładu normalnego zdarza się to raz na około 16 tysięcy prób, a ziarna są stałe, więc wynik testu zawsze jest taki sam

    inline void require_close(double estimate, double std_error, double expected) {
        CAPTURE(estimate, std_error, expected);
        REQUIRE_THAT(estimate, Catch::Matchers::WithinAbs(expected, 4.0 * std_error));
    }

    inline void require_mean(const heston::RunningStats& stats, double expected) {
        require_close(stats.mean(), stats.std_error(), expected);
    }

    inline void require_price(const heston::McResult& result, double expected) {
        require_close(result.price, result.std_error, expected);
    }

    //Teoretyczne momenty po jednym kroku schematu, startując z log_s = 0 i v = v0

    struct StepMoments {
        double mean_v;
        double var_v;
        double var_log_s;
        double covariance;
    };

    //Każdy schemat sprawdzam osobno na jednym kroku, bo w cenie opcji błędy z wielu kroków mogłyby się znosić

    template <heston::HestonStepper Stepper>
    void require_step_moments(const heston::HestonParams& model, double dt, const StepMoments& expected) {
        constexpr std::size_t num_samples = 50'000;
        const Stepper stepper(model, kWithRates, dt);
        heston::Xoshiro256pp rng(17);

        std::vector<heston::PathState> samples(num_samples);
        heston::RunningStats v;
        heston::RunningStats log_s;
        heston::RunningStats growth;
        for (auto& state : samples) {
            state = { .log_s = 0.0, .v = model.v0() };
            stepper.step(state, rng);
            v.add(state.v);
            log_s.add(state.log_s);
            growth.add(std::exp(state.log_s));
        }

        heston::RunningStats var_v;
        heston::RunningStats var_log_s;
        heston::RunningStats covariance;
        for (const auto& state : samples) {
            const double dv = state.v - v.mean();
            const double dx = state.log_s - log_s.mean();
            var_v.add(dv * dv);
            var_log_s.add(dx * dx);
            covariance.add(dv * dx);
        }

        CAPTURE(model.kappa(), model.v_bar(), model.gamma(), model.rho(), model.v0(), dt);
        require_mean(v, expected.mean_v);
        require_mean(var_v, expected.var_v);
        require_mean(var_log_s, expected.var_log_s);
        require_mean(covariance, expected.covariance);

        //Własność martyngałowa, czyli E[S(dt)] = S(0) * exp((r - q) * dt)

        require_mean(growth, std::exp((kWithRates.r() - kWithRates.q()) * dt));
    }

    //AES i QE-M mają zachować dokładną średnią i wariancję procesu CIR, a całkę z wariancji po kroku przybliżają średnią z obu jego końców. Stąd biorą się momenty logarytmu ceny

    inline StepMoments cir_step_moments(const heston::HestonParams& model, double dt) {
        const double gamma = model.gamma();
        const double rho = model.rho();
        const double decay = std::exp(-model.kappa() * dt);
        const double integrated_decay = model.integrated_decay(dt);

        const double mean_v = model.v_bar() + (model.v0() - model.v_bar()) * decay;
        const double var_v = gamma * gamma * integrated_decay * (model.v0() * decay + 0.5 * model.v_bar() * (1.0 - decay));
        const double slope = rho / gamma + 0.5 * dt * (rho * model.kappa() / gamma - 0.5);
        const double mean_integrated_v = 0.5 * dt * (model.v0() + mean_v);

        return {
            .mean_v = mean_v,
            .var_v = var_v,
            .var_log_s = slope * slope * var_v + (1.0 - rho * rho) * mean_integrated_v,
            .covariance = slope * var_v
        };
    }

}