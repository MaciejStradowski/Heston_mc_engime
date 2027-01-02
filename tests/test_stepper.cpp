#include <catch2/catch_template_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <tuple>

#include "heston/analytic/heston_cos_pricer.hpp"
#include "heston/simulation/aes_stepper.hpp"
#include "heston/simulation/euler_stepper.hpp"
#include "heston/simulation/heston_mc_pricer.hpp"
#include "heston/simulation/milstein_stepper.hpp"
#include "heston/simulation/qe_stepper.hpp"
#include "test_helpers.hpp"

using Catch::Matchers::WithinAbs;

//Tutaj jest wszystko, co musi spełniać każdy schemat. Nowy schemat wystarczy dopisać do listy, a numer na końcu nazwy testu to miejsce schematu na niej, licząc od zera

using AllSteppers = std::tuple<heston::EulerStepper, heston::MilsteinStepper, heston::AesStepper, heston::QeStepper>;

//Te schematy dzielą przez gamma i mają poprawkę martyngałową

using GammaSteppers = std::tuple<heston::AesStepper, heston::QeStepper>;

static_assert(!heston::HestonStepper<heston::RunningStats>);

TEMPLATE_LIST_TEST_CASE("Every stepper: matches COS", "[simulation]", AllSteppers) {
    const heston::HestonParams positive_rho({ .kappa = 2.0, .v_bar = 0.04, .gamma = 0.3, .rho = 0.6, .v0 = 0.09 });
    const heston::EuropeanOptionSpec itm_call({ .strike = 80.0, .maturity = 1.0 });
    const heston::EuropeanOptionSpec otm_call({ .strike = 130.0, .maturity = 1.0 });
    const heston::EuropeanOptionSpec put({ .strike = 100.0, .maturity = 1.0, .type = heston::OptionType::Put });

    struct Case {
        heston::HestonParams model;
        heston::MarketParams market;
        heston::EuropeanOptionSpec option;
    };

    //Skrajne ceny wykonania pokazują korelację ceny i wariancji, a rynek ze stopami sprawdza dryf i dyskontowanie

    const Case cases[] = {
        { test::kMild,  test::kNoRates,   itm_call },
        { test::kMild,  test::kNoRates,   otm_call },
        { test::kMild,  test::kWithRates, put },
        { positive_rho, test::kWithRates, otm_call }
    };

    for (const auto& c : cases) {
        const auto result = heston::heston_mc_price<TestType>(c.model, c.market, c.option, 32, 40'000, 7);
        CAPTURE(c.model.rho(), c.option.strike(), c.option.sign());
        test::require_price(result, heston::heston_cos_price(c.model, c.market, c.option));
    }
}

TEMPLATE_LIST_TEST_CASE("Every stepper: discounted price is a martingale", "[simulation]", AllSteppers) {

    //Każdy schemat ma tę własność dokładnie, nawet przy bardzo dużym kroku

    for (const auto& model : { test::kMild, test::kAndersen }) {
        constexpr double maturity = 2.0;
        constexpr int num_steps = 4;
        const TestType stepper(model, test::kWithRates, maturity / num_steps);
        heston::Xoshiro256pp rng(5);
        heston::RunningStats discounted_spot;

        for (int path = 0; path < 50'000; ++path) {
            heston::PathState state{ .log_s = std::log(100.0), .v = model.v0() };
            for (int i = 0; i < num_steps; ++i) {
                stepper.step(state, rng);
            }
            discounted_spot.add(std::exp(state.log_s - 0.03 * maturity));
        }

        CAPTURE(model.gamma());
        test::require_mean(discounted_spot, 100.0);
    }
}

TEMPLATE_LIST_TEST_CASE("Every stepper: zero variance stays at zero", "[simulation]", AllSteppers) {
    const heston::HestonParams absorbed({ .kappa = 0.0, .v_bar = 0.04, .gamma = 1.0, .rho = -0.9, .v0 = 0.0 });
    const TestType stepper(absorbed, test::kWithRates, 0.1);
    heston::Xoshiro256pp rng(3);
    heston::PathState state{ .log_s = 1.0, .v = 0.0 };
    stepper.step(state, rng);

    //Bez wariancji cena rośnie tylko o dryf

    REQUIRE(state.v == 0.0);
    REQUIRE_THAT(state.log_s, WithinAbs(1.0 + 0.03 * 0.1, 1e-15));
}

TEMPLATE_LIST_TEST_CASE("Every stepper: result is finite for extreme parameters", "[simulation]", AllSteppers) {
    const heston::HestonParams models[] = {
        heston::HestonParams({ .kappa = 4.0, .v_bar = 0.04, .gamma = 2.0, .rho = 0.9, .v0 = 0.04 }),
        heston::HestonParams({ .kappa = 0.5, .v_bar = 0.04, .gamma = 1.0, .rho = -1.0, .v0 = 0.0 }),
        heston::HestonParams({ .kappa = 0.5, .v_bar = 0.04, .gamma = 1.0, .rho = 1.0, .v0 = 2.0 }),
        heston::HestonParams({ .kappa = 2.0, .v_bar = 0.0, .gamma = 0.3, .rho = -0.7, .v0 = 1e-170 })
    };

    for (const auto& model : models) {
        for (const double dt : { 1e-6, 0.1, 5.0 }) {
            const TestType stepper(model, test::kWithRates, dt);
            heston::Xoshiro256pp rng(3);
            bool all_finite = true;
            for (int i = 0; i < 1'000; ++i) {
                heston::PathState state{ .log_s = 0.0, .v = model.v0() };
                stepper.step(state, rng);
                stepper.step(state, rng);
                all_finite = all_finite && std::isfinite(state.log_s) && std::isfinite(state.v);
            }
            CAPTURE(model.rho(), model.v0(), dt);
            REQUIRE(all_finite);
        }
    }
}

TEMPLATE_LIST_TEST_CASE("Every stepper: rejects invalid input", "[simulation]", AllSteppers) {
    for (const double bad : { 0.0, -0.1, test::kNaN, test::kInf }) {
        CAPTURE(bad);
        REQUIRE_THROWS_AS(TestType(test::kMild, test::kNoRates, bad), std::invalid_argument);
    }
}

TEMPLATE_LIST_TEST_CASE("AES and QE-M: small gamma", "[simulation]", GammaSteppers) {
    const heston::EuropeanOptionSpec option({ .strike = 100.0, .maturity = 1.0 });
    auto input = test::kMild.to_input();
    input.v0 = 0.09;

    //Dzielenie przez małą gammę powiększa każdy błąd w przybliżeniu całki z wariancji

    for (const double gamma : { 0.1, 0.001, 1e-6 }) {
        input.gamma = gamma;
        const heston::HestonParams model(input);
        const auto result = heston::heston_mc_price<TestType>(model, test::kNoRates, option, 16, 40'000, 7);
        CAPTURE(gamma);
        test::require_price(result, heston::heston_cos_price(model, test::kNoRates, option));
    }

    input.gamma = 0.0;
    REQUIRE_THROWS_AS(TestType(heston::HestonParams(input), test::kNoRates, 0.1), std::invalid_argument);
}

TEMPLATE_LIST_TEST_CASE("AES and QE-M: no martingale correction when it is infinite", "[simulation]", GammaSteppers) {
    constexpr double dt = 5.0;

    //Dla rho > 0 i ogromnego kroku poprawka nie istnieje, wtedy średnia logarytmu ceny ma wynikać z samego modelu. W QE-M pierwszy zestaw trafia do gałęzi wykładniczej, a drugi do kwadratowej

    const heston::HestonParams models[] = {
        heston::HestonParams({ .kappa = 4.0, .v_bar = 0.04, .gamma = 2.0, .rho = 0.9, .v0 = 0.09 }),
        heston::HestonParams({ .kappa = 8.0, .v_bar = 0.3, .gamma = 2.0, .rho = 0.9, .v0 = 0.2 })
    };

    for (const auto& model : models) {
        const TestType stepper(model, test::kWithRates, dt);
        heston::Xoshiro256pp rng(11);
        heston::RunningStats log_s;
        for (int i = 0; i < 50'000; ++i) {
            heston::PathState state{ .log_s = 0.0, .v = model.v0() };
            stepper.step(state, rng);
            log_s.add(state.log_s);
        }

        const double mean_v = test::cir_step_moments(model, dt).mean_v;
        const double integrated_v = 0.5 * dt * (model.v0() + mean_v);
        const double noise = (mean_v - model.v0() - model.kappa() * (model.v_bar() * dt - integrated_v)) / model.gamma();
        CAPTURE(model.kappa());
        test::require_mean(log_s, 0.03 * dt - 0.5 * integrated_v + model.rho() * noise);
    }
}