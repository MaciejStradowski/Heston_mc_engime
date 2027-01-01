#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <limits>
#include <stdexcept>
#include <cmath>

#include "heston/core/types.hpp"

using Catch::Matchers::WithinAbs;

TEST_CASE("HestonParams: getters, Feller condition and CIR degrees of freedom", "[types]") {

    //zachowany warunek Fellera: 2 * 2.0 * 0.04 = 0.16 >= 0.09 (delta = 32/9)

    const heston::HestonParams mild({
        .kappa = 2.0,
        .v_bar = 0.04,
        .gamma = 0.3,
        .rho = -0.7,
        .v0 = 0.04
        });

    REQUIRE_THAT(mild.kappa(), WithinAbs(2.0, 1e-12));
    REQUIRE_THAT(mild.v_bar(), WithinAbs(0.04, 1e-12));
    REQUIRE_THAT(mild.gamma(), WithinAbs(0.3, 1e-12));
    REQUIRE_THAT(mild.rho(), WithinAbs(-0.7, 1e-12));
    REQUIRE_THAT(mild.v0(), WithinAbs(0.04, 1e-12));

    REQUIRE_FALSE(mild.is_deterministic_variance());
    REQUIRE(mild.feller_condition());
    REQUIRE(mild.cir_dof().has_value());
    REQUIRE_THAT(mild.cir_dof().value(), WithinAbs(32.0 / 9.0, 1e-12));

    //dokładna granica Fellera: 2 * kappa * v_bar == gamma^2 (delta == 2)

    const heston::HestonParams feller_boundary({
        .kappa = 0.5,
        .v_bar = 0.25,
        .gamma = 0.5,
        .rho = -0.5,
        .v0 = 0.25
        });

    REQUIRE(feller_boundary.feller_condition());
    REQUIRE(feller_boundary.cir_dof().has_value());
    REQUIRE_THAT(feller_boundary.cir_dof().value(), WithinAbs(2.0, 1e-12));

    //silne naruszenie warunku Fellera (delta = 0.08)

    const heston::HestonParams andersen_stress({
        .kappa = 0.5,
        .v_bar = 0.04,
        .gamma = 1.0,
        .rho = -0.9,
        .v0 = 0.04
        });

    REQUIRE_FALSE(andersen_stress.feller_condition());
    REQUIRE(andersen_stress.cir_dof().has_value());
    REQUIRE_THAT(andersen_stress.cir_dof().value(), WithinAbs(0.08, 1e-12));
}

TEST_CASE("HestonParams: degenerate boundary regimes and immutability", "[types]") {

    // gamma = 0 (brak stopni swobody CIR)

    const heston::HestonParams bs_limit({
        .kappa = 0.0,
        .v_bar = 0.04,
        .gamma = 0.0,
        .rho = 0.0,
        .v0 = 0.04
        });

    REQUIRE(bs_limit.is_deterministic_variance());
    REQUIRE_FALSE(bs_limit.cir_dof().has_value());

    // gamma > 0, ale poniżej progu, więc traktuję ją jak zero

    for (const double tiny_gamma : { 1e-200, 1e-16, 9e-7 }) {
        const heston::HestonParams tiny({
            .kappa = 2.0, .v_bar = 0.04, .gamma = tiny_gamma, .rho = 0.0, .v0 = 0.04
            });
        REQUIRE(tiny.is_deterministic_variance());
        REQUIRE_FALSE(tiny.cir_dof().has_value());
    }

    // Brak powrotu do średniej (kappa = 0, gamma > 0 -> delta = 0)

    const heston::HestonParams zero_kappa({
        .kappa = 0.0,
        .v_bar = 0.04,
        .gamma = 0.5,
        .rho = -1.0,
        .v0 = 0.0
        });

    REQUIRE_FALSE(zero_kappa.is_deterministic_variance());
    REQUIRE_FALSE(zero_kappa.feller_condition());
    REQUIRE(zero_kappa.cir_dof().has_value());
    REQUIRE_THAT(zero_kappa.cir_dof().value(), WithinAbs(0.0, 1e-12));

    //Zerowa długoterminowa wariancja (v_bar = 0 -> delta = 0)

    const heston::HestonParams zero_vbar({
        .kappa = 1.5,
        .v_bar = 0.0,
        .gamma = 0.5,
        .rho = 1.0,
        .v0 = 0.04
        });

    REQUIRE_FALSE(zero_vbar.feller_condition());
    REQUIRE(zero_vbar.cir_dof().has_value());
    REQUIRE_THAT(zero_vbar.cir_dof().value(), WithinAbs(0.0, 1e-12));

    //Sprawdzenie, że to_input() zwraca kopię i nie zmienia oryginału

    auto copy = zero_vbar.to_input();
    copy.v_bar = 0.09;
    REQUIRE_THAT(zero_vbar.v_bar(), WithinAbs(0.0, 1e-15));
    const heston::HestonParams modified(copy);
    REQUIRE_THAT(modified.v_bar(), WithinAbs(0.09, 1e-15));
}

TEST_CASE("HestonParams: rejects invalid inputs on construction", "[types]") {
    const heston::HestonParams base({
        .kappa = 1.0, .v_bar = 0.04, .gamma = 0.5, .rho = -0.5, .v0 = 0.04
        });

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    auto bad = base.to_input();
    bad.kappa = -0.01;
    REQUIRE_THROWS_AS(heston::HestonParams(bad), std::invalid_argument);

    bad = base.to_input();
    bad.v_bar = -1e-6;
    REQUIRE_THROWS_AS(heston::HestonParams(bad), std::invalid_argument);

    bad = base.to_input();
    bad.gamma = -0.1;
    REQUIRE_THROWS_AS(heston::HestonParams(bad), std::invalid_argument);

    bad = base.to_input();
    bad.v0 = -0.01;
    REQUIRE_THROWS_AS(heston::HestonParams(bad), std::invalid_argument);

    bad = base.to_input();
    bad.rho = -1.01;
    REQUIRE_THROWS_AS(heston::HestonParams(bad), std::invalid_argument);

    bad = base.to_input();
    bad.rho = 1.01;
    REQUIRE_THROWS_AS(heston::HestonParams(bad), std::invalid_argument);

    bad = base.to_input();
    bad.kappa = nan;
    REQUIRE_THROWS_AS(heston::HestonParams(bad), std::invalid_argument);

    bad = base.to_input();
    bad.gamma = inf;
    REQUIRE_THROWS_AS(heston::HestonParams(bad), std::invalid_argument);

    bad = base.to_input();
    bad.v_bar = nan;
    REQUIRE_THROWS_AS(heston::HestonParams(bad), std::invalid_argument);

    bad = base.to_input();
    bad.v0 = nan;
    REQUIRE_THROWS_AS(heston::HestonParams(bad), std::invalid_argument);

    bad = base.to_input();
    bad.rho = nan;
    REQUIRE_THROWS_AS(heston::HestonParams(bad), std::invalid_argument);
}

TEST_CASE("MarketParams and OptionSpec: valid defaults and validation", "[types]") {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    //Domyślne q = 0.0 oraz ujemne stopy procentowe są poprawne

    const heston::MarketParams market_default({ .s0 = 100.0, .r = -0.01 });
    REQUIRE_THAT(market_default.s0(), WithinAbs(100.0, 1e-12));
    REQUIRE_THAT(market_default.r(), WithinAbs(-0.01, 1e-12));
    REQUIRE_THAT(market_default.q(), WithinAbs(0.0, 1e-12));

    REQUIRE_THROWS_AS(heston::MarketParams({ .s0 = 0.0, .r = 0.05 }), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::MarketParams({ .s0 = -10.0, .r = 0.05 }), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::MarketParams({ .s0 = 100.0, .r = nan }), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::MarketParams({ .s0 = 100.0, .r = 0.05, .q = inf }), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::MarketParams({ .s0 = nan, .r = 0.05 }), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::OptionSpec({ .strike = 100.0, .maturity = inf }), std::invalid_argument);

    //Domyślny typ opcji: Call

    const heston::OptionSpec call_default({ .strike = 100.0, .maturity = 1.5 });
    REQUIRE(call_default.type() == heston::OptionType::Call);
    REQUIRE_THAT(call_default.strike(), WithinAbs(100.0, 1e-12));
    REQUIRE_THAT(call_default.maturity(), WithinAbs(1.5, 1e-12));

    const heston::OptionSpec put_opt({
        .strike = 95.0, .maturity = 0.5, .type = heston::OptionType::Put
        });
    REQUIRE(put_opt.type() == heston::OptionType::Put);

    REQUIRE_THROWS_AS(heston::OptionSpec({ .strike = 0.0, .maturity = 1.0 }), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::OptionSpec({ .strike = 100.0, .maturity = 0.0 }), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::OptionSpec({ .strike = 100.0, .maturity = -0.5 }), std::invalid_argument);
    REQUIRE_THROWS_AS(heston::OptionSpec({ .strike = nan, .maturity = 1.0 }), std::invalid_argument);
}

TEST_CASE("McResult: 95% confidence interval half-width", "[types]") {
    const heston::McResult res{ .price = 10.5, .std_error = 0.02, .num_paths = 100'000 };
    REQUIRE_THAT(res.ci95_half_width(), WithinAbs(1.959963984540054 * 0.02, 1e-12));
}


TEST_CASE("OptionSpec: sign and payoff", "[types]") {
    const heston::OptionSpec call({ .strike = 100.0, .maturity = 1.0 });
    const heston::OptionSpec put({ .strike = 100.0, .maturity = 1.0, .type = heston::OptionType::Put });

    REQUIRE(call.sign() == 1.0);
    REQUIRE(put.sign() == -1.0);
    REQUIRE(call.payoff(120.0) == 20.0);
    REQUIRE(call.payoff(80.0) == 0.0);
    REQUIRE(put.payoff(120.0) == 0.0);
    REQUIRE(put.payoff(80.0) == 20.0);

    //Błędna cena ma być widoczna w wyniku, a nie zamienić się w zero

    const double nan = std::numeric_limits<double>::quiet_NaN();
    REQUIRE(std::isnan(call.payoff(nan)));
    REQUIRE(std::isnan(put.payoff(nan)));
}

TEST_CASE("HestonParams: integrated decay", "[types]") {
    auto input = heston::HestonParamsInput{ .kappa = 2.0, .v_bar = 0.04, .gamma = 0.3, .rho = -0.5, .v0 = 0.04 };
    REQUIRE_THAT(heston::HestonParams(input).integrated_decay(1.5), WithinAbs(0.5 * (1.0 - std::exp(-3.0)), 1e-15));

    //Dla kappa dążącej do zera wynik dąży do t i nigdy go nie przekracza

    for (const double kappa : { 0.0, 1e-300, 1e-20, 1e-9 }) {
        input.kappa = kappa;
        const heston::HestonParams model(input);
        for (const double t : { 1e-4, 0.3, 30.0 }) {
            CAPTURE(kappa, t);
            REQUIRE(model.integrated_decay(t) <= t);
            REQUIRE_THAT(model.integrated_decay(t), WithinAbs(t, 1e-6));
        }
    }
}