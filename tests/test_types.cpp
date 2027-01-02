#include <cmath>
#include <stdexcept>

#include "heston/core/distributions.hpp"
#include "heston/core/types.hpp"
#include "test_helpers.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using test::kInf;
using test::kNaN;

TEST_CASE("HestonParams: stores its parameters", "[types]") {

    //Każda wartość jest inna, dlatego test wykryje też zamianę dwóch pól miejscami

    const heston::HestonParams model({ .kappa = 2.0, .v_bar = 0.04, .gamma = 0.3, .rho = -0.7, .v0 = 0.09 });
    REQUIRE(model.kappa() == 2.0);
    REQUIRE(model.v_bar() == 0.04);
    REQUIRE(model.gamma() == 0.3);
    REQUIRE(model.rho() == -0.7);
    REQUIRE(model.v0() == 0.09);

    //to_input zwraca kopię, więc jej zmiana nie zmienia modelu

    auto input = model.to_input();
    input.v_bar = 0.05;
    REQUIRE(model.v_bar() == 0.04);
    REQUIRE(heston::HestonParams(input).v_bar() == 0.05);
}

TEST_CASE("HestonParams: Feller condition and CIR degrees of freedom", "[types]") {
    struct Case {
        double kappa;
        double v_bar;
        double gamma;
        bool feller;
        double dof;
    };

    const Case cases[] = {
        { 2.0, 0.04, 0.3, true,  32.0 / 9.0 }, //warunek spełniony
        { 0.5, 0.25, 0.5, true,  2.0 },        //dokładnie na granicy
        { 0.5, 0.04, 1.0, false, 0.08 },       //stress test Andersena
        { 0.0, 0.04, 0.5, false, 0.0 },        //brak powrotu do średniej
        { 1.5, 0.0,  0.5, false, 0.0 }         //zerowa średnia długoterminowa
    };

    for (const auto& c : cases) {
        const heston::HestonParams model({ .kappa = c.kappa, .v_bar = c.v_bar, .gamma = c.gamma, .rho = 0.0, .v0 = 0.04 });
        CAPTURE(c.kappa, c.v_bar, c.gamma);
        REQUIRE(model.feller_condition() == c.feller);
        REQUIRE(model.cir_dof().has_value());
        REQUIRE_THAT(model.cir_dof().value(), WithinAbs(c.dof, 1e-12));
    }
}

TEST_CASE("HestonParams: variance is deterministic below the gamma threshold", "[types]") {
    auto input = test::kMild.to_input();

    for (const double gamma : { 0.0, 1e-200, 9e-7 }) {
        input.gamma = gamma;
        const heston::HestonParams model(input);
        CAPTURE(gamma);
        REQUIRE(model.is_deterministic_variance());
        REQUIRE_FALSE(model.cir_dof().has_value());
    }

    input.gamma = heston::HestonParams::kMinGamma;
    REQUIRE_FALSE(heston::HestonParams(input).is_deterministic_variance());
}

TEST_CASE("HestonParams: integrated decay", "[types]") {
    REQUIRE_THAT(test::kMild.integrated_decay(1.5), WithinAbs(0.5 * (1.0 - std::exp(-3.0)), 1e-15));

    //Dla kappa dążącej do zera wynik dąży do t i nigdy go nie przekracza

    auto input = test::kMild.to_input();
    for (const double kappa : { 0.0, 1e-300, 1e-20, 1e-9 }) {
        input.kappa = kappa;
        const heston::HestonParams model(input);
        for (const double t : { 1e-4, 0.3, 30.0 }) {
            CAPTURE(kappa, t);
            REQUIRE(model.integrated_decay(t) <= t);
            REQUIRE_THAT(model.integrated_decay(t), WithinRel(t, 1e-7));
        }
    }
}

TEST_CASE("HestonParams: rejects invalid input", "[types]") {

    //Zmieniam po jednym polu w poprawnym zestawie, dzięki temu wiadomo, które z nich zostało odrzucone

    const auto rejects = [](auto change) {
        auto input = test::kMild.to_input();
        change(input);
        REQUIRE_THROWS_AS(heston::HestonParams(input), std::invalid_argument);
        };

    for (const double bad : { -1e-6, kNaN, kInf }) {
        CAPTURE(bad);
        rejects([bad](auto& input) { input.kappa = bad; });
        rejects([bad](auto& input) { input.v_bar = bad; });
        rejects([bad](auto& input) { input.gamma = bad; });
        rejects([bad](auto& input) { input.v0 = bad; });
    }
    for (const double bad : { -1.01, 1.01, kNaN }) {
        CAPTURE(bad);
        rejects([bad](auto& input) { input.rho = bad; });
    }

    //Wartości na samej granicy są poprawne

    REQUIRE_NOTHROW(heston::HestonParams({ .kappa = 0.0, .v_bar = 0.0, .gamma = 0.0, .rho = -1.0, .v0 = 0.0 }));
    REQUIRE_NOTHROW(heston::HestonParams({ .kappa = 0.0, .v_bar = 0.0, .gamma = 0.0, .rho = 1.0, .v0 = 0.0 }));
}

TEST_CASE("MarketParams: stores its parameters and rejects invalid input", "[types]") {
    const heston::MarketParams market({ .s0 = 100.0, .r = -0.01, .q = 0.02 });
    REQUIRE(market.s0() == 100.0);
    REQUIRE(market.r() == -0.01);
    REQUIRE(market.q() == 0.02);
    REQUIRE(market.to_input().q == 0.02);

    //Stopy, których nie podam, są równe zero

    REQUIRE(heston::MarketParams({ .s0 = 100.0 }).r() == 0.0);
    REQUIRE(heston::MarketParams({ .s0 = 100.0 }).q() == 0.0);

    for (const double bad : { 0.0, -10.0, kNaN, kInf }) {
        CAPTURE(bad);
        REQUIRE_THROWS_AS(heston::MarketParams({ .s0 = bad }), std::invalid_argument);
    }
    for (const double bad : { kNaN, kInf }) {
        CAPTURE(bad);
        REQUIRE_THROWS_AS(heston::MarketParams({ .s0 = 100.0, .r = bad }), std::invalid_argument);
        REQUIRE_THROWS_AS(heston::MarketParams({ .s0 = 100.0, .q = bad }), std::invalid_argument);
    }
}

TEST_CASE("EuropeanOptionSpec: stores its parameters and rejects invalid input", "[types]") {
    const heston::EuropeanOptionSpec put({ .strike = 95.0, .maturity = 0.5, .type = heston::OptionType::Put });
    REQUIRE(put.strike() == 95.0);
    REQUIRE(put.maturity() == 0.5);
    REQUIRE(put.type() == heston::OptionType::Put);
    REQUIRE(put.to_input().strike == 95.0);

    //Typ, którego nie podam, to call

    REQUIRE(heston::EuropeanOptionSpec({ .strike = 95.0, .maturity = 0.5 }).type() == heston::OptionType::Call);

    for (const double bad : { 0.0, -1.0, kNaN, kInf }) {
        CAPTURE(bad);
        REQUIRE_THROWS_AS(heston::EuropeanOptionSpec({ .strike = bad, .maturity = 1.0 }), std::invalid_argument);
        REQUIRE_THROWS_AS(heston::EuropeanOptionSpec({ .strike = 100.0, .maturity = bad }), std::invalid_argument);
    }
}

TEST_CASE("EuropeanOptionSpec: sign and payoff", "[types]") {
    const heston::EuropeanOptionSpec call({ .strike = 100.0, .maturity = 1.0 });
    const heston::EuropeanOptionSpec put({ .strike = 100.0, .maturity = 1.0, .type = heston::OptionType::Put });

    REQUIRE(call.sign() == 1.0);
    REQUIRE(call.payoff(120.0) == 20.0);
    REQUIRE(call.payoff(80.0) == 0.0);

    REQUIRE(put.sign() == -1.0);
    REQUIRE(put.payoff(120.0) == 0.0);
    REQUIRE(put.payoff(80.0) == 20.0);

    //Błędna cena ma być widoczna w wyniku, a nie zamienić się w zero

    REQUIRE(std::isnan(call.payoff(kNaN)));
    REQUIRE(std::isnan(put.payoff(kNaN)));
}

TEST_CASE("AsianOptionSpec: stores its parameters and rejects invalid input", "[types]") {
    const heston::AsianOptionSpec put({ .strike = 95.0, .maturity = 0.5, .type = heston::OptionType::Put, .num_dates = 6, .average = heston::AverageType::Geometric });
    REQUIRE(put.strike() == 95.0);
    REQUIRE(put.maturity() == 0.5);
    REQUIRE(put.type() == heston::OptionType::Put);
    REQUIRE(put.num_dates() == 6);
    REQUIRE(put.average() == heston::AverageType::Geometric);
    REQUIRE(put.to_input().num_dates == 6);

    //Typ i średnia, których nie podam, to call i średnia arytmetyczna

    const heston::AsianOptionSpec call({ .strike = 95.0, .maturity = 0.5, .num_dates = 6 });
    REQUIRE(call.type() == heston::OptionType::Call);
    REQUIRE(call.average() == heston::AverageType::Arithmetic);

    for (const double bad : { 0.0, -1.0, kNaN, kInf }) {
        CAPTURE(bad);
        REQUIRE_THROWS_AS(heston::AsianOptionSpec({ .strike = bad, .maturity = 1.0, .num_dates = 6 }), std::invalid_argument);
        REQUIRE_THROWS_AS(heston::AsianOptionSpec({ .strike = 100.0, .maturity = bad, .num_dates = 6 }), std::invalid_argument);
    }
    REQUIRE_THROWS_AS(heston::AsianOptionSpec({ .strike = 100.0, .maturity = 1.0, .num_dates = 0 }), std::invalid_argument);
}

TEST_CASE("AsianOptionSpec: sign and payoff", "[types]") {
    const heston::AsianOptionSpec call({ .strike = 100.0, .maturity = 1.0, .num_dates = 6 });
    const heston::AsianOptionSpec put({ .strike = 100.0, .maturity = 1.0, .type = heston::OptionType::Put, .num_dates = 6 });

    REQUIRE(call.sign() == 1.0);
    REQUIRE(call.payoff(120.0) == 20.0);
    REQUIRE(call.payoff(80.0) == 0.0);

    REQUIRE(put.sign() == -1.0);
    REQUIRE(put.payoff(120.0) == 0.0);
    REQUIRE(put.payoff(80.0) == 20.0);

    REQUIRE(std::isnan(call.payoff(kNaN)));
    REQUIRE(std::isnan(put.payoff(kNaN)));
}

TEST_CASE("McResult: 95% confidence interval", "[types]") {
    const heston::McResult result{ .price = 10.5, .std_error = 0.02, .num_paths = 100'000 };
    REQUIRE_THAT(result.ci95_half_width(), WithinRel(0.02 * heston::normal_inv_cdf(0.975), 1e-12));
}