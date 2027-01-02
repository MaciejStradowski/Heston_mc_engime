#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <optional>

namespace heston {

    enum class OptionType {
        Call,
        Put
    };

    //Definiowanie parametrów do modelu notacja z Oosterlee str.231
    struct HestonParamsInput {
        double kappa{};  //szybkość powrotu wariancji do średniej >= 0
        double v_bar{};  //długoterminowa średnia wariancji >= 0
        double gamma{};  //zmienność wariancji >= 0
        double rho{};    //korelacja ruchów Browna ceny i wariancji, w [-1, 1]
        double v0{};     //wariancja początkowa >= 0
    };

    //Struktura modelu

    class HestonParams {

        //Sprawdzenie poprawności danych parametrów, implementuje w ten sposób by nigdzie na pewno nie dało się działać z niepoprawnymi danymi

    private:

        HestonParamsInput data_;

        void validate() const {
            if (!std::isfinite(data_.kappa) || data_.kappa < 0.0) {
                throw std::invalid_argument("HestonParams: kappa must be finite and >= 0");
            }
            if (!std::isfinite(data_.v_bar) || data_.v_bar < 0.0) {
                throw std::invalid_argument("HestonParams: v_bar must be finite and >= 0");
            }
            if (!std::isfinite(data_.gamma) || data_.gamma < 0.0) {
                throw std::invalid_argument("HestonParams: gamma must be finite and >= 0");
            }
            if (!std::isfinite(data_.v0) || data_.v0 < 0.0) {
                throw std::invalid_argument("HestonParams: v0 must be finite and >= 0");
            }
            if (!std::isfinite(data_.rho) || data_.rho < -1.0 || data_.rho > 1.0) {
                throw std::invalid_argument("HestonParams: rho must be finite and in [-1, 1]");
            }
        }

    public:

        //Poziom tolerancji dla gammy na tyle bliskiej zera, że wariancja będzie traktowana jak deterministyczna

        static constexpr double kMinGamma = 1e-6;

        explicit HestonParams(HestonParamsInput in) : data_(in) {
            validate();
        }

        //Dane przeszły kontrole to dajemy dostęp do odczytu

        [[nodiscard]] double kappa() const noexcept { return data_.kappa; }
        [[nodiscard]] double v_bar() const noexcept { return data_.v_bar; }
        [[nodiscard]] double gamma() const noexcept { return data_.gamma; }
        [[nodiscard]] double rho() const noexcept { return data_.rho; }
        [[nodiscard]] double v0() const noexcept { return data_.v0; }

        [[nodiscard]] HestonParamsInput to_input() const noexcept { return data_; }

        //Mimo, że przy deklaracji zmiennych zakomentowałem gamme większą od 0 to prawda jest taka, że dla gammy równej zero, lub w praktyce odpowiednio bliskiej 0 na ustalonym progu, o ile nie jest to model Hestona to bez większych kosztów możemy to obliczyć, ponieważ jest to wtedy proste równanie zwyczajne. Dlatego nie odrzucam takiej gammy przy weryfikacji poprawności zmiennych

        [[nodiscard]] bool is_deterministic_variance() const noexcept {
            return data_.gamma < kMinGamma;
        }

        //Do zagwarantowania ścisłej dodatniości procesu CIR, który jest składową modelu Hestona potrzebne jest spełnienie warunku Fellera: 2 * kappa * v_bar >= gamma^2, warto zaznaczyć, że wynik jest diagnostyczny, ponieważ dokładnie na granicy może zależeć od przybliżeń,

        [[nodiscard]] bool feller_condition() const noexcept {
            return 2.0 * data_.kappa * data_.v_bar >= data_.gamma * data_.gamma;
        }

        //Proces CIR można związać dystrybuantą z niecentralnym rozkładem chi-kwadratu a ilość stopni swobody jest wyrażana wzorem 4 * kappa * v_bar / gamma^2, dla wariancji deterministycznej nie zachodzi

        [[nodiscard]] std::optional<double> cir_dof() const noexcept {
            if (is_deterministic_variance()) {
                return std::nullopt;
            }
            return (4.0 * data_.kappa * data_.v_bar) / (data_.gamma * data_.gamma);
        }

        //Wielokrotnie później używana całka z exp(-kappa * s) po s od 0 do t. Dla kappa = 0 dzieliłbym przez zero, a wynik to po prostu t. Dla bardzo małej kappy zaokrąglenia mogłyby dać wynik minimalnie większy od t, stąd min

        [[nodiscard]] double integrated_decay(double t) const noexcept {
            return (data_.kappa > 0.0) ? std::min(-std::expm1(-data_.kappa * t) / data_.kappa, t) : t;
        }

    };

    // Struktura początkowa rynku

    struct MarketParamsInput {
        double s0{};    // cena początkowa instrumentu > 0
        double r{};     // stopa wolna od ryzyka
        double q{};  // ciągła stopa dywidendy
    };

    class MarketParams {

        //Sprawdzenie poprawności danych parametrów, implementuje w ten sposób by nigdzie na pewno nie dało się działać z niepoprawnymi danymi

    private:
        MarketParamsInput data_;

        void validate() const {
            if (!std::isfinite(data_.s0) || data_.s0 <= 0.0) {
                throw std::invalid_argument("MarketParams: s0 must be finite and > 0");
            }
            if (!std::isfinite(data_.r)) {
                throw std::invalid_argument("MarketParams: r must be finite");
            }
            if (!std::isfinite(data_.q)) {
                throw std::invalid_argument("MarketParams: q must be finite");
            }
        }

    public:
        explicit MarketParams(MarketParamsInput in) : data_(in) {
            validate();
        }

        //Dane przeszły kontrole to dajemy dostęp do odczytu

        [[nodiscard]] double s0() const noexcept { return data_.s0; }
        [[nodiscard]] double r() const noexcept { return data_.r; }
        [[nodiscard]] double q() const noexcept { return data_.q; }

        [[nodiscard]] MarketParamsInput to_input() const noexcept { return data_; }
    };

    //Struktura opcji europejskiej, wypłata zależy tylko od ceny w chwili wygaśnięcia

    struct EuropeanEuropeanOptionSpecInput {
        double strike{};    //cena wykonania
        double maturity{};  //czas do wygaśnięcia opcji w latach
        OptionType type{ OptionType::Call };
    };

    class EuropeanOptionSpec {

        //Sprawdzenie poprawności danych parametrów, implementuje w ten sposób by nigdzie na pewno nie dało się działać z niepoprawnymi danymi

    private:
        EuropeanEuropeanOptionSpecInput data_;

        void validate() const {
            if (!std::isfinite(data_.strike) || data_.strike <= 0.0) {
                throw std::invalid_argument("EuropeanOptionSpec: strike must be finite and > 0");
            }
            if (!std::isfinite(data_.maturity) || data_.maturity <= 0.0) {
                throw std::invalid_argument("EuropeanOptionSpec: maturity must be finite and > 0");
            }
        }

    public:
        explicit EuropeanOptionSpec(EuropeanEuropeanOptionSpecInput in) : data_(in) {
            validate();
        }

        //Dane przeszły kontrole to dajemy dostęp do odczytu

        [[nodiscard]] double strike() const noexcept { return data_.strike; }
        [[nodiscard]] double maturity() const noexcept { return data_.maturity; }
        [[nodiscard]] OptionType type() const noexcept { return data_.type; }
        [[nodiscard]] EuropeanEuropeanOptionSpecInput to_input() const noexcept { return data_; }

        //Wzory dla call i put różnią się tylko znakiem

        [[nodiscard]] double sign() const noexcept { return (data_.type == OptionType::Call) ? 1.0 : -1.0; }

        //Wypłata opcji, gdy cena instrumentu w chwili T wynosi spot. Kolejność w max jest ważna, bo NaN na pierwszym miejscu przechodzi do wyniku, a na drugim zamieniłby się w zero

        [[nodiscard]] double payoff(double spot) const noexcept {
            return std::max(sign() * (spot - data_.strike), 0.0);
        }

    };

    //Struktura opcji azjatyckiej, zamiast ceny końcowej bierze średnią cen z num_dates równo odległych dat, ostatnia z nich to termin wygaśnięcia

    enum class AverageType {
        Arithmetic,
        Geometric
    };

    struct AsianOptionSpecInput {
        double strike{};    //cena wykonania
        double maturity{};  //czas do wygaśnięcia opcji w latach
        OptionType type{ OptionType::Call };
        std::size_t num_dates{};  //liczba dat, z których liczona jest średnia >= 1
        AverageType average{ AverageType::Arithmetic };
    };

    class AsianOptionSpec {

        //Sprawdzenie poprawności danych parametrów, implementuje w ten sposób by nigdzie na pewno nie dało się działać z niepoprawnymi danymi

    private:
        AsianOptionSpecInput data_;

        void validate() const {
            if (!std::isfinite(data_.strike) || data_.strike <= 0.0) {
                throw std::invalid_argument("AsianOptionSpec: strike must be finite and > 0");
            }
            if (!std::isfinite(data_.maturity) || data_.maturity <= 0.0) {
                throw std::invalid_argument("AsianOptionSpec: maturity must be finite and > 0");
            }
            if (data_.num_dates == 0) {
                throw std::invalid_argument("AsianOptionSpec: num_dates must be > 0");
            }
        }

    public:
        explicit AsianOptionSpec(AsianOptionSpecInput in) : data_(in) {
            validate();
        }

        //Dane przeszły kontrole to dajemy dostęp do odczytu

        [[nodiscard]] double strike() const noexcept { return data_.strike; }
        [[nodiscard]] double maturity() const noexcept { return data_.maturity; }
        [[nodiscard]] OptionType type() const noexcept { return data_.type; }
        [[nodiscard]] std::size_t num_dates() const noexcept { return data_.num_dates; }
        [[nodiscard]] AverageType average() const noexcept { return data_.average; }
        [[nodiscard]] AsianOptionSpecInput to_input() const noexcept { return data_; }

        //Wzory dla call i put różnią się tylko znakiem

        [[nodiscard]] double sign() const noexcept { return (data_.type == OptionType::Call) ? 1.0 : -1.0; }

        //Wypłata opcji, gdy średnia cen z ustalonych dat wynosi average_spot. Kolejność w max jest ważna z tego samego powodu co w opcji europejskiej

        [[nodiscard]] double payoff(double average_spot) const noexcept {
            return std::max(sign() * (average_spot - data_.strike), 0.0);
        }

    };

    //Struktura wyników Monte Carlo

    struct McResult {
        double price{};             //Wyliczona symulacjami cena opcji
        double std_error{};         //Bład standardowy estymacji Monte Carlo
        std::size_t num_paths{};

        //Chcemy, żeby poza wartością otrzymywać przedział ufności na poziomie 95%, stała to Phi^{-1}(0.975), gdzie Phi to dystrybuanta rozkładu normalnego

        [[nodiscard]] constexpr double ci95_half_width() const noexcept {
            return 1.959963984540054 * std_error;
        }
    };

}