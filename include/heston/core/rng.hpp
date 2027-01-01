#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <limits>

namespace heston {

    //Wprowadzamy generator liczb losowych Xoshiro256++

    class Xoshiro256pp {
    public:
        using result_type = std::uint64_t;

        explicit Xoshiro256pp(std::uint64_t seed_value = 17) noexcept {
            seed(seed_value);
        }

        //Zakres losowanych liczb całkowitych od 0 do 2^64-1

        static constexpr result_type min() noexcept { return 0; }
        static constexpr result_type max() noexcept {
            return std::numeric_limits<result_type>::max();
        }

        //Inicjalizuje 256-bitowy stan w sposób gwarantujący niezerowy stan i dobrą losowość liczb

        void seed(std::uint64_t seed_value) noexcept {
            std::uint64_t sm = seed_value;
            s_[0] = splitmix64(sm);
            s_[1] = splitmix64(sm);
            s_[2] = splitmix64(sm);
            s_[3] = splitmix64(sm);
        }

        //Podstawowy krok Xoshiro256++

        [[nodiscard]] std::uint64_t next_u64() noexcept {
            const std::uint64_t result = std::rotl(s_[0] + s_[3], 23) + s_[0];
            const std::uint64_t t = s_[1] << 17;

            s_[2] ^= s_[0];
            s_[3] ^= s_[1];
            s_[1] ^= s_[2];
            s_[0] ^= s_[3];

            s_[2] ^= t;
            s_[3] = std::rotl(s_[3], 45);

            return result;
        }

        //Interfejs zgodny z std::uniform_random_bit_generator (dla STL <random>)

        [[nodiscard]] result_type operator()() noexcept {
            return next_u64();
        }

        //Przesuwa stan generatora o 2^128 kroków, żeby zapewnić rozłączne strumienie dla wątków

        void jump() noexcept {
            static constexpr std::array<std::uint64_t, 4> kJump = {
                0x180ec6d33cfd0abaULL,
                0xd5a61266f0c9392cULL,
                0xa9582618e03fc9aaULL,
                0x39abdc4529b1661cULL
            };

            std::uint64_t s0 = 0;
            std::uint64_t s1 = 0;
            std::uint64_t s2 = 0;
            std::uint64_t s3 = 0;

            for (const std::uint64_t j : kJump) {
                for (int b = 0; b < 64; ++b) {
                    if ((j & (std::uint64_t{ 1 } << b)) != 0ULL) {
                        s0 ^= s_[0];
                        s1 ^= s_[1];
                        s2 ^= s_[2];
                        s3 ^= s_[3];
                    }
                    (void)next_u64();
                }
            }

            s_[0] = s0;
            s_[1] = s1;
            s_[2] = s2;
            s_[3] = s3;
        }

        //Nowa instancja przesunięta o 2^128 kroków

        [[nodiscard]] Xoshiro256pp jumped() const noexcept {
            Xoshiro256pp copy = *this;
            copy.jump();
            return copy;
        }

        [[nodiscard]] bool operator==(const Xoshiro256pp&) const noexcept = default;

    private:
        std::array<std::uint64_t, 4> s_{};

        static constexpr std::uint64_t splitmix64(std::uint64_t& x) noexcept {
            std::uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        }
    };

}