#include <catch2/catch_test_macros.hpp>

TEST_CASE("Catch 2 check", "[smoke]") {
    REQUIRE(1 + 1 == 2);
}