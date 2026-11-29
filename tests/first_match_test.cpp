//
//  first_match_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/first_match.hpp> included on its own. The full behaviour of first_match and fn_ptr is in
//  tests/overloaded_test.cpp; here: that the small header is enough, at compile time and at run time.
//

#include <snicholls/core/first_match.hpp>

#include <gtest/gtest.h>

#include <concepts>
#include <type_traits>

namespace {

constexpr int twice(int n) noexcept { return 2 * n; }

constexpr auto kind = snicholls::first_match{
    [](std::same_as<bool> auto) noexcept { return 1; },
    [](std::integral auto) noexcept { return 2; },
    [](const auto&) { return 3; },
};
static_assert(kind(true) == 1);   // bool is integral too: the order is the rule
static_assert(kind('c') == 2);
static_assert(kind(1.5) == 3);
static_assert(noexcept(kind(1)));
static_assert(!noexcept(kind(1.5)));
static_assert(std::is_empty_v<decltype(kind)>);
static_assert(snicholls::first_match{&twice}(4) == 8);
static_assert(!std::is_invocable_v<decltype(snicholls::first_match{[](int*) {}}), double>);

TEST(FirstMatch, TheFirstCallableThatAcceptsRuns)
{
    int n = 0;
    auto set = snicholls::first_match{
        [&](std::integral auto v) { n += static_cast<int>(v); },
        [&](const auto&) { n = -1; },
    };
    set(5);
    EXPECT_EQ(n, 5);
    set("text");
    EXPECT_EQ(n, -1);
}

} // namespace
