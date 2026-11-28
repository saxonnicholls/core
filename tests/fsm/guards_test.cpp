//
//  guards_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  fsm's guard algebra on its own: what the operators build, what is an operand, and holds() evaluating with
//  short-circuits, at compile time where it can.
//

#include <snicholls/core/fsm/guards.hpp>

#include <gtest/gtest.h>

#include <type_traits>

namespace {

using namespace snicholls::fsm;

constexpr auto positive = [](int x) { return x > 0; };
constexpr auto even = [](int x) { return x % 2 == 0; };
using positive_t = std::remove_cvref_t<decltype(positive)>;
using even_t = std::remove_cvref_t<decltype(even)>;
constexpr bool small(int x) { return x < 10; }

// What the operators build
static_assert(std::is_same_v<decltype(positive && even), detail::and_<positive_t, even_t>>);
static_assert(std::is_same_v<decltype(positive || even), detail::or_<positive_t, even_t>>);
static_assert(std::is_same_v<decltype(!positive), detail::not_<positive_t>>);
static_assert(std::is_same_v<decltype(wrap(&small)), detail::wrapped<bool (*)(int)>>);

// Empty guards take no space in a combination
static_assert(std::is_empty_v<decltype(positive && !even)>);

// Operands
static_assert(guard_or_action<positive_t> && guard_or_action<decltype(positive && even)>);
static_assert(guard_or_action<bool (*)(int)> && guard_or_action<decltype(wrap(&small))>);
static_assert(!guard_or_action<int> && !guard_or_action<bool>);
struct final_guard final {
    bool operator()(int) const { return true; }
};
static_assert(!guard_or_action<final_guard>);   // final: its operator() cannot be probed

// holds, at compile time
static_assert(holds(positive && even, 4) && !holds(positive && even, 3) && !holds(positive && even, -2));
static_assert(holds(positive || even, -2) && !holds(positive || even, -3));
static_assert(holds(!positive, -1) && !holds(!positive, 1));
static_assert(holds(wrap(&small) && positive, 5) && !holds(wrap(&small) && positive, 12));
static_assert(holds(positive && (even || !wrap(&small)), 11));

TEST(FsmGuards, AndAndOrShortCircuitInTheOrderWritten)
{
    int calls = 0;
    const auto count_true = [&calls](int) { ++calls; return true; };
    const auto count_false = [&calls](int) { ++calls; return false; };
    EXPECT_FALSE(holds(count_false && count_true, 0));
    EXPECT_EQ(calls, 1);
    calls = 0;
    EXPECT_TRUE(holds(count_true || count_false, 0));
    EXPECT_EQ(calls, 1);
    calls = 0;
    EXPECT_TRUE(holds(count_false || count_true, 0));
    EXPECT_EQ(calls, 2);
}

TEST(FsmGuards, EveryLeafSeesTheSameArguments)
{
    struct order {
        int quantity;
        bool approved;
    };
    const auto approved = [](const order& o) { return o.approved; };
    const auto sized = [](const order& o) { return o.quantity > 0 && o.quantity <= 100; };
    EXPECT_TRUE(holds(approved && sized, order{50, true}));
    EXPECT_FALSE(holds(approved && sized, order{500, true}));
    EXPECT_FALSE(holds(approved && sized, order{50, false}));
    EXPECT_TRUE(holds(!approved || sized, order{50, false}));
}

TEST(FsmGuards, CombinationsCopyTheirOperands)
{
    int limit = 10;
    const auto under = [limit](int x) { return x < limit; };
    const auto both = under && under;
    limit = 0;
    EXPECT_TRUE(holds(both, 5));
}

} // namespace
