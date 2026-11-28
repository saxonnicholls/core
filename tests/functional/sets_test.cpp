//
//  sets_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/functional/sets.hpp>: difference, intersection, union_of and symmetric_difference, with
//  their _by and _on forms, at compile time and over run-time ranges.
//

#include <snicholls/core/functional/sets.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace fn = snicholls::fn;

template <class V> constexpr bool eq(const V& v, std::initializer_list<int> l) { return std::equal(v.begin(), v.end(), l.begin(), l.end()); }

constexpr std::array xs{3, 1, 4, 1, 5};
constexpr std::array ys{1, 5, 9};
constexpr std::array<int, 0> none{};

// lodash's documented examples, and the order and repeats rules
static_assert(eq(fn::difference(std::array{2, 1}, std::array{2, 3}), {1}));
static_assert(eq(fn::difference(xs, ys), {3, 4}));
static_assert(eq(fn::difference(std::array{1, 2, 1, 3}, std::array{3}), {1, 2, 1}));   // repeats in xs kept
static_assert(eq(fn::intersection(std::array{2, 1}, std::array{2, 3}), {2}));
static_assert(eq(fn::intersection(xs, ys), {1, 5}));                                  // the repeated 1 once
static_assert(eq(fn::union_of(std::array{2}, std::array{1, 2}), {2, 1}));
static_assert(eq(fn::union_of(xs, ys), {3, 1, 4, 5, 9}));
static_assert(eq(fn::symmetric_difference(std::array{2, 1}, std::array{2, 3}), {1, 3}));
static_assert(eq(fn::symmetric_difference(xs, ys), {3, 4, 9}));

// capacities
static_assert(decltype(fn::difference(xs, ys))::capacity() == 5);
static_assert(decltype(fn::union_of(xs, ys))::capacity() == 8);
static_assert(decltype(fn::symmetric_difference(xs, ys))::capacity() == 8);

// empty inputs
static_assert(fn::difference(none, ys).empty() && eq(fn::difference(xs, none), {3, 1, 4, 1, 5}));
static_assert(fn::intersection(xs, none).empty() && fn::intersection(none, ys).empty());
static_assert(eq(fn::union_of(none, ys), {1, 5, 9}) && fn::union_of(none, none).empty());
static_assert(eq(fn::symmetric_difference(none, xs), {3, 1, 4, 5}));
static_assert(eq(fn::symmetric_difference(xs, xs), {}));

// lodash's By (a key) and With (an equality)
constexpr auto floor_of = [](double d) { return static_cast<int>(d); };
static_assert(fn::difference_on(floor_of, std::array{2.1, 1.2}, std::array{2.3, 3.4}).size() == 1);
static_assert(fn::difference_on(floor_of, std::array{2.1, 1.2}, std::array{2.3, 3.4})[0] == 1.2);
static_assert(fn::intersection_on(floor_of, std::array{2.1, 1.2}, std::array{2.3, 3.4})[0] == 2.1);
static_assert(fn::union_on(floor_of, std::array{2.1}, std::array{1.2, 2.3}).size() == 2);
static_assert(fn::symmetric_difference_on(floor_of, std::array{2.1, 1.2}, std::array{2.3, 3.4})[1] == 3.4);
constexpr auto same_parity = [](int a, int b) { return a % 2 == b % 2; };
static_assert(eq(fn::difference_by(same_parity, xs, std::array{2}), {3, 1, 1, 5}));
static_assert(eq(fn::intersection_by(same_parity, xs, std::array{7}), {3}));
static_assert(eq(fn::union_by(same_parity, xs, std::array{8}), {3, 4}));
static_assert(eq(fn::symmetric_difference_by(same_parity, std::array{1, 3}, std::array{2}), {1, 2}));

struct order {
    int id;
    char side;
};

TEST(FunctionalSetsRunTime, DifferenceTakesAVectorAsTheSecondList)
{
    const std::vector<int> filled{1, 4};
    const auto open = fn::difference(xs, filled);
    EXPECT_TRUE(eq(open, {3, 5}));
    EXPECT_TRUE(eq(fn::intersection(xs, filled), {1, 4}));
}

TEST(FunctionalSetsRunTime, StringsAndKeysOfAggregates)
{
    const std::array<std::string, 3> today{"rates", "fx", "credit"};
    const std::array<std::string, 2> yesterday{"fx", "repo"};
    const auto both = fn::union_of(today, yesterday);
    ASSERT_EQ(both.size(), 4U);
    EXPECT_EQ(both[3], "repo");
    EXPECT_EQ(fn::symmetric_difference(today, yesterday).size(), 3U);

    const std::array<order, 3> book{order{1, 'B'}, order{2, 'S'}, order{3, 'B'}};
    const std::array<order, 1> cancelled{order{2, 'S'}};
    const auto live = fn::difference_on(&order::id, book, cancelled);
    ASSERT_EQ(live.size(), 2U);
    EXPECT_EQ(live[1].id, 3);
}

} // namespace
