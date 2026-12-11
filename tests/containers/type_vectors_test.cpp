//
//  type_vectors_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/containers/type_vectors.hpp>: compile-time use, the type checks, per-type order,
//  for_each and for_each_span with one callable per type, erase_if, capacity limits, and the layout contract.
//

#include <snicholls/core/containers/type_vectors.hpp>

#include <snicholls/core/overloaded.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using snicholls::overloaded;
using snicholls::containers::inplace_type_vectors;
using snicholls::containers::type_vectors;

struct trade {
    double price = 0;
    double quantity = 0;
    friend constexpr bool operator==(const trade&, const trade&) = default;
};
struct quote {
    double bid = 0;
    double ask = 0;
    friend constexpr bool operator==(const quote&, const quote&) = default;
};
struct cancel {
    std::uint64_t id = 0;
    friend constexpr bool operator==(const cancel&, const cancel&) = default;
};

using batch = inplace_type_vectors<8, trade, quote, cancel>;

// ---- compile time ----

consteval batch built()
{
    batch b;
    b.push_back(trade{100.0, 2.0});
    b.push_back(quote{99.5, 100.5});
    b.emplace_back<trade>(101.0, 1.0);
    b.push_back(cancel{7});
    return b;
}
static_assert(built().size() == 4 && !built().empty());
static_assert(built().of<trade>().size() == 2 && built().of<trade>()[1] == trade{101.0, 1.0});
static_assert(built().of<quote>()[0].ask == 100.5);

consteval double notional()
{
    double total = 0;
    built().for_each(overloaded{
        [&](const trade& t) { total += t.price * t.quantity; },
        [&](const quote&) {},
        [&](const cancel&) {},
    });
    return total;
}
static_assert(notional() == 100.0 * 2.0 + 101.0 * 1.0);

consteval std::size_t after_erase()
{
    batch b = built();
    const std::size_t removed = b.erase_if(overloaded{
        [](const trade& t) { return t.price > 100.5; },
        [](const quote&) { return false; },
        [](const cancel&) { return true; },
    });
    return removed * 10 + b.size();
}
static_assert(after_erase() == 2 * 10 + 2);

// ---- the type checks ----

static_assert(batch::holds<trade> && batch::holds<const quote&> && !batch::holds<float>);
template <typename C, typename T>
concept can_reach = requires(C c) { c.template of<T>(); };
template <typename C, typename T>
concept can_add = requires(C c, T t) { c.push_back(t); };
template <typename C>
concept can_reserve = requires(C c) { c.reserve(4); };

static_assert(can_reach<batch, trade> && !can_reach<batch, float>, "a type not in the list is a compile error");
static_assert(can_add<batch, quote> && !can_add<batch, float>, "so is adding one");
static_assert(std::is_same_v<batch::types, snicholls::meta::type_list<trade, quote, cancel>>);
static_assert(std::is_same_v<snicholls::meta::rename_t<snicholls::meta::type_list<int, double>, type_vectors>,
                             type_vectors<int, double>>);

// ---- the layout contract ----

using vecs = type_vectors<trade, quote, cancel>;
static_assert(sizeof(vecs) == 3 * sizeof(std::vector<int>), "the arrays and nothing else");
static_assert(sizeof(batch) == sizeof(snicholls::containers::inplace_vector<trade, 8>) +
                                   sizeof(snicholls::containers::inplace_vector<quote, 8>) +
                                   sizeof(snicholls::containers::inplace_vector<cancel, 8>));
static_assert(std::is_trivially_copyable_v<batch>, "one copy to a device");
static_assert(!std::is_trivially_copyable_v<vecs>);
static_assert(std::is_nothrow_move_constructible_v<vecs>);
static_assert(noexcept(std::declval<vecs&>().of<trade>()) && noexcept(std::declval<const vecs&>().size()) &&
              noexcept(std::declval<const vecs&>().empty()) && noexcept(std::declval<vecs&>().clear()));

// ---- run time ----

TEST(TypeVectors, KeepsEachTypesOrder)
{
    vecs v;
    v.push_back(trade{1, 1});
    v.push_back(quote{2, 3});
    v.push_back(trade{4, 1});
    v.emplace_back<cancel>(9u);
    EXPECT_EQ(v.size(), 4u);
    ASSERT_EQ(v.of<trade>().size(), 2u);
    EXPECT_EQ(v.of<trade>()[0].price, 1);
    EXPECT_EQ(v.of<trade>()[1].price, 4);
    EXPECT_EQ(v.of<cancel>().front().id, 9u);
}

TEST(TypeVectors, PushBackReturnsTheElementAdded)
{
    vecs v;
    trade& t = v.push_back(trade{1, 1});
    t.quantity = 5;
    EXPECT_EQ(v.of<trade>()[0].quantity, 5);
}

TEST(TypeVectors, StartsEmptyAndClearsEveryType)
{
    vecs v;
    EXPECT_TRUE(v.empty());
    EXPECT_EQ(v.size(), 0u);
    v.push_back(trade{});
    v.push_back(cancel{});
    EXPECT_FALSE(v.empty());
    v.clear();
    EXPECT_TRUE(v.empty());
    EXPECT_TRUE(v.of<trade>().empty() && v.of<cancel>().empty());
}

TEST(TypeVectors, ReservesEveryType)
{
    vecs v;
    v.reserve(64);
    EXPECT_GE(v.of<trade>().capacity(), 64u);
    EXPECT_GE(v.of<quote>().capacity(), 64u);
    EXPECT_GE(v.of<cancel>().capacity(), 64u);
    static_assert(can_reserve<vecs> && !can_reserve<batch>, "the fixed-capacity form has nothing to reserve");
}

TEST(TypeVectors, ForEachVisitsTypesInListOrderWithStatefulCallable)
{
    vecs v;
    v.push_back(cancel{1});
    v.push_back(trade{1, 1});
    v.push_back(quote{1, 2});
    std::string order;
    v.for_each(overloaded{
        [&](trade&) { order += 't'; },
        [&](quote&) { order += 'q'; },
        [&](cancel&) { order += 'c'; },
    });
    EXPECT_EQ(order, "tqc");

    int count = 0;
    const vecs& cv = v;
    cv.for_each([&](const auto&) { ++count; });
    EXPECT_EQ(count, 3);
}

TEST(TypeVectors, ForEachCanModify)
{
    vecs v;
    v.push_back(trade{10, 1});
    v.for_each(overloaded{[](trade& t) { t.price *= 2; }, [](auto&) {}});
    EXPECT_EQ(v.of<trade>()[0].price, 20);
}

TEST(TypeVectors, ForEachSpanHandsOverEachTypeContiguous)
{
    vecs v;
    for (int i = 0; i < 5; ++i)
        v.push_back(trade{double(i), 1});
    v.push_back(cancel{3});
    std::vector<std::size_t> sizes;
    const trade* first = nullptr;
    v.for_each_span(overloaded{
        [&](std::span<trade> s) { sizes.push_back(s.size()); first = s.data(); },
        [&](std::span<quote> s) { sizes.push_back(s.size()); },
        [&](std::span<cancel> s) { sizes.push_back(s.size()); },
    });
    EXPECT_EQ(sizes, (std::vector<std::size_t>{5, 0, 1}));
    EXPECT_EQ(first, v.of<trade>().data());

    std::size_t total = 0;
    std::as_const(v).for_each_span([&](auto s) {
        static_assert(std::is_const_v<typename decltype(s)::element_type>);
        total += s.size();
    });
    EXPECT_EQ(total, 6u);
}

TEST(TypeVectors, EraseIfKeepsTheRestInOrder)
{
    vecs v;
    for (int i = 0; i < 6; ++i)
        v.push_back(trade{double(i), 1});
    v.push_back(quote{1, 2});
    const std::size_t removed = v.erase_if(overloaded{
        [](const trade& t) { return static_cast<int>(t.price) % 2 == 0; },
        [](const auto&) { return false; },
    });
    EXPECT_EQ(removed, 3u);
    ASSERT_EQ(v.of<trade>().size(), 3u);
    EXPECT_EQ(v.of<trade>()[0].price, 1);
    EXPECT_EQ(v.of<trade>()[2].price, 5);
    EXPECT_EQ(v.of<quote>().size(), 1u);
    EXPECT_EQ(v.erase_if([](const auto&) { return false; }), 0u);
}

TEST(TypeVectors, ComparesEveryType)
{
    vecs a, b;
    EXPECT_EQ(a, b);
    a.push_back(trade{1, 1});
    EXPECT_NE(a, b);
    b.push_back(trade{1, 1});
    EXPECT_EQ(a, b);
    b.push_back(cancel{1});
    EXPECT_NE(a, b);
}

TEST(TypeVectors, HoldsMoveOnlyAndAllocatingTypes)
{
    type_vectors<std::unique_ptr<int>, std::string> v;
    v.push_back(std::make_unique<int>(4));
    v.emplace_back<std::string>(3, 'x');
    auto moved = std::move(v);
    EXPECT_EQ(*moved.of<std::unique_ptr<int>>()[0], 4);
    EXPECT_EQ(moved.of<std::string>()[0], "xxx");
}

TEST(InplaceTypeVectors, RefusesPastCapacityAndLeavesTheRest)
{
    inplace_type_vectors<2, int, double> v;
    v.push_back(1);
    v.push_back(2);
    EXPECT_THROW(v.push_back(3), std::length_error);
    EXPECT_EQ(v.of<int>().size(), 2u);
    v.push_back(1.5);   // another type has its own capacity
    EXPECT_EQ(v.size(), 3u);
}

TEST(InplaceTypeVectors, CopiesAsBytes)
{
    batch a = built();
    batch b;
    std::memcpy(static_cast<void*>(&b), &a, sizeof(batch));   // what a host-to-device copy does
    EXPECT_EQ(a, b);
}

} // namespace
