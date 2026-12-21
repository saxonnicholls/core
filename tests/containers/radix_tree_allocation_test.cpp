//
//  radix_tree_allocation_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Allocation-failure tests for <snicholls/core/containers/radix_tree.hpp>: a bad_alloc at each allocation of an
//  insert or a match in turn leaves a tree that still holds exactly what it held (an edge may be split), and from which
//  everything can still be evicted.
//

#include <snicholls/core/containers/radix_tree.hpp>

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <new>
#include <span>
#include <vector>

#include "../support/failing_new.hpp"

namespace {

using tree = snicholls::containers::radix_tree<std::uint32_t, std::int32_t>;
using keys = std::vector<std::uint32_t>;
using vals = std::vector<std::int32_t>;

const std::vector<keys> stored{{1, 2, 3, 4}, {1, 2, 7}, {5, 6}};

tree make()
{
    tree t;
    std::int32_t next = 0;
    for (const auto& k : stored) {
        vals v(k.size());
        for (auto& x : v)
            x = next++;
        t.insert(std::span<const std::uint32_t>(k), std::span<const std::int32_t>(v));
    }
    return t;
}

// The tree still answers every stored sequence with the same values, and empties completely
void expect_intact(tree& t, std::size_t size)
{
    tree reference = make();
    EXPECT_EQ(t.size(), size);
    for (const auto& k : stored) {
        vals got(k.size()), want(k.size());
        EXPECT_EQ(t.match(std::span<const std::uint32_t>(k), std::span<std::int32_t>(got)).length, k.size());
        reference.match(std::span<const std::uint32_t>(k), std::span<std::int32_t>(want));
        EXPECT_EQ(got, want);
    }
    EXPECT_EQ(t.evict(1000, [](std::span<const std::int32_t>) {}), size);
    EXPECT_TRUE(t.empty());
    EXPECT_EQ(t.node_count(), 1u);
}

TEST(RadixTreeAllocationFailure, AFailedInsertLeavesTheTreeHoldingWhatItHeld)
{
    const keys k{1, 2, 3, 9, 9};   // splits 1 2 | 3 4 and adds a leaf
    const vals v{0, 0, 0, 90, 91};
    bool succeeded = false;
    for (long n = 1; n < 50 && !succeeded; ++n) {
        tree t = make();
        const std::size_t before = t.size();
        try {
            const snicholls_test::failing_new fail(n);
            t.insert(std::span<const std::uint32_t>(k), std::span<const std::int32_t>(v));
            succeeded = true;
        } catch (const std::bad_alloc&) {
        }
        if (succeeded) {
            vals got(k.size());
            EXPECT_EQ(t.match(std::span<const std::uint32_t>(k), std::span<std::int32_t>(got)).length, k.size());
            EXPECT_EQ(got[3], 90);
            expect_intact(t, before + 2);
        } else {
            expect_intact(t, before);
        }
    }
    EXPECT_TRUE(succeeded);
}

TEST(RadixTreeAllocationFailure, AFailedMatchLeavesTheTreeHoldingWhatItHeld)
{
    const keys k{1, 2, 3, 8};   // splits 3 | 4 under 1 2
    bool succeeded = false;
    for (long n = 1; n < 50 && !succeeded; ++n) {
        tree t = make();
        const std::size_t before = t.size();
        try {
            const snicholls_test::failing_new fail(n);
            (void)t.match(std::span<const std::uint32_t>(k));
            succeeded = true;
        } catch (const std::bad_alloc&) {
        }
        expect_intact(t, before);
    }
    EXPECT_TRUE(succeeded);
}

} // namespace
