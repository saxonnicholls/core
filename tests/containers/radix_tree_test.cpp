//
//  radix_tree_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/containers/radix_tree.hpp>: insert and match, edge splits, values kept for a prefix
//  already stored, locks across splits, eviction least recently used first and never of a locked path, a randomised
//  comparison with a brute-force model (every stored prefix mapped to its value), and compile-time use.
//

#include <snicholls/core/containers/radix_tree.hpp>
#include <snicholls/core/stats/random.hpp>

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <vector>

namespace {

using tree = snicholls::containers::radix_tree<std::uint32_t, std::int32_t>;
using keys = std::vector<std::uint32_t>;
using vals = std::vector<std::int32_t>;

std::size_t insert(tree& t, const keys& k, const vals& v) { return t.insert(std::span<const std::uint32_t>(k), std::span<const std::int32_t>(v)); }

tree::match_result match(tree& t, const keys& k, vals* out = nullptr)
{
    if (out)
        out->assign(k.size(), -1);
    return t.match(std::span<const std::uint32_t>(k), out ? std::span<std::int32_t>(*out) : std::span<std::int32_t>{});
}

TEST(ContainersRadixTree, AnEmptyTreeMatchesNothing)
{
    tree t;
    EXPECT_TRUE(t.empty());
    EXPECT_EQ(t.node_count(), 1u);
    const auto m = match(t, {1, 2, 3});
    EXPECT_EQ(m.length, 0u);
    EXPECT_EQ(m.node, tree::root);
    EXPECT_EQ(match(t, {}).length, 0u);
    EXPECT_EQ(insert(t, {}, {}), 0u);
    EXPECT_TRUE(t.empty());
}

TEST(ContainersRadixTree, MatchFindsTheLongestStoredPrefixAndItsValues)
{
    tree t;
    EXPECT_EQ(insert(t, {1, 2, 3, 4}, {10, 20, 30, 40}), 0u);
    EXPECT_EQ(t.size(), 4u);
    EXPECT_EQ(t.node_count(), 2u);   // one edge
    vals out;
    EXPECT_EQ(match(t, {1, 2, 3, 4, 5}, &out).length, 4u);
    EXPECT_EQ(out, (vals{10, 20, 30, 40, -1}));
    EXPECT_EQ(match(t, {2, 3}).length, 0u);
    EXPECT_EQ(t.node_count(), 2u);   // a full-edge match splits nothing
}

TEST(ContainersRadixTree, AMatchEndingInsideAnEdgeSplitsIt)
{
    tree t;
    insert(t, {1, 2, 3, 4}, {10, 20, 30, 40});
    vals out;
    const auto m = match(t, {1, 2, 9}, &out);
    EXPECT_EQ(m.length, 2u);
    EXPECT_EQ(out, (vals{10, 20, -1}));
    EXPECT_EQ(t.node_count(), 3u);
    EXPECT_EQ(t.size(), 4u);
    EXPECT_EQ(match(t, {1, 2, 3, 4}, &out).length, 4u);   // still whole
    EXPECT_EQ(out, (vals{10, 20, 30, 40}));
    const auto again = match(t, {1, 2});
    EXPECT_EQ(again.node, m.node);   // the node ending at 2
}

TEST(ContainersRadixTree, InsertKeepsTheValuesOfAPrefixAlreadyStored)
{
    tree t;
    insert(t, {1, 2, 3}, {10, 20, 30});
    EXPECT_EQ(insert(t, {1, 2, 7, 8}, {-1, -2, 70, 80}), 2u);   // the caller frees its slots -1 and -2
    EXPECT_EQ(t.size(), 5u);
    vals out;
    EXPECT_EQ(match(t, {1, 2, 7, 8}, &out).length, 4u);
    EXPECT_EQ(out, (vals{10, 20, 70, 80}));
    EXPECT_EQ(insert(t, {1, 2, 3}, {0, 0, 0}), 3u);   // all present: nothing taken
    EXPECT_EQ(insert(t, {1}, {0}), 1u);
    EXPECT_EQ(t.size(), 5u);
    EXPECT_EQ(insert(t, {5}, {50}), 0u);   // a second branch from the root
    EXPECT_EQ(match(t, {5, 1}).length, 1u);
}

TEST(ContainersRadixTree, EvictionFreesTheLeastRecentlyUsedLeavesFirst)
{
    tree t;
    insert(t, {1, 2}, {10, 20});
    insert(t, {3, 4}, {30, 40});
    insert(t, {5, 6}, {50, 60});
    match(t, {1, 2});   // now 3-4 is the oldest, then 5-6
    vals freed;
    const auto collect = [&](std::span<const std::int32_t> v) { freed.insert(freed.end(), v.begin(), v.end()); };
    EXPECT_EQ(t.evict(1, collect), 2u);   // a whole leaf
    EXPECT_EQ(freed, (vals{30, 40}));
    EXPECT_EQ(t.evict(2, collect), 2u);
    EXPECT_EQ(freed, (vals{30, 40, 50, 60}));
    EXPECT_EQ(match(t, {1, 2}).length, 2u);
    EXPECT_EQ(match(t, {3}).length, 0u);
    EXPECT_EQ(t.size(), 2u);
}

TEST(ContainersRadixTree, AParentBecomesALeafWhenItsChildrenGo)
{
    tree t;
    insert(t, {1, 2, 3}, {10, 20, 30});
    insert(t, {1, 2, 4}, {10, 20, 40});   // splits after 1, 2
    EXPECT_EQ(t.node_count(), 4u);
    std::size_t calls = 0;
    EXPECT_EQ(t.evict(100, [&](std::span<const std::int32_t>) { ++calls; }), 4u);
    EXPECT_EQ(calls, 3u);
    EXPECT_TRUE(t.empty());
    EXPECT_EQ(t.node_count(), 1u);
    insert(t, {9}, {90});   // a freed id is reused
    EXPECT_EQ(t.node_count(), 2u);
}

TEST(ContainersRadixTree, ALockedPathIsNeverEvictedAndSurvivesASplit)
{
    tree t;
    insert(t, {1, 2, 3, 4}, {10, 20, 30, 40});
    insert(t, {7}, {70});
    const auto m = match(t, {1, 2, 3, 4});
    t.lock(m.node);
    EXPECT_EQ(t.evictable_size(), 1u);
    match(t, {1, 2, 9});   // splits the locked edge
    EXPECT_EQ(t.lock_count(m.node), 1u);
    EXPECT_EQ(t.lock_count(match(t, {1, 2}).node), 1u);   // the new upper half is covered
    EXPECT_EQ(t.evict(100, [](std::span<const std::int32_t>) {}), 1u);   // only 7
    EXPECT_EQ(match(t, {1, 2, 3, 4}).length, 4u);
    t.unlock(m.node);
    EXPECT_EQ(t.lock_count(m.node), 0u);
    EXPECT_EQ(t.evictable_size(), 4u);
    EXPECT_EQ(t.evict(100, [](std::span<const std::int32_t>) {}), 4u);
    EXPECT_TRUE(t.empty());
}

// The model: every stored prefix, with the value of its last key. A stored set of sequences is prefix-closed.
TEST(ContainersRadixTree, RandomOperationsAgreeWithABruteForceModel)
{
    snicholls::stats::wyrand rng(20261221);
    const auto below = [&](std::uint64_t n) { return std::size_t(rng() % n); };
    tree t;
    std::map<keys, std::int32_t> model;
    std::map<std::int32_t, keys> owner;   // value -> the prefix it ends
    std::int32_t next = 0;
    const auto random_keys = [&] {
        keys k(1 + below(8));
        for (auto& x : k)
            x = std::uint32_t(below(3));   // a small alphabet: many shared prefixes
        return k;
    };
    for (int step = 0; step < 4000; ++step) {
        const keys k = random_keys();
        const std::size_t op = below(10);
        if (op < 5) {
            vals v(k.size());
            for (auto& x : v)
                x = next++;
            std::size_t present = 0;
            for (std::size_t i = 1; i <= k.size(); ++i) {
                const keys p(k.begin(), k.begin() + std::ptrdiff_t(i));
                if (model.count(p)) {
                    ++present;
                    continue;
                }
                model[p] = v[i - 1];
                owner[v[i - 1]] = p;
            }
            ASSERT_EQ(insert(t, k, v), present);
        } else if (op < 9) {
            vals out;
            const auto m = match(t, k, &out);
            std::size_t longest = 0;
            for (std::size_t i = 1; i <= k.size(); ++i)
                if (model.count(keys(k.begin(), k.begin() + std::ptrdiff_t(i))))
                    longest = i;
            ASSERT_EQ(m.length, longest);
            for (std::size_t i = 0; i < longest; ++i)
                ASSERT_EQ(out[i], model.at(keys(k.begin(), k.begin() + std::ptrdiff_t(i + 1))));
        } else {
            const std::size_t want = below(6);
            std::size_t told = 0;
            const std::size_t freed = t.evict(want, [&](std::span<const std::int32_t> v) {
                told += v.size();
                for (const auto x : v) {
                    model.erase(owner.at(x));
                    owner.erase(x);
                }
            });
            ASSERT_EQ(freed, told);
            ASSERT_TRUE(freed >= want || t.empty());
        }
        ASSERT_EQ(t.size(), model.size());
        if (step % 50 == 0) {
            for (const auto& [p, v] : model) {   // still prefix-closed: eviction took whole suffixes
                ASSERT_TRUE(p.size() == 1 || model.count(keys(p.begin(), p.end() - 1)));
            }
        }
    }
}

constexpr bool compile_time()
{
    snicholls::containers::radix_tree<char, int> t;
    const char a[] = {'c', 'a', 't'}, b[] = {'c', 'a', 'r'};
    const int va[] = {1, 2, 3}, vb[] = {4, 5, 6};
    t.insert(a, va);
    const std::size_t shared = t.insert(b, vb);
    int out[3] = {};
    const auto m = t.match(b, out);
    return shared == 2 && m.length == 3 && out[0] == 1 && out[1] == 2 && out[2] == 6 && t.size() == 4;
}
static_assert(compile_time());

} // namespace
