//
//  tree_index_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/bits/tree_index.hpp>: every index of trees of up to 4,095 nodes against a tree built
//  with links (level order, K-ary, in order); a binary indexed tree and a segment tree built on the index steps
//  against plain sums; that the index types do not mix.
//

#include <snicholls/core/bits/tree_index.hpp>

#include <snicholls/core/stats/random.hpp>

#include <gtest/gtest.h>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using namespace snicholls::bits;

// ---- the types ------------------------------------------------------------------------------------------------------
static_assert(sizeof(heap_index) == sizeof(std::size_t) && std::is_trivially_copyable_v<heap_index> && std::is_trivially_copyable_v<inorder_index>);
static_assert(!std::is_convertible_v<heap_index, inorder_index> && !std::is_convertible_v<inorder_index, heap_index> && !std::is_convertible_v<std::size_t, heap_index>);
static_assert(!std::is_convertible_v<fenwick_index, segment_index> && !std::is_convertible_v<kary_index<3>, kary_index<4>> && !std::is_convertible_v<kary_index<2>, heap_index>);
template <typename I>
concept has_fenwick_step = requires(I i) { next_update(i); };
template <typename I>
concept has_sibling = requires(I i) { sibling(i); };
static_assert(has_fenwick_step<fenwick_index> && !has_fenwick_step<heap_index> && !has_fenwick_step<std::size_t>);
static_assert(has_sibling<heap_index> && has_sibling<segment_index> && !has_sibling<inorder_index> && !has_sibling<fenwick_index>);
static_assert(std::same_as<decltype(parent(heap_index{1})), heap_index> && std::same_as<decltype(parent(inorder_index{1})), inorder_index>);
static_assert(std::same_as<decltype(parent(segment_index{2})), segment_index> && std::same_as<decltype(parent(kary_index<3>{1})), kary_index<3>>);
static_assert(noexcept(parent(heap_index{1})) && noexcept(lowest_common_ancestor(inorder_index{1}, inorder_index{2})) && noexcept(to_root_path(heap_index{5})));

// ---- compile time ---------------------------------------------------------------------------------------------------
static_assert(is_root(heap_index{0}) && !is_root(heap_index{1}) && parent(heap_index{1}) == heap_index{0} && parent(heap_index{2}) == heap_index{0});
static_assert(left(heap_index{0}) == heap_index{1} && right(heap_index{0}) == heap_index{2} && left(heap_index{5}) == heap_index{11} && parent(heap_index{12}) == heap_index{5});
static_assert(sibling(heap_index{1}) == heap_index{2} && sibling(heap_index{2}) == heap_index{1} && sibling(heap_index{11}) == heap_index{12});
static_assert(depth(heap_index{0}) == 0 && depth(heap_index{2}) == 1 && depth(heap_index{3}) == 2 && depth(heap_index{6}) == 2 && depth(heap_index{7}) == 3);
static_assert(level_first(0) == heap_index{0} && level_last(0) == heap_index{0} && level_first(3) == heap_index{7} && level_last(3) == heap_index{14});
static_assert(is_leaf(heap_index{3}, 7) && !is_leaf(heap_index{2}, 7) && !is_leaf(heap_index{2}, 6) && is_leaf(heap_index{0}, 1));
static_assert(ancestor(heap_index{11}, 0) == heap_index{11} && ancestor(heap_index{11}, 1) == heap_index{5} && ancestor(heap_index{11}, 3) == heap_index{0});
static_assert(lowest_common_ancestor(heap_index{7}, heap_index{8}) == heap_index{3} && lowest_common_ancestor(heap_index{7}, heap_index{4}) == heap_index{1});
static_assert(lowest_common_ancestor(heap_index{7}, heap_index{14}) == heap_index{0} && lowest_common_ancestor(heap_index{3}, heap_index{7}) == heap_index{3});
static_assert(lowest_common_ancestor(heap_index{5}, heap_index{5}) == heap_index{5} && lowest_common_ancestor(heap_index{0}, heap_index{9}) == heap_index{0});
// Node 11 is root, right (2), left (5), left (11): bit 0 is the turn at the root
static_assert(to_root_path(heap_index{11}) == root_path{0b001, 3} && to_root_path(heap_index{0}) == root_path{} && to_root_path(heap_index{2}) == root_path{1, 1});
static_assert(from_root_path(root_path{0b001, 3}) == heap_index{11} && from_root_path(root_path{}) == heap_index{0} && from_root_path(root_path{0b111, 3}) == heap_index{14});

static_assert(parent(kary_index<3>{1}) == kary_index<3>{0} && parent(kary_index<3>{3}) == kary_index<3>{0} && parent(kary_index<3>{4}) == kary_index<3>{1});
static_assert(child(kary_index<3>{1}, 0) == kary_index<3>{4} && child(kary_index<3>{1}, 2) == kary_index<3>{6} && child_number(kary_index<3>{6}) == 2);
static_assert(kary_level_first<3>(0) == kary_index<3>{0} && kary_level_first<3>(2) == kary_index<3>{4} && kary_level_first<3>(3) == kary_index<3>{13});
static_assert(depth(kary_index<3>{0}) == 0 && depth(kary_index<3>{3}) == 1 && depth(kary_index<3>{4}) == 2 && depth(kary_index<3>{12}) == 2 && depth(kary_index<3>{13}) == 3);
static_assert(is_leaf(kary_index<4>{1}, 5) && !is_leaf(kary_index<4>{0}, 5));

// In order, seven nodes: 3 is the root, 1 and 5 its children, the even indices the leaves
static_assert(inorder_root(3) == inorder_index{3} && inorder_root(1) == inorder_index{0} && height(inorder_index{3}) == 2 && height(inorder_index{4}) == 0);
static_assert(parent(inorder_index{0}) == inorder_index{1} && parent(inorder_index{2}) == inorder_index{1} && parent(inorder_index{1}) == inorder_index{3} && parent(inorder_index{5}) == inorder_index{3});
static_assert(left(inorder_index{3}) == inorder_index{1} && right(inorder_index{3}) == inorder_index{5} && left(inorder_index{5}) == inorder_index{4} && right(inorder_index{5}) == inorder_index{6});
static_assert(is_leaf(inorder_index{6}) && !is_leaf(inorder_index{5}) && inorder_leaf(3) == inorder_index{6});
static_assert(leaves_under(inorder_index{3}) == leaf_span{0, 4} && leaves_under(inorder_index{5}) == leaf_span{2, 2} && leaves_under(inorder_index{4}) == leaf_span{2, 1});
static_assert(lowest_common_ancestor(inorder_index{0}, inorder_index{2}) == inorder_index{1} && lowest_common_ancestor(inorder_index{2}, inorder_index{4}) == inorder_index{3});
static_assert(lowest_common_ancestor(inorder_index{1}, inorder_index{2}) == inorder_index{1} && lowest_common_ancestor(inorder_index{6}, inorder_index{6}) == inorder_index{6});
static_assert(to_inorder(heap_index{0}, 3) == inorder_index{3} && to_inorder(heap_index{2}, 3) == inorder_index{5} && to_inorder(heap_index{6}, 3) == inorder_index{6});
static_assert(to_heap(inorder_index{3}, 3) == heap_index{0} && to_heap(inorder_index{4}, 3) == heap_index{5} && to_heap(inorder_index{0}, 1) == heap_index{0});

static_assert(next_update(fenwick_index{1}) == fenwick_index{2} && next_update(fenwick_index{6}) == fenwick_index{8} && next_update(fenwick_index{8}) == fenwick_index{16});
static_assert(next_query(fenwick_index{7}) == fenwick_index{6} && next_query(fenwick_index{6}) == fenwick_index{4} && next_query(fenwick_index{4}) == fenwick_index{0});
static_assert(fenwick_covers(fenwick_index{6}) == leaf_span{4, 2} && fenwick_covers(fenwick_index{8}) == leaf_span{0, 8} && fenwick_covers(fenwick_index{7}) == leaf_span{6, 1});

static_assert(segment_leaf(8, 3) == segment_index{11} && parent(segment_index{11}) == segment_index{5} && left(segment_index{5}) == segment_index{10});
static_assert(right(segment_index{5}) == segment_index{11} && sibling(segment_index{10}) == segment_index{11} && sibling(segment_index{11}) == segment_index{10});
static_assert(is_leaf(segment_index{8}, 8) && !is_leaf(segment_index{7}, 8));
constexpr std::size_t segment_nodes(std::size_t n, std::size_t first, std::size_t last)
{
    std::size_t count = 0;
    for_each_segment_node(n, first, last, [&](segment_index) { ++count; });
    return count;
}
static_assert(segment_nodes(8, 0, 8) == 1 && segment_nodes(8, 3, 3) == 0 && segment_nodes(8, 1, 7) == 4 && segment_nodes(8, 2, 3) == 1);

// ---- level order against links --------------------------------------------------------------------------------------
struct linked {
    std::vector<std::size_t> parent, depth;
    std::vector<std::vector<std::size_t>> children;
};

// Nodes numbered as a queue fills them: each node in turn takes the next `arity` unused numbers as its children
linked build_level_order(std::size_t size, std::size_t arity)
{
    linked t;
    t.parent.assign(size, 0);
    t.depth.assign(size, 0);
    t.children.assign(size, {});
    std::size_t next = 1;
    for (std::size_t i = 0; i < size; ++i)
        for (std::size_t c = 0; c < arity && next < size; ++c, ++next) {
            t.children[i].push_back(next);
            t.parent[next] = i;
            t.depth[next] = t.depth[i] + 1;
        }
    return t;
}

std::size_t linked_lca(const linked& t, std::size_t a, std::size_t b)
{
    while (a != b) {
        if (t.depth[a] < t.depth[b])
            b = t.parent[b];
        else
            a = t.parent[a];
    }
    return a;
}

TEST(BitsTreeIndex, LevelOrderAgreesWithALinkedTreeOfEverySizeTried)
{
    snicholls::stats::wyrand g(71);
    for (const std::size_t size : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{6}, std::size_t{7}, std::size_t{8}, std::size_t{1000}, std::size_t{4095}, std::size_t{4096}}) {
        const linked t = build_level_order(size, 2);
        for (std::size_t i = 0; i < size; ++i) {
            const heap_index at{i};
            ASSERT_EQ(depth(at), t.depth[i]) << i;
            ASSERT_EQ(is_leaf(at, size), t.children[i].empty()) << i;
            ASSERT_EQ(is_root(at), i == 0);
            if (i != 0) {
                ASSERT_EQ(parent(at).value, t.parent[i]) << i;
                const auto& family = t.children[t.parent[i]];
                if (family.size() == 2) {
                    ASSERT_EQ(sibling(at).value, family[0] == i ? family[1] : family[0]) << i;
                }
            }
            if (!t.children[i].empty()) {
                ASSERT_EQ(left(at).value, t.children[i][0]) << i;
            }
            if (t.children[i].size() == 2) {
                ASSERT_EQ(right(at).value, t.children[i][1]) << i;
            }
            ASSERT_TRUE(level_first(depth(at)) <= at && at <= level_last(depth(at))) << i;
            ASSERT_TRUE(i == 0 || t.depth[level_first(depth(at)).value - 1] + 1 == t.depth[i]) << i;
            // The path of turns, followed through the links, arrives at the node
            const root_path way = to_root_path(at);
            ASSERT_EQ(way.depth, t.depth[i]);
            std::size_t walk = 0;
            for (unsigned turn = 0; turn < way.depth; ++turn)
                walk = t.children[walk][(way.turns >> turn) & 1u];
            ASSERT_EQ(walk, i);
            ASSERT_EQ(from_root_path(way), at);
            std::size_t up = i;
            for (unsigned generations = 0; generations <= t.depth[i]; ++generations) {
                ASSERT_EQ(ancestor(at, generations).value, up);
                up = t.parent[up];
            }
        }
        const std::size_t pairs = size <= 300 ? size * size : 60000;
        for (std::size_t n = 0; n < pairs; ++n) {
            const std::size_t a = size <= 300 ? n / size : g() % size, b = size <= 300 ? n % size : g() % size;
            ASSERT_EQ(lowest_common_ancestor(heap_index{a}, heap_index{b}).value, linked_lca(t, a, b)) << a << ' ' << b;
        }
    }
}

template <std::size_t K>
void check_kary(std::size_t size)
{
    const linked t = build_level_order(size, K);
    for (std::size_t i = 0; i < size; ++i) {
        const kary_index<K> at{i};
        ASSERT_EQ(depth(at), t.depth[i]) << K << ' ' << i;
        ASSERT_EQ(is_leaf(at, size), t.children[i].empty()) << K << ' ' << i;
        for (std::size_t c = 0; c < t.children[i].size(); ++c) {
            ASSERT_EQ(child(at, c).value, t.children[i][c]) << K << ' ' << i;
            ASSERT_EQ(child_number(child(at, c)), c);
            ASSERT_EQ(parent(child(at, c)), at);
        }
        if (i != 0) {
            ASSERT_EQ(parent(at).value, t.parent[i]) << K << ' ' << i;
        }
        ASSERT_LE(kary_level_first<K>(depth(at)).value, i);
        ASSERT_GT(kary_level_first<K>(depth(at) + 1).value, i);
    }
}

TEST(BitsTreeIndex, KaryLevelOrderAgreesWithALinkedTree)
{
    check_kary<2>(3000);
    check_kary<3>(3000);
    check_kary<4>(3000);
    check_kary<5>(3000);
    check_kary<16>(3000);
    // With two children it is the binary layout
    for (std::size_t i = 1; i < 3000; ++i) {
        ASSERT_EQ(parent(kary_index<2>{i}).value, parent(heap_index{i}).value);
        ASSERT_EQ(child(kary_index<2>{i}, 1).value, right(heap_index{i}).value);
        ASSERT_EQ(depth(kary_index<2>{i}), depth(heap_index{i}));
    }
}

// ---- in order against links -----------------------------------------------------------------------------------------
struct inorder_tree {
    std::vector<std::size_t> parent, left, right, height, first_leaf, leaves, level_order;
    std::size_t root{};
    std::size_t next{};
    std::size_t next_leaf{};
};

constexpr std::size_t none = static_cast<std::size_t>(-1);

// A perfect tree built by recursion and numbered in the order an in-order walk meets its nodes
std::size_t build_inorder(inorder_tree& t, unsigned levels, std::size_t level_order)
{
    const std::size_t l = levels > 1 ? build_inorder(t, levels - 1, 2 * level_order + 1) : none;
    const std::size_t me = t.next++;
    t.left[me] = l;
    t.height[me] = levels - 1;
    t.level_order[me] = level_order;
    t.first_leaf[me] = l == none ? t.next_leaf++ : t.first_leaf[l];
    const std::size_t r = levels > 1 ? build_inorder(t, levels - 1, 2 * level_order + 2) : none;
    t.right[me] = r;
    t.leaves[me] = l == none ? 1 : t.leaves[l] + t.leaves[r];
    if (l != none)
        t.parent[l] = t.parent[r] = me;
    return me;
}

TEST(BitsTreeIndex, InOrderLayoutAgreesWithALinkedPerfectTree)
{
    snicholls::stats::wyrand g(72);
    for (unsigned levels = 1; levels <= 12; ++levels) {
        const std::size_t size = (std::size_t{1} << levels) - 1;
        inorder_tree t;
        for (auto* v : {&t.parent, &t.left, &t.right, &t.height, &t.first_leaf, &t.leaves, &t.level_order})
            v->assign(size, none);
        t.root = build_inorder(t, levels, 0);
        ASSERT_EQ(inorder_root(levels).value, t.root);
        for (std::size_t i = 0; i < size; ++i) {
            const inorder_index at{i};
            ASSERT_EQ(height(at), t.height[i]) << levels << ' ' << i;
            ASSERT_EQ(is_leaf(at), t.left[i] == none);
            if (i != t.root) {
                ASSERT_EQ(parent(at).value, t.parent[i]) << levels << ' ' << i;
            }
            if (t.left[i] != none) {
                ASSERT_EQ(left(at).value, t.left[i]) << levels << ' ' << i;
                ASSERT_EQ(right(at).value, t.right[i]) << levels << ' ' << i;
            } else {
                ASSERT_EQ(inorder_leaf(t.first_leaf[i]), at);
            }
            ASSERT_EQ(leaves_under(at), (leaf_span{t.first_leaf[i], t.leaves[i]})) << levels << ' ' << i;
            ASSERT_EQ(to_heap(at, levels).value, t.level_order[i]) << levels << ' ' << i;
            ASSERT_EQ(to_inorder(heap_index{t.level_order[i]}, levels), at) << levels << ' ' << i;
        }
        const auto linked_lca_of = [&](std::size_t a, std::size_t b) {
            while (a != b) {
                if (t.height[a] < t.height[b])
                    a = t.parent[a];
                else
                    b = t.parent[b];
            }
            return a;
        };
        const std::size_t pairs = size <= 255 ? size * size : 60000;
        for (std::size_t n = 0; n < pairs; ++n) {
            const std::size_t a = size <= 255 ? n / size : g() % size, b = size <= 255 ? n % size : g() % size;
            ASSERT_EQ(lowest_common_ancestor(inorder_index{a}, inorder_index{b}).value, linked_lca_of(a, b)) << levels << ' ' << a << ' ' << b;
        }
    }
}

// ---- trees built on the steps ---------------------------------------------------------------------------------------
TEST(BitsTreeIndex, ABinaryIndexedTreeBuiltOnTheStepsSumsPrefixes)
{
    snicholls::stats::wyrand g(73);
    for (const std::size_t n : {std::size_t{1}, std::size_t{2}, std::size_t{7}, std::size_t{8}, std::size_t{9}, std::size_t{1000}, std::size_t{2048}}) {
        std::vector<std::int64_t> values(n), tree(n + 1, 0);
        for (std::size_t i = 0; i < n; ++i) {
            values[i] = static_cast<std::int64_t>(g() % 2001) - 1000;
            for (fenwick_index at{i + 1}; at.value <= n; at = next_update(at))
                tree[at.value] += values[i];
        }
        std::int64_t running = 0;
        for (std::size_t count = 0; count <= n; ++count) {
            std::int64_t sum = 0;
            for (fenwick_index at{count}; at.value != 0; at = next_query(at))
                sum += tree[at.value];
            ASSERT_EQ(sum, running) << n << ' ' << count;
            if (count < n)
                running += values[count];
        }
        // Each entry holds exactly the run it is said to cover
        for (std::size_t entry = 1; entry <= n; ++entry) {
            const leaf_span run = fenwick_covers(fenwick_index{entry});
            std::int64_t sum = 0;
            for (std::size_t i = run.first; i < run.first + run.count; ++i)
                sum += values[i];
            ASSERT_EQ(run.first + run.count, entry);
            ASSERT_EQ(tree[entry], sum) << n << ' ' << entry;
        }
    }
}

TEST(BitsTreeIndex, SegmentNodesCoverEveryRangeExactlyAndInOrder)
{
    for (std::size_t n = 1; n <= 70; ++n) {
        // Each node holds the letters of its leaves in order: joining is not commutative, so order shows
        std::vector<std::string> tree(2 * n);
        for (std::size_t p = 0; p < n; ++p)
            tree[segment_leaf(n, p).value] = std::string(1, static_cast<char>('!' + p));
        for (std::size_t i = n - 1; i >= 1; --i)
            tree[i] = tree[left(segment_index{i}).value] + tree[right(segment_index{i}).value];
        for (std::size_t first = 0; first <= n; ++first)
            for (std::size_t last = first; last <= n; ++last) {
                std::string joined, expected;
                std::size_t nodes = 0;
                for_each_segment_node(n, first, last, [&](segment_index at) {
                    joined += tree[at.value];
                    ++nodes;
                });
                for (std::size_t p = first; p < last; ++p)
                    expected += static_cast<char>('!' + p);
                ASSERT_EQ(joined, expected) << n << ' ' << first << ' ' << last;
                ASSERT_LE(nodes, 2 * (ceil_log2(n) + 1)) << n << ' ' << first << ' ' << last;
            }
        for (std::size_t i = 2; i < 2 * n; ++i) {
            ASSERT_EQ(parent(segment_index{i}).value, i / 2);
            ASSERT_EQ(sibling(sibling(segment_index{i})), segment_index{i});
            ASSERT_EQ(parent(sibling(segment_index{i})), parent(segment_index{i}));
            ASSERT_EQ(is_leaf(segment_index{i}, n), i >= n);
        }
    }
    // A large tree: sums of random ranges
    snicholls::stats::wyrand g(74);
    const std::size_t n = 3001;
    std::vector<std::uint64_t> tree(2 * n);
    for (std::size_t p = 0; p < n; ++p)
        tree[segment_leaf(n, p).value] = g() >> 8;
    for (std::size_t i = n - 1; i >= 1; --i)
        tree[i] = tree[2 * i] + tree[2 * i + 1];
    for (int i = 0; i < 3000; ++i) {
        std::size_t first = g() % (n + 1), last = g() % (n + 1);
        if (first > last)
            std::swap(first, last);
        std::uint64_t sum = 0, expected = 0;
        for_each_segment_node(n, first, last, [&](segment_index at) { sum += tree[at.value]; });
        for (std::size_t p = first; p < last; ++p)
            expected += tree[n + p];
        ASSERT_EQ(sum, expected) << first << ' ' << last;
    }
}

} // namespace
