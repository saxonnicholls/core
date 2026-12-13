//
//  tree_index_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/bits/tree_index.hpp>: the index arithmetic of each layout, running sums in a binary
//  indexed tree, a range maximum in a segment tree, and a search of a level-order array. Exits non-zero if any figure
//  is not the one documented.
//

#include <snicholls/core/bits/tree_index.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace {

using namespace snicholls::bits;

//! [heap]
// Level order: node 11 is at depth 3, reached from the root by right, left, left
constexpr heap_index node{11};
static_assert(parent(node) == heap_index{5} && left(node) == heap_index{23} && right(node) == heap_index{24} && sibling(node) == heap_index{12});
static_assert(depth(node) == 3 && level_first(3) == heap_index{7} && level_last(3) == heap_index{14} && is_leaf(node, 15) && !is_root(node));
static_assert(ancestor(node, 2) == heap_index{2} && lowest_common_ancestor(node, heap_index{13}) == heap_index{2});
static_assert(to_root_path(node) == root_path{0b001, 3} && from_root_path(root_path{0b001, 3}) == node);

// Four children to a node
static_assert(child(kary_index<4>{1}, 2) == kary_index<4>{7} && parent(kary_index<4>{7}) == kary_index<4>{1} && child_number(kary_index<4>{7}) == 2);
static_assert(depth(kary_index<4>{7}) == 2 && kary_level_first<4>(2) == kary_index<4>{5} && is_leaf(kary_index<4>{7}, 21));

// In order: seven nodes numbered left to right, the root in the middle, the leaves at the even indices
static_assert(inorder_root(3) == inorder_index{3} && height(inorder_index{3}) == 2 && left(inorder_index{3}) == inorder_index{1});
static_assert(right(inorder_index{3}) == inorder_index{5} && parent(inorder_index{4}) == inorder_index{5} && is_leaf(inorder_leaf(2)));
static_assert(leaves_under(inorder_index{5}) == leaf_span{2, 2} && lowest_common_ancestor(inorder_index{0}, inorder_index{4}) == inorder_index{3});
static_assert(to_inorder(heap_index{2}, 3) == inorder_index{5} && to_heap(inorder_index{5}, 3) == heap_index{2});

// An index of one layout is not an index of another: parent(heap_index) and parent(inorder_index) are different functions
//! [heap]

//! [fenwick]
constexpr std::array<int, 8> values{3, 1, 4, 1, 5, 9, 2, 6};

// A binary indexed tree: adding a value walks up by the lowest set bit, a running sum walks down by it
constexpr int sum_of_first_six = [] {
    std::array<int, 9> tree{};   // entries are counted from 1
    for (std::size_t i = 0; i < values.size(); ++i)
        for (fenwick_index at{i + 1}; at.value <= values.size(); at = next_update(at))
            tree[at.value] += values[i];
    int sum = 0;
    for (fenwick_index at{6}; at.value != 0; at = next_query(at))
        sum += tree[at.value];
    return sum;
}();
static_assert(sum_of_first_six == 23 && fenwick_covers(fenwick_index{6}) == leaf_span{4, 2});

// A segment tree: the largest of elements 2, 3, 4 and 5 from the two nodes that cover them
constexpr int largest_of_middle = [] {
    std::array<int, 16> tree{};
    for (std::size_t p = 0; p < 8; ++p)
        tree[segment_leaf(8, p).value] = values[p];
    for (std::size_t i = 7; i >= 1; --i)
        tree[i] = tree[left(segment_index{i}).value] > tree[right(segment_index{i}).value] ? tree[left(segment_index{i}).value] : tree[right(segment_index{i}).value];
    int best = 0;
    for_each_segment_node(8, 2, 6, [&](segment_index at) { best = tree[at.value] > best ? tree[at.value] : best; });
    return best;
}();
static_assert(largest_of_middle == 9 && parent(segment_leaf(8, 3)) == segment_index{5} && sibling(segment_index{10}) == segment_index{11} && is_leaf(segment_index{8}, 8));
//! [fenwick]

} // namespace

int main()
{
    std::printf("snicholls-core tree index demo\n");
    bool ok = true;

    // Fifteen sorted numbers laid out in level order: the in-order index of each heap position says which goes there
    std::array<int, 15> sorted{}, level_order{};
    for (std::size_t i = 0; i < 15; ++i)
        sorted[i] = static_cast<int>(10 * (i + 1));
    for (std::size_t i = 0; i < 15; ++i)
        level_order[i] = sorted[to_inorder(heap_index{i}, 4).value];
    std::printf("  10..150 in level order:");
    for (const int v : level_order)
        std::printf(" %d", v);
    std::printf("\n");
    ok = ok && level_order[0] == 80 && level_order[1] == 40 && level_order[2] == 120 && level_order[14] == 150;

    // A search walks left or right from the root: no pointers, and the first levels share a cache line
    unsigned found = 0, comparisons = 0;
    for (int wanted = 5; wanted <= 155; wanted += 5) {
        heap_index at{0};
        while (at.value < level_order.size() && level_order[at.value] != wanted) {
            at = wanted < level_order[at.value] ? left(at) : right(at);
            ++comparisons;
        }
        if (at.value < level_order.size()) {
            ++found;
            ok = ok && comparisons != 0 && depth(at) <= 3 && to_root_path(at).depth == depth(at);
        }
    }
    std::printf("  searching for 5, 10, ..., 155: %u found, %u steps down in all\n", found, comparisons);
    ok = ok && found == 15 && sum_of_first_six == 23 && largest_of_middle == 9 && node.value == 11;

    std::printf(ok ? "tree index demo: ok\n" : "tree index demo: FAILED\n");
    return ok ? 0 : 1;
}
