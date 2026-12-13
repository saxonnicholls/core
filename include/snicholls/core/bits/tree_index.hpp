//
//  tree_index.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief Trees that live in an array and are walked by arithmetic on an index: `bits::heap_index`, `kary_index`, `inorder_index`, `fenwick_index`, `segment_index`, `root_path`.
/// \ingroup core
///
/// **Overview.** A tree whose shape is fixed needs no pointers and no allocation: its nodes are the elements of one
/// array, and a node's parent and children are found from its index with a shift, an add or the lowest set bit.
/// This header is that arithmetic for the usual layouts, and nothing else: no storage, no values.
///
/// Each layout has its own index type, so an index of one cannot be used where another is wanted, and `parent`,
/// `left` and `right` mean the right thing for each:
///
/// - `heap_index`: level order, the root at 0, the children of `i` at `2i + 1` and `2i + 2` (a binary heap, an
///   Eytzinger-ordered search array). `depth`, `level_first`, `level_last`, `sibling`, `ancestor`, `is_leaf`, and
///   `lowest_common_ancestor` in O(1).
/// - `kary_index<K>`: the same with `K` children to a node.
/// - `inorder_index`: a perfect binary tree numbered left to right as it is drawn, so the leaves are the even
///   indices and a node's height is the number of trailing ones of its index. A tree of this layout grows by
///   appending, and the leaves under a node are a contiguous run (`leaves_under`).
/// - `fenwick_index`: the steps of a binary indexed tree, counted from 1: `next_update` and `next_query` add and
///   remove the lowest set bit, and `fenwick_covers` is the run of elements an entry sums.
/// - `segment_index`: a bottom-up segment tree over `n` leaves, the root at 1 and leaf `p` at `n + p`;
///   `for_each_segment_node` visits the O(log n) nodes that exactly cover a range of leaves, left to right.
/// - `root_path`: the way from the root to a node as a word of turns, `to_root_path` and `from_root_path`.
///
/// \snippet bits/tree_index_demo.cpp heap
///
/// \snippet bits/tree_index_demo.cpp fenwick
///
/// **Relationships.** `bits/bits.hpp`, `bits/reverse.hpp`; `meta/type_tree.hpp` is the shape of a tree of types
/// and has no index arithmetic. Group: \ref core.
///
/// **Guarantees.** `constexpr`, `noexcept`, no allocation. Everything is O(1) except `depth` of a `kary_index`
/// (one step for each level) and `for_each_segment_node` (O(log n) calls). Index types are the size of a
/// `std::size_t` and trivially copyable.
///
/// **Errors.** None. Asking for the parent of a root, or a child of a leaf of an in-order tree, is a precondition
/// violation with an unspecified result.
///
/// **Performance.** Not benchmarked.
///
/// **Tests and demos.** `tests/bits/tree_index_test.cpp` (every index of trees of up to 4,095 nodes against a tree
/// built with pointers), `demos/bits/tree_index_demo.cpp`.
///
/// **Dependencies.** `bits/bits.hpp`, `bits/reverse.hpp`; `<array>`, `<compare>`, `<cstddef>`, `<cstdint>`.
///
/// **Known issues.** `for_each_segment_node` is for the bottom-up tree with the root at 1; when `n` is not a power
/// of two that tree is still right for range queries, but node 1 is then not the whole range.
///
/// **Status.** Experimental; new, not yet released.

#ifndef snicholls_core_bits_tree_index_hpp
#define snicholls_core_bits_tree_index_hpp

#include <snicholls/core/bits/bits.hpp>
#include <snicholls/core/bits/reverse.hpp>

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>

namespace snicholls::bits {

    // ---- level order ------------------------------------------------------------------------------------------------

    /// \brief A node of a binary tree in level order: the root is 0, the children of `i` are `2i + 1` and `2i + 2`.
    /// \ingroup core
    struct heap_index {
        std::size_t value{};   ///< The position in the array.
        /// \brief Ordered as the positions are: by level, then left to right.
        friend constexpr auto operator<=>(const heap_index&, const heap_index&) noexcept = default;
    };

    /// \brief Whether `i` is the root.
    /// \ingroup core
    /// \param i The node.
    /// \return `true` for index 0.
    [[nodiscard]] constexpr bool is_root(heap_index i) noexcept { return i.value == 0; }

    /// \brief The parent of `i`.
    /// \ingroup core
    /// \param i The node, not the root.
    /// \return Its parent.
    [[nodiscard]] constexpr heap_index parent(heap_index i) noexcept { return {(i.value - 1) / 2}; }

    /// \brief The left child of `i`.
    /// \ingroup core
    /// \param i The node.
    /// \return Its left child, which may be beyond the tree's size.
    [[nodiscard]] constexpr heap_index left(heap_index i) noexcept { return {2 * i.value + 1}; }

    /// \brief The right child of `i`.
    /// \ingroup core
    /// \param i The node.
    /// \return Its right child, which may be beyond the tree's size.
    [[nodiscard]] constexpr heap_index right(heap_index i) noexcept { return {2 * i.value + 2}; }

    /// \brief The other child of the parent of `i`.
    /// \ingroup core
    /// \param i The node, not the root.
    /// \return Its sibling.
    [[nodiscard]] constexpr heap_index sibling(heap_index i) noexcept { return {((i.value - 1) ^ std::size_t{1}) + 1}; }

    /// \brief The number of edges from the root to `i`.
    /// \ingroup core
    /// \param i The node.
    /// \return Its depth; 0 for the root.
    [[nodiscard]] constexpr unsigned depth(heap_index i) noexcept { return floor_log2(i.value + 1); }

    /// \brief The ancestor of `i` a number of generations up.
    /// \ingroup core
    /// \param i           The node.
    /// \param generations How far up, at most `depth(i)`; 0 is `i` itself.
    /// \return The ancestor.
    [[nodiscard]] constexpr heap_index ancestor(heap_index i, unsigned generations) noexcept
    {
        return {shift_right(i.value + 1, generations) - 1};
    }

    /// \brief The leftmost node at a depth.
    /// \ingroup core
    /// \param d The depth.
    /// \return The first index of that level.
    [[nodiscard]] constexpr heap_index level_first(unsigned d) noexcept { return {low_mask<std::size_t>(d).bits}; }

    /// \brief The rightmost node at a depth.
    /// \ingroup core
    /// \param d The depth.
    /// \return The last index of that level.
    [[nodiscard]] constexpr heap_index level_last(unsigned d) noexcept { return {2 * low_mask<std::size_t>(d).bits}; }

    /// \brief Whether `i` has no child in a tree of `size` nodes.
    /// \ingroup core
    /// \param i    The node, below `size`.
    /// \param size The number of nodes in the array.
    /// \return `true` if its left child is beyond the array.
    [[nodiscard]] constexpr bool is_leaf(heap_index i, std::size_t size) noexcept { return 2 * i.value + 1 >= size; }

    /// \brief The deepest node that is an ancestor of both `a` and `b` (a node is its own ancestor).
    /// \ingroup core
    /// \param a One node.
    /// \param b The other.
    /// \return Their lowest common ancestor.
    [[nodiscard]] constexpr heap_index lowest_common_ancestor(heap_index a, heap_index b) noexcept
    {
        // Counted from 1, a node's number is a 1 followed by the turns from the root: bring both to the same depth,
        // then drop the turns from the first one in which they differ
        std::size_t x = a.value + 1, y = b.value + 1;
        const unsigned dx = floor_log2(x), dy = floor_log2(y);
        if (dx > dy)
            x >>= dx - dy;
        else
            y >>= dy - dx;
        const std::size_t differ = x ^ y;
        return {shift_right(x, differ == 0 ? 0u : floor_log2(differ) + 1) - 1};
    }

    /// \brief The way from the root to a node: one turn for each level.
    /// \ingroup core
    struct root_path {
        std::uint64_t turns{};   ///< Bit `t` is the turn taken at depth `t`: 0 left, 1 right. Bit 0 is the turn at the root.
        unsigned depth{};        ///< The number of turns.
        /// \brief Equal when the members are.
        friend constexpr bool operator==(const root_path&, const root_path&) noexcept = default;
    };

    /// \brief The turns from the root to `i`.
    /// \ingroup core
    /// \param i The node.
    /// \return Its path; empty for the root.
    [[nodiscard]] constexpr root_path to_root_path(heap_index i) noexcept
    {
        const std::uint64_t v = std::uint64_t{i.value} + 1;
        const unsigned d = floor_log2(v);
        return {reverse_low(v, d), d};
    }

    /// \brief The node reached from the root by a path.
    /// \ingroup core
    /// \param p The path.
    /// \return The node.
    [[nodiscard]] constexpr heap_index from_root_path(root_path p) noexcept
    {
        return {static_cast<std::size_t>((shift_left(std::uint64_t{1}, p.depth) | reverse_low(p.turns, p.depth)) - 1)};
    }

    /// \brief A node of a tree with `K` children to a node, in level order: the children of `i` are `K * i + 1` to `K * i + K`.
    /// \ingroup core
    /// \tparam K The number of children, at least 2.
    template <std::size_t K>
        requires(K >= 2)
    struct kary_index {
        std::size_t value{};   ///< The position in the array.
        /// \brief Ordered as the positions are.
        friend constexpr auto operator<=>(const kary_index&, const kary_index&) noexcept = default;
    };

    /// \brief The parent of `i`.
    /// \ingroup core
    /// \tparam K The number of children to a node.
    /// \param i The node, not the root.
    /// \return Its parent.
    template <std::size_t K>
    [[nodiscard]] constexpr kary_index<K> parent(kary_index<K> i) noexcept
    {
        return {(i.value - 1) / K};
    }

    /// \brief A child of `i`.
    /// \ingroup core
    /// \tparam K The number of children to a node.
    /// \param i     The node.
    /// \param which Which child, below `K`, from the left.
    /// \return The child, which may be beyond the tree's size.
    template <std::size_t K>
    [[nodiscard]] constexpr kary_index<K> child(kary_index<K> i, std::size_t which) noexcept
    {
        return {K * i.value + 1 + which};
    }

    /// \brief Which child of its parent `i` is.
    /// \ingroup core
    /// \tparam K The number of children to a node.
    /// \param i The node, not the root.
    /// \return Its place among its siblings, from 0 at the left.
    template <std::size_t K>
    [[nodiscard]] constexpr std::size_t child_number(kary_index<K> i) noexcept
    {
        return (i.value - 1) % K;
    }

    /// \brief The leftmost node at a depth.
    /// \ingroup core
    /// \tparam K The number of children to a node.
    /// \param d The depth.
    /// \return The first index of that level: `(K^d - 1) / (K - 1)`.
    template <std::size_t K>
    [[nodiscard]] constexpr kary_index<K> kary_level_first(unsigned d) noexcept
    {
        std::size_t first = 0;
        for (unsigned level = 0; level < d; ++level)
            first = first * K + 1;
        return {first};
    }

    /// \brief The number of edges from the root to `i`.
    /// \ingroup core
    /// \tparam K The number of children to a node.
    /// \param i The node.
    /// \return Its depth.
    template <std::size_t K>
    [[nodiscard]] constexpr unsigned depth(kary_index<K> i) noexcept
    {
        unsigned d = 0;
        for (std::size_t v = i.value; v != 0; v = (v - 1) / K)
            ++d;
        return d;
    }

    /// \brief Whether `i` has no child in a tree of `size` nodes.
    /// \ingroup core
    /// \tparam K The number of children to a node.
    /// \param i    The node, below `size`.
    /// \param size The number of nodes in the array.
    /// \return `true` if its first child is beyond the array.
    template <std::size_t K>
    [[nodiscard]] constexpr bool is_leaf(kary_index<K> i, std::size_t size) noexcept
    {
        return K * i.value + 1 >= size;
    }

    // ---- in order ---------------------------------------------------------------------------------------------------

    /// \brief A node of a perfect binary tree numbered left to right from 0: leaves are the even indices.
    /// \ingroup core
    struct inorder_index {
        std::size_t value{};   ///< The position in the array.
        /// \brief Ordered left to right.
        friend constexpr auto operator<=>(const inorder_index&, const inorder_index&) noexcept = default;
    };

    /// \brief A run of leaves, numbered from 0 at the left.
    /// \ingroup core
    struct leaf_span {
        std::size_t first{};   ///< The leftmost leaf.
        std::size_t count{};   ///< How many.
        /// \brief Equal when the members are.
        friend constexpr bool operator==(const leaf_span&, const leaf_span&) noexcept = default;
    };

    /// \brief The height of `i` above the leaves: the number of trailing ones of its index.
    /// \ingroup core
    /// \param i The node.
    /// \return 0 for a leaf.
    [[nodiscard]] constexpr unsigned height(inorder_index i) noexcept { return trailing_ones(i.value); }

    /// \brief Whether `i` is a leaf.
    /// \ingroup core
    /// \param i The node.
    /// \return `true` for an even index.
    [[nodiscard]] constexpr bool is_leaf(inorder_index i) noexcept { return (i.value & 1u) == 0; }

    /// \brief The node of leaf number `k`.
    /// \ingroup core
    /// \param k The leaf, counted from 0 at the left.
    /// \return Its index, `2k`.
    [[nodiscard]] constexpr inorder_index inorder_leaf(std::size_t k) noexcept { return {2 * k}; }

    /// \brief The root of the perfect tree with `levels` levels (`2^levels - 1` nodes).
    /// \ingroup core
    /// \param levels The number of levels, at least 1.
    /// \return The middle index.
    [[nodiscard]] constexpr inorder_index inorder_root(unsigned levels) noexcept { return {low_mask<std::size_t>(levels - 1).bits}; }

    /// \brief The parent of `i`.
    /// \ingroup core
    /// \param i The node; in a tree of a given size, not its root.
    /// \return Its parent.
    [[nodiscard]] constexpr inorder_index parent(inorder_index i) noexcept
    {
        // The parent is one height up: set the bit at this height, clear the one above it
        const unsigned h = height(i);
        return {clear(set(i.value, bit_index{h}), bit_index{h + 1})};
    }

    /// \brief The left child of `i`.
    /// \ingroup core
    /// \param i The node, not a leaf.
    /// \return Its left child.
    [[nodiscard]] constexpr inorder_index left(inorder_index i) noexcept { return {i.value - (std::size_t{1} << (height(i) - 1))}; }

    /// \brief The right child of `i`.
    /// \ingroup core
    /// \param i The node, not a leaf.
    /// \return Its right child.
    [[nodiscard]] constexpr inorder_index right(inorder_index i) noexcept { return {i.value + (std::size_t{1} << (height(i) - 1))}; }

    /// \brief The leaves in the subtree of `i`: a contiguous run.
    /// \ingroup core
    /// \param i The node.
    /// \return The run; one leaf for a leaf.
    [[nodiscard]] constexpr leaf_span leaves_under(inorder_index i) noexcept
    {
        const std::size_t width = std::size_t{1} << height(i);
        return {(i.value + 1 - width) / 2, width};
    }

    /// \brief The deepest node that is an ancestor of both `a` and `b` (a node is its own ancestor).
    /// \ingroup core
    /// \param a One node.
    /// \param b The other.
    /// \return Their lowest common ancestor: the highest node between them.
    [[nodiscard]] constexpr inorder_index lowest_common_ancestor(inorder_index a, inorder_index b) noexcept
    {
        // Counted from 1, height is the number of trailing zeros. Between x and y, the number with the most is x
        // itself, or y with everything below the top bit in which they differ cleared.
        const std::size_t x = (a.value < b.value ? a.value : b.value) + 1, y = (a.value < b.value ? b.value : a.value) + 1;
        if (x == y)
            return a;
        const unsigned top = floor_log2(x ^ y);
        return {(trailing_zeros(x) > top ? x : (y >> top) << top) - 1};
    }

    /// \brief The in-order index of a level-order node, in the perfect tree with `levels` levels.
    /// \ingroup core
    /// \param i      The node in level order.
    /// \param levels The number of levels of the tree.
    /// \return The same node in the in-order layout.
    [[nodiscard]] constexpr inorder_index to_inorder(heap_index i, unsigned levels) noexcept
    {
        const unsigned d = depth(i), h = levels - 1 - d;
        const std::size_t across = i.value - level_first(d).value;
        return {((2 * across + 1) << h) - 1};
    }

    /// \brief The level-order index of an in-order node, in the perfect tree with `levels` levels.
    /// \ingroup core
    /// \param i      The node in the in-order layout.
    /// \param levels The number of levels of the tree.
    /// \return The same node in level order.
    [[nodiscard]] constexpr heap_index to_heap(inorder_index i, unsigned levels) noexcept
    {
        const unsigned h = height(i), d = levels - 1 - h;
        return {level_first(d).value + ((i.value + 1) >> (h + 1))};
    }

    // ---- binary indexed (Fenwick) tree ------------------------------------------------------------------------------

    /// \brief An entry of a binary indexed tree, counted from 1; 0 is "no entry", where a query stops.
    /// \ingroup core
    struct fenwick_index {
        std::size_t value{};   ///< The entry, from 1.
        /// \brief Ordered as the entries are.
        friend constexpr auto operator<=>(const fenwick_index&, const fenwick_index&) noexcept = default;
    };

    /// \brief The next entry to change when the element at `i` changes: `i` plus its lowest set bit.
    /// \ingroup core
    /// \param i The entry, not zero.
    /// \return The next entry; stop when it is beyond the tree's size.
    [[nodiscard]] constexpr fenwick_index next_update(fenwick_index i) noexcept { return {i.value + lowest_set(i.value)}; }

    /// \brief The next entry to add when summing the elements up to `i`: `i` less its lowest set bit.
    /// \ingroup core
    /// \param i The entry.
    /// \return The next entry; zero when the sum is complete.
    [[nodiscard]] constexpr fenwick_index next_query(fenwick_index i) noexcept { return {clear_lowest_set(i.value)}; }

    /// \brief The elements entry `i` sums, as positions counted from 0.
    /// \ingroup core
    /// \param i The entry, not zero.
    /// \return The run that ends at element `i - 1` and is as long as the lowest set bit of `i`.
    [[nodiscard]] constexpr leaf_span fenwick_covers(fenwick_index i) noexcept
    {
        return {clear_lowest_set(i.value), lowest_set(i.value)};
    }

    // ---- bottom-up segment tree -------------------------------------------------------------------------------------

    /// \brief A node of a bottom-up segment tree over `n` leaves: the root is 1, leaf `p` is `n + p`, the children of `i` are `2i` and `2i + 1`.
    /// \ingroup core
    struct segment_index {
        std::size_t value{};   ///< The position in an array of `2n` entries; entry 0 is unused.
        /// \brief Ordered as the positions are.
        friend constexpr auto operator<=>(const segment_index&, const segment_index&) noexcept = default;
    };

    /// \brief The node of a leaf.
    /// \ingroup core
    /// \param n        The number of leaves.
    /// \param position The leaf, below `n`.
    /// \return Its node.
    [[nodiscard]] constexpr segment_index segment_leaf(std::size_t n, std::size_t position) noexcept { return {n + position}; }

    /// \brief The parent of `i`.
    /// \ingroup core
    /// \param i The node, not the root.
    /// \return Its parent.
    [[nodiscard]] constexpr segment_index parent(segment_index i) noexcept { return {i.value / 2}; }

    /// \brief The left child of `i`.
    /// \ingroup core
    /// \param i The node, not a leaf.
    /// \return Its left child.
    [[nodiscard]] constexpr segment_index left(segment_index i) noexcept { return {2 * i.value}; }

    /// \brief The right child of `i`.
    /// \ingroup core
    /// \param i The node, not a leaf.
    /// \return Its right child.
    [[nodiscard]] constexpr segment_index right(segment_index i) noexcept { return {2 * i.value + 1}; }

    /// \brief The other child of the parent of `i`.
    /// \ingroup core
    /// \param i The node, not the root.
    /// \return Its sibling.
    [[nodiscard]] constexpr segment_index sibling(segment_index i) noexcept { return {i.value ^ std::size_t{1}}; }

    /// \brief Whether `i` is a leaf of the tree over `n` leaves.
    /// \ingroup core
    /// \param i The node.
    /// \param n The number of leaves.
    /// \return `true` for the nodes from `n` up.
    [[nodiscard]] constexpr bool is_leaf(segment_index i, std::size_t n) noexcept { return i.value >= n; }

    /// \brief Call `f(node)` for the nodes whose leaves are exactly the leaves from `first` up to, not including, `last`.
    ///
    /// There are at most `2 * log2(n)` of them, and they are visited from the leftmost leaves to the rightmost, so
    /// the values of the nodes can be combined in order by an operation that does not commute.
    /// \ingroup core
    /// \tparam F The callable's type.
    /// \param n     The number of leaves.
    /// \param first The first leaf of the range.
    /// \param last  One past its last leaf, at most `n`.
    /// \param f     Called as `f(segment_index)`.
    template <typename F>
    constexpr void for_each_segment_node(std::size_t n, std::size_t first, std::size_t last, F&& f) noexcept(noexcept(f(segment_index{})))
    {
        // Walk both boundaries up the tree. A left boundary that is a right child is a whole node of the cover, and
        // so is the left sibling of a right boundary that is a right child; the latter are met right to left, so
        // they wait in a stack.
        std::array<std::size_t, 64> waiting{};
        std::size_t held = 0;
        for (std::size_t lo = first + n, hi = last + n; lo < hi; lo /= 2, hi /= 2) {
            if ((lo & 1u) != 0)
                f(segment_index{lo++});
            if ((hi & 1u) != 0)
                waiting[held++] = --hi;
        }
        while (held != 0)
            f(segment_index{waiting[--held]});
    }

} // namespace snicholls::bits

#endif /* snicholls_core_bits_tree_index_hpp */
