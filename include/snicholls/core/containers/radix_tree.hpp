//
//  radix_tree.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::containers::radix_tree<Key, Value>`: sequences of keys stored as a compressed trie, a value for every key, with longest-prefix match, locking of the paths in use and eviction of the least recently used leaves: the prefix cache of an inference server.
/// \ingroup core
///
/// **Overview.** An inference server sees the same prefixes again and again: a system prompt, the earlier turns of a
/// chat, a few-shot block. Each token of a prefix has keys and values in the KV cache, and recomputing them is the
/// prompt's whole cost. A radix tree over token sequences remembers which slot holds each cached token, so a new
/// request starts from its longest cached prefix (SGLang's RadixAttention, Zheng et al., 2024). Each edge holds a run
/// of keys and their values, so a chain without branches is one node.
///
/// - `insert(keys, values)` stores a sequence and a value per key; a prefix already present keeps its values, and the
///   return value says how long it was, so the caller frees its own copies of those.
/// - `match(keys, values)` finds the longest stored prefix, writes its values, and returns its length and the node
///   that ends exactly there (an edge is split if the match ends inside it).
/// - `lock(node)` / `unlock(node)` pin the path from a node to the root while a request reads it; `evict(n, on_free)`
///   frees at least `n` values from unlocked leaves, least recently used first, calling `on_free` with each run.
///
/// The keys need `<` and `==` (token ids); the values are anything copyable (KV slot numbers). Recency is a logical
/// clock the tree advances on each `insert` and `match`: core reads no clock.
///
/// \snippet containers/radix_tree_demo.cpp radix_tree
///
/// **Relationships.** `ml/kv_cells.hpp` holds what each slot of the cache contains; this tree says which slots hold a
/// token sequence. `ml/token_trie.hpp` is the fixed, allocation-free trie over a vocabulary's bytes; this one changes at
/// run time. Group: \ref core.
///
/// **Implementations.** One: nodes in one vector with a free list, the children of a node sorted by their first key
/// (a binary search a branch), the eviction order a heap built on demand.
///
/// **Guarantees.** `constexpr` (C++20's transient allocation: a tree can be built and used in a constant expression).
/// Not thread-safe. Basic exception safety: a `bad_alloc` from `match` or `insert` leaves a valid tree holding the same
/// sequences (an edge may have been split); from `evict`, a valid tree with the leaves freed so far gone. Shrinking an
/// edge in a split moves its keys and values, so they should not throw on move (token ids and slot numbers do not). Node ids
/// stay valid until the node is evicted; `match` and `insert` may split an edge, after which a locked node id still
/// names the node ending where it did and the lock still covers the whole path. Complexity, `L` the keys given and
/// `b` the branching: `match` and `insert` O(L log b) plus a copy of the keys inserted; `evict` O(n log n) in the
/// leaves.
///
/// **Errors.** Preconditions, asserted: `values` the size of `keys` in `insert`, empty or at least that size in
/// `match`; `unlock` only of a locked node. Allocation failure throws `std::bad_alloc`.
///
/// **Performance.** `benchmarks/containers/radix_tree_benchmark.cpp` (Release, Apple clang 17, Xeon W-3245,
/// 2026-12-21, one thread on a loaded machine): 1,024 conversations of 768 tokens sharing 64 system prompts, each query
/// 384 cached tokens and a new turn of 64; `match` answers 2.7 million queries/s against 0.35 million for a node per
/// token with a `std::map` of children (llama.cpp's `naive_trie` over token ids), about 7.8 times faster: a branch is
/// one binary search and then a run of contiguous keys compared in place.
///
/// **Tests and demos.** `tests/containers/radix_tree_test.cpp` (against a brute-force list of stored sequences on random
/// inserts, matches and evictions; splits; locks; compile-time use), `demos/containers/radix_tree_demo.cpp`.
///
/// **Dependencies.** `<algorithm>`, `<cassert>`, `<cstddef>`, `<cstdint>`, `<span>`, `<utility>`, `<vector>`.
///
/// **Known issues.** Eviction frees whole leaves, so it may free more than asked for. SGLang's page size (keys matched
/// in blocks of a page) is the caller's: insert and match whole pages.
///
/// **Status.** Experimental, new in 0.50.0.

#ifndef snicholls_core_containers_radix_tree_hpp
#define snicholls_core_containers_radix_tree_hpp

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace snicholls::containers
{

/// \brief Sequences of keys as a compressed trie, a value per key, with longest-prefix match, locks and LRU eviction.
/// \ingroup core
/// \tparam Key The sequence's element (a token id): copyable, with `<` and `==`.
/// \tparam Value What is stored for each key (a KV slot): copyable.
template <typename Key, typename Value>
class radix_tree
{
public:
    /// \brief A node's number. The root is `root`; ids of evicted nodes are reused.
    using node_id = std::uint32_t;

    /// \brief The root: the empty sequence.
    static constexpr node_id root = 0;

    /// \brief What `match` found.
    struct match_result
    {
        std::size_t length = 0;   ///< The keys matched: the longest stored prefix of the query.
        node_id node = root;      ///< The node ending exactly there (`root` if nothing matched): the one to `lock`.
    };

    /// \brief An empty tree.
    constexpr radix_tree() : nodes_(1) {}

    /// \brief Finds the longest stored prefix of `keys`, writes its values, and marks the path used.
    /// \param keys The query.
    /// \param values Filled with the matched keys' values; empty to skip, otherwise at least `keys.size()`.
    /// \return The length matched and the node ending there; an edge is split if the match ends inside it.
    constexpr match_result match(std::span<const Key> keys, std::span<Value> values = {})
    {
        assert(values.empty() || values.size() >= keys.size());
        const std::uint64_t now = ++clock_;
        node_id n = root;
        std::size_t at = 0;
        while (at < keys.size()) {
            const node_id c = child(n, keys[at]);
            if (c == none)
                break;
            const std::size_t k = common(c, keys.subspan(at));
            const node_id m = k < nodes_[c].keys.size() ? split(c, k) : c;
            if (!values.empty())
                std::copy_n(nodes_[m].values.begin(), k, values.begin() + std::ptrdiff_t(at));
            nodes_[m].last_use = now;
            n = m;
            at += k;
            if (m != c)
                break;
        }
        return {at, n};
    }

    /// \brief Stores `keys` with a value per key. Where a prefix is already stored, its values are kept.
    /// \param keys The sequence.
    /// \param values One per key.
    /// \return The length of the prefix that was already stored: `values[0, return)` were not taken.
    constexpr std::size_t insert(std::span<const Key> keys, std::span<const Value> values)
    {
        assert(values.size() == keys.size());
        const auto found = match(keys);
        if (found.length < keys.size()) {
            // Everything that can throw happens before the tree changes
            node leaf;
            leaf.keys.assign(keys.begin() + std::ptrdiff_t(found.length), keys.end());
            leaf.values.assign(values.begin() + std::ptrdiff_t(found.length), values.end());
            leaf.parent = found.node;
            leaf.last_use = clock_;
            auto& siblings = nodes_[found.node].children;
            siblings.reserve(siblings.size() + 1);   // survives a move of nodes_: the vector moves with its node
            const Key first = leaf.keys.front();
            const node_id n = allocate(std::move(leaf));
            nodes_[found.node].children.insert(lower(found.node, first), n);   // reserved: no allocation
            size_ += keys.size() - found.length;
        }
        return found.length;
    }

    /// \brief Pins the path from `n` to the root: none of it is evicted until `unlock(n)`.
    /// \param n A node `match` returned.
    constexpr void lock(node_id n) noexcept
    {
        for (; n != root; n = nodes_[n].parent)
            ++nodes_[n].refs;
    }

    /// \brief Releases one `lock(n)`.
    /// \param n The node locked.
    constexpr void unlock(node_id n) noexcept
    {
        for (; n != root; n = nodes_[n].parent) {
            assert(nodes_[n].refs > 0);
            --nodes_[n].refs;
        }
    }

    /// \brief Frees at least `count` values, if that many are unlocked, from the leaves least recently used first.
    /// \tparam OnFree A callable `on_free(std::span<const Value>)`, called with each leaf's values before it goes.
    /// \param count The values to free.
    /// \param on_free Told what is freed (to return the KV slots to their pool).
    /// \return The values freed.
    template <typename OnFree>
    constexpr std::size_t evict(std::size_t count, OnFree&& on_free)
    {
        const auto later = [this](node_id a, node_id b) { return nodes_[a].last_use > nodes_[b].last_use; };
        std::vector<node_id> heap;
        for (node_id i = 1; i < nodes_.size(); ++i)
            if (evictable(i))
                heap.push_back(i);
        std::make_heap(heap.begin(), heap.end(), later);
        std::size_t freed = 0;
        while (freed < count && !heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), later);
            const node_id n = heap.back();
            heap.pop_back();
            const node_id p = nodes_[n].parent;
            on_free(std::span<const Value>(nodes_[n].values));
            freed += nodes_[n].values.size();
            size_ -= nodes_[n].values.size();
            detach(p, n);
            release(n);
            if (evictable(p)) {
                heap.push_back(p);
                std::push_heap(heap.begin(), heap.end(), later);
            }
        }
        return freed;
    }

    /// \brief The values stored: the sum of every edge's length.
    /// \return The number of keys stored, each with its value.
    [[nodiscard]] constexpr std::size_t size() const noexcept { return size_; }

    /// \brief Whether nothing is stored.
    /// \return `size() == 0`.
    [[nodiscard]] constexpr bool empty() const noexcept { return size_ == 0; }

    /// \brief The nodes in use, the root included.
    /// \return The count of live nodes.
    [[nodiscard]] constexpr std::size_t node_count() const noexcept { return nodes_.size() - free_.size(); }

    /// \brief The locks held on a node (its own and those of its descendants).
    /// \param n A live node.
    /// \return How many `lock` calls cover it.
    [[nodiscard]] constexpr std::uint32_t lock_count(node_id n) const noexcept { return nodes_[n].refs; }

    /// \brief The values that `evict` could free now: those of nodes no lock covers.
    /// \return Their number.
    [[nodiscard]] constexpr std::size_t evictable_size() const noexcept
    {
        std::size_t s = 0;
        for (node_id i = 1; i < nodes_.size(); ++i)
            if (nodes_[i].live && nodes_[i].refs == 0)
                s += nodes_[i].values.size();
        return s;
    }

private:
    static constexpr node_id none = ~node_id{0};

    struct node
    {
        std::vector<Key> keys;           // the edge from the parent
        std::vector<Value> values;       // one per key
        std::vector<node_id> children;   // sorted by their first key
        node_id parent = none;
        std::uint32_t refs = 0;
        std::uint64_t last_use = 0;
        bool live = true;
    };

    std::vector<node> nodes_;
    std::vector<node_id> free_;
    std::size_t size_ = 0;
    std::uint64_t clock_ = 0;

    constexpr auto lower(node_id n, const Key& k) const
    {
        const auto& ch = nodes_[n].children;
        return std::lower_bound(ch.begin(), ch.end(), k, [this](node_id c, const Key& key) { return nodes_[c].keys.front() < key; });
    }

    constexpr node_id child(node_id n, const Key& k) const
    {
        const auto it = lower(n, k);
        return it != nodes_[n].children.end() && nodes_[*it].keys.front() == k ? *it : none;
    }

    constexpr std::size_t common(node_id c, std::span<const Key> keys) const
    {
        const auto& e = nodes_[c].keys;
        const std::size_t n = std::min(e.size(), keys.size());
        std::size_t k = 0;
        while (k < n && e[k] == keys[k])
            ++k;
        return k;
    }

    constexpr bool evictable(node_id n) const
    {
        return n != root && nodes_[n].live && nodes_[n].refs == 0 && nodes_[n].children.empty();
    }

    // Takes a finished node: either the vector grows (strong guarantee) or a free slot is reused (no throw)
    constexpr node_id allocate(node&& made)
    {
        if (free_.empty()) {
            nodes_.push_back(std::move(made));
            return node_id(nodes_.size() - 1);
        }
        const node_id n = free_.back();
        free_.pop_back();
        nodes_[n] = std::move(made);
        return n;
    }

    constexpr void release(node_id n)
    {
        free_.push_back(n);   // the only step that can throw, first
        nodes_[n] = node{};
        nodes_[n].live = false;
    }

    constexpr void detach(node_id p, node_id c)
    {
        auto& ch = nodes_[p].children;
        ch.erase(std::find(ch.begin(), ch.end(), c));
    }

    // Splits c's edge after k keys: a new node takes the first k and becomes c's parent. Returns the new node.
    // Everything that can throw happens before the tree changes.
    constexpr node_id split(node_id c, std::size_t k)
    {
        node top;
        {
            const node& bottom = nodes_[c];
            top.keys.assign(bottom.keys.begin(), bottom.keys.begin() + std::ptrdiff_t(k));
            top.values.assign(bottom.values.begin(), bottom.values.begin() + std::ptrdiff_t(k));
            top.parent = bottom.parent;
            top.refs = bottom.refs;
            top.last_use = bottom.last_use;
            top.children.push_back(c);
        }
        const node_id m = allocate(std::move(top));   // may move nodes_: index from here on
        node& bottom = nodes_[c];
        bottom.keys.erase(bottom.keys.begin(), bottom.keys.begin() + std::ptrdiff_t(k));
        bottom.values.erase(bottom.values.begin(), bottom.values.begin() + std::ptrdiff_t(k));
        auto& siblings = nodes_[nodes_[m].parent].children;
        *std::find(siblings.begin(), siblings.end(), c) = m;   // same first key: the order holds
        bottom.parent = m;
        return m;
    }
};

} // namespace snicholls::containers

#endif // snicholls_core_containers_radix_tree_hpp
