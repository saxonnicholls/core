//
//  kv_history.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Per-key versions and history of a key-value store: what an audit trail, an optimistic update by version and a
//  "what did we know at sequence N" query need (a versioned PostgreSQL store, crtp's "versioned KV"). Drafted by crtp
//  for core 0.29.
//

/// \file
/// \brief The version and history capability of a store, static form: `kv_history<S>`, `kv_revision`.
/// \ingroup core
///
/// **Overview.** Every change to a key is a **revision**: the key's version (1, 2, 3, ... per key, never reused), the
/// store's `sequence()` after the call that made it, and the value, or a tombstone for an erase. A store with this
/// capability answers four more questions:
/// - `s.version_of(key) -> result<std::uint64_t, kv_errc>`: the key's latest version, `0` if it was never written
///   (an erased key keeps the version of its tombstone);
/// - `s.history(key, fn) -> result<std::size_t, kv_errc>`: `fn(const kv_revision&) -> continue?` over the key's
///   retained revisions in ascending version;
/// - `s.read_as_of(key, sequence, fn) -> result<bool, kv_errc>`: `fn(value)` with the value the key had once the call
///   that set the store's sequence to `sequence` (or the last before it) had completed; `false` if it was absent then;
/// - `s.compare_and_swap_version(key, expected_version, desired) -> result<bool, kv_errc>`: sets the key to `desired`
///   (or erases it, for `std::nullopt`) only when its version is exactly `expected_version` (`0`: never written).
///
/// `kv_version_of`, `kv_history_of` (a visitor returning `void` or `bool`), `kv_get_as_of` (a copy) and
/// `kv_compare_and_swap_version` take any one-byte sequence as the key.
///
/// Use it for audit history, optimistic concurrency by version (a client that read version 7 writes only if it is
/// still 7), and point-in-time reads. Value CAS stays `kv_cas` (`concepts/kv_cas.hpp`): it compares bytes, this
/// compares versions, which also detects an ABA change (A, then B, then A again). Do not use it as a cache or a
/// changefeed: the history is per key, and nothing here lists the keys that changed since a sequence.
///
/// **Relationships.** A capability of a `kv_writable` store (`concepts/key_value_store.hpp`), as `kv_cas` and
/// `kv_health` are: the concept names only its four operations, and the history is of that store's writes (the kit
/// requires both). The virtual twin is `kv_history_interface` (`interfaces/kv_history.hpp`), which models this concept,
/// and `kv_history_adapter` puts any model behind it; the reference is `reference_kv_history_store`
/// (`interfaces/kv_history_reference.hpp`); the kit is `run_kv_history_conformance`
/// (`interfaces/kv_history_conformance.hpp`). \see kv_cas, key_value_store. Group: \ref core.
///
/// **Implementations / variants.** In core, `reference_kv_history_store` (keeps every revision unless asked to prune).
/// Above core: crtp's SQL store (a revisions table written in the same transaction as the value), RocksDB (a revision
/// column family).
///
/// **Guarantees.** Every implementation promises, and the kit checks:
/// - **One revision per change:** each `put` (the same value again included), successful `insert`, `erase` of a
///   present key, swap and batch write that changes a key adds exactly one revision, with version = previous + 1.
///   Calls that change nothing add none and do not move the sequence: an erase of an absent key, a refused insert or
///   swap, an `erase_range` that matches nothing, a failed batch.
/// - **Sequence:** a revision's `sequence` is the store's `sequence()` after the call that made it; the writes of one
///   `apply` (and the tombstones of one `erase_range`) share one sequence, and `read_as_of` at that sequence sees the
///   last of them.
/// - **Tombstones:** an erase is a revision with `erased` set and an empty value; the key keeps the tombstone's
///   version, and re-creating the key continues from it. Versions never go back and are never reused. Version `0`
///   means "never written", so `compare_and_swap_version(key, 0, v)` creates a key never written and refuses an erased
///   one.
/// - **Version CAS:** `compare_and_swap_version` swaps only when the key's version is exactly `expected_version`;
///   otherwise it answers `false` and changes nothing. From absent to absent (`desired` is `std::nullopt` and the key is
///   absent or a tombstone at `expected_version`) it answers `true` and changes nothing: no revision, no new sequence.
///   It compares versions, not bytes, so it refuses after A, B, A again (ABA).
/// - **Point in time:** `read_as_of(key, n, fn)` for a sequence the store has not reached yet is
///   `kv_errc::invalid_argument`; for one older than the backend retains it is `kv_errc::not_retained`; never a wrong
///   value.
/// - **Atomicity:** a revision is written with its value, all or nothing, and `compare_and_swap_version` is atomic with
///   respect to every other write of the store.
/// - **Retention:** a backend may prune revisions superseded before a sequence it documents; `version_of` is
///   unaffected, `history` visits what is retained, and `read_as_of` a pruned moment is `kv_errc::not_retained`.
/// - As for the store: no backend exception crosses; visitors see bytes valid only during the call and must not call
///   back into the store; their exceptions propagate unchanged. Thread safety is the implementation's.
///
/// **Errors.** The store's `kv_errc`; `invalid_argument` and `not_retained` from `read_as_of` as above. A version
/// mismatch is `false`, not an error.
///
/// **Examples.** An optimistic update by version, the audit trail of one key and a point-in-time read:
/// \snippet concepts/kv_history_demo.cpp history
///
/// **Performance.** Not benchmarked: the contract costs nothing on the static path; the reference is one map lookup
/// and a binary search of the key's revisions per call.
///
/// **Tests and demos.** `tests/concepts/kv_history_test.cpp`, `demos/concepts/kv_history_demo.cpp`; the kit through
/// both forms in `tests/interfaces/kv_history_test.cpp`.
///
/// **Dependencies.** `<concepts>`, `<cstddef>`, `<cstdint>`, `<optional>`, `<string>`, `<type_traits>`, `<utility>`,
/// `concepts/key_value_store.hpp`.
///
/// **Known issues and gotchas.** No pruning operation in the contract (retention is a backend policy); no range
/// history (the history of a prefix) yet. `kv_revision::value` is a view: copy it out inside the visitor.
///
/// **Status.** New in 0.29.0. Experimental until two real implementations pass the kit.

#ifndef snicholls_core_concepts_kv_history_hpp
#define snicholls_core_concepts_kv_history_hpp

#include <snicholls/core/concepts/key_value_store.hpp>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

namespace snicholls {

    /// \brief One change to a key: its version, the store's sequence after the change, and the value or a tombstone.
    /// \ingroup core
    struct kv_revision {
        std::uint64_t version = 0;   ///< the key's version after this change: 1 for the first write, +1 per change
        std::uint64_t sequence = 0;  ///< the store's `sequence()` after the call that made it
        bool erased = false;         ///< a tombstone (the key was erased); `value` is then empty
        kv_bytes value{};            ///< the value; valid only during the visitor call
    };

    /// \brief The visitor of `history()`: `fn(revision) -> continue?`.
    /// \ingroup core
    using kv_history_visitor = function_ref<bool(const kv_revision&)>;

    /// \brief A store with per-key versions and history: `version_of`, `history`, `read_as_of` and
    /// `compare_and_swap_version` (see the file's description). A capability of a `kv_writable` store, named alone as
    /// `kv_cas` is.
    /// \ingroup core
    /// \tparam S the store type.
    template <typename S>
    concept kv_history =
        requires(const S& s, S& m, kv_bytes key, std::uint64_t n, kv_read_visitor rv, kv_history_visitor hv,
                 std::optional<kv_bytes> desired) {
            { s.version_of(key) } -> std::same_as<result<std::uint64_t, kv_errc>>;
            { s.history(key, hv) } -> std::same_as<result<std::size_t, kv_errc>>;
            { s.read_as_of(key, n, rv) } -> std::same_as<result<bool, kv_errc>>;
            { m.compare_and_swap_version(key, n, desired) } -> std::same_as<result<bool, kv_errc>>;
        };

    /// \brief The latest version of `key` (`0`: never written), for any one-byte sequence.
    /// \ingroup core
    /// \tparam S a `kv_history` store.
    /// \tparam K a `kv_byte_source`.
    /// \param store the store.
    /// \param key the key.
    /// \return the version, or the error.
    /// Complexity: one `version_of` call.
    template <kv_history S, kv_byte_source K>
    result<std::uint64_t, kv_errc> kv_version_of(const S& store, const K& key)
    {
        return store.version_of(kv_bytes_of(key));
    }

    /// \brief The revisions of `key` in ascending version, `fn` returning `void` or `bool` (false stops).
    /// \ingroup core
    /// \tparam S a `kv_history` store.
    /// \tparam K a `kv_byte_source`.
    /// \tparam F callable as `void(const kv_revision&)` or `bool(const kv_revision&)`.
    /// \param store the store.
    /// \param key the key.
    /// \param fn the visitor; must not call back into the store.
    /// \return the number of revisions passed to `fn`, or the error.
    /// \throws whatever `fn` throws, unchanged.
    template <kv_history S, kv_byte_source K, typename F>
        requires std::is_invocable_v<F&, const kv_revision&>
    result<std::size_t, kv_errc> kv_history_of(const S& store, const K& key, F&& fn)
    {
        using answer = std::invoke_result_t<F&, const kv_revision&>;
        if constexpr (std::is_void_v<answer>)
            return store.history(kv_bytes_of(key), [&](const kv_revision& r) {
                fn(r);
                return true;
            });
        else
            return store.history(kv_bytes_of(key), kv_history_visitor(fn));
    }

    /// \brief A copy of the value `key` had as of `sequence`, or `std::nullopt` if it was absent then.
    /// \ingroup core
    /// \tparam S a `kv_history` store.
    /// \tparam K a `kv_byte_source`.
    /// \param store the store.
    /// \param key the key.
    /// \param sequence a value the store's `sequence()` has had.
    /// \return the value, `std::nullopt` (absent then), or the error (`invalid_argument`: not reached yet;
    /// `not_retained`: pruned).
    /// \throws std::bad_alloc when the copy cannot be made.
    template <kv_history S, kv_byte_source K>
    result<std::optional<std::string>, kv_errc> kv_get_as_of(const S& store, const K& key, std::uint64_t sequence)
    {
        std::string value;
        auto found = store.read_as_of(kv_bytes_of(key), sequence, [&](kv_bytes v) {
            value.assign(reinterpret_cast<const char*>(v.data()), v.size());
        });
        if (found.is_err())
            return err(found.unwrap_err_unchecked());
        return ok(*found ? std::optional<std::string>(std::move(value)) : std::nullopt);
    }

    /// \brief `compare_and_swap_version` over any one-byte sequences.
    /// \ingroup core
    /// \tparam S a `kv_history` store.
    /// \tparam K a `kv_byte_source`.
    /// \param store the store.
    /// \param key the key.
    /// \param expected_version the version the key must have (`0`: never written).
    /// \param desired the value to set, or `std::nullopt` to erase.
    /// \return whether it swapped (`false`: nothing changed), or the error.
    template <kv_history S, kv_byte_source K>
    result<bool, kv_errc> kv_compare_and_swap_version(S& store, const K& key, std::uint64_t expected_version,
                                                      std::optional<kv_bytes> desired)
    {
        return store.compare_and_swap_version(kv_bytes_of(key), expected_version, desired);
    }
}

#endif /* snicholls_core_concepts_kv_history_hpp */
