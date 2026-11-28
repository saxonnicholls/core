//
//  kv_history_reference.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The reference implementation of kv_history: a key-value store that keeps every revision of every key. Drafted by
//  crtp for core 0.29.
//

/// \file
/// \brief `reference_kv_history_store`: the reference and test fake of `kv_history` (and of `key_value_store`, `kv_cas`).
/// \ingroup core
///
/// **Overview.** A complete store, standard library only, that keeps every revision: a `std::map` from key to its
/// revisions in version order. It models `key_value_store` (its snapshot reads as of the sequence it was taken at),
/// `kv_cas` and `kv_history`, so it is both the behavioural reference for the history kit and a fake for code that
/// needs versions. Nothing is persisted. Nothing is pruned unless a test asks: `prune_before(n)` drops the revisions
/// superseded at or before sequence `n`, so that code meeting a backend's retention policy (`kv_errc::not_retained`)
/// can be tested. Not for production: memory grows with every write.
///
/// **Relationships.** Models `kv_history` (`concepts/kv_history.hpp`), `key_value_store` and `kv_cas`
/// (`concepts/key_value_store.hpp`, `concepts/kv_cas.hpp`); `reference_kv_history_snapshot` models `kv_readable`. Put it
/// behind `kv_history_adapter` (`interfaces/kv_history.hpp`) and `key_value_store_adapter` for the virtual forms; it
/// passes `run_kv_history_conformance` (`interfaces/kv_history_conformance.hpp`), `run_kv_conformance` and
/// `check_kv_cas`. \see reference_key_value_store, the reference without history. Group: \ref core.
///
/// **Implementations / variants.** This one only.
///
/// **Guarantees.** As the concepts, plus: point operations O(log n + log r) for r revisions of the key; `scan` O(n log r)
/// (it resolves each key's revision at the sequence); a snapshot costs O(1) to take and stays valid while the store
/// lives (its reads are `kv_errc::not_retained` once `prune_before` passed its sequence, never a wrong value). Writes
/// give the strong guarantee (`std::bad_alloc` changes nothing). Not synchronised; not copyable.
///
/// **Errors.** `kv_errc::out_of_memory` (from `std::bad_alloc`) from writes; `read_as_of` a sequence the store has not
/// reached yet is `kv_errc::invalid_argument`, and one before the last `prune_before` is `kv_errc::not_retained`.
///
/// **Examples.** Versions, a tombstone, a point-in-time read and a pruned moment:
/// \snippet interfaces/kv_history_reference_demo.cpp reference
///
/// **Performance.** Not benchmarked: a fake. Each write copies the touched keys' revision lists (the strong guarantee).
///
/// **Tests and demos.** `tests/interfaces/kv_history_reference_test.cpp`, `demos/interfaces/kv_history_reference_demo.cpp`.
///
/// **Dependencies.** `<algorithm>`, `<cstddef>`, `<cstdint>`, `<functional>`, `<iterator>`, `<map>`, `<new>`,
/// `<optional>`, `<span>`, `<string>`, `<string_view>`, `<utility>`, `<vector>`, `concepts/kv_history.hpp`,
/// `concepts/kv_cas.hpp`.
///
/// **Known issues and gotchas.** Memory grows with every write until `prune_before`: a fake, not a cache. A key
/// erased long ago keeps its tombstone, so `version_of` never goes back.
///
/// **Status.** New in 0.29.0. Experimental until two real implementations pass the kit.

#ifndef snicholls_core_interfaces_kv_history_reference_hpp
#define snicholls_core_interfaces_kv_history_reference_hpp

#include <snicholls/core/concepts/kv_cas.hpp>
#include <snicholls/core/concepts/kv_history.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <map>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace snicholls {

    namespace detail {
        // One stored revision (owns its value).
        struct kv_stored_revision {
            std::uint64_t version;
            std::uint64_t sequence;
            bool erased;
            std::string value;
        };
        using kv_history_map = std::map<std::string, std::vector<kv_stored_revision>, std::less<>>;

        inline std::string_view kv_sv(kv_bytes b) noexcept { return {reinterpret_cast<const char*>(b.data()), b.size()}; }
        inline kv_bytes kv_bv(std::string_view s) noexcept { return {reinterpret_cast<const std::byte*>(s.data()), s.size()}; }

        // The revision of `revs` in force at `sequence`: the last one whose sequence is <= it, or none.
        inline const kv_stored_revision* kv_at(const std::vector<kv_stored_revision>& revs, std::uint64_t sequence) noexcept
        {
            const auto it = std::upper_bound(revs.begin(), revs.end(), sequence,
                                             [](std::uint64_t s, const kv_stored_revision& r) { return s < r.sequence; });
            return it == revs.begin() ? nullptr : &*std::prev(it);
        }

        // Reads of one history map as of one sequence: the store's latest state, or a snapshot's. `floor` is the oldest
        // sequence still retained: anything before it is not_retained, never a wrong value.
        inline result<bool, kv_errc> kv_read_at(const kv_history_map& m, std::uint64_t floor, kv_bytes key, std::uint64_t sequence,
                                                kv_read_visitor fn)
        {
            if (sequence < floor)
                return err(kv_errc::not_retained);
            const auto it = m.find(kv_sv(key));
            if (it == m.end())
                return ok(false);
            const kv_stored_revision* r = kv_at(it->second, sequence);
            if (r == nullptr || r->erased)
                return ok(false);
            fn(kv_bv(r->value));
            return ok(true);
        }

        inline result<std::size_t, kv_errc> kv_scan_at(const kv_history_map& m, std::uint64_t floor, const kv_range& range,
                                                       std::uint64_t sequence, kv_scan_visitor fn)
        {
            if (sequence < floor)
                return err(kv_errc::not_retained);
            std::size_t n = 0;
            if (range.empty())
                return ok(n);
            for (auto it = m.lower_bound(kv_sv(range.lower())); it != m.end(); ++it) {
                const kv_bytes k = kv_bv(it->first);
                if (!range.contains(k)) {
                    if (range.beyond(k))
                        break;
                    continue;   // an open lower bound
                }
                const kv_stored_revision* r = kv_at(it->second, sequence);
                if (r == nullptr || r->erased)
                    continue;
                ++n;
                if (!fn(k, kv_bv(r->value)))
                    break;
            }
            return ok(n);
        }
    }

    /// \brief A read-only view of a `reference_kv_history_store` as of one sequence. Models `kv_readable`.
    /// \ingroup core
    ///
    /// Taken by `reference_kv_history_store::snapshot()`; valid while the store lives. Once the store's `prune_before`
    /// passes its sequence, every read is `kv_errc::not_retained`.
    class reference_kv_history_snapshot {
    public:
        /// \brief See `kv_readable`.
        /// \param key the key.
        /// \param fn the visitor.
        /// \return whether the key was present at the snapshot's sequence, or `not_retained`.
        result<bool, kv_errc> read(kv_bytes key, kv_read_visitor fn) const
        {
            return detail::kv_read_at(*map_, *floor_, key, sequence_, fn);
        }
        /// \brief See `kv_readable`.
        /// \param key the key.
        /// \return whether the key was present, or `not_retained`.
        result<bool, kv_errc> contains(kv_bytes key) const
        {
            return detail::kv_read_at(*map_, *floor_, key, sequence_, [](kv_bytes) {});
        }
        /// \brief See `kv_readable`.
        /// \param range the keys.
        /// \param fn the visitor.
        /// \return the number of entries passed to `fn`, or `not_retained`.
        result<std::size_t, kv_errc> scan(const kv_range& range, kv_scan_visitor fn) const
        {
            return detail::kv_scan_at(*map_, *floor_, range, sequence_, fn);
        }
        /// \brief The sequence the snapshot was taken at.
        /// \return it.
        result<std::uint64_t, kv_errc> sequence() const { return ok(sequence_); }

    private:
        friend class reference_kv_history_store;
        reference_kv_history_snapshot(const detail::kv_history_map* m, const std::uint64_t* floor, std::uint64_t s) noexcept
            : map_(m), floor_(floor), sequence_(s)
        {
        }
        const detail::kv_history_map* map_;
        const std::uint64_t* floor_;
        std::uint64_t sequence_;
    };

    /// \brief The reference `kv_history` store: every revision of every key, in memory.
    /// \ingroup core
    class reference_kv_history_store {
    public:
        /// \brief An empty store, sequence 0.
        reference_kv_history_store() = default;
        /// \brief Not copyable: snapshots refer to it.
        reference_kv_history_store(const reference_kv_history_store&) = delete;
        /// \brief Not assignable: snapshots refer to it.
        /// \return never.
        reference_kv_history_store& operator=(const reference_kv_history_store&) = delete;

        // --- kv_readable ---

        /// \brief See `kv_readable`. \param key the key. \param fn the visitor. \return found.
        result<bool, kv_errc> read(kv_bytes key, kv_read_visitor fn) const
        {
            return detail::kv_read_at(map_, retained_from_, key, sequence_, fn);
        }
        /// \brief See `kv_readable`. \param key the key. \return found.
        result<bool, kv_errc> contains(kv_bytes key) const { return ok(present(key)); }
        /// \brief See `kv_readable`. \param range the keys. \param fn the visitor. \return the count.
        result<std::size_t, kv_errc> scan(const kv_range& range, kv_scan_visitor fn) const
        {
            return detail::kv_scan_at(map_, retained_from_, range, sequence_, fn);
        }
        /// \brief See `kv_readable`. \return the sequence.
        result<std::uint64_t, kv_errc> sequence() const { return ok(sequence_); }

        // --- kv_writable ---

        /// \brief See `kv_writable`. \param key the key. \param value the value. \return nothing.
        result<void, kv_errc> put(kv_bytes key, kv_bytes value)
        {
            return commit([&](auto& add) {
                add(key, value, false);
                return true;
            });
        }
        /// \brief See `kv_writable`. \param key the key. \param value the value. \return inserted.
        result<bool, kv_errc> insert(kv_bytes key, kv_bytes value)
        {
            if (present(key))
                return ok(false);
            auto r = commit([&](auto& add) {
                add(key, value, false);
                return true;
            });
            if (r.is_err())
                return err(r.unwrap_err_unchecked());
            return ok(true);
        }
        /// \brief See `kv_writable`. \param key the key. \return existed.
        result<bool, kv_errc> erase(kv_bytes key)
        {
            if (!present(key))
                return ok(false);
            auto r = commit([&](auto& add) {
                add(key, {}, true);
                return true;
            });
            if (r.is_err())
                return err(r.unwrap_err_unchecked());
            return ok(true);
        }
        /// \brief See `kv_writable`: a tombstone for each removed key, all in one call. \param range the keys. \return the count.
        result<std::size_t, kv_errc> erase_range(const kv_range& range)
        {
            std::vector<std::string> keys;
            try {
                static_cast<void>(scan(range, [&](kv_bytes k, kv_bytes) {
                    keys.emplace_back(detail::kv_sv(k));
                    return true;
                }));
            } catch (const std::bad_alloc&) {
                return err(kv_errc::out_of_memory);
            }
            if (keys.empty())
                return ok(std::size_t{0});
            auto r = commit([&](auto& add) {
                for (const std::string& k : keys)
                    add(detail::kv_bv(k), {}, true);
                return true;
            });
            if (r.is_err())
                return err(r.unwrap_err_unchecked());
            return ok(keys.size());
        }
        /// \brief See `kv_writable`: one revision per write that changes a key, all with one sequence.
        /// \param batch the writes. \return nothing, or `conflict` (nothing applied).
        result<void, kv_errc> apply(std::span<const kv_write> batch)
        {
            bool conflict = false;
            auto r = commit([&](auto& add) {
                for (const kv_write& w : batch) {
                    const bool now = add.present(w.key);
                    if (w.op == kv_op::insert && now) {
                        conflict = true;
                        return false;   // nothing is committed
                    }
                    if (w.op == kv_op::erase) {
                        if (now)
                            add(w.key, {}, true);
                    } else {
                        add(w.key, w.value, false);
                    }
                }
                return true;
            });
            if (r.is_err())
                return err(r.unwrap_err_unchecked());
            if (conflict)
                return err(kv_errc::conflict);
            return ok();
        }

        // --- key_value_store ---

        /// \brief A view as of the current sequence: O(1), valid while the store lives. \return the snapshot.
        result<reference_kv_history_snapshot, kv_errc> snapshot() const
        {
            return ok(reference_kv_history_snapshot(&map_, &retained_from_, sequence_));
        }

        // --- kv_cas ---

        /// \brief See `kv_cas`. \param key the key. \param expected the value or absent. \param desired the value or erase.
        /// \return swapped.
        result<bool, kv_errc> compare_and_swap(kv_bytes key, std::optional<kv_bytes> expected, std::optional<kv_bytes> desired)
        {
            const detail::kv_stored_revision* now = latest(key);
            const bool is_present = now != nullptr && !now->erased;
            if (is_present != expected.has_value() || (is_present && !kv_equal(detail::kv_bv(now->value), *expected)))
                return ok(false);
            return swap_to(key, is_present, desired);
        }

        // --- kv_history ---

        /// \brief See `kv_history`. \param key the key. \return the version (0: never written).
        result<std::uint64_t, kv_errc> version_of(kv_bytes key) const
        {
            const detail::kv_stored_revision* now = latest(key);
            return ok(now == nullptr ? std::uint64_t{0} : now->version);
        }
        /// \brief See `kv_history`. \param key the key. \param fn the visitor. \return the count.
        result<std::size_t, kv_errc> history(kv_bytes key, kv_history_visitor fn) const
        {
            std::size_t n = 0;
            const auto it = map_.find(detail::kv_sv(key));
            if (it == map_.end())
                return ok(n);
            for (const detail::kv_stored_revision& r : it->second) {
                ++n;
                if (!fn(kv_revision{r.version, r.sequence, r.erased, detail::kv_bv(r.value)}))
                    break;
            }
            return ok(n);
        }
        /// \brief See `kv_history`. \param key the key. \param sequence the moment. \param fn the visitor.
        /// \return found, `invalid_argument` for a sequence not reached yet, or `not_retained` for one before the last
        /// `prune_before`.
        result<bool, kv_errc> read_as_of(kv_bytes key, std::uint64_t sequence, kv_read_visitor fn) const
        {
            if (sequence > sequence_)
                return err(kv_errc::invalid_argument);
            return detail::kv_read_at(map_, retained_from_, key, sequence, fn);
        }
        /// \brief See `kv_history`. \param key the key. \param expected_version the version. \param desired the value or erase.
        /// \return swapped.
        result<bool, kv_errc> compare_and_swap_version(kv_bytes key, std::uint64_t expected_version, std::optional<kv_bytes> desired)
        {
            const detail::kv_stored_revision* now = latest(key);
            if ((now == nullptr ? 0 : now->version) != expected_version)
                return ok(false);
            return swap_to(key, now != nullptr && !now->erased, desired);
        }

        // --- retention (a test hook: the contract has no pruning operation) ---

        /// \brief Drops every revision superseded at or before `sequence`, as a backend's retention policy would: each
        /// key keeps the revision in force at `sequence` and every later one. `version_of` is unaffected; `history`
        /// visits what is left; `read_as_of` (and a snapshot's reads) before `sequence` are then
        /// `kv_errc::not_retained`. A `sequence` past the store's is taken as the store's; an earlier one than a
        /// previous call's changes nothing. Neither the store's contents nor its `sequence()` change.
        /// \param sequence the oldest sequence still to be answered.
        /// \return how many revisions were dropped.
        std::size_t prune_before(std::uint64_t sequence) noexcept
        {
            sequence = std::min(sequence, sequence_);
            if (sequence <= retained_from_)
                return 0;
            std::size_t dropped = 0;
            for (auto& [key, revs] : map_) {
                const detail::kv_stored_revision* in_force = detail::kv_at(revs, sequence);
                if (in_force == nullptr)
                    continue;
                const auto first = revs.begin() + (in_force - revs.data());
                dropped += static_cast<std::size_t>(first - revs.begin());
                revs.erase(revs.begin(), first);   // moves strings down: cannot throw
            }
            retained_from_ = sequence;
            return dropped;
        }
        /// \brief The oldest sequence `read_as_of` answers: 0 until `prune_before` is called.
        /// \return it.
        [[nodiscard]] std::uint64_t retained_from() const noexcept { return retained_from_; }

    private:
        // Stages writes, then commits them all with one new sequence: f(stager&) -> commit?; nothing is committed when it
        // answers false or staged nothing.
        class stager {
        public:
            explicit stager(reference_kv_history_store& s) : s_(s) {}
            // Whether `key` is present as seen by this batch so far.
            bool present(kv_bytes key) const
            {
                for (auto it = staged_.rbegin(); it != staged_.rend(); ++it)
                    if (it->first == detail::kv_sv(key))
                        return !it->second.erased;
                return s_.present(key);
            }
            void operator()(kv_bytes key, kv_bytes value, bool erased)
            {
                staged_.emplace_back(std::string(detail::kv_sv(key)), detail::kv_stored_revision{0, 0, erased, std::string(detail::kv_sv(value))});
            }
            std::vector<std::pair<std::string, detail::kv_stored_revision>> staged_;

        private:
            reference_kv_history_store& s_;
        };

        template <typename F>
        result<void, kv_errc> commit(F&& f)
        {
            try {
                stager add(*this);
                if (!f(add) || add.staged_.empty())
                    return ok();
                // Allocate everything first (strong guarantee): a copy of each touched key's revisions, plus the new ones.
                const std::uint64_t seq = sequence_ + 1;
                std::map<std::string, std::vector<detail::kv_stored_revision>, std::less<>> touched;
                for (auto& [key, rev] : add.staged_) {
                    auto [it, fresh] = touched.try_emplace(key);
                    if (fresh) {
                        const auto old = map_.find(key);
                        if (old != map_.end())
                            it->second = old->second;
                    }
                    rev.version = (it->second.empty() ? 0 : it->second.back().version) + 1;
                    rev.sequence = seq;
                    it->second.push_back(std::move(rev));
                }
                std::vector<std::string> fresh_keys;
                for (auto& [key, revs] : touched)
                    if (map_.find(key) == map_.end())
                        fresh_keys.push_back(key);
                for (const std::string& key : fresh_keys)
                    map_.try_emplace(key);   // may throw: an empty entry left behind reads as never written
                for (auto& [key, revs] : touched)
                    map_.find(key)->second.swap(revs);   // cannot throw
                sequence_ = seq;
                return ok();
            } catch (const std::bad_alloc&) {
                return err(kv_errc::out_of_memory);
            }
        }

        result<bool, kv_errc> swap_to(kv_bytes key, bool is_present, std::optional<kv_bytes> desired)
        {
            if (!desired && !is_present)
                return ok(true);   // absent to absent: nothing to change
            auto r = commit([&](auto& add) {
                add(key, desired ? *desired : kv_bytes{}, !desired);
                return true;
            });
            if (r.is_err())
                return err(r.unwrap_err_unchecked());
            return ok(true);
        }

        const detail::kv_stored_revision* latest(kv_bytes key) const
        {
            const auto it = map_.find(detail::kv_sv(key));
            return it == map_.end() || it->second.empty() ? nullptr : &it->second.back();
        }
        bool present(kv_bytes key) const
        {
            const detail::kv_stored_revision* now = latest(key);
            return now != nullptr && !now->erased;
        }

        detail::kv_history_map map_;
        std::uint64_t sequence_ = 0;
        std::uint64_t retained_from_ = 0;
    };

    static_assert(kv_readable<reference_kv_history_snapshot>);
    static_assert(key_value_store<reference_kv_history_store>);
    static_assert(kv_cas<reference_kv_history_store>);
    static_assert(kv_history<reference_kv_history_store>);
}

#endif /* snicholls_core_interfaces_kv_history_reference_hpp */
