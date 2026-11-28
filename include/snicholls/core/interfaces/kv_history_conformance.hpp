//
//  kv_history_conformance.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The conformance kit of kv_history, as plain functions over the concept, like run_kv_conformance. Drafted by crtp
//  for core 0.29.
//

/// \file
/// \brief The conformance kit of `kv_history`: `run_kv_history_conformance(make)` and `(make, prune)`.
/// \ingroup core
///
/// **Overview.** One kit for every implementation of `kv_history` (`concepts/kv_history.hpp`), in either form.
/// `run_kv_history_conformance(make)` calls `make()` once per check for a fresh, empty store (a model by value, or a
/// pointer-like handle), runs the check, and records every failed expectation with the check's name, in the same
/// `kv_conformance_report` as `run_kv_conformance`. The model must also be `kv_writable`: the kit writes through the
/// store and reads the history back. A store that also models `kv_cas` has its value swaps checked as revisions too.
/// A backend with a retention policy passes `prune(store, sequence)`, which asks it to drop what is superseded before
/// `sequence`, and the kit adds the check that a pruned moment is `kv_errc::not_retained`.
///
/// The checks, by name, each tied to a guarantee of the concept:
/// - one revision per change, version = previous + 1: `a_new_key_has_version_zero`, `each_change_adds_one_revision`,
///   `history_visitor_can_stop`, `history_is_per_key`;
/// - no revision (and no new sequence) for a call that changes nothing: `calls_that_change_nothing_add_no_revision`,
///   `a_failed_batch_adds_no_revision`;
/// - a revision's sequence is the store's after the call, and an `apply` shares one: `revisions_carry_the_store_sequence`,
///   `a_batch_shares_one_sequence`, `erase_range_tombstones_each_key`;
/// - an erase is a tombstone keeping the version, re-creation continues, version 0 is "never written":
///   `erase_leaves_a_tombstone_and_versions_continue`, `version_cas_swaps_only_on_the_expected_version`;
/// - version CAS from absent to absent at a matching version is `true` and changes nothing:
///   `version_cas_absent_to_absent_changes_nothing`;
/// - version CAS detects ABA: `version_cas_detects_aba`;
/// - point in time: `read_as_of_sees_the_past`, `read_as_of_a_sequence_not_reached_is_invalid_argument`, and with
///   `prune`, `a_pruned_moment_is_not_retained`.
///
/// **Relationships.** Drives `kv_history` implementations; run on `reference_kv_history_store` directly and through
/// `kv_history_interface` by `tests/interfaces/kv_history_test.cpp` and `tests/interfaces/kv_history_conformance_test.cpp`.
/// Uses `kv_conformance_report` and the runner of `run_kv_conformance` (`interfaces/key_value_store_conformance.hpp`);
/// run that kit and `check_kv_cas` (`interfaces/kv_cas.hpp`) beside this one for the whole contract. Group: \ref core.
///
/// **Implementations / variants.** One kit for both forms; with or without `prune`.
///
/// **Guarantees.** A check never lets an exception out (recorded as `no exception crosses the interface`). Not
/// thread-safe; contention is the implementation's to prove. Each check uses its own fresh store.
///
/// **Errors.** Failures are data, never thrown.
///
/// **Examples.** The kit on the reference, with its pruning hook:
/// \snippet interfaces/kv_history_conformance_demo.cpp kit
///
/// **Performance.** Not benchmarked: a test kit.
///
/// **Tests and demos.** `tests/interfaces/kv_history_conformance_test.cpp` (the kit catches broken stores),
/// `demos/interfaces/kv_history_conformance_demo.cpp`.
///
/// **Dependencies.** `<cstddef>`, `<cstdint>`, `<optional>`, `<string>`, `<string_view>`, `<type_traits>`, `<vector>`,
/// `concepts/kv_cas.hpp`, `concepts/kv_history.hpp`, `interfaces/key_value_store_conformance.hpp`.
///
/// **Known issues and gotchas.** Without `prune`, the kit assumes history is retained for the duration of a check: a
/// backend that prunes on its own runs it with pruning off, and passes `prune` to prove `not_retained`.
///
/// **Status.** New in 0.29.0. Experimental until two real implementations pass the kit.

#ifndef snicholls_core_interfaces_kv_history_conformance_hpp
#define snicholls_core_interfaces_kv_history_conformance_hpp

#include <snicholls/core/concepts/kv_cas.hpp>
#include <snicholls/core/concepts/kv_history.hpp>
#include <snicholls/core/interfaces/key_value_store_conformance.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace snicholls {

    namespace detail {
        // A revision copied out of the visitor.
        struct kv_revision_copy {
            std::uint64_t version;
            std::uint64_t sequence;
            bool erased;
            std::string value;
            bool operator==(const kv_revision_copy&) const = default;
        };

        template <typename S>
        std::vector<kv_revision_copy> kv_revisions(const S& s, std::string_view key)
        {
            std::vector<kv_revision_copy> out;
            static_cast<void>(kv_history_of(s, key, [&](const kv_revision& r) {
                out.push_back({r.version, r.sequence, r.erased, std::string(reinterpret_cast<const char*>(r.value.data()), r.value.size())});
            }));
            return out;
        }

        template <typename S>
        std::uint64_t kv_ver(const S& s, std::string_view key)
        {
            const auto v = kv_version_of(s, key);
            return v.is_ok() ? *v : ~std::uint64_t{0};
        }
    }

    /// \brief Runs every check of the history capability, each on a fresh store from `make()`; with `prune`, also the
    /// check that a pruned moment is `kv_errc::not_retained`.
    /// \ingroup core
    /// \tparam Make callable with no arguments, returning a store that models `kv_history` and `kv_writable`, or a
    /// handle to one.
    /// \tparam Prune `std::nullptr_t` (no retention check), or callable as `prune(store&, std::uint64_t sequence)`.
    /// \param make makes a fresh, empty store.
    /// \param prune asks the store to drop the revisions superseded before `sequence`, as its retention policy would.
    /// \return the report: 15 checks, 16 with `prune`.
    template <typename Make, typename Prune = std::nullptr_t>
    kv_conformance_report run_kv_history_conformance(Make&& make, Prune&& prune = nullptr)
    {
        using detail::kv_b;
        using detail::kv_is;
        using detail::kv_revisions;
        using detail::kv_seq;
        using detail::kv_value;
        using detail::kv_ver;
        using rev = detail::kv_revision_copy;
        kv_conformance_report report;
        const auto run = [&](std::string_view name, auto&& check) { detail::kv_run(report, name, make, check); };

        run("a_new_key_has_version_zero", [](auto& s, const auto& expect) {
            expect(kv_ver(s, "k") == 0, "a key never written has version 0");
            expect(kv_revisions(s, "k").empty(), "and no history");
        });

        run("each_change_adds_one_revision", [](auto& s, const auto& expect) {
            static_cast<void>(kv_put(s, "k", "1"));
            const auto s1 = kv_seq(s);
            static_cast<void>(kv_put(s, "k", "2"));
            const auto s2 = kv_seq(s);
            static_cast<void>(kv_put(s, "k", "2"));   // the same value is still a change of version
            const auto s3 = kv_seq(s);
            expect(kv_ver(s, "k") == 3, "three puts make version 3");
            expect(kv_revisions(s, "k") == std::vector<rev>{{1, s1, false, "1"}, {2, s2, false, "2"}, {3, s3, false, "2"}},
                   "history lists each revision in version order, with its value and sequence");
            expect(kv_is(kv_insert(s, "j", "x"), true) && kv_ver(s, "j") == 1, "a successful insert is version 1");
            expect(kv_is(s.compare_and_swap_version(kv_b("j"), 1, kv_b("y")), true) && kv_ver(s, "j") == 2,
                   "a version swap is a revision");
            if constexpr (kv_cas<std::remove_cvref_t<decltype(s)>>)
                expect(kv_is(s.compare_and_swap(kv_b("j"), kv_b("y"), kv_b("z")), true) && kv_ver(s, "j") == 3,
                       "a value swap is a revision");
        });

        run("calls_that_change_nothing_add_no_revision", [](auto& s, const auto& expect) {
            static_cast<void>(kv_put(s, "k", "1"));
            const auto before = kv_seq(s);
            static_cast<void>(kv_insert(s, "k", "2"));
            static_cast<void>(kv_erase(s, "missing"));
            static_cast<void>(s.compare_and_swap_version(kv_b("k"), 7, kv_b("x")));
            static_cast<void>(s.erase_range(kv_range::prefixed(kv_b("nothing/"))));
            if constexpr (kv_cas<std::remove_cvref_t<decltype(s)>>)
                static_cast<void>(s.compare_and_swap(kv_b("k"), kv_b("not-1"), kv_b("x")));
            expect(kv_ver(s, "k") == 1 && kv_revisions(s, "k").size() == 1, "a refused insert or swap adds none");
            expect(kv_ver(s, "missing") == 0 && kv_revisions(s, "missing").empty(), "an erase of an absent key adds none");
            expect(kv_seq(s) == before, "and none of them moves the sequence");
        });

        run("erase_leaves_a_tombstone_and_versions_continue", [](auto& s, const auto& expect) {
            static_cast<void>(kv_put(s, "k", "1"));
            static_cast<void>(kv_erase(s, "k"));
            const auto h = kv_revisions(s, "k");
            expect(h.size() == 2 && h[1].erased && h[1].value.empty() && h[1].version == 2, "an erase is a tombstone revision");
            expect(kv_ver(s, "k") == 2, "an erased key keeps its version");
            static_cast<void>(kv_erase(s, "k"));
            expect(kv_ver(s, "k") == 2, "erasing a tombstone adds none");
            static_cast<void>(kv_put(s, "k", "again"));
            expect(kv_ver(s, "k") == 3 && kv_value(s, "k") == "again", "re-creating the key continues from the tombstone");
        });

        run("revisions_carry_the_store_sequence", [](auto& s, const auto& expect) {
            static_cast<void>(kv_put(s, "a", "1"));
            static_cast<void>(kv_put(s, "b", "1"));
            const auto h = kv_revisions(s, "b");
            expect(h.size() == 1 && h[0].sequence == kv_seq(s), "a revision's sequence is the store's after its call");
            expect(kv_revisions(s, "a")[0].sequence < h[0].sequence, "and later calls have later sequences");
        });

        run("a_batch_shares_one_sequence", [](auto& s, const auto& expect) {
            kv_write_batch batch;
            batch.put("a", "1").put("b", "1").put("a", "2");
            expect(s.apply(batch).is_ok(), "the batch applies");
            const auto a = kv_revisions(s, "a");
            const auto b = kv_revisions(s, "b");
            expect(a.size() == 2 && b.size() == 1, "each write that changes a key is a revision");
            expect(a.size() == 2 && b.size() == 1 && a[0].sequence == a[1].sequence && a[0].sequence == b[0].sequence &&
                       a[0].sequence == kv_seq(s),
                   "all with the batch's one sequence");
            expect(kv_get_as_of(s, "a", kv_seq(s)).is_ok() && *kv_get_as_of(s, "a", kv_seq(s)) == "2",
                   "read_as_of that sequence sees the batch's last write");
        });

        run("a_failed_batch_adds_no_revision", [](auto& s, const auto& expect) {
            static_cast<void>(kv_put(s, "present", "1"));
            kv_write_batch batch;
            batch.put("a", "1").insert("present", "2");
            expect(s.apply(batch).is_err(), "a batch whose insert finds its key fails");
            expect(kv_ver(s, "a") == 0 && kv_ver(s, "present") == 1 && kv_revisions(s, "a").empty(), "and adds no revision");
        });

        run("erase_range_tombstones_each_key", [](auto& s, const auto& expect) {
            static_cast<void>(kv_put(s, "p/1", "x"));
            static_cast<void>(kv_put(s, "p/2", "x"));
            static_cast<void>(kv_put(s, "q", "x"));
            static_cast<void>(s.erase_range(kv_range::prefixed(kv_b("p/"))));
            const auto h1 = kv_revisions(s, "p/1");
            const auto h2 = kv_revisions(s, "p/2");
            expect(h1.size() == 2 && h1[1].erased && h2.size() == 2 && h2[1].erased, "each removed key gets a tombstone");
            expect(h1.size() == 2 && h2.size() == 2 && h1[1].sequence == h2[1].sequence, "in one call");
            expect(kv_ver(s, "q") == 1, "keys outside the range are untouched");
        });

        run("read_as_of_sees_the_past", [](auto& s, const auto& expect) {
            const auto s0 = kv_seq(s);
            static_cast<void>(kv_put(s, "k", "1"));
            const auto s1 = kv_seq(s);
            static_cast<void>(kv_put(s, "other", "x"));
            const auto s2 = kv_seq(s);
            static_cast<void>(kv_put(s, "k", "2"));
            const auto s3 = kv_seq(s);
            static_cast<void>(kv_erase(s, "k"));
            const auto s4 = kv_seq(s);
            const auto at = [&](std::uint64_t q) {
                const auto r = kv_get_as_of(s, "k", q);
                return r.is_ok() ? *r : std::optional<std::string>("<error>");
            };
            expect(at(s0) == std::nullopt, "before the first write the key was absent");
            expect(at(s1) == "1" && at(s2) == "1", "a value holds until the next change of that key");
            expect(at(s3) == "2", "then the next");
            expect(at(s4) == std::nullopt, "after the erase it is absent");
            expect(kv_value(s, "k") == std::nullopt, "and the store agrees");
        });

        run("version_cas_swaps_only_on_the_expected_version", [](auto& s, const auto& expect) {
            expect(kv_is(s.compare_and_swap_version(kv_b("k"), 0, kv_b("a")), true) && kv_value(s, "k") == "a",
                   "expected 0 creates a key never written");
            expect(kv_is(s.compare_and_swap_version(kv_b("k"), 0, kv_b("b")), false) && kv_value(s, "k") == "a",
                   "expected 0 on a written key refuses and changes nothing");
            const auto before = kv_seq(s);
            expect(kv_is(s.compare_and_swap_version(kv_b("k"), 5, kv_b("b")), false) && kv_seq(s) == before,
                   "a wrong version refuses; the sequence does not move");
            expect(kv_is(s.compare_and_swap_version(kv_b("k"), 1, kv_b("b")), true) && kv_value(s, "k") == "b" &&
                       kv_ver(s, "k") == 2,
                   "the right version swaps and adds a revision");
            expect(kv_is(s.compare_and_swap_version(kv_b("k"), 2, std::nullopt), true) && kv_value(s, "k") == std::nullopt &&
                       kv_ver(s, "k") == 3,
                   "desired nullopt erases, as a tombstone");
            expect(kv_is(s.compare_and_swap_version(kv_b("k"), 0, kv_b("c")), false),
                   "an erased key is not version 0: expected 0 refuses");
            expect(kv_is(s.compare_and_swap_version(kv_b("k"), 3, kv_b("c")), true) && kv_ver(s, "k") == 4,
                   "the tombstone's version re-creates it");
            const auto s5 = kv_seq(s);
            expect(kv_is(s.compare_and_swap_version(kv_b("never"), 0, std::nullopt), true) && kv_seq(s) == s5 &&
                       kv_ver(s, "never") == 0,
                   "absent to absent at version 0 succeeds and changes nothing");
        });

        run("version_cas_absent_to_absent_changes_nothing", [](auto& s, const auto& expect) {
            const auto s0 = kv_seq(s);
            expect(kv_is(s.compare_and_swap_version(kv_b("never"), 0, std::nullopt), true), "absent to absent at version 0 is true");
            expect(kv_seq(s) == s0 && kv_ver(s, "never") == 0 && kv_revisions(s, "never").empty(),
                   "and adds no revision and no sequence");
            static_cast<void>(kv_put(s, "k", "1"));
            static_cast<void>(kv_erase(s, "k"));
            const auto s1 = kv_seq(s);
            expect(kv_is(s.compare_and_swap_version(kv_b("k"), 2, std::nullopt), true), "erasing a tombstone at its version is true");
            expect(kv_seq(s) == s1 && kv_ver(s, "k") == 2 && kv_revisions(s, "k").size() == 2, "and changes nothing");
            expect(kv_is(s.compare_and_swap_version(kv_b("k"), 1, std::nullopt), false), "at another version it is refused");
        });

        run("version_cas_detects_aba", [](auto& s, const auto& expect) {
            static_cast<void>(kv_put(s, "k", "A"));
            const auto seen = kv_ver(s, "k");
            static_cast<void>(kv_put(s, "k", "B"));
            static_cast<void>(kv_put(s, "k", "A"));
            expect(kv_is(s.compare_and_swap_version(kv_b("k"), seen, kv_b("C")), false) && kv_value(s, "k") == "A",
                   "the value is A again, but the version moved on: refused");
        });

        run("read_as_of_a_sequence_not_reached_is_invalid_argument", [](auto& s, const auto& expect) {
            static_cast<void>(kv_put(s, "k", "1"));
            const auto now = kv_seq(s);
            const auto future = kv_get_as_of(s, "k", now + 1);
            expect(future.is_err() && future.unwrap_err_unchecked() == kv_errc::invalid_argument,
                   "a sequence the store has not reached is invalid_argument");
            expect(kv_value(s, "k") == "1" && kv_seq(s) == now, "and changes nothing");
            expect(kv_get_as_of(s, "k", now).is_ok(), "the current sequence answers");
        });

        run("history_visitor_can_stop", [](auto& s, const auto& expect) {
            for (int i = 0; i < 5; ++i)
                static_cast<void>(kv_put(s, "k", std::string(1, static_cast<char>('0' + i))));
            std::size_t seen = 0;
            const auto n = kv_history_of(s, "k", [&](const kv_revision&) { return ++seen < 2; });
            expect(kv_is(n, std::size_t{2}) && seen == 2, "returning false stops the walk; the count includes the stopper");
        });

        run("history_is_per_key", [](auto& s, const auto& expect) {
            static_cast<void>(kv_put(s, "a", "1"));
            static_cast<void>(kv_put(s, "ab", "1"));
            static_cast<void>(kv_put(s, "ab", "2"));
            expect(kv_revisions(s, "a").size() == 1 && kv_revisions(s, "ab").size() == 2, "a key's history is only its own");
        });

        if constexpr (!std::is_null_pointer_v<std::remove_cvref_t<Prune>>) {
            run("a_pruned_moment_is_not_retained", [&prune](auto& s, const auto& expect) {
                static_cast<void>(kv_put(s, "k", "1"));
                const auto s1 = kv_seq(s);
                static_cast<void>(kv_put(s, "k", "2"));
                const auto s2 = kv_seq(s);
                static_cast<void>(kv_put(s, "k", "3"));
                const auto s3 = kv_seq(s);
                prune(s, s3);
                const auto old = kv_get_as_of(s, "k", s1);
                expect(old.is_err() && old.unwrap_err_unchecked() == kv_errc::not_retained,
                       "a moment older than the store retains is not_retained, never a wrong value");
                const auto older = kv_get_as_of(s, "k", s2);
                expect(older.is_err() && older.unwrap_err_unchecked() == kv_errc::not_retained, "for every pruned moment");
                const auto kept = kv_get_as_of(s, "k", s3);
                expect(kept.is_ok() && *kept == "3", "the retained moment still answers");
                expect(kv_ver(s, "k") == 3 && kv_value(s, "k") == "3", "version_of and the value are unaffected");
                const auto h = kv_revisions(s, "k");
                expect(!h.empty() && h.back().version == 3 && h.front().version >= 1, "history visits what is retained");
                const auto future = kv_get_as_of(s, "k", s3 + 1);
                expect(future.is_err() && future.unwrap_err_unchecked() == kv_errc::invalid_argument,
                       "a sequence not reached is still invalid_argument");
            });
        }
        return report;
    }
}

#endif /* snicholls_core_interfaces_kv_history_conformance_hpp */
