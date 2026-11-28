//
//  kv_history_conformance_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/interfaces/kv_history_conformance.hpp>: the kit is only worth what it catches, so each
//  test hands it a history store broken in one way and checks that exactly the right checks fail.
//

#include <snicholls/core/interfaces/kv_history_conformance.hpp>
#include <snicholls/core/interfaces/kv_history_reference.hpp>

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

using namespace snicholls;

namespace {

enum class flaw { none, ignores_version, forgets_on_erase, future_reads_absent, absent_to_absent_writes,
                  pruned_reads_absent, pruned_is_invalid_argument, sequence_off_by_one, history_ignores_stop,
                  version_of_throws };

// The reference history store, broken in one way.
template <flaw F>
struct broken_history {
    reference_kv_history_store inner;

    result<bool, kv_errc> read(kv_bytes k, kv_read_visitor fn) const { return inner.read(k, fn); }
    result<bool, kv_errc> contains(kv_bytes k) const { return inner.contains(k); }
    result<std::size_t, kv_errc> scan(const kv_range& r, kv_scan_visitor fn) const { return inner.scan(r, fn); }
    result<std::uint64_t, kv_errc> sequence() const { return inner.sequence(); }
    result<void, kv_errc> put(kv_bytes k, kv_bytes v) { return inner.put(k, v); }
    result<bool, kv_errc> insert(kv_bytes k, kv_bytes v) { return inner.insert(k, v); }
    result<bool, kv_errc> erase(kv_bytes k) { return inner.erase(k); }
    result<std::size_t, kv_errc> erase_range(const kv_range& r) { return inner.erase_range(r); }
    result<void, kv_errc> apply(std::span<const kv_write> w) { return inner.apply(w); }

    result<std::uint64_t, kv_errc> version_of(kv_bytes k) const
    {
        if constexpr (F == flaw::version_of_throws) {
            throw std::runtime_error("driver");
        } else {
            if constexpr (F == flaw::forgets_on_erase)
                if (!*inner.contains(k))
                    return ok(std::uint64_t{0});   // an erased key looks never written
            return inner.version_of(k);
        }
    }
    result<std::size_t, kv_errc> history(kv_bytes k, kv_history_visitor fn) const
    {
        if constexpr (F == flaw::sequence_off_by_one)
            return inner.history(k, [&](const kv_revision& r) {
                kv_revision before = r;
                --before.sequence;   // the sequence before the call, not after it
                return fn(before);
            });
        if constexpr (F == flaw::history_ignores_stop)
            return inner.history(k, [&](const kv_revision& r) {
                static_cast<void>(fn(r));
                return true;
            });
        return inner.history(k, fn);
    }
    result<bool, kv_errc> read_as_of(kv_bytes k, std::uint64_t s, kv_read_visitor fn) const
    {
        if constexpr (F == flaw::future_reads_absent)
            if (s > *inner.sequence())
                return ok(false);
        if constexpr (F == flaw::pruned_reads_absent)
            if (s < inner.retained_from())
                return ok(false);
        if constexpr (F == flaw::pruned_is_invalid_argument)
            if (s < inner.retained_from())
                return err(kv_errc::invalid_argument);
        return inner.read_as_of(k, s, fn);
    }
    result<bool, kv_errc> compare_and_swap_version(kv_bytes k, std::uint64_t e, std::optional<kv_bytes> d)
    {
        if constexpr (F == flaw::ignores_version) {
            if (d) {
                if (auto r = inner.put(k, *d); r.is_err())
                    return err(r.unwrap_err_unchecked());
                return ok(true);
            }
            static_cast<void>(inner.erase(k));
            return ok(true);
        }
        if constexpr (F == flaw::absent_to_absent_writes)
            if (!d && !*inner.contains(k) && *inner.version_of(k) == e) {   // writes a tombstone it did not need
                static_cast<void>(inner.put(k, kv_bytes{}));
                static_cast<void>(inner.erase(k));
                return ok(true);
            }
        return inner.compare_and_swap_version(k, e, d);
    }
};

template <flaw F>
kv_conformance_report run()
{
    return run_kv_history_conformance([] { return std::make_unique<broken_history<F>>(); },
                                      [](broken_history<F>& s, std::uint64_t n) { s.inner.prune_before(n); });
}

std::set<std::string> failed_checks(const kv_conformance_report& r)
{
    std::set<std::string> out;
    for (const auto& f : r.failures)
        out.emplace(f.check);
    return out;
}

std::set<std::string> names(std::initializer_list<const char*> l) { return {l.begin(), l.end()}; }

} // namespace

TEST(KvHistoryConformance, RunsEveryCheckAndPassesAnUnbrokenStore)
{
    const auto report = run<flaw::none>();
    EXPECT_EQ(report.checks, 16U);
    EXPECT_TRUE(report.ok());
    EXPECT_FALSE(report.failed("a_new_key_has_version_zero"));
    const auto without = run_kv_history_conformance([] { return std::make_unique<broken_history<flaw::none>>(); });
    EXPECT_EQ(without.checks, 15U);   // no prune hook: no retention check
}

TEST(KvHistoryConformance, CatchesAVersionCasThatIgnoresTheVersion)
{
    EXPECT_EQ(failed_checks(run<flaw::ignores_version>()),
              names({"calls_that_change_nothing_add_no_revision", "version_cas_swaps_only_on_the_expected_version",
                     "version_cas_absent_to_absent_changes_nothing", "version_cas_detects_aba"}));
}

TEST(KvHistoryConformance, CatchesVersionsThatRestartAfterAnErase)
{
    const auto failed = failed_checks(run<flaw::forgets_on_erase>());
    EXPECT_TRUE(failed.contains("erase_leaves_a_tombstone_and_versions_continue"));
    EXPECT_TRUE(failed.contains("version_cas_swaps_only_on_the_expected_version"));
    EXPECT_FALSE(failed.contains("version_cas_detects_aba"));
}

TEST(KvHistoryConformance, CatchesAFutureSequenceReadAsAbsent)
{
    EXPECT_EQ(failed_checks(run<flaw::future_reads_absent>()),
              names({"read_as_of_a_sequence_not_reached_is_invalid_argument", "a_pruned_moment_is_not_retained"}));
}

TEST(KvHistoryConformance, CatchesAnAbsentToAbsentSwapThatWrites)
{
    EXPECT_EQ(failed_checks(run<flaw::absent_to_absent_writes>()),
              names({"version_cas_swaps_only_on_the_expected_version", "version_cas_absent_to_absent_changes_nothing"}));
}

TEST(KvHistoryConformance, CatchesAPrunedMomentReadAsAbsentOrInvalid)
{
    EXPECT_EQ(failed_checks(run<flaw::pruned_reads_absent>()), names({"a_pruned_moment_is_not_retained"}));
    EXPECT_EQ(failed_checks(run<flaw::pruned_is_invalid_argument>()), names({"a_pruned_moment_is_not_retained"}));
}

TEST(KvHistoryConformance, CatchesARevisionSequenceFromBeforeTheCall)
{
    const auto failed = failed_checks(run<flaw::sequence_off_by_one>());
    EXPECT_TRUE(failed.contains("each_change_adds_one_revision"));
    EXPECT_TRUE(failed.contains("revisions_carry_the_store_sequence"));
    EXPECT_TRUE(failed.contains("a_batch_shares_one_sequence"));
}

TEST(KvHistoryConformance, CatchesAHistoryThatIgnoresStop)
{
    EXPECT_EQ(failed_checks(run<flaw::history_ignores_stop>()), names({"history_visitor_can_stop"}));
}

TEST(KvHistoryConformance, RecordsAnExceptionInsteadOfLettingItOut)
{
    const auto report = run<flaw::version_of_throws>();
    EXPECT_FALSE(report.ok());
    bool recorded = false;
    for (const auto& f : report.failures)
        recorded |= f.expectation == "no exception crosses the interface";
    EXPECT_TRUE(recorded);
}
