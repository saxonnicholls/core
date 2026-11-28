//
//  kv_history_reference_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/interfaces/kv_history_reference.hpp>: the reference passes the history, store and cas kits;
//  its snapshots read as of their sequence; read_as_of beyond the store is invalid_argument; prune_before drops what is
//  superseded and makes a pruned moment not_retained.
//

#include <snicholls/core/interfaces/key_value_store_conformance.hpp>
#include <snicholls/core/interfaces/kv_cas.hpp>
#include <snicholls/core/interfaces/kv_history_conformance.hpp>
#include <snicholls/core/interfaces/kv_history_reference.hpp>

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

using namespace snicholls;

namespace {

static_assert(key_value_store<reference_kv_history_store>);
static_assert(kv_cas<reference_kv_history_store>);
static_assert(kv_history<reference_kv_history_store>);
static_assert(kv_readable<reference_kv_history_snapshot>);
static_assert(!std::is_copy_constructible_v<reference_kv_history_store> && !std::is_copy_assignable_v<reference_kv_history_store>);
static_assert(noexcept(std::declval<reference_kv_history_store&>().prune_before(0)));

std::string failures(const kv_conformance_report& r)
{
    std::string out;
    for (const auto& f : r.failures)
        out += std::string(f.check) + ": " + std::string(f.expectation) + "\n";
    return out;
}

kv_bytes b(std::string_view s) { return kv_bytes_of(s); }

std::vector<std::uint64_t> versions(const reference_kv_history_store& s, std::string_view key)
{
    std::vector<std::uint64_t> out;
    static_cast<void>(kv_history_of(s, key, [&](const kv_revision& r) { out.push_back(r.version); }));
    return out;
}

} // namespace

TEST(KvHistoryReference, PassesTheHistoryKitWithAndWithoutPruning)
{
    const auto plain = run_kv_history_conformance([] { return std::make_unique<reference_kv_history_store>(); });
    EXPECT_EQ(plain.checks, 15U);
    EXPECT_TRUE(plain.ok()) << failures(plain);
    const auto pruned = run_kv_history_conformance([] { return std::make_unique<reference_kv_history_store>(); },
                                                   [](reference_kv_history_store& s, std::uint64_t n) { s.prune_before(n); });
    EXPECT_EQ(pruned.checks, 16U);
    EXPECT_TRUE(pruned.ok()) << failures(pruned);
}

TEST(KvHistoryReference, IsAFullStoreAndCasToo)
{
    const auto store = run_kv_conformance([] { return std::make_unique<reference_kv_history_store>(); });
    EXPECT_TRUE(store.ok()) << failures(store);
    reference_kv_history_store s;
    EXPECT_EQ(check_kv_cas(s), std::nullopt);
}

TEST(KvHistoryReference, ReadAsOfTheFutureIsInvalid)
{
    reference_kv_history_store s;
    EXPECT_EQ(s.read_as_of(b("k"), 1, [](kv_bytes) {}).unwrap_err(), kv_errc::invalid_argument);
    ASSERT_TRUE(kv_put(s, "k", "v").is_ok());
    EXPECT_EQ(s.read_as_of(b("k"), *s.sequence() + 1, [](kv_bytes) {}).unwrap_err(), kv_errc::invalid_argument);
    EXPECT_TRUE(*s.read_as_of(b("k"), *s.sequence(), [](kv_bytes) {}));
}

TEST(KvHistoryReference, ASnapshotIsReadAsOfItsSequence)
{
    reference_kv_history_store s;
    ASSERT_TRUE(kv_put(s, "k", "1").is_ok());
    ASSERT_TRUE(kv_put(s, "gone", "x").is_ok());
    auto snap = s.snapshot();
    ASSERT_TRUE(snap.is_ok());
    ASSERT_TRUE(kv_put(s, "k", "2").is_ok());
    ASSERT_TRUE(kv_erase(s, "gone").is_ok());
    ASSERT_TRUE(kv_put(s, "new", "y").is_ok());
    EXPECT_EQ(*kv_get(*snap, "k"), "1");
    EXPECT_TRUE(*snap->contains(b("gone")));
    EXPECT_FALSE(*snap->contains(b("new")));
    EXPECT_EQ(*kv_count(*snap), 2U);
    EXPECT_EQ(*snap->sequence(), 2U);
    EXPECT_EQ(*kv_get(s, "k"), "2");
    EXPECT_EQ(*kv_count(s), 2U);
}

TEST(KvHistoryReference, EveryRevisionIsKeptUntilPruned)
{
    reference_kv_history_store s;
    for (const char* v : {"1", "2", "3"})
        ASSERT_TRUE(kv_put(s, "k", v).is_ok());
    ASSERT_TRUE(kv_erase(s, "k").is_ok());
    EXPECT_EQ(versions(s, "k"), (std::vector<std::uint64_t>{1, 2, 3, 4}));
    EXPECT_EQ(s.retained_from(), 0U);
}

TEST(KvHistoryReference, PruneBeforeDropsWhatIsSupersededAndMakesItNotRetained)
{
    reference_kv_history_store s;
    ASSERT_TRUE(kv_put(s, "k", "1").is_ok());   // sequence 1
    ASSERT_TRUE(kv_put(s, "k", "2").is_ok());   // 2
    ASSERT_TRUE(kv_put(s, "j", "x").is_ok());   // 3
    ASSERT_TRUE(kv_put(s, "k", "3").is_ok());   // 4
    auto old_snapshot = s.snapshot();
    ASSERT_TRUE(old_snapshot.is_ok());
    ASSERT_TRUE(kv_put(s, "k", "4").is_ok());   // 5

    EXPECT_EQ(s.prune_before(3), 1U);   // k's version 1 was superseded at 2; version 2 is in force at 3
    EXPECT_EQ(s.retained_from(), 3U);
    EXPECT_EQ(versions(s, "k"), (std::vector<std::uint64_t>{2, 3, 4}));
    EXPECT_EQ(versions(s, "j"), (std::vector<std::uint64_t>{1}));
    EXPECT_EQ(s.read_as_of(b("k"), 2, [](kv_bytes) {}).unwrap_err(), kv_errc::not_retained);
    EXPECT_EQ(*kv_get_as_of(s, "k", 3), "2");
    EXPECT_EQ(*kv_get_as_of(s, "k", 4), "3");
    EXPECT_EQ(*old_snapshot->sequence(), 4U);
    EXPECT_EQ(*kv_get(*old_snapshot, "k"), "3");   // its sequence is still retained

    EXPECT_EQ(s.prune_before(2), 0U);   // never goes back
    EXPECT_EQ(s.retained_from(), 3U);
    EXPECT_EQ(s.prune_before(99), 2U);   // past the store: taken as the store's sequence (5)
    EXPECT_EQ(s.retained_from(), 5U);
    EXPECT_EQ(versions(s, "k"), (std::vector<std::uint64_t>{4}));
    EXPECT_EQ(*kv_version_of(s, "k"), 4U);
    EXPECT_EQ(*kv_get(s, "k"), "4");
    EXPECT_EQ(*s.sequence(), 5U);   // pruning is not a write
    EXPECT_EQ(old_snapshot->read(b("k"), [](kv_bytes) {}).unwrap_err(), kv_errc::not_retained);
    EXPECT_EQ(old_snapshot->contains(b("k")).unwrap_err(), kv_errc::not_retained);
    EXPECT_EQ(old_snapshot->scan(kv_range::all(), [](kv_bytes, kv_bytes) { return true; }).unwrap_err(), kv_errc::not_retained);
}

TEST(KvHistoryReference, PruningKeepsATombstoneSoVersionsNeverGoBack)
{
    reference_kv_history_store s;
    ASSERT_TRUE(kv_put(s, "k", "1").is_ok());
    ASSERT_TRUE(kv_erase(s, "k").is_ok());
    s.prune_before(*s.sequence());
    EXPECT_EQ(*kv_version_of(s, "k"), 2U);
    EXPECT_FALSE(*kv_compare_and_swap_version(s, std::string_view{"k"}, 0, b("again")));   // not "never written"
    EXPECT_TRUE(*kv_compare_and_swap_version(s, std::string_view{"k"}, 2, b("again")));
    EXPECT_EQ(*kv_version_of(s, "k"), 3U);
}

TEST(KvHistoryReference, AConflictingBatchChangesNothing)
{
    reference_kv_history_store s;
    ASSERT_TRUE(kv_put(s, "present", "1").is_ok());
    kv_write_batch batch;
    batch.put("a", "1").erase("present").insert("present", "2");   // the erase is seen by the insert: applies
    EXPECT_TRUE(s.apply(batch).is_ok());
    EXPECT_EQ(versions(s, "present"), (std::vector<std::uint64_t>{1, 2, 3}));
    kv_write_batch conflict;
    conflict.put("b", "1").insert("present", "3");
    EXPECT_EQ(s.apply(conflict).unwrap_err(), kv_errc::conflict);
    EXPECT_EQ(*kv_version_of(s, "b"), 0U);
    EXPECT_EQ(*s.sequence(), 2U);
}

TEST(KvHistoryReference, ValueCasIsARevisionAndAbsentToAbsentIsNot)
{
    reference_kv_history_store s;
    EXPECT_TRUE(*s.compare_and_swap(b("k"), std::nullopt, std::nullopt));   // absent to absent
    EXPECT_EQ(*s.sequence(), 0U);
    EXPECT_TRUE(*s.compare_and_swap(b("k"), std::nullopt, b("a")));
    EXPECT_FALSE(*s.compare_and_swap(b("k"), b("x"), b("b")));
    EXPECT_TRUE(*s.compare_and_swap(b("k"), b("a"), std::nullopt));
    EXPECT_EQ(versions(s, "k"), (std::vector<std::uint64_t>{1, 2}));
}
