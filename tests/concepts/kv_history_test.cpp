//
//  kv_history_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/concepts/kv_history.hpp>: which types model kv_history and which do not (at compile time),
//  kv_revision's defaults, and the conveniences kv_version_of, kv_history_of, kv_get_as_of and
//  kv_compare_and_swap_version over text keys on the reference store.
//

#include <snicholls/core/concepts/kv_history.hpp>
#include <snicholls/core/interfaces/key_value_store_reference.hpp>
#include <snicholls/core/interfaces/kv_history.hpp>
#include <snicholls/core/interfaces/kv_history_reference.hpp>

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

using namespace snicholls;

namespace {

// --- models ---
static_assert(kv_history<reference_kv_history_store>);
static_assert(kv_history<kv_history_interface>);
static_assert(kv_history<kv_history_adapter<reference_kv_history_store>>);
static_assert(kv_history<kv_history_adapter<reference_kv_history_store&>>);
static_assert(kv_writable<reference_kv_history_store>);
static_assert(!kv_history<const reference_kv_history_store>);   // the version swap writes

// --- not models ---
static_assert(!kv_history<reference_key_value_store>);   // a store without history
static_assert(!kv_history<int>);

struct no_history {   // everything but history()
    result<std::uint64_t, kv_errc> version_of(kv_bytes) const;
    result<bool, kv_errc> read_as_of(kv_bytes, std::uint64_t, kv_read_visitor) const;
    result<bool, kv_errc> compare_and_swap_version(kv_bytes, std::uint64_t, std::optional<kv_bytes>);
};
struct plain_version {   // version_of answers a bare number: storage failure would be lost
    std::uint64_t version_of(kv_bytes) const;
    result<std::size_t, kv_errc> history(kv_bytes, kv_history_visitor) const;
    result<bool, kv_errc> read_as_of(kv_bytes, std::uint64_t, kv_read_visitor) const;
    result<bool, kv_errc> compare_and_swap_version(kv_bytes, std::uint64_t, std::optional<kv_bytes>);
};
struct cannot_erase {   // the version swap takes a value only: it cannot erase
    result<std::uint64_t, kv_errc> version_of(kv_bytes) const;
    result<std::size_t, kv_errc> history(kv_bytes, kv_history_visitor) const;
    result<bool, kv_errc> read_as_of(kv_bytes, std::uint64_t, kv_read_visitor) const;
    result<bool, kv_errc> compare_and_swap_version(kv_bytes, std::uint64_t, kv_bytes);
};
struct mutable_reads {   // the reads are not const
    result<std::uint64_t, kv_errc> version_of(kv_bytes);
    result<std::size_t, kv_errc> history(kv_bytes, kv_history_visitor);
    result<bool, kv_errc> read_as_of(kv_bytes, std::uint64_t, kv_read_visitor);
    result<bool, kv_errc> compare_and_swap_version(kv_bytes, std::uint64_t, std::optional<kv_bytes>);
};
static_assert(!kv_history<no_history>);
static_assert(!kv_history<plain_version>);
static_assert(!kv_history<cannot_erase>);
static_assert(!kv_history<mutable_reads>);

// --- kv_revision ---
static_assert(std::is_aggregate_v<kv_revision> && std::is_trivially_copyable_v<kv_revision>);
static_assert(kv_revision{}.version == 0 && kv_revision{}.sequence == 0 && !kv_revision{}.erased && kv_revision{}.value.empty());
static_assert(std::is_same_v<kv_history_visitor, function_ref<bool(const kv_revision&)>>);

kv_bytes b(std::string_view s) { return kv_bytes_of(s); }

} // namespace

TEST(KvHistoryConcept, VersionOfIsZeroForAKeyNeverWrittenThenCounts)
{
    reference_kv_history_store s;
    EXPECT_EQ(*kv_version_of(s, std::string_view{"k"}), 0U);
    ASSERT_TRUE(kv_put(s, "k", "1").is_ok());
    ASSERT_TRUE(kv_put(s, "k", "2").is_ok());
    EXPECT_EQ(*kv_version_of(s, std::string{"k"}), 2U);
}

TEST(KvHistoryConcept, HistoryOfTakesAVoidOrABoolVisitor)
{
    reference_kv_history_store s;
    for (const char* v : {"a", "b", "c"})
        ASSERT_TRUE(kv_put(s, "k", v).is_ok());
    std::vector<std::string> all;
    EXPECT_EQ(*kv_history_of(s, "k", [&](const kv_revision& r) {
        all.emplace_back(reinterpret_cast<const char*>(r.value.data()), r.value.size());
    }),
              3U);
    EXPECT_EQ(all, (std::vector<std::string>{"a", "b", "c"}));
    std::vector<std::uint64_t> versions;
    EXPECT_EQ(*kv_history_of(s, "k", [&](const kv_revision& r) {
        versions.push_back(r.version);
        return r.version < 2;
    }),
              2U);
    EXPECT_EQ(versions, (std::vector<std::uint64_t>{1, 2}));
    EXPECT_EQ(*kv_history_of(s, "missing", [](const kv_revision&) {}), 0U);
}

TEST(KvHistoryConcept, GetAsOfCopiesThePastValueOrNullopt)
{
    reference_kv_history_store s;
    const std::uint64_t empty = *s.sequence();
    ASSERT_TRUE(kv_put(s, "k", "old").is_ok());
    const std::uint64_t first = *s.sequence();
    ASSERT_TRUE(kv_put(s, "k", "new").is_ok());
    EXPECT_EQ(*kv_get_as_of(s, "k", first), "old");
    EXPECT_EQ(*kv_get_as_of(s, "k", *s.sequence()), "new");
    EXPECT_EQ(*kv_get_as_of(s, "k", empty), std::nullopt);
    EXPECT_EQ(kv_get_as_of(s, "k", *s.sequence() + 1).unwrap_err(), kv_errc::invalid_argument);
}

TEST(KvHistoryConcept, GetAsOfAPrunedMomentIsNotRetained)
{
    reference_kv_history_store s;
    ASSERT_TRUE(kv_put(s, "k", "old").is_ok());
    const std::uint64_t first = *s.sequence();
    ASSERT_TRUE(kv_put(s, "k", "new").is_ok());
    s.prune_before(*s.sequence());
    EXPECT_EQ(kv_get_as_of(s, "k", first).unwrap_err(), kv_errc::not_retained);
    EXPECT_EQ(*kv_get_as_of(s, "k", *s.sequence()), "new");
}

TEST(KvHistoryConcept, CompareAndSwapVersionSwapsOnlyAtTheExpectedVersion)
{
    reference_kv_history_store s;
    EXPECT_TRUE(*kv_compare_and_swap_version(s, std::string_view{"k"}, 0, b("a")));    // 0: never written
    EXPECT_FALSE(*kv_compare_and_swap_version(s, std::string_view{"k"}, 0, b("b")));   // now version 1
    EXPECT_TRUE(*kv_compare_and_swap_version(s, std::string_view{"k"}, 1, std::nullopt));
    EXPECT_EQ(*kv_version_of(s, "k"), 2U);   // the tombstone keeps the version
    EXPECT_FALSE(*kv_contains(s, "k"));
}
