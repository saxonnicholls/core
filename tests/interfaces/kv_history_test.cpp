//
//  kv_history_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/interfaces/kv_history.hpp>, kv_history_reference.hpp and kv_history_conformance.hpp: the
//  reference passes the history kit directly and through the virtual interfaces, and the store, cas and history kits
//  together; the kit catches stores that break the contract.
//

#include <snicholls/core/interfaces/key_value_store.hpp>
#include <snicholls/core/interfaces/key_value_store_conformance.hpp>
#include <snicholls/core/interfaces/kv_cas.hpp>
#include <snicholls/core/interfaces/kv_history.hpp>
#include <snicholls/core/interfaces/kv_history_conformance.hpp>
#include <snicholls/core/interfaces/kv_history_reference.hpp>

#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <string>
#include <type_traits>

using namespace snicholls;

namespace {

static_assert(std::is_abstract_v<kv_history_interface>);
static_assert(kv_history<reference_kv_history_store>);
static_assert(key_value_store<reference_kv_history_store>);

std::string failures(const kv_conformance_report& r)
{
    std::string out;
    for (const auto& f : r.failures)
        out += std::string(f.check) + ": " + std::string(f.expectation) + "\n";
    return out;
}

kv_bytes b(std::string_view s) { return kv_bytes_of(s); }

// The store through key_value_store_interface and its history through kv_history_interface: the virtual form a
// component written against both interfaces sees.
class virtual_history {
public:
    virtual_history() : store_(model_), history_(model_) {}
    result<bool, kv_errc> read(kv_bytes k, kv_read_visitor fn) const { return store().read(k, fn); }
    result<bool, kv_errc> contains(kv_bytes k) const { return store().contains(k); }
    result<std::size_t, kv_errc> scan(const kv_range& r, kv_scan_visitor fn) const { return store().scan(r, fn); }
    result<std::uint64_t, kv_errc> sequence() const { return store().sequence(); }
    result<void, kv_errc> put(kv_bytes k, kv_bytes v) { return store_.put(k, v); }
    result<bool, kv_errc> insert(kv_bytes k, kv_bytes v) { return store_.insert(k, v); }
    result<bool, kv_errc> erase(kv_bytes k) { return store_.erase(k); }
    result<std::size_t, kv_errc> erase_range(const kv_range& r) { return store_.erase_range(r); }
    result<void, kv_errc> apply(std::span<const kv_write> w) { return store_.apply(w); }
    result<std::uint64_t, kv_errc> version_of(kv_bytes k) const { return hist().version_of(k); }
    result<std::size_t, kv_errc> history(kv_bytes k, kv_history_visitor fn) const { return hist().history(k, fn); }
    result<bool, kv_errc> read_as_of(kv_bytes k, std::uint64_t s, kv_read_visitor fn) const { return hist().read_as_of(k, s, fn); }
    result<bool, kv_errc> compare_and_swap_version(kv_bytes k, std::uint64_t e, std::optional<kv_bytes> d)
    {
        return history_.compare_and_swap_version(k, e, d);
    }

private:
    const key_value_store_interface& store() const { return store_; }
    const kv_history_interface& hist() const { return history_; }
    reference_kv_history_store model_;
    key_value_store_adapter<reference_kv_history_store&> store_;
    kv_history_adapter<reference_kv_history_store&> history_;
};
static_assert(kv_history<virtual_history>);

TEST(KvHistoryKit, PassesOnTheReference)
{
    const auto report = run_kv_history_conformance([] { return std::make_unique<reference_kv_history_store>(); });
    EXPECT_EQ(report.checks, 13U);
    EXPECT_TRUE(report.ok()) << failures(report);
}

TEST(KvHistoryKit, PassesThroughTheVirtualInterfaces)
{
    const auto report = run_kv_history_conformance([] { return std::make_unique<virtual_history>(); });
    EXPECT_TRUE(report.ok()) << failures(report);
}

TEST(KvHistoryReference, IsAFullStoreAndCasToo)
{
    const auto store = run_kv_conformance([] { return std::make_unique<reference_kv_history_store>(); });
    EXPECT_TRUE(store.ok()) << failures(store);
    reference_kv_history_store s;
    const auto cas = check_kv_cas(s);
    EXPECT_FALSE(cas) << *cas;
}

TEST(KvHistoryReference, ReadAsOfTheFutureIsInvalid)
{
    reference_kv_history_store s;
    ASSERT_TRUE(kv_put(s, "k", "v").is_ok());
    const auto r = s.read_as_of(b("k"), *s.sequence() + 1, [](kv_bytes) {});
    ASSERT_TRUE(r.is_err());
    EXPECT_EQ(r.unwrap_err_unchecked(), kv_errc::invalid_argument);
}

TEST(KvHistoryReference, ASnapshotIsReadAsOfItsSequence)
{
    reference_kv_history_store s;
    ASSERT_TRUE(kv_put(s, "k", "1").is_ok());
    auto snap = s.snapshot();
    ASSERT_TRUE(snap.is_ok());
    ASSERT_TRUE(kv_put(s, "k", "2").is_ok());
    EXPECT_EQ(*kv_get(*snap, "k"), "1");
    EXPECT_EQ(*kv_get(s, "k"), "2");
}

TEST(KvHistoryAdapter, VisitorExceptionsPropagateUnchanged)
{
    reference_kv_history_store s;
    ASSERT_TRUE(kv_put(s, "k", "1").is_ok());
    kv_history_adapter<reference_kv_history_store&> h(s);
    const kv_history_interface& i = h;
    EXPECT_THROW(static_cast<void>(i.history(b("k"), [](const kv_revision&) -> bool { throw std::logic_error("mine"); })),
                 std::logic_error);
    EXPECT_THROW(static_cast<void>(i.read_as_of(b("k"), 1, [](kv_bytes) { throw std::logic_error("mine"); })), std::logic_error);
}

// --- the kit catches broken stores ---

// A store whose version CAS ignores the version (value-only thinking): fails the version checks.
struct ignores_version : reference_kv_history_store {
    result<bool, kv_errc> compare_and_swap_version(kv_bytes k, std::uint64_t, std::optional<kv_bytes> d)
    {
        if (d)
            return put(k, *d).is_ok() ? result<bool, kv_errc>(ok(true)) : result<bool, kv_errc>(err(kv_errc::backend));
        return erase(k);
    }
};

// A store that forgets the history on erase (versions restart): fails the tombstone checks.
struct forgets_on_erase {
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
        const auto present = inner.contains(k);
        if (present.is_ok() && !*present)
            return ok(std::uint64_t{0});   // the bug: an erased key looks never written
        return inner.version_of(k);
    }
    result<std::size_t, kv_errc> history(kv_bytes k, kv_history_visitor fn) const { return inner.history(k, fn); }
    result<bool, kv_errc> read_as_of(kv_bytes k, std::uint64_t s, kv_read_visitor fn) const { return inner.read_as_of(k, s, fn); }
    result<bool, kv_errc> compare_and_swap_version(kv_bytes k, std::uint64_t e, std::optional<kv_bytes> d)
    {
        return inner.compare_and_swap_version(k, e, d);
    }
};

TEST(KvHistoryKit, CatchesAVersionCasThatIgnoresTheVersion)
{
    const auto report = run_kv_history_conformance([] { return std::make_unique<ignores_version>(); });
    EXPECT_TRUE(report.failed("version_cas_swaps_only_on_the_expected_version"));
    EXPECT_TRUE(report.failed("version_cas_detects_aba"));
}

TEST(KvHistoryKit, CatchesVersionsThatRestartAfterAnErase)
{
    const auto report = run_kv_history_conformance([] { return std::make_unique<forgets_on_erase>(); });
    EXPECT_TRUE(report.failed("erase_leaves_a_tombstone_and_versions_continue"));
}

} // namespace
