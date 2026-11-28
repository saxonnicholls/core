//
//  kv_history_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/interfaces/kv_history.hpp>: the interface models the concept, the adapter owns or refers
//  to its model, the history kit passes through the virtual interfaces, a model's exceptions become kv_errc and the
//  caller's visitor's exceptions pass unchanged.
//

#include <snicholls/core/interfaces/key_value_store.hpp>
#include <snicholls/core/interfaces/key_value_store_conformance.hpp>
#include <snicholls/core/interfaces/kv_history.hpp>
#include <snicholls/core/interfaces/kv_history_conformance.hpp>
#include <snicholls/core/interfaces/kv_history_reference.hpp>

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

using namespace snicholls;

namespace {

static_assert(std::is_abstract_v<kv_history_interface>);
static_assert(std::has_virtual_destructor_v<kv_history_interface>);
static_assert(!std::is_constructible_v<kv_history_interface>);   // a base, not a value
static_assert(kv_history<kv_history_interface>);
static_assert(std::is_base_of_v<kv_history_interface, kv_history_adapter<reference_kv_history_store&>>);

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
        return static_cast<kv_history_interface&>(history_).compare_and_swap_version(k, e, d);
    }
    void prune_before(std::uint64_t s) { static_cast<void>(model_.prune_before(s)); }

private:
    const key_value_store_interface& store() const { return store_; }
    const kv_history_interface& hist() const { return history_; }
    reference_kv_history_store model_;
    key_value_store_adapter<reference_kv_history_store&> store_;
    kv_history_adapter<reference_kv_history_store&> history_;
};
static_assert(kv_history<virtual_history> && kv_writable<virtual_history>);

// A model whose every operation throws what it is told to.
struct throwing_history {
    enum class mode { bad_alloc, runtime_error };
    mode m = mode::runtime_error;
    [[noreturn]] void raise() const
    {
        if (m == mode::bad_alloc)
            throw std::bad_alloc();
        throw std::runtime_error("driver");
    }
    result<std::uint64_t, kv_errc> version_of(kv_bytes) const { raise(); }
    result<std::size_t, kv_errc> history(kv_bytes, kv_history_visitor) const { raise(); }
    result<bool, kv_errc> read_as_of(kv_bytes, std::uint64_t, kv_read_visitor) const { raise(); }
    result<bool, kv_errc> compare_and_swap_version(kv_bytes, std::uint64_t, std::optional<kv_bytes>) { raise(); }
};
static_assert(kv_history<throwing_history>);
static_assert(std::is_same_v<decltype(kv_history_adapter{throwing_history{}}), kv_history_adapter<throwing_history>>);

// A movable model that counts its swaps: owned by value. (The reference store is not movable: snapshots refer to it.)
struct counting_history {
    std::uint64_t swaps = 0;
    result<std::uint64_t, kv_errc> version_of(kv_bytes) const { return ok(swaps); }
    result<std::size_t, kv_errc> history(kv_bytes, kv_history_visitor) const { return ok(std::size_t{0}); }
    result<bool, kv_errc> read_as_of(kv_bytes, std::uint64_t, kv_read_visitor) const { return ok(false); }
    result<bool, kv_errc> compare_and_swap_version(kv_bytes, std::uint64_t e, std::optional<kv_bytes>)
    {
        if (e != swaps)
            return ok(false);
        ++swaps;
        return ok(true);
    }
};

} // namespace

TEST(KvHistoryInterface, TheKitPassesThroughTheVirtualInterfaces)
{
    const auto report = run_kv_history_conformance([] { return std::make_unique<virtual_history>(); },
                                                   [](virtual_history& s, std::uint64_t n) { s.prune_before(n); });
    EXPECT_EQ(report.checks, 16U);
    EXPECT_TRUE(report.ok()) << failures(report);
}

TEST(KvHistoryInterface, TheInterfaceItselfIsAModelForGenericCode)
{
    reference_kv_history_store model;
    kv_history_adapter<reference_kv_history_store&> adapter(model);
    kv_history_interface& history = adapter;
    EXPECT_TRUE(*kv_compare_and_swap_version(history, std::string_view{"k"}, 0, b("1")));
    EXPECT_EQ(*kv_version_of(history, "k"), 1U);
    EXPECT_EQ(*kv_get_as_of(history, "k", *model.sequence()), "1");
    EXPECT_EQ(*kv_history_of(history, "k", [](const kv_revision&) {}), 1U);
    EXPECT_EQ(&adapter.get(), &model);
}

TEST(KvHistoryAdapter, OwnsAModelGivenByValue)
{
    kv_history_adapter owned{counting_history{}};
    EXPECT_TRUE(*owned.compare_and_swap_version(b("k"), 0, b("v")));
    EXPECT_FALSE(*owned.compare_and_swap_version(b("k"), 0, b("v")));
    EXPECT_EQ(*owned.version_of(b("k")), 1U);
    EXPECT_EQ(owned.get().swaps, 1U);
}

TEST(KvHistoryAdapter, PassesTheModelsErrorsThrough)
{
    reference_kv_history_store model;
    kv_history_adapter<reference_kv_history_store&> adapter(model);
    EXPECT_EQ(adapter.read_as_of(b("k"), 1, [](kv_bytes) {}).unwrap_err(), kv_errc::invalid_argument);
    ASSERT_TRUE(kv_put(model, "k", "1").is_ok());
    ASSERT_TRUE(kv_put(model, "k", "2").is_ok());
    model.prune_before(2);
    EXPECT_EQ(adapter.read_as_of(b("k"), 1, [](kv_bytes) {}).unwrap_err(), kv_errc::not_retained);
}

TEST(KvHistoryAdapter, TranslatesTheModelsExceptions)
{
    for (const auto& [mode, expected] : {std::pair{throwing_history::mode::runtime_error, kv_errc::backend},
                                         std::pair{throwing_history::mode::bad_alloc, kv_errc::out_of_memory}}) {
        kv_history_adapter adapter{throwing_history{mode}};
        const kv_history_interface& reader = adapter;
        EXPECT_EQ(reader.version_of(b("k")).unwrap_err(), expected);
        EXPECT_EQ(reader.history(b("k"), [](const kv_revision&) { return true; }).unwrap_err(), expected);
        EXPECT_EQ(reader.read_as_of(b("k"), 0, [](kv_bytes) {}).unwrap_err(), expected);
        EXPECT_EQ(adapter.compare_and_swap_version(b("k"), 0, std::nullopt).unwrap_err(), expected);
    }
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
    EXPECT_THROW(static_cast<void>(i.history(b("k"), [](const kv_revision&) -> bool { throw std::bad_alloc(); })), std::bad_alloc);
    EXPECT_EQ(*i.version_of(b("k")), 1U);   // the store stays usable
}
