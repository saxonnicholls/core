//
//  kv_history_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/interfaces/kv_history.hpp>: an optimistic update, the audit trail and a point-in-time read
//  through the virtual interface, with the store's writes through its own interface, and a driver's exception turned
//  into kv_errc. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/interfaces/key_value_store.hpp>
#include <snicholls/core/interfaces/kv_history.hpp>
#include <snicholls/core/interfaces/kv_history_reference.hpp>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

using namespace snicholls;

namespace {
int failures = 0;
void check(bool ok, const char* what)
{
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok)
        ++failures;
}
kv_bytes b(std::string_view s) { return kv_bytes_of(s); }

// A driver whose every call throws: the adapter answers kv_errc instead.
struct broken_driver {
    result<std::uint64_t, kv_errc> version_of(kv_bytes) const { throw std::runtime_error("connection reset"); }
    result<std::size_t, kv_errc> history(kv_bytes, kv_history_visitor) const { throw std::runtime_error("connection reset"); }
    result<bool, kv_errc> read_as_of(kv_bytes, std::uint64_t, kv_read_visitor) const { throw std::runtime_error("connection reset"); }
    result<bool, kv_errc> compare_and_swap_version(kv_bytes, std::uint64_t, std::optional<kv_bytes>)
    {
        throw std::runtime_error("connection reset");
    }
};
} // namespace

int main()
{
    std::printf("snicholls-core interfaces/kv_history.hpp demo\n");
    reference_kv_history_store model;
    //! [virtual]
    // One model, two interfaces: the store's writes and its history.
    std::unique_ptr<key_value_store_interface> store = std::make_unique<key_value_store_adapter<reference_kv_history_store&>>(model);
    std::unique_ptr<kv_history_interface> history = std::make_unique<kv_history_adapter<reference_kv_history_store&>>(model);

    static_cast<void>(store->put(b("limit/desk-7"), b("1000000")));
    const std::uint64_t set_at = *store->sequence();
    const std::uint64_t seen = *history->version_of(b("limit/desk-7"));                      // 1
    const auto raised = history->compare_and_swap_version(b("limit/desk-7"), seen, b("2000000"));
    const auto stale = history->compare_and_swap_version(b("limit/desk-7"), seen, b("500000"));   // read version 1 too late
    //! [virtual]
    check(seen == 1 && raised && *raised, "the first update of version 1 wins");
    check(stale && !*stale, "a stale update by version is refused");

    std::size_t revisions = 0;
    const auto walked = history->history(b("limit/desk-7"), [&](const kv_revision& r) {
        std::printf("    v%llu at sequence %llu\n", static_cast<unsigned long long>(r.version), static_cast<unsigned long long>(r.sequence));
        ++revisions;
        return true;
    });
    check(walked && *walked == 2 && revisions == 2, "the audit trail has two revisions");

    std::optional<std::string_view> then;
    std::string copy;
    const auto found = history->read_as_of(b("limit/desk-7"), set_at, [&](kv_bytes v) {
        copy.assign(reinterpret_cast<const char*>(v.data()), v.size());
        then = copy;
    });
    check(found && *found && then == "1000000", "as of the first sequence, the old limit");
    check(*kv_get_as_of(*history, "limit/desk-7", *store->sequence()) == "2000000", "generic code takes the interface too");
    const auto future = history->read_as_of(b("limit/desk-7"), *store->sequence() + 1, [](kv_bytes) {});
    check(future.is_err() && future.unwrap_err_unchecked() == kv_errc::invalid_argument, "a sequence not reached is invalid_argument");
    model.prune_before(*store->sequence());
    const auto pruned = history->read_as_of(b("limit/desk-7"), set_at, [](kv_bytes) {});
    check(pruned.is_err() && pruned.unwrap_err_unchecked() == kv_errc::not_retained, "a pruned moment is not_retained");

    kv_history_adapter driver{broken_driver{}};
    const kv_history_interface& through = driver;
    check(through.version_of(b("k")).unwrap_err() == kv_errc::backend, "a driver's exception becomes kv_errc::backend");
    check(driver.compare_and_swap_version(b("k"), 0, std::nullopt).unwrap_err() == kv_errc::backend, "on every operation");
    check(through.history(b("k"), [](const kv_revision&) { return true; }).unwrap_err() == kv_errc::backend &&
              through.read_as_of(b("k"), 0, [](kv_bytes) {}).unwrap_err() == kv_errc::backend,
          "the reads too; the adapter owns its driver");
    return failures == 0 ? 0 : 1;
}
