//
//  kv_history_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo of <snicholls/core/concepts/kv_history.hpp>: an optimistic update by version, the audit trail of one key and a
//  point-in-time read, on the reference store. Exits non-zero if anything differs from what is printed.
//

#include <snicholls/core/interfaces/kv_history_reference.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdio>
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
}

int main()
{
    std::printf("snicholls-core concepts/kv_history.hpp demo\n");
    //! [history]
    reference_kv_history_store store;
    static_cast<void>(kv_put(store, "account/7", R"({"status":"pending"})"));
    const std::uint64_t opened = *store.sequence();

    // Two clients read version 1; the first to write wins, the second is refused and must re-read.
    const std::uint64_t seen = *kv_version_of(store, "account/7");
    check(*kv_compare_and_swap_version(store, "account/7", seen, kv_bytes_of(std::string_view(R"({"status":"approved"})"))),
          "the first writer of version 1 wins");
    check(!*kv_compare_and_swap_version(store, "account/7", seen, kv_bytes_of(std::string_view(R"({"status":"rejected"})"))),
          "the second writer of version 1 is refused");

    // The audit trail: every revision, in order, with the store sequence it was made at.
    static_cast<void>(kv_erase(store, "account/7"));
    std::size_t revisions = 0;
    static_cast<void>(kv_history_of(store, "account/7", [&](const kv_revision& r) {
        std::printf("    v%llu at sequence %llu: %s\n", static_cast<unsigned long long>(r.version),
                    static_cast<unsigned long long>(r.sequence),
                    r.erased ? "(erased)" : std::string(reinterpret_cast<const char*>(r.value.data()), r.value.size()).c_str());
        ++revisions;
    }));
    check(revisions == 3, "three revisions: created, approved, erased");

    // What did we know when the account was opened?
    check(*kv_get_as_of(store, "account/7", opened) == R"({"status":"pending"})", "read as of the opening sequence");
    check(!*kv_get(store, "account/7"), "and today it is gone");
    //! [history]
    return failures == 0 ? 0 : 1;
}
