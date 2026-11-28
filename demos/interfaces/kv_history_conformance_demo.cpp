//
//  kv_history_conformance_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/interfaces/kv_history_conformance.hpp>: the history kit run on the reference, with and
//  without its retention hook, and on a store that forgets versions on erase, with what it reports. Exits non-zero if
//  a result is not the one documented.
//

#include <snicholls/core/interfaces/kv_history_conformance.hpp>
#include <snicholls/core/interfaces/kv_history_reference.hpp>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <span>

using namespace snicholls;

namespace {
int failures = 0;
void check(bool ok, const char* what)
{
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok)
        ++failures;
}

// A store whose version CAS compares nothing: what a backend that forgot the WHERE clause would do.
struct careless_store : reference_kv_history_store {
    result<bool, kv_errc> compare_and_swap_version(kv_bytes k, std::uint64_t, std::optional<kv_bytes> d)
    {
        if (!d)
            return erase(k);
        static_cast<void>(put(k, *d));
        return ok(true);
    }
};
} // namespace

int main()
{
    std::printf("snicholls-core interfaces/kv_history_conformance.hpp demo\n");
    //! [kit]
    const kv_conformance_report report = run_kv_history_conformance(
        [] { return std::make_unique<reference_kv_history_store>(); },          // a fresh store per check
        [](reference_kv_history_store& s, std::uint64_t n) { s.prune_before(n); });   // its retention policy
    for (const auto& f : report.failures)
        std::printf("    %.*s: %.*s\n", static_cast<int>(f.check.size()), f.check.data(), static_cast<int>(f.expectation.size()),
                    f.expectation.data());
    //! [kit]
    check(report.ok() && report.checks == 16, "the reference passes all 16 checks");
    const auto without = run_kv_history_conformance([] { return std::make_unique<reference_kv_history_store>(); });
    check(without.ok() && without.checks == 15, "without a prune hook, 15 (no retention check)");

    const auto careless = run_kv_history_conformance([] { return std::make_unique<careless_store>(); });
    std::printf("  a careless store fails:\n");
    for (const auto& f : careless.failures)
        std::printf("    %.*s: %.*s\n", static_cast<int>(f.check.size()), f.check.data(), static_cast<int>(f.expectation.size()),
                    f.expectation.data());
    check(careless.failed("version_cas_detects_aba") && careless.failed("version_cas_swaps_only_on_the_expected_version"),
          "a version CAS that compares nothing fails the version checks");
    check(!careless.failed("history_is_per_key"), "and only those that test it");
    return failures == 0 ? 0 : 1;
}
