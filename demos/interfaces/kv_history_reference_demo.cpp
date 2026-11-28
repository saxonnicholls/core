//
//  kv_history_reference_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/interfaces/kv_history_reference.hpp>: the reference store's versions, tombstones, batches,
//  snapshots, point-in-time reads and its retention hook prune_before. Exits non-zero if a result is not the one
//  documented.
//

#include <snicholls/core/interfaces/kv_history_reference.hpp>

#include <cstdint>
#include <cstdio>
#include <optional>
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
} // namespace

int main()
{
    std::printf("snicholls-core interfaces/kv_history_reference.hpp demo\n");
    //! [reference]
    reference_kv_history_store store;
    static_cast<void>(kv_put(store, "order/1", "new"));       // version 1, sequence 1
    static_cast<void>(kv_put(store, "order/1", "filled"));    // version 2, sequence 2
    static_cast<void>(kv_erase(store, "order/1"));            // version 3: a tombstone, sequence 3
    const auto version = kv_version_of(store, "order/1");     // 3: an erased key keeps its version
    const auto then = kv_get_as_of(store, "order/1", 1);      // "new"
    const std::size_t dropped = store.prune_before(2);        // keep what is in force from sequence 2
    const auto pruned = kv_get_as_of(store, "order/1", 1);    // kv_errc::not_retained
    //! [reference]
    check(version && *version == 3, "an erased key keeps its version");
    check(then && *then == "new", "read as of sequence 1");
    check(dropped == 1 && store.retained_from() == 2, "pruning dropped the superseded first revision");
    check(pruned.is_err() && pruned.unwrap_err_unchecked() == kv_errc::not_retained, "a pruned moment is not_retained");
    check(*kv_get_as_of(store, "order/1", 2) == "filled", "the retained moment still answers");

    // Re-creating the key continues its numbering; a batch shares one sequence.
    kv_write_batch batch;
    batch.put("order/1", "reopened").put("order/2", "new").insert("order/3", "new");
    check(store.apply(batch).is_ok() && *kv_version_of(store, "order/1") == 4, "re-created at version 4");
    std::uint64_t first = 0, last = 0;
    static_cast<void>(kv_history_of(store, "order/2", [&](const kv_revision& r) { first = r.sequence; }));
    static_cast<void>(kv_history_of(store, "order/1", [&](const kv_revision& r) { last = r.sequence; }));
    check(first == last && first == *store.sequence(), "the batch's revisions share its sequence");
    kv_write_batch conflict;
    conflict.put("order/4", "x").insert("order/3", "again");
    check(store.apply(conflict).unwrap_err() == kv_errc::conflict && *kv_version_of(store, "order/4") == 0,
          "a failed batch adds no revision");

    // insert, erase_range, value and version swaps.
    check(!*kv_insert(store, "order/2", "dup") && *kv_insert(store, "order/5", "new"), "insert only when absent");
    check(*store.compare_and_swap(b("order/5"), b("new"), b("sent")) && *kv_version_of(store, "order/5") == 2,
          "a value swap is a revision");
    check(*store.compare_and_swap_version(b("order/5"), 2, b("done")) && !*store.compare_and_swap_version(b("order/5"), 2, b("x")),
          "a version swap at version 2, then refused");
    check(*store.compare_and_swap_version(b("never"), 0, std::nullopt) && *kv_version_of(store, "never") == 0,
          "absent to absent is true and changes nothing");

    auto snap = store.snapshot();
    check(snap.is_ok() && *snap->sequence() == *store.sequence(), "a snapshot is the current sequence");
    check(*store.erase_range(kv_range::prefixed(b("order/"))) == 4, "erase_range tombstones each key");
    check(*kv_count(*snap) == 4 && *snap->contains(b("order/2")) && *kv_get(*snap, "order/5") == "done",
          "the snapshot still sees them");
    std::size_t live = 0;
    static_cast<void>(store.scan(kv_range::all(), [&](kv_bytes, kv_bytes) {
        ++live;
        return true;
    }));
    check(live == 0 && !*store.contains(b("order/2")) && !*kv_get(store, "order/2"), "the store does not");
    check(store.read_as_of(b("order/1"), *store.sequence() + 1, [](kv_bytes) {}).unwrap_err() == kv_errc::invalid_argument,
          "a sequence not reached is invalid_argument");
    store.prune_before(*store.sequence());
    check(snap->read(b("order/2"), [](kv_bytes) {}).unwrap_err() == kv_errc::not_retained, "once pruned past, the snapshot is not_retained");
    std::size_t kept = 0;
    check(*store.history(b("order/5"), [&](const kv_revision& r) {
        ++kept;
        return r.erased;
    }) == 1 && kept == 1,
          "history visits what is retained: the tombstone");
    return failures == 0 ? 0 : 1;
}
