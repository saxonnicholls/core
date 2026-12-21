//
//  radix_tree_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/containers/radix_tree.hpp>: the prefix cache of an inference server. Two chats share a
//  system prompt; the second request reuses its KV slots, locks them while it runs, and an eviction under memory
//  pressure frees only what no request holds. Exits non-zero if a result is not what it documents.
//

#include <snicholls/core/containers/radix_tree.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

int main()
{
    std::printf("snicholls-core radix_tree demo\n");
    bool ok = true;

    //! [radix_tree]
    // Token ids to the KV-cache slot holding each token's keys and values
    snicholls::containers::radix_tree<std::uint32_t, std::int32_t> cache;
    std::int32_t next_slot = 0;
    const auto slots_for = [&](std::size_t n) {
        std::vector<std::int32_t> s(n);
        for (auto& x : s)
            x = next_slot++;
        return s;
    };

    // Request 1: system prompt 1 2 3 4, then the user's 7 8; prefill computes every slot, then caches them
    const std::vector<std::uint32_t> first{1, 2, 3, 4, 7, 8};
    const auto first_slots = slots_for(first.size());
    cache.insert(std::span<const std::uint32_t>(first), std::span<const std::int32_t>(first_slots));

    // Request 2: the same system prompt, another question. Reuse the cached prefix and lock it while it runs
    const std::vector<std::uint32_t> second{1, 2, 3, 4, 9, 9, 9};
    std::vector<std::int32_t> second_slots(second.size(), -1);
    const auto hit = cache.match(std::span<const std::uint32_t>(second), std::span<std::int32_t>(second_slots));
    cache.lock(hit.node);
    const auto fresh = slots_for(second.size() - hit.length);   // prefill only the tokens not cached
    std::copy(fresh.begin(), fresh.end(), second_slots.begin() + std::ptrdiff_t(hit.length));
    cache.insert(std::span<const std::uint32_t>(second), std::span<const std::int32_t>(second_slots));

    // Memory pressure: free what no running request holds, least recently used first
    std::vector<std::int32_t> freed;
    cache.evict(10, [&](std::span<const std::int32_t> slots) { freed.insert(freed.end(), slots.begin(), slots.end()); });
    cache.unlock(hit.node);   // request 2 finished
    //! [radix_tree]

    std::printf("  request 2 reused %zu of %zu tokens; evicted slots:", hit.length, second.size());
    for (const auto s : freed)
        std::printf(" %d", s);
    std::printf("; %zu values still cached\n", cache.size());
    ok &= hit.length == 4 && second_slots[0] == 0 && second_slots[3] == 3 && second_slots[4] == 6;
    // request 1's tail (7 8) and request 2's tail (9 9 9) are leaves; the shared prompt is locked
    ok &= freed == std::vector<std::int32_t>{4, 5, 6, 7, 8} && cache.size() == 4 && cache.evictable_size() == 4;

    std::printf(ok ? "radix_tree demo: ok\n" : "radix_tree demo: FAILED\n");
    return ok ? 0 : 1;
}
