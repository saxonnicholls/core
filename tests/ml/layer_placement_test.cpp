//
//  layer_placement_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/ml/layer_placement.hpp>: ds4's rule (antirez/ds4 dd23541, ds4_layer_pack.c): exact fits
//  stay, an entry too large moves on, once no device can hold an entry it and every later one stay on the host; no
//  devices, no entries, zero-byte entries; the guarantees on random inputs; compile-time use.
//

#include <snicholls/core/ml/layer_placement.hpp>
#include <snicholls/core/stats/random.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace {

namespace ml = snicholls::ml;
using bytes = std::vector<std::uint64_t>;
using devices = std::vector<std::int32_t>;

struct placed
{
    std::size_t count;
    devices device_of;
    bytes used;
};

placed place(const bytes& entries, const bytes& budgets)
{
    placed p{0, devices(entries.size(), 99), bytes(budgets.size(), 99)};
    p.count = ml::place_layers(entries, budgets, std::span<std::int32_t>(p.device_of), std::span<std::uint64_t>(p.used));
    return p;
}

TEST(MlLayerPlacement, ConsecutiveEntriesFillEachDeviceInOrder)
{
    const auto p = place({4, 3, 3, 5, 2}, {10, 8});
    EXPECT_EQ(p.device_of, (devices{0, 0, 0, 1, 1}));   // 4 + 3 + 3 = 10 fits exactly
    EXPECT_EQ(p.used, (bytes{10, 7}));
    EXPECT_EQ(p.count, 5u);
}

TEST(MlLayerPlacement, AnEntryTooLargeMovesOnAndNeverComesBack)
{
    const auto p = place({2, 9, 1}, {5, 10});
    EXPECT_EQ(p.device_of, (devices{0, 1, 1}));   // 1 would have fitted on device 0: contiguity forbids it
    const auto skip = place({2, 9}, {5, 3, 10});
    EXPECT_EQ(skip.device_of, (devices{0, 2}));   // device 1 skipped, left empty
    EXPECT_EQ(skip.used, (bytes{2, 0, 9}));
}

TEST(MlLayerPlacement, WhatNoDeviceHoldsStaysOnTheHostFromThereOn)
{
    const auto p = place({3, 20, 1, 1}, {4, 4});
    EXPECT_EQ(p.device_of, (devices{0, ml::host_device, ml::host_device, ml::host_device}));
    EXPECT_EQ(p.count, 1u);
    EXPECT_EQ(p.used, (bytes{3, 0}));
}

TEST(MlLayerPlacement, EdgeCases)
{
    EXPECT_EQ(place({}, {5}).count, 0u);
    const auto none = place({1, 2}, {});
    EXPECT_EQ(none.device_of, (devices{ml::host_device, ml::host_device}));
    const auto zeros = place({0, 0, 5, 0}, {0, 5});
    EXPECT_EQ(zeros.device_of, (devices{0, 0, 1, 1}));   // a zero-byte entry fits anywhere
    std::array<std::int32_t, 2> d{};
    const std::array<std::uint64_t, 2> e{1, 1}, b{1, 1};
    EXPECT_EQ(ml::place_layers(e, b, std::span<std::int32_t>(d)), 2u);   // without `used`
    EXPECT_EQ(d, (std::array<std::int32_t, 2>{0, 1}));
}

TEST(MlLayerPlacement, RandomPlacementsKeepTheGuarantees)
{
    snicholls::stats::wyrand rng(20261221);
    for (int trial = 0; trial < 2000; ++trial) {
        bytes entries(rng() % 12), budgets(rng() % 5);
        for (auto& e : entries)
            e = rng() % 10;
        for (auto& b : budgets)
            b = rng() % 25;
        const auto p = place(entries, budgets);
        bytes sum(budgets.size(), 0);
        std::int32_t last = 0;
        bool host = false;
        for (std::size_t e = 0; e < entries.size(); ++e) {
            const std::int32_t d = p.device_of[e];
            if (d == ml::host_device) {
                host = true;
                continue;
            }
            ASSERT_FALSE(host) << "a device entry after a host entry";
            ASSERT_GE(d, last) << "not monotone";
            last = d;
            sum[std::size_t(d)] += entries[e];
        }
        ASSERT_EQ(sum, p.used);
        for (std::size_t d = 0; d < budgets.size(); ++d)
            ASSERT_LE(p.used[d], budgets[d]);
        std::size_t on_devices = 0;
        for (const auto d : p.device_of)
            on_devices += d != ml::host_device;
        ASSERT_EQ(p.count, on_devices);
    }
}

constexpr bool compile_time()
{
    const std::array<std::uint64_t, 3> e{2, 2, 2}, b{4, 1};
    std::array<std::int32_t, 3> d{};
    return ml::place_layers(e, b, std::span<std::int32_t>(d)) == 2 && d[0] == 0 && d[1] == 0 && d[2] == ml::host_device;
}
static_assert(compile_time());
static_assert(noexcept(ml::place_layers({}, {}, {})));

} // namespace
