//
//  layer_placement_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/ml/layer_placement.hpp>: a model's embedding, eight blocks and output head placed on a
//  24 GB and a 12 GB device, the rest on the host, printed as ds4 prints its layout. Exits non-zero if a result is not
//  what it documents.
//

#include <snicholls/core/ml/layer_placement.hpp>

#include <array>
#include <cstdint>
#include <cstdio>
#include <span>

int main()
{
    std::printf("snicholls-core layer_placement demo\n");
    namespace ml = snicholls::ml;
    bool ok = true;
    constexpr std::uint64_t gb = 1ull << 30;

    //! [layer_placement]
    // In forward order: the embedding, eight blocks of 4 GB, the output head; budgets net of each device's scratch
    const std::array<std::uint64_t, 10> entries{2 * gb, 4 * gb, 4 * gb, 4 * gb, 4 * gb, 4 * gb, 4 * gb, 4 * gb, 4 * gb, 2 * gb};
    const std::array<std::uint64_t, 2> budgets{24 * gb, 12 * gb};
    std::array<std::int32_t, 10> device_of{};
    std::array<std::uint64_t, 2> used{};
    const std::size_t on_devices = ml::place_layers(entries, budgets, std::span<std::int32_t>(device_of), std::span<std::uint64_t>(used));
    //! [layer_placement]

    for (std::size_t d = 0; d <= budgets.size(); ++d) {
        const auto id = d < budgets.size() ? std::int32_t(d) : ml::host_device;
        if (d < budgets.size())
            std::printf("  GPU%zu:", d);
        else
            std::printf("  CPU :");
        for (std::size_t e = 0; e < entries.size(); ++e)
            if (device_of[e] == id) {
                if (e == 0)
                    std::printf(" embedding");
                else if (e + 1 == entries.size())
                    std::printf(" head");
                else
                    std::printf(" b%zu", e - 1);
            }
        if (d < budgets.size())
            std::printf("  (%llu / %llu GB)", static_cast<unsigned long long>(used[d] / gb), static_cast<unsigned long long>(budgets[d] / gb));
        std::printf("\n");
    }
    // 2 + 5 · 4 = 22 GB on the first (a sixth block would be 26), three blocks on the second, then the head does not fit
    ok &= on_devices == 9 && used[0] == 22 * gb && used[1] == 12 * gb;
    ok &= device_of[5] == 0 && device_of[6] == 1 && device_of[8] == 1 && device_of[9] == ml::host_device;

    std::printf(ok ? "layer_placement demo: ok\n" : "layer_placement demo: FAILED\n");
    return ok ? 0 : 1;
}
