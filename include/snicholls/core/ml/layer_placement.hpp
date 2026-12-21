//
//  layer_placement.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::ml::place_layers`: a model's layers, in forward order, placed on devices by memory budget, consecutive layers together and the devices filled in order, with whatever does not fit left on the host.
/// \ingroup core
///
/// **Overview.** A model too large for one device is split by layers: device 0 takes the first layers, device 1 the
/// next, and so on, so activations cross each boundary once per pass (pipeline order). `place_layers` makes that split
/// from each entry's size and each device's budget, as ds4 does (antirez/ds4 dd23541, `ds4_layer_pack.c`,
/// `ds4_compute_layer_placement`): each entry goes on the current device if it fits in what is left there, otherwise
/// the next device that can hold it; once no device can, it and every entry after it stay on the host
/// (`host_device`), so the placement never goes back to a device. The entries are whatever the caller sizes: ds4 uses
/// the embedding, each block, then the output head.
///
/// - `place_layers(entry_bytes, budgets, device_of, used)` fills `device_of` and, if given, each device's bytes used,
///   and returns the number of entries placed on devices (the first host entry's index).
///
/// \snippet ml/layer_placement_demo.cpp layer_placement
///
/// **Relationships.** Placement by memory. `ml/expert_parallel.hpp` places experts rather than layers. The sizes come
/// from the model (snicholls-ml); the budgets are net of what each device must keep for itself (scratch, workspaces,
/// logits), which the caller subtracts. Group: \ref core.
///
/// **Implementations.** One, ds4's greedy, which keeps the first devices full. It does not balance the stages'
/// compute; for pipeline training, where the slowest stage sets the pace, a balanced split is a different function.
///
/// **Guarantees.** `constexpr`, `noexcept`, no allocation, O(entries + devices). The placement is monotone: the device of
/// a later entry is never smaller than that of an earlier one, and every host entry comes after every device entry.
/// No device's `used` exceeds its budget. An entry that fits exactly stays on the current device.
///
/// **Errors.** Preconditions, asserted: `device_of` the size of `entry_bytes`; `used` empty or the size of `budgets`.
/// There is no "too large" error: the host takes what the devices cannot.
///
/// **Performance.** Not benchmarked: one pass over the entries.
///
/// **Tests and demos.** `tests/ml/layer_placement_test.cpp`, `demos/ml/layer_placement_demo.cpp`.
///
/// **Dependencies.** `<cassert>`, `<cstddef>`, `<cstdint>`, `<span>`.
///
/// **Known issues.** An entry too large for the current device moves on even if later, smaller entries would have
/// fitted there: that is the contiguity rule, not waste to recover.
///
/// **Status.** Experimental, new in 0.50.0.

#ifndef snicholls_core_ml_layer_placement_hpp
#define snicholls_core_ml_layer_placement_hpp

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>

namespace snicholls::ml
{

/// \brief The device number `place_layers` gives an entry left on the host.
inline constexpr std::int32_t host_device = -1;

/// \brief Places entries, in forward order, on devices by budget: consecutive entries together, devices filled in
/// order, the rest on the host.
/// \param entry_bytes Each entry's size, in forward order.
/// \param budgets Each device's capacity for entries, in the order the entries visit them.
/// \param device_of Filled: each entry's device, or `host_device`.
/// \param used Filled if not empty: the bytes placed on each device, `budgets`' size.
/// \return The number of entries placed on devices; entries from there on are on the host.
[[nodiscard]] constexpr std::size_t place_layers(std::span<const std::uint64_t> entry_bytes, std::span<const std::uint64_t> budgets,
                                                 std::span<std::int32_t> device_of, std::span<std::uint64_t> used = {}) noexcept
{
    assert(device_of.size() == entry_bytes.size());
    assert(used.empty() || used.size() == budgets.size());
    for (auto& u : used)
        u = 0;
    std::size_t d = 0, placed = 0;
    std::uint64_t left = budgets.empty() ? 0 : budgets[0];
    for (std::size_t e = 0; e < entry_bytes.size(); ++e) {
        while (d < budgets.size() && entry_bytes[e] > left)
            left = ++d < budgets.size() ? budgets[d] : 0;
        if (d == budgets.size()) {
            device_of[e] = host_device;
            continue;
        }
        device_of[e] = static_cast<std::int32_t>(d);
        left -= entry_bytes[e];
        if (!used.empty())
            used[d] += entry_bytes[e];
        ++placed;
    }
    return placed;
}

} // namespace snicholls::ml

#endif // snicholls_core_ml_layer_placement_hpp
