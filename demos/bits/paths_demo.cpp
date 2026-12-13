//
//  paths_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/bits/paths.hpp>: one walk and the barriers it touches, the reflection principle as a
//  count, and a ladder of barriers. Exits non-zero if any figure is not the one documented.
//

#include <snicholls/core/bits/paths.hpp>

#include <snicholls/core/combinatorics/subsets.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace {

using namespace snicholls::bits;

//! [barrier]
// Bit 0 is the first step and 1 is up: up up down up down down down up, through levels 1 2 1 2 1 0 -1 0
constexpr path walk{0b1000'1011, 8};
static_assert(excess(walk) == 0 && running_extremes(walk) == extremes{2, -1});

// One barrier: is it touched, is it passed, and after how many steps
static_assert(touches(walk, 2) && !crosses(walk, 2) && crosses(walk, 1));
static_assert(first_hit(walk, 2) == 2 && first_hit(walk, -1) == 7 && first_hit(walk, 3) == never);

// Two barriers, and the classical shapes
static_assert(stays_within(walk, -1, 2) && !stays_within(walk, 0, 2));
static_assert(!is_ballot(walk) && is_ballot(prefix(walk, 6)) && is_dyck(prefix(walk, 6)) && excess(prefix(walk, 3)) == 1);

// The reflection principle: invert every step after the first touch of 2. The path now ends at 2 * 2 - 0.
constexpr path mirrored = reflect_after_first_hit(walk, 2);
static_assert(mirrored == path{0b0111'0111, 8} && excess(mirrored) == 4 && reflect_after_first_hit(mirrored, 2) == walk);
//! [barrier]

//! [ladder]
// Three barriers below the start and three above
enum rung : std::size_t { B3, B2, B1, A1, A2, A3 };
constexpr ladder<6> barriers{{-3, -2, -1, 1, 2, 3}};

// Which were touched, when, and in what order
static_assert(touched(walk, barriers) == level_set::of(B1, A1, A2));
static_assert(first_touches(walk, barriers)[A2] == 2 && first_touches(walk, barriers)[B1] == 7 && first_touches(walk, barriers)[A3] == never);
static_assert(order_of_touch(walk, barriers).count == 3 && order_of_touch(walk, barriers).rungs[0] == A1 && order_of_touch(walk, barriers).rungs[2] == B1);

// A rule: reaches A1 and A2, never B2
constexpr eligibility rule{level_set::of(A1, A2), level_set::of(B2)};
static_assert(eligible(walk, barriers, rule) && !eligible(prefix(walk, 1), barriers, rule) && eligible(touched(walk, barriers), rule));
//! [ladder]

} // namespace

int main()
{
    std::printf("snicholls-core paths demo\n");
    bool ok = true;

    // Paths of 12 steps that end where they began: how many touch +3? As many as end at +6, by reflection
    std::uint64_t returning = 0, touching = 0, dyck = 0;
    for_each_path(12, 6, [&](path p) {
        ++returning;
        touching += touches(p, 3) ? 1u : 0u;
        dyck += is_dyck(p) ? 1u : 0u;
    });
    const std::uint64_t ending_at_six = *snicholls::checked_binomial(12, 9);
    std::printf("  of %llu paths of 12 steps that return to the start, %llu touch +3 (C(12, 9) = %llu) and %llu never go below it\n",
                static_cast<unsigned long long>(returning), static_cast<unsigned long long>(touching), static_cast<unsigned long long>(ending_at_six),
                static_cast<unsigned long long>(dyck));
    ok = ok && returning == 924 && touching == 220 && touching == ending_at_six && dyck == 132;

    // Every path of 12 steps against the rule "reaches A1 and A2, never B1": C(12, 6) - 1
    const eligibility never_below{level_set::of(A1, A2), level_set::of(B1)};
    std::uint64_t eligible_paths = 0, by_rule = 0;
    for (std::uint64_t steps = 0; steps < (std::uint64_t{1} << 12); ++steps) {
        eligible_paths += eligible(path{steps, 12}, barriers, never_below) ? 1u : 0u;
        by_rule += eligible(path{steps, 12}, barriers, rule) ? 1u : 0u;
    }
    std::printf("  of 4096 paths of 12 steps, %llu reach A2 without touching B1, and %llu without touching B2\n",
                static_cast<unsigned long long>(eligible_paths), static_cast<unsigned long long>(by_rule));
    ok = ok && eligible_paths == 923 && by_rule > eligible_paths;

    // A 64-step path at run time
    volatile std::uint64_t steps = 0x0f0f'0f0f'ffff'0000ull;
    const path p{steps, 64};
    const extremes e = running_extremes(p);
    std::printf("  a 64-step path: ends at %d, between %d and %d, first at -16 after %u steps\n", excess(p), e.min, e.max, first_hit(p, -16));
    ok = ok && excess(p) == 0 && e.min == -16 && e.max == 4 && first_hit(p, -16) == 16 && first_hit(p, 4) == 36;

    std::printf(ok ? "paths demo: ok\n" : "paths demo: FAILED\n");
    return ok ? 0 : 1;
}
