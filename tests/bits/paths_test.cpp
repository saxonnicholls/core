//
//  paths_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/bits/paths.hpp>: which bit is the first step; every path of up to 16 steps, and random
//  longer ones, against a step-by-step walk; ballot and Dyck counts; the reflection principle as a bijection and as a
//  count, for one barrier and (by repeated reflection) for two; ladders of barriers, with counts of eligible paths.
//

#include <snicholls/core/bits/paths.hpp>

#include <snicholls/core/combinatorics/subsets.hpp>
#include <snicholls/core/stats/random.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <set>
#include <type_traits>

namespace {

using namespace snicholls::bits;
using u64 = std::uint64_t;

// ---- which end is first ---------------------------------------------------------------------------------------------
// Bit 0 is the first step: 0b01 goes up and then down, 0b10 down and then up
static_assert(running_extremes(path{0b01, 2}) == extremes{1, 0} && running_extremes(path{0b10, 2}) == extremes{0, -1});
static_assert(first_hit(path{0b01, 2}, 1) == 1 && first_hit(path{0b01, 2}, -1) == never && first_hit(path{0b10, 2}, -1) == 1 && first_hit(path{0b10, 2}, 1) == never);
static_assert(is_ballot(path{0b01, 2}) && !is_ballot(path{0b10, 2}) && is_dyck(path{0b01, 2}) && !is_dyck(path{0b10, 2}));
// Up, up, down, up, down, down, down, up: levels 1 2 1 2 1 0 -1 0
constexpr path zigzag{0b10001011, 8};
static_assert(excess(zigzag) == 0 && running_extremes(zigzag) == extremes{2, -1});
static_assert(first_hit(zigzag, 0) == 0 && first_hit(zigzag, 1) == 1 && first_hit(zigzag, 2) == 2 && first_hit(zigzag, -1) == 7 && first_hit(zigzag, 3) == never);
static_assert(touches(zigzag, 2) && touches(zigzag, -1) && !touches(zigzag, 3) && !touches(zigzag, -2) && touches(zigzag, 0));
static_assert(crosses(zigzag, 1) && !crosses(zigzag, 2) && !crosses(zigzag, -1) && crosses(zigzag, 0) && !crosses(path{0b11, 2}, 0));
static_assert(stays_within(zigzag, -1, 2) && !stays_within(zigzag, 0, 2) && !stays_within(zigzag, -1, 1) && stays_within(zigzag, -9, 9));
static_assert(excess(prefix(zigzag, 3)) == 1 && excess(prefix(zigzag, 7)) == -1 && prefix(zigzag, 99) == zigzag && prefix(zigzag, 0) == path{});
// Reflected in level 2 after step 2: up, up, then the rest inverted; it ends at 2 * 2 - 0
static_assert(reflect_after_first_hit(zigzag, 2) == path{0b01110111, 8} && excess(reflect_after_first_hit(zigzag, 2)) == 4);
static_assert(reflect_after_first_hit(zigzag, 3) == zigzag && reflect_after_first_hit(reflect_after_first_hit(zigzag, -1), -1) == zigzag);
// Bits above the length are not steps
static_assert(running_extremes(path{~u64{0}, 3}) == extremes{3, 0} && excess(path{~u64{0}, 3}) == 3 && first_hit(path{~u64{0}, 3}, 4) == never);
// The empty path and the longest
static_assert(running_extremes(path{}) == extremes{0, 0} && excess(path{}) == 0 && is_dyck(path{}) && first_hit(path{}, 1) == never && first_hit(path{}, 0) == 0);
static_assert(running_extremes(path{~u64{0}, 64}) == extremes{64, 0} && running_extremes(path{0, 64}) == extremes{0, -64});
static_assert(first_hit(path{~u64{0}, 64}, 64) == 64 && first_hit(path{0, 64}, -64) == 64 && excess(path{0, 64}) == -64);
static_assert(first_hit(path{u64{1} << 63, 64}, -63) == 63 && excess(path{u64{1} << 63, 64}) == -62);
static_assert(sizeof(path) <= 16 && std::is_trivially_copyable_v<path> && noexcept(running_extremes(path{})) && noexcept(first_hit(path{}, 1)));

// ---- a ladder -------------------------------------------------------------------------------------------------------
// B3 < B2 < B1 < start < A1 < A2 < A3, as indices 0 .. 5
constexpr ladder<6> rungs{{-3, -2, -1, 1, 2, 3}};
static_assert(touched(zigzag, rungs) == level_set::of(2, 3, 4) && touched(path{}, rungs) == level_set{});
static_assert(first_touches(zigzag, rungs) == std::array<unsigned, 6>{never, never, 7, 1, 2, never});
static_assert(order_of_touch(zigzag, rungs).count == 3 && order_of_touch(zigzag, rungs).rungs[0] == 3 && order_of_touch(zigzag, rungs).rungs[1] == 4 &&
              order_of_touch(zigzag, rungs).rungs[2] == 2);
static_assert(eligible(zigzag, rungs, eligibility{level_set::of(3, 4), level_set::of(1)}) && !eligible(zigzag, rungs, eligibility{level_set::of(3, 4), level_set::of(2)}));
static_assert(!eligible(zigzag, rungs, eligibility{level_set::of(5), {}}) && eligible(zigzag, rungs, eligibility{}));
static_assert(level_set::of(0, 5).bits == 0b100001 && level_set::of(3).contains(3) && !level_set::of(3).contains(4) && level_set::of(1, 2, 3).count() == 3);
static_assert(level_set::of().bits == 0 && !level_set::of(1).contains(99));
// A ladder may hold the start itself, touched before any step
static_assert(touched(path{}, ladder<3>{{-1, 0, 1}}) == level_set::of(1) && first_touches(path{0b1, 1}, ladder<3>{{-1, 0, 1}}) == std::array<unsigned, 3>{never, 0, 1});

// ---- the step-by-step reference -------------------------------------------------------------------------------------
struct walked {
    int end{};
    int max{};
    int min{};
};

constexpr walked walk(path p)
{
    walked w{};
    for (unsigned t = 0; t < p.length; ++t) {
        w.end += ((p.steps >> t) & 1u) != 0 ? 1 : -1;
        w.max = w.end > w.max ? w.end : w.max;
        w.min = w.end < w.min ? w.end : w.min;
    }
    return w;
}

constexpr unsigned slow_first_hit(path p, int level)
{
    int at = 0;
    if (level == 0)
        return 0;
    for (unsigned t = 0; t < p.length; ++t) {
        at += ((p.steps >> t) & 1u) != 0 ? 1 : -1;
        if (at == level)
            return t + 1;
    }
    return never;
}

void check_against_walk(path p)
{
    const walked w = walk(p);
    const extremes e = running_extremes(p);
    ASSERT_EQ(e.max, w.max) << p.steps << ' ' << p.length;
    ASSERT_EQ(e.min, w.min) << p.steps << ' ' << p.length;
    ASSERT_EQ(excess(p), w.end) << p.steps << ' ' << p.length;
    ASSERT_EQ(is_ballot(p), w.min == 0);
    ASSERT_EQ(is_dyck(p), w.min == 0 && w.end == 0);
    const int n = static_cast<int>(p.length);
    for (int level = -n - 1; level <= n + 1; ++level) {
        const unsigned t = slow_first_hit(p, level);
        ASSERT_EQ(first_hit(p, level), t) << p.steps << ' ' << p.length << ' ' << level;
        ASSERT_EQ(touches(p, level), t != never);
        if (level != 0) {
            ASSERT_EQ(crosses(p, level), slow_first_hit(p, level > 0 ? level + 1 : level - 1) != never);
        }
        const path r = reflect_after_first_hit(p, level);
        if (t == never) {
            ASSERT_EQ(r, p);
        } else {
            // The same up to the hit, every step inverted after it, so it ends at 2 * level - end
            ASSERT_EQ(prefix(r, t), prefix(p, t));
            ASSERT_EQ(r.steps ^ (p.steps & low_mask<u64>(p.length).bits), low_mask<u64>(p.length).bits & ~low_mask<u64>(t).bits);
            ASSERT_EQ(excess(r), 2 * level - w.end);
            ASSERT_EQ(first_hit(r, level), t);
            ASSERT_EQ(reflect_after_first_hit(r, level).steps, p.steps & low_mask<u64>(p.length).bits);
        }
    }
    ASSERT_EQ(crosses(p, 0), w.max > 0 && w.min < 0);
    ASSERT_TRUE(stays_within(p, w.min, w.max));
    ASSERT_FALSE(stays_within(p, w.min + 1, w.max));
    ASSERT_FALSE(stays_within(p, w.min, w.max - 1));
}

// C(n, (n + m) / 2): the paths of n steps that end at m
u64 ending_at(unsigned n, int m)
{
    const int twice = static_cast<int>(n) + m;
    if (twice < 0 || twice % 2 != 0 || twice > 2 * static_cast<int>(n))
        return 0;
    return *snicholls::checked_binomial(n, static_cast<u64>(twice / 2));
}

TEST(BitsPaths, EveryPathOfUpToTwelveStepsAgreesWithTheWalk)
{
    for (unsigned n = 0; n <= 12; ++n)
        for (u64 steps = 0; steps < (u64{1} << n); ++steps) {
            check_against_walk(path{steps, n});
            if (HasFatalFailure())
                return;
        }
}

TEST(BitsPaths, ExtremesOfEveryPathOfThirteenToSixteenSteps)
{
    for (unsigned n = 13; n <= 16; ++n)
        for (u64 steps = 0; steps < (u64{1} << n); ++steps) {
            const path p{steps, n};
            const walked w = walk(p);
            ASSERT_EQ(running_extremes(p), (extremes{w.max, w.min})) << steps << ' ' << n;
            ASSERT_EQ(first_hit(p, w.max), slow_first_hit(p, w.max)) << steps << ' ' << n;
            ASSERT_EQ(first_hit(p, w.min), slow_first_hit(p, w.min)) << steps << ' ' << n;
        }
}

TEST(BitsPaths, RandomLongPathsOfEveryLengthAgreeWithTheWalk)
{
    snicholls::stats::wyrand g(61);
    for (int i = 0; i < 4000; ++i) {
        const u64 a = g(), b = g();
        // Balanced, mostly up and mostly down
        const u64 steps = i % 3 == 0 ? a : i % 3 == 1 ? (a | b) : (a & b);
        check_against_walk(path{steps, 17 + static_cast<unsigned>(i % 48)});
        if (HasFatalFailure())
            return;
    }
    for (const u64 steps : {u64{0}, ~u64{0}, u64{0x5555555555555555ull}, u64{0xaaaaaaaaaaaaaaaaull}, u64{0x00000000ffffffffull}, u64{0xffffffff00000000ull}})
        for (unsigned n = 0; n <= 64; ++n) {
            check_against_walk(path{steps, n});
            if (HasFatalFailure())
                return;
        }
}

TEST(BitsPaths, BallotAndDyckCountsAreTheKnownNumbers)
{
    for (unsigned n = 0; n <= 16; ++n) {
        u64 ballots = 0, dycks = 0, visited = 0;
        for (unsigned ups = 0; ups <= n; ++ups)
            for_each_path(n, ups, [&](path p) {
                ++visited;
                ballots += is_ballot(p) ? 1u : 0u;
                dycks += is_dyck(p) ? 1u : 0u;
                ASSERT_EQ(excess(p), 2 * static_cast<int>(ups) - static_cast<int>(n));
            });
        ASSERT_EQ(visited, u64{1} << n);
        // Never below zero: C(n, floor(n / 2)). Dyck paths of 2m steps: the Catalan number C(2m, m) / (m + 1)
        EXPECT_EQ(ballots, *snicholls::checked_binomial(n, n / 2)) << n;
        EXPECT_EQ(dycks, n % 2 == 0 ? *snicholls::checked_binomial(n, n / 2) / (n / 2 + 1) : 0) << n;
    }
}

TEST(BitsPaths, ReflectionIsABijectionAndCountsPathsThatHitABarrier)
{
    // Paths of n steps that touch b and end at k <= b are as many as the paths that end at 2b - k
    for (unsigned n = 1; n <= 14; ++n)
        for (int b = 1; b <= static_cast<int>(n); ++b)
            for (unsigned ups = 0; ups <= n; ++ups) {
                const int k = 2 * static_cast<int>(ups) - static_cast<int>(n);
                if (k > b)
                    continue;
                u64 hitting = 0;
                std::set<u64> images;
                for_each_path(n, ups, [&](path p) {
                    if (!touches(p, b))
                        return;
                    ++hitting;
                    const path r = reflect_after_first_hit(p, b);
                    ASSERT_EQ(excess(r), 2 * b - k);
                    images.insert(r.steps);
                });
                ASSERT_EQ(hitting, ending_at(n, 2 * b - k)) << n << ' ' << b << ' ' << k;
                // One to one and onto: every path that ends at 2b - k (it must pass b) is an image
                ASSERT_EQ(images.size(), hitting);
                // The same below the start, by symmetry
                u64 below = 0;
                for_each_path(n, n - ups, [&](path p) { below += touches(p, -b) ? 1u : 0u; });
                ASSERT_EQ(below, hitting);
            }
}

TEST(BitsPaths, TwoBarriersAreCountedByRepeatedReflection)
{
    // Paths that end at k and stay strictly between a < 0 < b: the sum over j of
    // N(k + 2j(b - a)) - N(2b - k + 2j(b - a)), N(m) the number of paths that end at m
    for (unsigned n = 0; n <= 14; ++n)
        for (int a = -4; a <= -1; ++a)
            for (int b = 1; b <= 4; ++b)
                for (unsigned ups = 0; ups <= n; ++ups) {
                    const int k = 2 * static_cast<int>(ups) - static_cast<int>(n);
                    u64 inside = 0;
                    for_each_path(n, ups, [&](path p) { inside += stays_within(p, a + 1, b - 1) ? 1u : 0u; });
                    std::int64_t formula = 0;
                    if (a < k && k < b)
                        for (int j = -20; j <= 20; ++j)
                            formula += static_cast<std::int64_t>(ending_at(n, k + 2 * j * (b - a))) - static_cast<std::int64_t>(ending_at(n, 2 * b - k + 2 * j * (b - a)));
                    ASSERT_EQ(static_cast<std::int64_t>(inside), formula) << n << ' ' << a << ' ' << b << ' ' << k;
                }
}

TEST(BitsPaths, LadderOfBarriersAgainstTheWalkAndEligibleCounts)
{
    const auto check = [](path p) {
        const walked w = walk(p);
        const level_set reached = touched(p, rungs);
        const std::array<unsigned, 6> steps = first_touches(p, rungs);
        const touch_order<6> order = order_of_touch(p, rungs);
        unsigned count = 0;
        for (std::size_t i = 0; i < 6; ++i) {
            const bool hit = w.min <= rungs.levels[i] && rungs.levels[i] <= w.max;
            ASSERT_EQ(reached.contains(i), hit);
            ASSERT_EQ(steps[i], slow_first_hit(p, rungs.levels[i]));
            count += hit ? 1u : 0u;
        }
        ASSERT_EQ(reached.count(), count);
        ASSERT_EQ(order.count, count);
        // Each touched rung once, in strictly increasing order of first touch
        level_set listed{};
        for (unsigned j = 0; j < order.count; ++j) {
            ASSERT_TRUE(reached.contains(order.rungs[j]));
            listed.bits |= std::uint32_t{1} << order.rungs[j];
            if (j > 0) {
                ASSERT_LT(steps[order.rungs[j - 1]], steps[order.rungs[j]]);
            }
        }
        ASSERT_EQ(listed, reached);
    };
    for (unsigned n = 0; n <= 12; ++n)
        for (u64 s = 0; s < (u64{1} << n); ++s) {
            check(path{s, n});
            if (HasFatalFailure())
                return;
        }
    snicholls::stats::wyrand g(62);
    for (int i = 0; i < 20000; ++i) {
        check(path{g(), static_cast<unsigned>(g() % 65)});
        if (HasFatalFailure())
            return;
    }

    const eligibility reaches_a2_never_b1{level_set::of(3, 4), level_set::of(2)};
    const eligibility reaches_a2_never_b2{level_set::of(4), level_set::of(1)};
    const eligibility reaches_a1_only{level_set::of(3), level_set::of(2, 4)};
    for (unsigned n = 0; n <= 16; ++n) {
        u64 first = 0, second = 0, third = 0;
        for (u64 s = 0; s < (u64{1} << n); ++s) {
            const path p{s, n};
            first += eligible(p, rungs, reaches_a2_never_b1) ? 1u : 0u;
            second += eligible(p, rungs, reaches_a2_never_b2) ? 1u : 0u;
            third += eligible(p, rungs, reaches_a1_only) ? 1u : 0u;
        }
        // Reaches +2 and never -1: the paths that never go below zero, C(n, floor(n / 2)), less the one that
        // stays in {0, 1}
        EXPECT_EQ(first, *snicholls::checked_binomial(n, n / 2) - 1) << n;
        // Reaches +2 and never -2. Never -2, by reflection in -2: the sum over the ends k > -2 of N(k) - N(-4 - k).
        // Less those that stay within [-1, 1], by repeated reflection between -2 and 2.
        std::int64_t never_b2 = 0, band = 0;
        for (int k = -1; k <= static_cast<int>(n); ++k)
            never_b2 += static_cast<std::int64_t>(ending_at(n, k)) - static_cast<std::int64_t>(ending_at(n, -4 - k));
        for (int k = -1; k <= 1; ++k)
            for (int j = -20; j <= 20; ++j)
                band += static_cast<std::int64_t>(ending_at(n, k + 8 * j)) - static_cast<std::int64_t>(ending_at(n, 4 - k + 8 * j));
        EXPECT_EQ(static_cast<std::int64_t>(second), never_b2 - band) << n;
        // Touches +1 but neither +2 nor -1: stays in {0, 1} and takes a step, the one alternating path
        EXPECT_EQ(third, n == 0 ? 0u : 1u) << n;
    }
}

} // namespace
