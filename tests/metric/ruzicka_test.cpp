//
//  ruzicka_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/metric/ruzicka.hpp>: ruzicka_similarity and weighted_jaccard against Python on closed
//  forms (identical, disjoint, two all-zero vectors, a hand-worked case); 0/1 vectors agree with jaccard on the same
//  bits; every point kind and integer weights; the metric axioms on random non-negative vectors; noexcept
//  propagated from the coordinate read; and constant evaluation.
//

#include <snicholls/core/metric/ruzicka.hpp>

#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/metric/binary.hpp>
#include <snicholls/core/metric/concepts.hpp>
#include <snicholls/core/stats/random.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

namespace {

    namespace mt = snicholls::metric;
    namespace la = snicholls::linalg;
    namespace stats = snicholls::stats;

    using v3 = std::array<double, 3>;

    // Compile time: the hand-worked case, the closed forms, and the distance functor
    static_assert(mt::ruzicka_similarity(v3{0.7, 0.2, 0.1}, v3{0.1, 0.3, 0.6}) == 0.25);
    static_assert(mt::ruzicka_similarity(v3{1, 2, 3}, v3{1, 2, 3}) == 1.0);
    static_assert(mt::ruzicka_similarity(v3{1, 0, 0}, v3{0, 2, 3}) == 0.0);
    static_assert(mt::ruzicka_similarity(v3{0, 0, 0}, v3{0, 0, 0}) == 1.0);
    static_assert(mt::weighted_jaccard{}(v3{0, 0, 0}, v3{0, 0, 0}) == 0.0);
    static_assert(mt::weighted_jaccard{}(v3{0.7, 0.2, 0.1}, v3{0.1, 0.3, 0.6}) == 0.75);
    static_assert(mt::weighted_jaccard::is_metric);
    static_assert(mt::distance_for<mt::weighted_jaccard, v3> && mt::true_metric<mt::weighted_jaccard>);

    // The result type follows distance_t: double for integers, float for float
    static_assert(std::is_same_v<decltype(mt::ruzicka_similarity(std::array<int, 2>{}, std::array<int, 2>{})), double>);
    static_assert(std::is_same_v<decltype(mt::weighted_jaccard{}(std::array<float, 2>{}, std::array<float, 2>{})), float>);
    static_assert(noexcept(mt::ruzicka_similarity(v3{}, v3{})));
    static_assert(noexcept(mt::weighted_jaccard{}(v3{}, v3{})));

    TEST(MetricRuzicka, HandWorkedCaseMatchesPython)
    {
        // python3: (0.1+0.2+0.1)/(0.7+0.3+0.6) summed in index order == 0.25
        EXPECT_EQ(mt::ruzicka_similarity(v3{0.7, 0.2, 0.1}, v3{0.1, 0.3, 0.6}), 0.25);
        EXPECT_EQ(mt::weighted_jaccard{}(v3{0.7, 0.2, 0.1}, v3{0.1, 0.3, 0.6}), 0.75);
        // python3: min sums 2, max sums 8; and 3/5
        EXPECT_EQ(mt::ruzicka_similarity(std::array<int, 4>{3, 0, 1, 2}, std::array<int, 4>{1, 2, 1, 0}), 0.25);
        EXPECT_EQ(mt::ruzicka_similarity(std::array<double, 2>{1.5, 2.5}, std::array<double, 2>{2.5, 1.5}), 0.6);
    }

    TEST(MetricRuzicka, IdenticalDisjointAndAllZero)
    {
        const v3 a{0.5, 0.0, 2.0};
        EXPECT_EQ(mt::ruzicka_similarity(a, a), 1.0);
        EXPECT_EQ(mt::weighted_jaccard{}(a, a), 0.0);
        EXPECT_EQ(mt::ruzicka_similarity(v3{1, 0, 0}, v3{0, 4, 0}), 0.0);
        EXPECT_EQ(mt::weighted_jaccard{}(v3{1, 0, 0}, v3{0, 4, 0}), 1.0);
        // Two all-zero vectors are identical: similarity 1, distance 0 (jaccard's "0 for two empty sets")
        EXPECT_EQ(mt::ruzicka_similarity(v3{}, v3{}), 1.0);
        EXPECT_EQ(mt::weighted_jaccard{}(v3{}, v3{}), 0.0);
        // An all-zero vector against a non-zero one: no overlap
        EXPECT_EQ(mt::ruzicka_similarity(v3{}, a), 0.0);
        // Empty points of dynamic extent are two all-zero vectors
        EXPECT_EQ(mt::weighted_jaccard{}(std::vector<double>{}, std::vector<double>{}), 0.0);
    }

    TEST(MetricRuzicka, ZeroOneVectorsAgreeWithBitJaccard)
    {
        // 0b1011 and 0b0110 as weights 0/1 per bit
        const std::array<double, 4> a{1, 1, 0, 1}, b{0, 1, 1, 0};
        EXPECT_EQ(mt::weighted_jaccard{}(a, b), mt::jaccard{}(std::array<std::uint8_t, 1>{0b1011}, std::array<std::uint8_t, 1>{0b0110}));
    }

    TEST(MetricRuzicka, EveryPointKind)
    {
        const la::fixed_vector<double, 3> fa{{0.7, 0.2, 0.1}}, fb{{0.1, 0.3, 0.6}};
        const std::vector<double> va{0.7, 0.2, 0.1};
        const double cb[3]{0.1, 0.3, 0.6};
        EXPECT_EQ(mt::ruzicka_similarity(fa, fb), 0.25);
        EXPECT_EQ(mt::ruzicka_similarity(va, std::span<const double, 3>(cb)), 0.25);
        EXPECT_EQ(mt::ruzicka_similarity(fa, va), mt::ruzicka_similarity(va, fa));
    }

    TEST(MetricRuzicka, MetricAxiomsOnRandomVectors)
    {
        stats::wyrand g(2026);
        const mt::weighted_jaccard d{};
        for (int trial = 0; trial < 500; ++trial) {
            std::array<double, 5> a{}, b{}, c{};
            for (std::size_t i = 0; i < 5; ++i) {
                // Some exact zeros, so supports partly overlap
                a[i] = stats::uniform_index(g, 4) == 0 ? 0.0 : stats::uniform_real(g);
                b[i] = stats::uniform_index(g, 4) == 0 ? 0.0 : stats::uniform_real(g);
                c[i] = stats::uniform_index(g, 4) == 0 ? 0.0 : stats::uniform_real(g);
            }
            const double ab = d(a, b), ba = d(b, a), bc = d(b, c), ac = d(a, c);
            EXPECT_GE(ab, 0.0);
            EXPECT_LE(ab, 1.0);
            EXPECT_EQ(ab, ba);
            EXPECT_EQ(d(a, a), 0.0);
            EXPECT_LE(ac, ab + bc + 1e-12);
        }
    }

    struct throwing_point {
        std::array<double, 2> v;
    };

} // namespace

template <>
struct snicholls::metric::point_traits<throwing_point> {
    using value_type = double;
    static constexpr std::size_t extent = 2;
    static constexpr std::size_t dimension(const throwing_point&) noexcept { return 2; }
    static double at(const throwing_point& p, std::size_t i) { return p.v[i]; }  // not noexcept
};

namespace {

    TEST(MetricRuzicka, NoexceptFollowsTheCoordinateRead)
    {
        const throwing_point p{{1.0, 2.0}};
        static_assert(!noexcept(mt::ruzicka_similarity(p, p)));
        static_assert(!noexcept(mt::weighted_jaccard{}(p, p)));
        EXPECT_EQ(mt::weighted_jaccard{}(p, p), 0.0);
    }

} // namespace
