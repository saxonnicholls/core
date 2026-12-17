//
//  gamma_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/stats/gamma.hpp>: the generator calls each draw makes, the mean and variance of Gamma,
//  exponential and Beta draws on both sides of shape 1, the frequencies below SciPy's quantiles, tiny Beta shapes,
//  pinned draws against an independent Python implementation (wyrand, SciPy's ndtri and Marsaglia-Tsang written from
//  the paper), and draws in a constant expression.
//

#include <snicholls/core/stats/gamma.hpp>

#include <snicholls/core/stats/random.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <utility>

namespace {

namespace st = snicholls::stats;

// A generator that counts its calls
struct counting {
    using result_type = std::uint64_t;
    st::wyrand g{1};
    int calls = 0;
    static constexpr result_type min() noexcept { return 0; }
    static constexpr result_type max() noexcept { return ~result_type{0}; }
    constexpr result_type operator()() noexcept
    {
        ++calls;
        return g();
    }
};

struct moments {
    double mean, variance;
};

template <typename Draw>
moments sample_moments(Draw draw, int n, std::uint64_t seed)
{
    st::wyrand g(seed);
    double m1 = 0, m2 = 0;
    for (int i = 0; i < n; ++i) {
        const double x = draw(g);
        m1 += x;
        m2 += x * x;
    }
    const double mean = m1 / n;
    return {mean, m2 / n - mean * mean};
}

template <typename Draw>
double fraction_below(Draw draw, double q, int n, std::uint64_t seed)
{
    st::wyrand g(seed);
    int below = 0;
    for (int i = 0; i < n; ++i)
        if (draw(g) < q)
            ++below;
    return static_cast<double>(below) / n;
}

constexpr double compile_time_sum(double shape)
{
    st::wyrand g(42);
    double s = 0;
    for (int i = 0; i < 8; ++i)
        s += st::gamma(g, shape);
    return s;
}

void expect_relative(double got, double want, double tol)
{
    EXPECT_NEAR(got, want, tol * std::abs(want)) << "want " << want;
}

} // namespace

static_assert(noexcept(st::gamma(std::declval<st::wyrand&>(), 1.0)) && noexcept(st::exponential(std::declval<st::wyrand&>())) &&
              noexcept(st::beta(std::declval<st::wyrand&>(), 1.0, 1.0)));
static_assert(compile_time_sum(2.5) > 0 && compile_time_sum(0.3) > 0);

TEST(StatsGamma, ExponentialTakesOneCallAndGammaTwoPerAttempt)
{
    counting g;
    for (int i = 0; i < 100; ++i)
        (void)st::exponential(g, 2.0);
    EXPECT_EQ(g.calls, 100);

    counting h;
    constexpr int n = 10000;
    for (int i = 0; i < n; ++i)
        (void)st::gamma(h, 3.0);
    EXPECT_EQ(h.calls % 2, 0);
    EXPECT_LT(h.calls, static_cast<int>(2 * n * 1.05));  // Marsaglia-Tsang accepts about 99% at shape 3

    counting b;
    for (int i = 0; i < n; ++i)
        (void)st::gamma(b, 0.5);
    EXPECT_GE(b.calls, 3 * n);  // the draw at 1.5, then the boost's uniform
    EXPECT_LT(b.calls, static_cast<int>(3 * n * 1.05));
}

TEST(StatsGamma, MeanAndVarianceAreShapeTimesScaleAndShapeTimesScaleSquared)
{
    constexpr int n = 400000;
    for (const double shape : {0.05, 0.3, 0.999, 1.0, 1.5, 7.0, 1000.0}) {
        const double scale = 0.7;
        const auto m = sample_moments([&](st::wyrand& g) { return st::gamma(g, shape, scale); }, n, 11);
        const double mean = shape * scale, var = shape * scale * scale;
        EXPECT_NEAR(m.mean, mean, 5 * std::sqrt(var / n)) << "shape " << shape;
        // The sample variance's standard error is sqrt((μ₄ - σ⁴) / n), μ₄ = 3σ⁴ (1 + 2/k) for Gamma(k)
        EXPECT_NEAR(m.variance, var, 5 * var * std::sqrt((2 + 6 / shape) / n)) << "shape " << shape;
    }
}

TEST(StatsGamma, FrequenciesBelowSciPysQuantilesAreTheProbabilities)
{
    // scipy.stats.gamma.ppf(p, a) for p = 0.1, 0.5, 0.9
    constexpr std::array<std::pair<double, std::array<double, 3>>, 4> table{{
        {0.05, {5.844632057286505e-21, 5.573878440746256e-07, 0.07631711390918905}},
        {0.4, {0.0023488772409990064, 0.14507814164343544, 1.1298428254726487}},
        {2.5, {0.8051539934811613, 2.175730095547763, 4.618178449890562}},
        {30.0, {23.22944415010172, 29.66733313822123, 37.1985028596843}},
    }};
    constexpr int n = 200000;
    constexpr std::array<double, 3> p{0.1, 0.5, 0.9};
    for (const auto& [shape, q] : table) {
        for (std::size_t i = 0; i < 3; ++i) {
            const double f = fraction_below([&](st::wyrand& g) { return st::gamma(g, shape); }, q[i], n, 5);
            EXPECT_NEAR(f, p[i], 5 * std::sqrt(p[i] * (1 - p[i]) / n)) << "shape " << shape << ", p " << p[i];
        }
    }
}

TEST(StatsGamma, ExponentialHasMeanOneOverRateAndMedianLog2OverRate)
{
    constexpr int n = 400000;
    const auto m = sample_moments([](st::wyrand& g) { return st::exponential(g, 4.0); }, n, 3);
    EXPECT_NEAR(m.mean, 0.25, 5 * 0.25 / std::sqrt(n));
    EXPECT_NEAR(m.variance, 0.0625, 5 * 0.0625 * std::sqrt(8.0 / n));
    const double f = fraction_below([](st::wyrand& g) { return st::exponential(g, 4.0); }, std::log(2.0) / 4, n, 4);
    EXPECT_NEAR(f, 0.5, 5 * 0.5 / std::sqrt(n));
}

TEST(StatsGamma, BetaMatchesItsMomentsAndSciPysQuantiles)
{
    constexpr int n = 200000;
    // scipy.stats.beta.ppf(p, a, b) for p = 0.1, 0.5, 0.9
    constexpr std::array<std::pair<std::pair<double, double>, std::array<double, 3>>, 3> table{{
        {{0.5, 2.0}, {0.004457681887621376, 0.12061475842818319, 0.5318774334735805}},
        {{2.0, 3.0}, {0.14255931671003072, 0.3857275681323895, 0.6795394162781817}},
        {{0.05, 0.05}, {9.711823602720037e-15, 0.5, 0.9999999999999903}},
    }};
    constexpr std::array<double, 3> p{0.1, 0.5, 0.9};
    for (const auto& [ab, q] : table) {
        const auto [a, b] = ab;
        const auto m = sample_moments([&](st::wyrand& g) { return st::beta(g, a, b); }, n, 9);
        const double mean = a / (a + b), var = a * b / ((a + b) * (a + b) * (a + b + 1));
        EXPECT_NEAR(m.mean, mean, 5 * std::sqrt(var / n)) << a << ", " << b;
        EXPECT_NEAR(m.variance / var, 1.0, 0.03) << a << ", " << b;
        for (std::size_t i = 0; i < 3; ++i) {
            const double f = fraction_below([&](st::wyrand& g) { return st::beta(g, a, b); }, q[i], n, 6);
            EXPECT_NEAR(f, p[i], 5 * std::sqrt(p[i] * (1 - p[i]) / n)) << a << ", " << b << ", p " << p[i];
        }
    }
}

TEST(StatsGamma, TinyBetaShapesNeverGiveNaNAndStayInTheUnitInterval)
{
    st::wyrand g(13);
    for (int i = 0; i < 100000; ++i) {
        const double x = st::beta(g, 1e-3, 2e-3);
        ASSERT_TRUE(x >= 0 && x <= 1) << x;
    }
}

TEST(StatsGamma, PinnedDrawsMatchAnIndependentImplementation)
{
    // From a Python implementation: wyrand, scipy.special.ndtri for the normal, Marsaglia-Tsang from the paper.
    // Agreement to 1e-13 relative, not to the bit: core's normal quantile and logarithm are its own.
    const auto run = [](auto draw, std::size_t n) {
        st::wyrand g(7);
        std::array<double, 6> out{};
        for (std::size_t i = 0; i < n; ++i)
            out[i] = draw(g);
        return out;
    };
    const auto g25 = run([](st::wyrand& g) { return st::gamma(g, 2.5); }, 6);
    const std::array<double, 6> want25{3.4688131157452413, 3.133247388336383, 0.8424953592279876, 3.595333101384042, 0.928944830545556, 2.650629786354429};
    const auto g04 = run([](st::wyrand& g) { return st::gamma(g, 0.4); }, 6);
    const std::array<double, 6> want04{0.08609389499984771, 0.6478769321047032, 1.4762928846830807, 0.8635622391577337, 1.004123183592346, 0.25835153393890053};
    const auto ex = run([](st::wyrand& g) { return st::exponential(g, 2.0); }, 4);
    const std::array<double, 4> want_ex{0.7422443141615135, 0.12582679957466048, 0.6334392792069736, 0.3280479723372122};
    const auto b23 = run([](st::wyrand& g) { return st::beta(g, 2.0, 3.0); }, 4);
    const std::array<double, 4> want23{0.4320742569393425, 0.11562570282088033, 0.162517182495789, 0.712442002857985};
    const auto b0307 = run([](st::wyrand& g) { return st::beta(g, 0.3, 0.7); }, 4);
    const std::array<double, 4> want0307{0.026851156869088417, 0.5123173111968321, 0.47750927528999415, 7.309205627707904e-05};
    for (std::size_t i = 0; i < 6; ++i) {
        expect_relative(g25[i], want25[i], 1e-13);
        expect_relative(g04[i], want04[i], 1e-13);
    }
    for (std::size_t i = 0; i < 4; ++i) {
        expect_relative(ex[i], want_ex[i], 1e-13);
        expect_relative(b23[i], want23[i], 1e-13);
        expect_relative(b0307[i], want0307[i], 1e-11);
    }
}

TEST(StatsGamma, ACompileTimeDrawIsTheRunTimeDrawBitForBit)
{
    // Every operation, the normal quantile's included, is core's own kernels in a constant expression and at run
    // time alike: the same bits, so the same on every platform
    constexpr double ct = compile_time_sum(2.5);
    constexpr double ct_small = compile_time_sum(0.3);
    volatile double shape = 2.5, small = 0.3;   // run-time arguments: no constant folding
    EXPECT_EQ(compile_time_sum(shape), ct);
    EXPECT_EQ(compile_time_sum(small), ct_small);
}
