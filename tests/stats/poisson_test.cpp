//
//  poisson_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/stats/poisson.hpp>: a mean of zero, the generator calls each method makes, the mean and
//  variance on both sides of the switch and far above it, the frequencies against the probability mass function, the
//  log-factorial against lgamma, pinned draws (the same on every platform), and draws in a constant expression.
//

#include <snicholls/core/stats/poisson.hpp>

#include <snicholls/core/stats/random.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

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

moments sample_moments(double lambda, int n, std::uint64_t seed)
{
    st::wyrand g(seed);
    double m1 = 0, m2 = 0;
    for (int i = 0; i < n; ++i) {
        const auto k = static_cast<double>(st::poisson(g, lambda));
        m1 += k;
        m2 += k * k;
    }
    const double mean = m1 / n;
    return {mean, m2 / n - mean * mean};
}

constexpr std::uint64_t compile_time_sum(double lambda)
{
    st::wyrand g(42);
    std::uint64_t s = 0;
    for (int i = 0; i < 8; ++i)
        s += st::poisson(g, lambda);
    return s;
}

} // namespace

static_assert(noexcept(st::poisson(std::declval<st::wyrand&>(), 1.0)));
static_assert(compile_time_sum(0) == 0);
static_assert(compile_time_sum(3) > 0 && compile_time_sum(250) > 8 * 200);

TEST(StatsPoisson, MeanZeroIsAlwaysZero)
{
    st::wyrand g(5);
    for (int i = 0; i < 1000; ++i)
        EXPECT_EQ(st::poisson(g, 0.0), 0u);
}

TEST(StatsPoisson, InversionTakesOneGeneratorCallPerDraw)
{
    counting g;
    for (int i = 0; i < 100; ++i)
        (void)st::poisson(g, 9.5);
    EXPECT_EQ(g.calls, 100);
}

TEST(StatsPoisson, RejectionTakesTwoCallsPerAttemptAndFewAttempts)
{
    counting g;
    constexpr int n = 10000;
    for (int i = 0; i < n; ++i)
        (void)st::poisson(g, 40.0);
    EXPECT_EQ(g.calls % 2, 0);
    EXPECT_LT(g.calls, static_cast<int>(2 * n * 1.25));
}

TEST(StatsPoisson, MeanAndVarianceAreLambdaOnBothSidesOfTheSwitch)
{
    constexpr int n = 200000;
    for (const double lambda : {0.05, 1.0, 3.7, 9.999, 10.0, 17.5, 250.0, 1e5, 1e9}) {
        const auto m = sample_moments(lambda, n, 11);
        const double se = std::sqrt(lambda / n);
        EXPECT_NEAR(m.mean, lambda, 5 * se) << "lambda " << lambda;
        EXPECT_NEAR(m.variance / lambda, 1.0, 0.03) << "lambda " << lambda;
    }
}

TEST(StatsPoisson, FrequenciesFollowTheProbabilityMassFunction)
{
    constexpr int n = 400000;
    for (const double lambda : {4.0, 15.0, 60.0}) {
        st::wyrand g(3);
        std::vector<int> counts(static_cast<std::size_t>(lambda * 3 + 20), 0);
        for (int i = 0; i < n; ++i) {
            const auto k = st::poisson(g, lambda);
            if (k < counts.size())
                ++counts[k];
        }
        for (std::size_t k = 0; k < counts.size(); ++k) {
            const double p = std::exp(-lambda + static_cast<double>(k) * std::log(lambda) - std::lgamma(static_cast<double>(k) + 1));
            const double expected = n * p;
            if (expected < 50)
                continue;
            EXPECT_NEAR(counts[k], expected, 5 * std::sqrt(expected)) << "lambda " << lambda << ", k " << k;
        }
    }
}

TEST(StatsPoisson, LogFactorialAgreesWithLgamma)
{
    for (double k = 0; k < 200; ++k)
        EXPECT_NEAR(st::detail::poisson::log_factorial(k), std::lgamma(k + 1), 1e-11 * (1 + k)) << k;
    EXPECT_NEAR(st::detail::poisson::log_factorial(1e6), std::lgamma(1e6 + 1), 1e-6);
}

TEST(StatsPoisson, PinnedDrawsAreTheSameOnEveryPlatform)
{
    st::wyrand small(2026), large(2026);
    std::array<std::uint64_t, 8> a{}, b{};
    for (auto& k : a)
        k = st::poisson(small, 2.5);
    for (auto& k : b)
        k = st::poisson(large, 50.0);
    EXPECT_EQ(a, (std::array<std::uint64_t, 8>{4, 4, 1, 2, 5, 2, 3, 1}));
    EXPECT_EQ(b, (std::array<std::uint64_t, 8>{58, 45, 63, 55, 52, 41, 43, 49}));
}

TEST(StatsPoisson, ACompileTimeDrawIsTheRunTimeDraw)
{
    constexpr auto ct = compile_time_sum(3);
    constexpr auto ct_large = compile_time_sum(250);
    EXPECT_EQ(compile_time_sum(3), ct);
    EXPECT_EQ(compile_time_sum(250), ct_large);
}
