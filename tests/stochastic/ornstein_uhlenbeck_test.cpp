//
//  ornstein_uhlenbeck_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/stochastic/ornstein_uhlenbeck.hpp>: the conditional mean and variance against the moment
//  equations integrated independently in Python (mpmath's ODE solver, 40 digits), the limits dt -> 0, dt -> infinity
//  and kappa -> 0, the stationary law and half-life, the linear-Gaussian transition, the exact step's moments over a
//  long path, float and long double, and everything in constant expressions.
//

#include <snicholls/core/stochastic/ornstein_uhlenbeck.hpp>

#include <snicholls/core/stats/normal.hpp>
#include <snicholls/core/stats/random.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <type_traits>

namespace {

namespace sc = snicholls::stochastic;
namespace st = snicholls::stats;
using ou = sc::ornstein_uhlenbeck<double>;

constexpr bool near(double a, double b, double tol) { return (a > b ? a - b : b - a) <= tol; }

} // namespace

// Layout and contracts
static_assert(std::is_aggregate_v<ou> && std::is_trivially_copyable_v<ou> && sizeof(ou) == 3 * sizeof(double));
static_assert(std::is_same_v<sc::ornstein_uhlenbeck<>, ou>);
static_assert(noexcept(ou{}.mean(0.0, 1.0)) && noexcept(ou{}.variance(1.0)) && noexcept(ou{}.step(0.0, 1.0, 0.0)) && noexcept(ou{}.transition(1.0)));

// In constant expressions: the mean halves in a half-life, the variance tends to the stationary one
static_assert(near(ou{2.0, 1.0, 0.3}.mean(0.0, ou{2.0, 1.0, 0.3}.half_life()), 0.5, 1e-15));
static_assert(near(ou{2.0, 1.0, 0.3}.variance(50.0), ou{2.0, 1.0, 0.3}.stationary_variance(), 1e-17));
static_assert(ou{2.0, 1.0, 0.3}.variance(0.0) == 0.0 && ou{2.0, 1.0, 0.3}.mean(0.7, 0.0) == 0.7);
static_assert(near(ou{0.0, 1.0, 0.3}.variance(2.0), 0.18, 1e-16));  // κ = 0: Brownian motion, σ² dt

TEST(StochasticOrnsteinUhlenbeck, MeanAndVarianceMatchTheMomentEquationsIntegrated)
{
    // (κ, θ, σ, x, dt) -> (mean, variance) from mpmath.odefun on m' = κ(θ - m), v' = -2κ v + σ²
    struct row {
        double k, th, s, x, dt, mean, var;
    };
    constexpr row rows[] = {
        {2.0, 1.0, 0.3, 0.0, 0.5, 0.6321205588285576784, 0.019454956127176212992},
        {0.5, -0.2, 1.1, 3.0, 4.0, 0.23307290635716060446, 1.1878380769446318337},
        {1e-6, 0.0, 0.2, 1.0, 2.0, 0.99999800000199999867, 0.079999840000213342002},
    };
    for (const auto& r : rows) {
        const ou p{r.k, r.th, r.s};
        EXPECT_NEAR(p.mean(r.x, r.dt), r.mean, 1e-15 * (1 + std::abs(r.mean)));
        EXPECT_NEAR(p.variance(r.dt), r.var, 1e-15 * r.var);
    }
}

TEST(StochasticOrnsteinUhlenbeck, SmallStepsKeepEveryDigitOfTheVariance)
{
    const ou p{3.0, 0.0, 0.5};
    for (const double dt : {1e-5, 1e-8, 1e-14}) {
        // σ² dt (1 - κ dt + (2/3)(κ dt)²): the series of σ² (1 - e^(-2κ dt)) / (2κ)
        const double kdt = 3.0 * dt;
        EXPECT_NEAR(p.variance(dt), 0.25 * dt * (1 - kdt + 2.0 / 3.0 * kdt * kdt - kdt * kdt * kdt / 3), 1e-15 * 0.25 * dt) << dt;
    }
}

TEST(StochasticOrnsteinUhlenbeck, StationaryLawAndHalfLife)
{
    const ou p{0.8, -1.5, 0.4};
    EXPECT_EQ(p.stationary_mean(), -1.5);
    EXPECT_DOUBLE_EQ(p.stationary_variance(), 0.16 / 1.6);
    EXPECT_DOUBLE_EQ(p.half_life(), std::log(2.0) / 0.8);
    volatile double no_reversion = 0.0;   // at run time: MSVC's C4723 sees a constant 1/0
    EXPECT_TRUE(std::isinf(ou{no_reversion, 0.0, 1.0}.stationary_variance()));
}

TEST(StochasticOrnsteinUhlenbeck, TransitionIsTheMeanAndVarianceAsAnAffineStep)
{
    const ou p{1.3, 2.0, 0.6};
    const auto s = p.transition(0.25);
    EXPECT_DOUBLE_EQ(s.f, std::exp(-1.3 * 0.25));
    EXPECT_DOUBLE_EQ(s.offset, 2.0 * (1 - std::exp(-1.3 * 0.25)));
    EXPECT_EQ(s.q, p.variance(0.25));
    for (const double x : {-3.0, 0.0, 2.0, 7.5}) {
        EXPECT_NEAR(s.mean(x), p.mean(x, 0.25), 1e-15 * (1 + std::abs(x)));
    }
    // At κ = 0 the step is the identity plus noise
    const auto b = ou{0.0, 5.0, 1.0}.transition(2.0);
    EXPECT_EQ(b.f, 1.0);
    EXPECT_EQ(b.offset, 0.0);
    EXPECT_EQ(b.q, 2.0);
}

TEST(StochasticOrnsteinUhlenbeck, ExactStepsReproduceTheTransitionLawOverAnyStep)
{
    // Many independent steps of a large dt from one point: their mean and variance are the transition's
    const ou p{0.7, 1.0, 0.5};
    st::wyrand g(17);
    constexpr int n = 200000;
    for (const double dt : {0.05, 3.0}) {
        double m1 = 0, m2 = 0;
        for (int i = 0; i < n; ++i) {
            const double y = p.step(-2.0, dt, st::normal_inverse_cdf{}(g));
            m1 += y;
            m2 += y * y;
        }
        const double mean = m1 / n, var = m2 / n - mean * mean;
        EXPECT_NEAR(mean, p.mean(-2.0, dt), 5 * std::sqrt(p.variance(dt) / n)) << dt;
        EXPECT_NEAR(var / p.variance(dt), 1.0, 5 * std::sqrt(2.0 / n)) << dt;
    }
}

TEST(StochasticOrnsteinUhlenbeck, FloatAndLongDoubleComputeInTheirOwnType)
{
    const sc::ornstein_uhlenbeck<float> f{2.0f, 1.0f, 0.3f};
    static_assert(std::is_same_v<decltype(f.variance(0.5f)), float>);
    EXPECT_NEAR(f.variance(0.5f), 0.019454956127176213f, 1e-8f);
    const sc::ornstein_uhlenbeck<long double> l{2.0L, 1.0L, 0.3L};
    EXPECT_NEAR(static_cast<double>(l.mean(0.0L, 0.5L)), 0.6321205588285576784, 1e-16);
}
