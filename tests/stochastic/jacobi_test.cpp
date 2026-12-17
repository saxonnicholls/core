//
//  jacobi_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/stochastic/jacobi.hpp>: the conditional mean and variance against the moment equations
//  integrated independently in Python (mpmath's ODE solver, 40 digits), the first-order variance of a small step, the
//  stationary Beta law and its moments, the Feller-type boundary condition, the Beta step's mean, variance and range
//  (one step and a long path against the stationary Beta), the clipped Euler step, and constant expressions.
//

#include <snicholls/core/stochastic/jacobi.hpp>

#include <snicholls/core/stats/normal.hpp>
#include <snicholls/core/stats/random.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <type_traits>

namespace {

namespace sc = snicholls::stochastic;
namespace st = snicholls::stats;
using jac = sc::jacobi<double>;

constexpr bool near(double a, double b, double tol) { return (a > b ? a - b : b - a) <= tol; }

constexpr double compile_time_step()
{
    st::wyrand g(3);
    return jac{1.5, 0.3, 0.8, 0.0, 1.0}.beta_step(g, 0.9, 0.7);
}

} // namespace

static_assert(std::is_aggregate_v<jac> && std::is_trivially_copyable_v<jac> && sizeof(jac) == 5 * sizeof(double));
static_assert(noexcept(jac{}.variance(0.5, 1.0)) && noexcept(jac{}.euler_step(0.5, 1.0, 0.0)));
static_assert(jac{}.lower == 0.0 && jac{}.upper == 1.0);

// In constant expressions: the variance of a zero step is zero, the stationary variance is reached, a step is inside
static_assert(jac{1.5, 0.3, 0.8, 0.0, 1.0}.variance(0.9, 0.0) == 0.0);
static_assert(near(jac{1.5, 0.3, 0.8, 0.0, 1.0}.variance(0.9, 60.0), jac{1.5, 0.3, 0.8, 0.0, 1.0}.stationary_variance(), 1e-16));
static_assert(compile_time_step() >= 0.0 && compile_time_step() <= 1.0);

TEST(StochasticJacobi, MeanAndVarianceMatchTheMomentEquationsIntegrated)
{
    // (κ, θ, σ, a, b, x, dt) -> (mean, variance) from mpmath.odefun on m' = κ(θ - m),
    // E[X²]' = 2κθ m - 2κ E[X²] + σ² (-E[X²] + (a + b) m - a b)
    struct row {
        double k, th, s, a, b, x, dt, mean, var;
    };
    constexpr row rows[] = {
        {1.5, 0.3, 0.8, 0.0, 1.0, 0.9, 0.7, 0.50996264946669322734, 0.037617091377323648903},
        {0.2, 0.5, 1.5, -1.0, 2.0, -0.9, 3.0, -0.26833629053163699228, 1.3200542031708192219},
        {3.0, 0.6, 0.05, 0.0, 1.0, 0.1, 0.25, 0.36381672362949263734, 0.000063579382365874449312},
        {0.0, 0.5, 0.7, 0.0, 1.0, 0.3, 2.0, 0.2999999999999999889, 0.1311846692412060843},  // κ = 0: a martingale
    };
    for (const auto& r : rows) {
        const jac p{r.k, r.th, r.s, r.a, r.b};
        EXPECT_NEAR(p.mean(r.x, r.dt), r.mean, 1e-15 * (1 + std::abs(r.mean)));
        EXPECT_NEAR(p.variance(r.x, r.dt), r.var, 1e-13 * r.var);
    }
}

TEST(StochasticJacobi, ASmallStepHasTheLocalVarianceSigmaSquaredTimesTheParabola)
{
    const jac p{2.0, 0.4, 0.6, -1.0, 3.0};
    for (const double x : {-0.99, 0.4, 2.5}) {
        const double dt = 1e-9;
        const double local = 0.36 * (x + 1) * (3 - x) * dt;
        EXPECT_NEAR(p.variance(x, dt), local, 1e-6 * local) << x;
    }
}

TEST(StochasticJacobi, StationaryLawIsTheScaledBeta)
{
    const jac p{1.5, 0.3, 0.8, 0.0, 1.0};
    const auto s = p.stationary_beta();
    EXPECT_DOUBLE_EQ(s.alpha, 2 * 1.5 * 0.3 / 0.64);
    EXPECT_DOUBLE_EQ(s.beta, 2 * 1.5 * 0.7 / 0.64);
    // The Beta law's moments are the process's
    const double ab = s.alpha + s.beta;
    EXPECT_DOUBLE_EQ(s.alpha / ab, p.stationary_mean());
    EXPECT_NEAR(s.alpha * s.beta / (ab * ab * (ab + 1)), p.stationary_variance(), 1e-16);
    EXPECT_NEAR(p.stationary_variance(), 0.036923076923076927, 1e-17);
    // On [a, b], scaled by (b - a)²
    const jac q{1.0, 2.0, 0.5, 1.0, 5.0};
    const auto t = q.stationary_beta();
    const double tb = t.alpha + t.beta;
    EXPECT_NEAR(16 * t.alpha * t.beta / (tb * tb * (tb + 1)), q.stationary_variance(), 1e-15);
    EXPECT_DOUBLE_EQ(1 + 4 * t.alpha / tb, 2.0);
}

TEST(StochasticJacobi, BoundariesAreUnattainableWhenTheBetaShapesReachOne)
{
    EXPECT_EQ((jac{1.5, 0.3, 0.8, 0.0, 1.0}.boundaries()), (sc::jacobi_boundaries{true, true}));      // α = 1.41, β = 3.28
    EXPECT_EQ((jac{0.5, 0.3, 0.8, 0.0, 1.0}.boundaries()), (sc::jacobi_boundaries{false, true}));     // α = 0.47, β = 1.09
    EXPECT_EQ((jac{0.1, 0.5, 1.0, 0.0, 1.0}.boundaries()), (sc::jacobi_boundaries{false, false}));
    // Exactly α = 1: unattainable
    EXPECT_TRUE((jac{1.0, 0.5, 1.0, 0.0, 1.0}.boundaries().lower_unattainable));
    for (const auto& p : {jac{1.5, 0.3, 0.8, 0.0, 1.0}, jac{0.5, 0.3, 0.8, 0.0, 1.0}, jac{0.1, 0.5, 1.0, 0.0, 1.0}}) {
        EXPECT_EQ(p.boundaries().lower_unattainable, p.stationary_beta().alpha >= 1);
        EXPECT_EQ(p.boundaries().upper_unattainable, p.stationary_beta().beta >= 1);
    }
}

TEST(StochasticJacobi, BetaStepHasTheExactMeanAndVarianceAndStaysInside)
{
    const jac p{1.5, 0.3, 0.8, -2.0, 2.0};
    constexpr int n = 200000;
    for (const double dt : {0.01, 0.7, 5.0}) {
        st::wyrand g(21);
        double m1 = 0, m2 = 0;
        for (int i = 0; i < n; ++i) {
            const double y = p.beta_step(g, 1.6, dt);
            ASSERT_TRUE(y >= -2.0 && y <= 2.0) << y;
            m1 += y;
            m2 += y * y;
        }
        const double mean = m1 / n, var = m2 / n - mean * mean, v = p.variance(1.6, dt);
        EXPECT_NEAR(mean, p.mean(1.6, dt), 5 * std::sqrt(v / n)) << dt;
        EXPECT_NEAR(var / v, 1.0, 0.03) << dt;
    }
}

TEST(StochasticJacobi, BetaStepsAlongAPathReachTheStationaryBeta)
{
    // Steps of 0.5 for a long path: the time average and variance are the stationary law's
    const jac p{1.0, 0.25, 1.0, 0.0, 1.0};
    st::wyrand g(5);
    double x = 0.9, m1 = 0, m2 = 0;
    constexpr int n = 200000;
    for (int i = 0; i < n; ++i) {
        x = p.beta_step(g, x, 0.5);
        m1 += x;
        m2 += x * x;
    }
    const double mean = m1 / n, var = m2 / n - mean * mean;
    EXPECT_NEAR(mean, 0.25, 0.005);
    EXPECT_NEAR(var / p.stationary_variance(), 1.0, 0.03);
}

TEST(StochasticJacobi, DegenerateStepsReturnTheMean)
{
    st::wyrand g(1);
    const jac still{1.0, 0.5, 0.0, 0.0, 1.0};  // σ = 0: deterministic
    EXPECT_DOUBLE_EQ(still.beta_step(g, 0.2, 1.0), still.mean(0.2, 1.0));
    const jac p{1.0, 0.5, 0.5, 0.0, 1.0};
    EXPECT_DOUBLE_EQ(p.beta_step(g, 0.2, 0.0), 0.2);  // dt = 0
    const jac absorbed{0.0, 0.5, 0.5, 0.0, 1.0};
    EXPECT_EQ(absorbed.beta_step(g, 0.0, 1.0), 0.0);  // at an end with no drift: stays
    // A martingale run long: nearly two points at the ends, still inside and no NaN
    for (int i = 0; i < 1000; ++i) {
        const double y = absorbed.beta_step(g, 0.3, 200.0);
        ASSERT_TRUE(y >= 0.0 && y <= 1.0) << y;
    }
}

TEST(StochasticJacobi, EulerStepIsTheDiscretisationClippedToTheInterval)
{
    const jac p{1.5, 0.3, 0.8, 0.0, 1.0};
    EXPECT_DOUBLE_EQ(p.euler_step(0.5, 0.01, 0.0), 0.5 + 1.5 * (0.3 - 0.5) * 0.01);
    EXPECT_DOUBLE_EQ(p.euler_step(0.5, 0.01, 1.0), 0.5 + 1.5 * (0.3 - 0.5) * 0.01 + 0.8 * std::sqrt(0.25 * 0.01));
    EXPECT_EQ(p.euler_step(0.99, 0.5, 10.0), 1.0);
    EXPECT_EQ(p.euler_step(0.01, 0.5, -10.0), 0.0);
    EXPECT_EQ(p.euler_step(0.0, 0.5, -10.0), 0.0 + 1.5 * 0.3 * 0.5);  // at the end the noise vanishes
}
