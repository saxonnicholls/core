//
//  ornstein_uhlenbeck_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/stochastic/ornstein_uhlenbeck.hpp>: a basis that reverts to its long-run level, its
//  half-life, the mean and spread an hour on, the stationary law, the step as a Kalman filter's affine transition, and
//  an exactly simulated path whose long-run moments are the stationary ones. Exits non-zero if a result is not what it
//  documents.
//

#include <snicholls/core/stochastic/ornstein_uhlenbeck.hpp>

#include <snicholls/core/stats/normal.hpp>
#include <snicholls/core/stats/random.hpp>

#include <cmath>
#include <cstdio>

int main()
{
    std::printf("snicholls-core ornstein_uhlenbeck demo\n");
    namespace sc = snicholls::stochastic;
    namespace st = snicholls::stats;
    bool ok = true;

    //! [ornstein_uhlenbeck]
    // A basis in basis points, pulled back to 12 at 3 per day, volatility 8 per root day; now 30.
    const sc::ornstein_uhlenbeck<double> basis{3.0, 12.0, 8.0};
    const double dt = 1.0 / 24;                                // an hour, in days
    const double expected = basis.mean(30.0, dt);              // 12 + 18 e^(-3/24)
    const double spread = std::sqrt(basis.variance(dt));       // the hour's standard deviation
    const auto step = basis.transition(dt);                    // x' = f x + offset + N(0, q), for a Kalman filter

    st::wyrand g(2026);
    double x = 30.0;
    x = basis.step(x, dt, st::normal_inverse_cdf{}(g));        // an exact draw an hour on
    //! [ornstein_uhlenbeck]
    std::printf("  half-life %.3f days; in an hour: mean %.4f, sd %.4f; one draw %.4f\n", basis.half_life(), expected, spread, x);
    std::printf("  as a transition: f %.6f, offset %.6f, q %.6f\n", step.f, step.offset, step.q);
    std::printf("  stationary: mean %.1f, sd %.4f\n", basis.stationary_mean(), std::sqrt(basis.stationary_variance()));
    ok &= std::abs(expected - (12.0 + 18.0 * std::exp(-3.0 / 24))) < 1e-12;
    ok &= std::abs(step.mean(30.0) - expected) < 1e-12 && step.q == basis.variance(dt);
    ok &= std::abs(basis.half_life() - std::log(2.0) / 3.0) < 1e-15;

    // A long path sampled hourly: its time averages approach the stationary law
    constexpr int n = 400000;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < n; ++i) {
        x = basis.step(x, dt, st::normal_inverse_cdf{}(g));
        m1 += x;
        m2 += x * x;
    }
    const double mean = m1 / n, var = m2 / n - mean * mean;
    std::printf("  path of %d hours: mean %.3f, variance %.3f (stationary %.3f)\n", n, mean, var, basis.stationary_variance());
    ok &= std::abs(mean - 12.0) < 0.2 && std::abs(var / basis.stationary_variance() - 1) < 0.05;

    std::printf(ok ? "ornstein_uhlenbeck demo: ok\n" : "ornstein_uhlenbeck demo: FAILED\n");
    return ok ? 0 : 1;
}
