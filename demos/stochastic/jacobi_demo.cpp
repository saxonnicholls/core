//
//  jacobi_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/stochastic/jacobi.hpp>: the fraction of a ladder sold, a state in [0, 1] that reverts to
//  0.3; its mean and variance a day on, its stationary Beta law, whether it can reach either end, a path by the
//  moment-matched Beta step and one by the clipped Euler step, both inside [0, 1]. Exits non-zero if a result is not
//  what it documents.
//

#include <snicholls/core/stochastic/jacobi.hpp>

#include <snicholls/core/stats/normal.hpp>
#include <snicholls/core/stats/random.hpp>

#include <cmath>
#include <cstdio>

int main()
{
    std::printf("snicholls-core jacobi demo\n");
    namespace sc = snicholls::stochastic;
    namespace st = snicholls::stats;
    bool ok = true;

    //! [jacobi]
    // The fraction of a ladder sold: reverts to 0.3 at 1.5 a day, volatility 0.8, inside [0, 1]; now 0.9.
    const sc::jacobi<double> sold{1.5, 0.3, 0.8, 0.0, 1.0};
    const double m = sold.mean(0.9, 1.0), v = sold.variance(0.9, 1.0);  // a day on, exactly
    const auto law = sold.stationary_beta();                            // the long run: Beta(1.41, 3.28)
    const auto ends = sold.boundaries();                                // both ends unattainable

    st::wyrand g(2026);
    const double tomorrow = sold.beta_step(g, 0.9, 1.0);                // a draw with that mean and variance
    const double next_hour = sold.euler_step(0.9, 1.0 / 24, st::normal_inverse_cdf{}(g));
    //! [jacobi]
    std::printf("  a day on: mean %.4f, sd %.4f; one draw %.4f; Euler an hour on %.4f\n", m, std::sqrt(v), tomorrow, next_hour);
    std::printf("  stationary Beta(%.3f, %.3f): mean %.3f, variance %.5f; ends unattainable: %s, %s\n", law.alpha, law.beta, sold.stationary_mean(),
                sold.stationary_variance(), ends.lower_unattainable ? "yes" : "no", ends.upper_unattainable ? "yes" : "no");
    ok &= std::abs(m - (0.3 + 0.6 * std::exp(-1.5))) < 1e-15;
    ok &= ends.lower_unattainable && ends.upper_unattainable;
    ok &= tomorrow >= 0 && tomorrow <= 1 && next_hour >= 0 && next_hour <= 1;
    ok &= std::abs(law.alpha / (law.alpha + law.beta) - 0.3) < 1e-15;

    // Paths of 20000 days by each step: the Beta step's moments are the stationary law's; both stay inside
    constexpr int n = 20000;
    double x = 0.9, y = 0.9, m1 = 0, m2 = 0;
    for (int i = 0; i < n; ++i) {
        x = sold.beta_step(g, x, 1.0);
        for (int h = 0; h < 24; ++h)
            y = sold.euler_step(y, 1.0 / 24, st::normal_inverse_cdf{}(g));
        m1 += x;
        m2 += x * x;
        ok &= x >= 0 && x <= 1 && y >= 0 && y <= 1;
    }
    const double mean = m1 / n, var = m2 / n - mean * mean;
    std::printf("  Beta-step path: mean %.4f, variance %.5f (stationary %.5f)\n", mean, var, sold.stationary_variance());
    ok &= std::abs(mean - 0.3) < 0.01 && std::abs(var / sold.stationary_variance() - 1) < 0.06;

    std::printf(ok ? "jacobi demo: ok\n" : "jacobi demo: FAILED\n");
    return ok ? 0 : 1;
}
