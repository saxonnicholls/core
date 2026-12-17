//
//  gamma_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/stats/gamma.hpp>: an uncertain arrival rate drawn from its Gamma belief and the counts it
//  gives (a negative binomial), a waiting time, a fraction drawn from a Beta law, their sample moments, and a seed
//  that reproduces. Exits non-zero if a result is not what it documents.
//

#include <snicholls/core/stats/gamma.hpp>

#include <snicholls/core/stats/poisson.hpp>
#include <snicholls/core/stats/random.hpp>

#include <cmath>
#include <cstdio>

int main()
{
    std::printf("snicholls-core gamma demo\n");
    namespace st = snicholls::stats;
    bool ok = true;

    //! [gamma]
    // A rate believed to be about 2 a minute, worth 4 minutes of evidence: Gamma(shape 8, scale 1/4).
    st::wyrand g(2026);
    const double rate = st::gamma(g, 8.0, 0.25);       // one possible rate
    const auto buyers = st::poisson(g, rate * 5.0);    // buyers in the next five minutes, at that rate
    const double wait = st::exponential(g, rate);      // the wait for the next one
    const double sold = st::beta(g, 2.0, 6.0);         // a fraction, about a quarter
    //! [gamma]
    std::printf("  rate %.3f a minute: %llu buyers in five minutes, the next in %.3f minutes; %.3f of the ladder sold\n", rate,
                static_cast<unsigned long long>(buyers), wait, sold);
    st::wyrand again(2026);
    ok &= st::gamma(again, 8.0, 0.25) == rate;
    ok &= sold >= 0 && sold <= 1;

    constexpr int n = 200000;
    for (const double shape : {0.4, 8.0}) {
        double m1 = 0, m2 = 0;
        for (int i = 0; i < n; ++i) {
            const double x = st::gamma(g, shape, 0.25);
            m1 += x;
            m2 += x * x;
        }
        const double mean = m1 / n, var = m2 / n - mean * mean;
        const double want_mean = shape * 0.25, want_var = shape * 0.0625;
        std::printf("  Gamma(%.1f, 0.25): mean %.4f (%.4f), variance %.4f (%.4f)\n", shape, mean, want_mean, var, want_var);
        ok &= std::abs(mean - want_mean) < 5 * std::sqrt(want_var / n) && std::abs(var / want_var - 1) < 0.04;
    }
    double b1 = 0;
    for (int i = 0; i < n; ++i)
        b1 += st::beta(g, 2.0, 6.0);
    std::printf("  Beta(2, 6): mean %.4f (0.25)\n", b1 / n);
    ok &= std::abs(b1 / n - 0.25) < 0.002;

    std::printf(ok ? "gamma demo: ok\n" : "gamma demo: FAILED\n");
    return ok ? 0 : 1;
}
