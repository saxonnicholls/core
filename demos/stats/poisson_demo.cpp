//
//  poisson_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/stats/poisson.hpp>: clutter counts per scan (a small rate, by inversion) and arrivals per
//  second (a large rate, by PTRS), their sample means and variances, and a seed that reproduces. Exits non-zero if a
//  result is not what it documents.
//

#include <snicholls/core/stats/poisson.hpp>

#include <snicholls/core/stats/random.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>

int main()
{
    std::printf("snicholls-core poisson demo\n");
    namespace st = snicholls::stats;
    bool ok = true;

    //! [poisson]
    // Clutter: 2.5 false detections a scan on average; arrivals: 400 a second. Both from one generator.
    st::wyrand g(2026);
    const std::uint64_t clutter = st::poisson(g, 2.5);    // inversion: one uniform
    const std::uint64_t arrivals = st::poisson(g, 400.0); // rejection (PTRS): about 2.2 uniforms
    //! [poisson]
    std::printf("  one scan: %llu clutter detections; one second: %llu arrivals\n", static_cast<unsigned long long>(clutter),
                static_cast<unsigned long long>(arrivals));

    st::wyrand again(2026);
    ok &= st::poisson(again, 2.5) == clutter && st::poisson(again, 400.0) == arrivals;

    constexpr int n = 100000;
    for (const double lambda : {2.5, 400.0}) {
        double m1 = 0, m2 = 0;
        for (int i = 0; i < n; ++i) {
            const auto k = static_cast<double>(st::poisson(g, lambda));
            m1 += k;
            m2 += k * k;
        }
        const double mean = m1 / n, var = m2 / n - mean * mean;
        std::printf("  lambda %6.1f: mean %8.3f, variance %8.3f\n", lambda, mean, var);
        ok &= std::abs(mean - lambda) < 5 * std::sqrt(lambda / n) && std::abs(var / lambda - 1) < 0.03;
    }

    std::printf(ok ? "poisson demo: ok\n" : "poisson demo: FAILED\n");
    return ok ? 0 : 1;
}
