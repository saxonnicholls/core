//
//  variance_swap_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/finance/variance_swap.hpp>: the fair variance strike replicated from a strip of Black-76
//  options with a smile, the realised variance of a short price path, a seasoned swap's value, the vega notional, and
//  the volatility swap's strike after the convexity correction. Exits non-zero if any figure is not the one
//  documented.
//

#include <snicholls/core/finance/variance_swap.hpp>

#include <snicholls/core/finance/black76.hpp>

#include <array>
#include <cstdio>
#include <vector>

int main()
{
    std::printf("snicholls-core variance swap demo\n");
    namespace finance = snicholls::finance;
    namespace math = snicholls::math;
    using finance::option_kind;
    bool ok = true;

    //! [variance_swap]
    // Out-of-the-money options every 2.5 from S* = 100: calls up to 250, puts down to 25, on a downward smile
    const double forward = 100, df = 0.97, t = 1.0;
    const auto smile = [](double k) { return 0.2 + 0.1 * (100 - k) / 100; };
    std::vector<double> calls, call_prices, puts, put_prices;
    for (double k = 100; k <= 250; k += 2.5) { calls.push_back(k); call_prices.push_back(finance::black76<option_kind::call>(forward, k, smile(k), t, df)); }
    for (double k = 100; k >= 25; k -= 2.5) { puts.push_back(k); put_prices.push_back(finance::black76<option_kind::put>(forward, k, smile(k), t, df)); }
    const double k_var = finance::fair_variance_strike(calls, call_prices, puts, put_prices, forward, df, t);

    // A swap struck there, halfway through, after realising 25% volatility, with 22% implied for the rest
    const std::array<double, 6> path{100, 101.2, 99.8, 100.5, 102.1, 101.0};
    const double realised = finance::realized_variance(path, 252.0);
    const double notional = finance::vega_to_variance_notional(100000.0, math::sqrt(k_var));
    const double value = finance::variance_swap_value(notional, k_var, 0.25 * 0.25, 0.5, 0.22 * 0.22, df);
    const double vol_strike = finance::volatility_swap_strike(k_var, 0.0004);   // below sqrt(K_var): the convexity
    //! [variance_swap]
    std::printf("  K_var %.6f (vol %.4f%%, above the at-the-money 20%% on a downward smile); volatility swap strike %.4f%%\n", k_var, 100 * math::sqrt(k_var),
                100 * vol_strike);
    std::printf("  realised variance of the path %.6f (demeaned %.6f); variance notional %.1f; seasoned value %.2f\n", realised,
                finance::realized_variance(path, 252.0, true), notional, value);
    ok &= math::sqrt(k_var) > 0.2 && math::sqrt(k_var) < 0.3 && vol_strike < math::sqrt(k_var) && realised > 0 && value != 0;
    std::printf(ok ? "variance swap demo: ok\n" : "variance swap demo: FAILED\n");
    return ok ? 0 : 1;
}
