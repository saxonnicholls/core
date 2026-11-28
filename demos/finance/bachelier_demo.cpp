//
//  bachelier_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/finance/bachelier.hpp>: a payer and a receiver on a negative forward rate under the normal
//  model, their greeks, and the implied normal volatility, plain and as a dual. Exits non-zero if any figure is not
//  the one documented.
//

#include <snicholls/core/finance/bachelier.hpp>

#include <snicholls/core/math/dual.hpp>

#include <cstdio>

int main()
{
    std::printf("snicholls-core Bachelier demo\n");
    namespace finance = snicholls::finance;
    namespace math = snicholls::math;
    using finance::option_kind;
    bool ok = true;

    //! [bachelier]
    // A forward rate of -0.2%, strike 0.1%, normal vol 60bp a year, two years, discount 1.004: prices, greeks and the
    // normal volatility back, by the compiler
    constexpr double call = finance::bachelier<option_kind::call>(-0.002, 0.001, 0.006, 2.0, 1.004);
    constexpr double put = finance::bachelier<option_kind::put>(-0.002, 0.001, 0.006, 2.0, 1.004);
    static_assert(math::near(call - put, 1.004 * (-0.002 - 0.001), 1e-16));
    constexpr auto risk = finance::bachelier_greeks<option_kind::put>(-0.002, 0.001, 0.006, 2.0, 1.004);
    constexpr auto vol = finance::bachelier_implied_vol(option_kind::put, put, -0.002, 0.001, 2.0, 1.004);
    static_assert(vol.is_ok() && math::near(*vol, 0.006, 1e-14));
    //! [bachelier]
    const auto dvol = finance::bachelier_implied_vol(option_kind::put, math::variable<0, 1>(put), -0.002, 0.001, 2.0, 1.004);
    std::printf("  call %.8f put %.8f: delta %.4f gamma %.3f vega %.6f theta %.6f rho %.8f\n", call, put, risk.delta, risk.gamma, risk.vega, risk.theta,
                risk.rho);
    std::printf("  implied normal vol %.10f, d vol / d price %.4f (1 / vega %.4f)\n", *vol, dvol->d[0], 1 / risk.vega);
    ok &= risk.delta < 0 && risk.gamma > 0 && risk.vega > 0 && math::near(dvol->d[0], 1 / risk.vega, 1e-9) && risk.vanna != 0 && risk.volga > 0;
    std::printf(ok ? "bachelier demo: ok\n" : "bachelier demo: FAILED\n");
    return ok ? 0 : 1;
}
