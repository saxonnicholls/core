//
//  black76_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/finance/black76.hpp>: a call and a put on a forward with their greeks, the displaced and
//  digital forms, a caplet and a payer swaption, and the implied volatility, plain and as a dual. Exits non-zero if
//  any figure is not the one documented.
//

#include <snicholls/core/finance/black76.hpp>

#include <snicholls/core/math/dual.hpp>

#include <cstdio>

int main()
{
    std::printf("snicholls-core Black-76 demo\n");
    namespace finance = snicholls::finance;
    namespace math = snicholls::math;
    using finance::option_kind;
    bool ok = true;

    //! [black76]
    // A one-year call on a futures price of 100, strike 105, vol 20%, discounted at 0.96: price and greeks by the compiler
    constexpr double call = finance::black76<option_kind::call>(100.0, 105.0, 0.2, 1.0, 0.96);
    constexpr double put = finance::black76<option_kind::put>(100.0, 105.0, 0.2, 1.0, 0.96);
    static_assert(math::near(call - put, 0.96 * (100.0 - 105.0), 1e-13));   // put-call parity
    constexpr auto risk = finance::black76_greeks<option_kind::call>(100.0, 105.0, 0.2, 1.0, 0.96);

    // The same model shifted for negative rates, a digital, a caplet and a payer swaption
    constexpr double shifted = finance::displaced_black76<option_kind::call>(-0.002, 0.001, 0.03, 0.15, 2.0, 0.99);
    constexpr double digital = finance::black76_digital<option_kind::call>(100.0, 105.0, 0.2, 1.0, 0.96);
    constexpr double caplet = finance::caplet<option_kind::call>(0.031, 0.03, 0.25, 1.0, 0.25, 0.965);   // per unit notional
    constexpr double payer = finance::swaption_black<option_kind::call>(4.35, 0.032, 0.03, 0.22, 2.0);
    //! [black76]
    std::printf("  call %.4f put %.4f: delta %.4f gamma %.5f vega %.3f vanna %.4f volga %.3f theta %.3f rho %.3f\n", call, put, risk.delta, risk.gamma,
                risk.vega, risk.vanna, risk.volga, risk.theta, risk.rho);
    std::printf("  shifted call %.6f, digital %.4f, caplet %.6f, payer swaption %.6f\n", shifted, digital, caplet, payer);
    ok &= risk.delta > 0.3 && risk.delta < 0.96 && risk.gamma > 0 && risk.vega > 0 && shifted > 0 && digital > 0 && digital < 0.96;
    ok &= caplet > 0 && payer > 4.35 * 0.002 * 0.99;

    //! [implied]
    // The volatility back from the price; with a dual price and forward, its sensitivities to both
    constexpr auto vol = finance::black76_implied_vol(option_kind::call, call, 100.0, 105.0, 1.0, 0.96);
    static_assert(vol.is_ok() && math::near(*vol, 0.2, 1e-13));
    const auto dvol = finance::black76_implied_vol(option_kind::call, math::variable<0, 2>(call), math::variable<1, 2>(100.0), 105.0, 1.0, 0.96);
    //! [implied]
    std::printf("  implied vol %.12f; d vol / d price %.6f (1 / vega %.6f), d vol / d forward %.6f\n", *vol, dvol->d[0], 1 / risk.vega, dvol->d[1]);
    ok &= math::near(dvol->d[0], 1 / risk.vega, 1e-12) && math::near(dvol->d[1], -risk.delta / risk.vega, 1e-12);
    ok &= finance::black76_implied_vol(option_kind::put, 0.0, 100.0, 105.0, 1.0, 0.96).unwrap_err_unchecked() == finance::implied_vol_errc::below_intrinsic;

    std::printf(ok ? "black76 demo: ok\n" : "black76 demo: FAILED\n");
    return ok ? 0 : 1;
}
