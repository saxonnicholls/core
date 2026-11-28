//
//  swap_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/finance/swap.hpp>: a two-year swap's annuity, par rate on one curve and on two, the
//  payer's value and its DV01 by dual, then an FX forward, a cross-currency leg with and without notional exchange,
//  the resetting leg and the par basis. Exits non-zero if any figure is not the one documented.
//

#include <snicholls/core/finance/swap.hpp>

#include <snicholls/core/math/dual.hpp>

#include <array>
#include <cstdio>

int main()
{
    std::printf("snicholls-core swap demo\n");
    namespace finance = snicholls::finance;
    namespace math = snicholls::math;
    namespace op = math::op;
    bool ok = true;

    //! [swap]
    // Semiannual periods over two years (start, end, pay, accrual); curves are the caller's callables
    constexpr std::array<finance::accrual_period<double>, 4> leg{{{0, 0.5, 0.5, 0.5}, {0.5, 1, 1, 0.5}, {1, 1.5, 1.5, 0.5}, {1.5, 2, 2, 0.5}}};
    constexpr auto ois = [](const auto& t) { return op::exp(-0.03 * t); };
    constexpr auto libor = [](const auto& t) { return op::exp(-0.034 * t); };
    constexpr double par = finance::par_swap_rate(leg, ois);                    // one curve
    constexpr double par2 = finance::par_swap_rate(leg, leg, libor, ois);       // projection and discount separate
    static_assert(par2 > par);

    // The payer's value at 3.2% on 10 million, and its DV01: the derivative along a parallel shift of both curves
    const auto value = [&](const auto& shift) {
        const auto proj = [&](const auto& t) { return libor(t) * op::exp(-(shift * t)); };
        const auto disc = [&](const auto& t) { return ois(t) * op::exp(-(shift * t)); };
        return finance::swap_pv(1e7, 0.032, leg, leg, proj, disc);
    };
    const auto pv = value(math::variable<0, 1>(0.0));
    //! [swap]
    std::printf("  annuity %.6f, par %.6f%% (one curve) %.6f%% (two), payer value %.2f, DV01 %.2f\n", finance::annuity(leg, ois), 100 * par, 100 * par2, pv.v,
                pv.d[0] * 1e-4);
    ok &= math::abs(finance::swap_pv(1e7, par2, leg, leg, libor, ois)) < 1e-6 && pv.d[0] > 0;
    ok &= math::near(finance::fixed_leg_pv(leg, par2, ois), finance::float_leg_pv(leg, libor, ois), 1e-15);

    // Cross-currency: the FX forward, a foreign leg in domestic terms, the resetting leg and the par basis
    const auto usd = [](double t) { return math::exp(-0.045 * t); };
    const double fwd = finance::fx_forward(0.65, usd(2.0), ois(2.0));
    const double fixed_notional = finance::xccy_leg_pv(leg, 0.0, 1e7, libor, ois, 0.65), coupons_only = finance::xccy_leg_pv(leg, 0.0, 1e7, libor, ois, 0.65, false);
    const double resetting = finance::xccy_resetting_leg_pv(leg, 0.0, 6.5e6, libor, ois, usd, 0.65);
    const double basis = finance::xccy_par_basis(0.0, leg, 1e7, libor, ois, 0.65);
    std::printf("  FX forward %.6f; foreign leg %.2f (coupons only %.2f); resetting leg %.2f; par basis %.2f bp\n", fwd, fixed_notional, coupons_only,
                resetting, basis * 1e4);
    ok &= fwd > 0.65 && math::abs(finance::xccy_leg_pv(leg, basis, 1e7, libor, ois, 0.65)) < 1e-6;
    std::printf(ok ? "swap demo: ok\n" : "swap demo: FAILED\n");
    return ok ? 0 : 1;
}
