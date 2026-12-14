//
//  bond_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/finance/bond.hpp>: a 4% semiannual bond's remaining flows timed from dated money flows,
//  its dirty and clean price at a yield, the yield back, durations, convexity, DV01, the yield's sensitivity to the
//  price as a dual, and the z-spread over a curve. Exits non-zero if any figure is not the one documented.
//

#include <snicholls/core/finance/bond.hpp>

#include <snicholls/core/finance/cash_flow.hpp>

#include <snicholls/core/math/dual.hpp>

#include <array>
#include <chrono>
#include <cstdio>
#include <span>

int main()
{
    std::printf("snicholls-core bond demo\n");
    namespace finance = snicholls::finance;
    namespace math = snicholls::math;
    using namespace std::chrono;
    bool ok = true;
    constexpr auto usd = snicholls::checked_asset("USD", 2);
    const auto cents = [&](std::uint64_t c) { return snicholls::money::from_units(usd, c); };

    //! [bond]
    // A 4% semiannual bond (30/360) maturing 2028-03-15, settled 2026-11-28: its remaining flows, timed from settlement
    const std::array<finance::cash_flow, 4> dated{{{year{2027} / 3 / 15, cents(200)}, {year{2027} / 9 / 15, cents(200)},
                                                   {year{2028} / 3 / 15, cents(10200)}, {year{2026} / 9 / 15, cents(200)}}};
    const sys_days settle = year{2026} / 11 / 28;
    std::array<finance::timed_flow<double>, 4> flows{};
    const auto n = *finance::flow_times(dated, settle, finance::day_count_basis::thirty_360, std::span(flows));   // 3: one is paid
    const std::span remaining(flows.data(), n);

    const double y = 0.045, dirty = finance::price(remaining, y);   // semiannual compounding by default
    const double accrued = *finance::accrued_interest(2.0, year{2026} / 9 / 15, year{2027} / 3 / 15, settle, finance::day_count_basis::thirty_360);
    const auto back = finance::yield(remaining, dirty);
    const double duration = finance::modified_duration(remaining, y), convexity = finance::convexity(remaining, y), dv01 = finance::dv01(remaining, y);
    //! [bond]
    std::printf("  %zu flows; dirty %.6f clean %.6f accrued %.6f; yield back %.10f\n", n, dirty, finance::clean_price(dirty, accrued), accrued, *back);
    std::printf("  Macaulay %.6f modified %.6f convexity %.6f DV01 %.6f\n", finance::macaulay_duration(remaining, y), duration, convexity, dv01);
    ok &= n == 3 && math::near(*back, y, 1e-12) && math::near(accrued, 2.0 * 73 / 180, 1e-15) && dirty > 99 && dirty < 101;
    ok &= math::near(finance::dirty_price(finance::clean_price(dirty, accrued), accrued), dirty, 1e-15);

    // The yield's sensitivity to the price by the implicit-function theorem, and the z-spread over a 3% curve
    const auto dy = finance::yield(remaining, math::variable<0, 1>(dirty));
    const auto curve = [](double t) { return math::exp(-0.03 * t); };
    const auto z = finance::z_spread(remaining, dirty, curve);
    std::printf("  d yield / d price %.8f (-1 / (D P) %.8f); z-spread %.6f%%\n", dy->d[0], -1 / (duration * dirty), 100 * *z);
    ok &= math::near(dy->d[0], -1 / (duration * dirty), 1e-12) && math::near(finance::price_on_curve(remaining, curve, *z), dirty, 1e-12);

    // ACT/ACT ICMA accrues against the coupon period (last, next): 74 of the period's 181 days. Timing flows from
    // settlement under it needs the schedule, so flow_times refuses it rather than give zero times.
    const auto icma = finance::accrued_interest(2.0, year{2026} / 9 / 15, year{2027} / 3 / 15, settle, finance::day_count_basis::act_act_icma);
    const auto untimed = finance::flow_times(dated, settle, finance::day_count_basis::act_act_icma, std::span(flows));
    std::printf("  ACT/ACT ICMA accrued %.6f; flow_times under ICMA: error %d\n", *icma, static_cast<int>(untimed.unwrap_err_unchecked()));
    ok &= icma.is_ok() && math::near(*icma, 2.0 * 74 / 181, 1e-15) && !untimed.is_ok() &&
          untimed.unwrap_err_unchecked() == finance::day_count_errc::needs_reference_period;

    std::printf(ok ? "bond demo: ok\n" : "bond demo: FAILED\n");
    return ok ? 0 : 1;
}
