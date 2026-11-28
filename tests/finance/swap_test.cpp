//
//  swap_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/finance/swap.hpp>: QuantLib 1.44's VanillaSwap as the oracle (tests/fixtures/finance/swap.txt,
//  scripts/generate_pricing_fixtures.py: fair rate and NPV on one flat curve and on separate projection and discount
//  curves), the single-curve identity, a swap at its par rate worth nothing, DV01 by dual against central differences,
//  the FX forward, the cross-currency legs and the par basis.
//

#include <snicholls/core/finance/swap.hpp>

#include <snicholls/core/math/dual.hpp>

#include "../support/fixture_file.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace {

namespace finance = snicholls::finance;
namespace m = snicholls::math;
namespace op = m::op;
using period = finance::accrual_period<double>;

constexpr std::array<period, 4> semi{{{0, 0.5, 0.5, 0.5}, {0.5, 1, 1, 0.5}, {1, 1.5, 1.5, 0.5}, {1.5, 2, 2, 0.5}}};
constexpr auto flat = [](const auto& t) { return op::exp(-0.03 * t); };
constexpr double par = finance::par_swap_rate(semi, flat);
static_assert(m::near(par, finance::par_swap_rate(semi, semi, flat, flat), 1e-14));   // one curve: the two forms agree
static_assert(m::abs(finance::swap_pv(1e6, par, semi, semi, flat, flat)) < 1e-8);
static_assert(finance::fixed_leg_pv(semi, 0.02, flat) == 0.02 * finance::annuity(semi, flat));
static_assert(m::near(finance::fx_forward(1.3, 0.97, 0.99), 1.3 * 0.99 / 0.97, 1e-15));

struct swap_case {
    double r_proj = 0, r_disc = 0, notional = 0, rate = 0, fair = 0, npv = 0;
    std::vector<period> fixed, floating;
};

TEST(FinanceSwapQuantLib, FairRatesAndValuesAgree)
{
    std::map<std::string, swap_case> swaps;
    for (const auto& row : snicholls::test::read_fixture("finance/swap.txt")) {
        const auto& f = row.fields;
        const auto d = [&](std::size_t i) { return std::stod(f.at(i)); };
        swap_case& s = swaps[f.at(1)];
        if (f[0] == "swap")
            s = {d(2), d(3), d(4), d(5), d(6), d(7), {}, {}};
        else
            (f[0] == "fixed" ? s.fixed : s.floating).push_back({d(2), d(3), d(4), d(5)});
    }
    ASSERT_EQ(swaps.size(), 3u);
    for (const auto& [id, s] : swaps) {
        const auto proj = [r = s.r_proj](double t) { return m::exp(-r * t); };
        const auto disc = [r = s.r_disc](double t) { return m::exp(-r * t); };
        EXPECT_NEAR(finance::par_swap_rate(s.fixed, s.floating, proj, disc), s.fair, 1e-14) << id;
        EXPECT_NEAR(finance::swap_pv(s.notional, s.rate, s.fixed, s.floating, proj, disc), s.npv, 1e-8 * s.notional) << id;
        if (s.r_proj == s.r_disc) {
            EXPECT_NEAR(finance::par_swap_rate(s.fixed, disc), s.fair, 1e-14) << id;
        }
    }
}

TEST(FinanceSwapRisk, DV01ByDualIsTheCentralDifference)
{
    const auto pv = [](const auto& r) {
        const auto curve = [&](const auto& t) { return op::exp(-(r * t)); };
        return finance::swap_pv(1e6, 0.025, semi, semi, curve, curve);
    };
    const double h = 1e-6, dual = m::derivative(pv, 0.03), fd = (pv(0.03 + h) - pv(0.03 - h)) / (2 * h);
    EXPECT_NEAR(dual, fd, 1e-5 * std::fabs(fd));
    EXPECT_GT(dual, 0.0);   // the payer gains when rates rise
}

TEST(FinanceSwapCrossCurrency, LegsAndTheBasisAreConsistent)
{
    const auto foreign = [](double t) { return m::exp(-0.02 * t); };
    const auto domestic = [](double t) { return m::exp(-0.04 * t); };
    // A floating leg with notional exchange, projected and discounted on one curve, is worth nothing at zero spread
    EXPECT_NEAR(finance::xccy_leg_pv(semi, 0.0, 1e6, foreign, foreign, 1.3), 0.0, 1e-6);
    EXPECT_NEAR(finance::xccy_leg_pv(semi, 0.0, 1e6, foreign, foreign, 1.3, false), 1.3e6 * (foreign(0.0) - foreign(2.0)), 1e-6);
    // So is the resetting leg, period by period
    EXPECT_NEAR(finance::xccy_resetting_leg_pv(semi, 0.0, 1e6, foreign, foreign, domestic, 1.3), 0.0, 1e-6);
    // With a spread, the resetting leg's coupon is the spread on each period's reset notional
    const double reset = finance::xccy_resetting_leg_pv(semi, 0.001, 1e6, foreign, foreign, domestic, 1.3);
    double expected = 0;
    for (const period& p : semi) expected += 1e6 * domestic(p.start) / foreign(p.start) * p.accrual * 0.001 * foreign(p.pay);
    EXPECT_NEAR(reset, expected, 1e-8);
    // The par basis reprices to its target
    const double target = 2500.0, s = finance::xccy_par_basis(target, semi, 1e6, foreign, foreign, 1.3);
    EXPECT_NEAR(finance::xccy_leg_pv(semi, s, 1e6, foreign, foreign, 1.3), target, 1e-8);
}

} // namespace
