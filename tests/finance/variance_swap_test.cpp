//
//  variance_swap_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/finance/variance_swap.hpp>: QuantLib 1.44's ReplicatingVarianceSwapEngine on a smile as
//  the oracle (tests/fixtures/finance/variance_swap.txt, scripts/generate_pricing_fixtures.py), the strip converging to
//  a flat volatility's square, realised variance by hand, the seasoned value, the vega notional and the convexity
//  correction.
//

#include <snicholls/core/finance/variance_swap.hpp>

#include <snicholls/core/finance/black76.hpp>

#include "../support/fixture_file.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace {

namespace finance = snicholls::finance;
namespace m = snicholls::math;
using finance::option_kind;

static_assert(finance::variance_swap_value(100.0, 0.04, 0.05, 0.5, 0.03, 0.9) == 100.0 * 0.9 * (0.5 * 0.05 + 0.5 * 0.03 - 0.04));
static_assert(finance::vega_to_variance_notional(50000.0, 0.2) == 50000.0 / 0.4);
static_assert(finance::volatility_swap_strike(0.04, 0.0) == 0.2 && finance::volatility_swap_strike(0.04, 1e-4) < 0.2);
static_assert(m::near(finance::volatility_swap_strike(0.04, 1e-4), 0.2 - 1e-4 / (8 * 0.008), 1e-15));

TEST(FinanceVarianceSwapQuantLib, TheReplicatedStrikeAgreesOnASmile)
{
    std::vector<double> cs, cp, ps, pp;
    double forward = 0, df = 0, t = 0, expected = 0;
    for (const auto& row : snicholls::test::read_fixture("finance/variance_swap.txt")) {
        const auto& f = row.fields;
        if (f[0] == "call") { cs.push_back(std::stod(f.at(1))); cp.push_back(std::stod(f.at(2))); }
        else if (f[0] == "put") { ps.push_back(std::stod(f.at(1))); pp.push_back(std::stod(f.at(2))); }
        else { forward = std::stod(f.at(1)); df = std::stod(f.at(2)); t = std::stod(f.at(3)); expected = std::stod(f.at(4)); }
    }
    ASSERT_EQ(cs.size(), 22u);
    ASSERT_EQ(ps.size(), 12u);
    EXPECT_NEAR(finance::fair_variance_strike(cs, cp, ps, pp, forward, df, t), expected, 1e-12);
}

TEST(FinanceVarianceSwapStrip, ADenseStripOfAFlatVolatilityGivesItsSquare)
{
    const double f = 100, t = 0.5, df = 0.99, vol = 0.2;
    for (const double step : {2.0, 0.5}) {
        std::vector<double> cs, cp, ps, pp;
        for (double k = 100; k <= 400; k += step) { cs.push_back(k); cp.push_back(finance::black76<option_kind::call>(f, k, vol, t, df)); }
        for (double k = 100; k >= 10; k -= step) { ps.push_back(k); pp.push_back(finance::black76<option_kind::put>(f, k, vol, t, df)); }
        EXPECT_NEAR(finance::fair_variance_strike(cs, cp, ps, pp, f, df, t), vol * vol, 4e-5 * step * step) << step;   // second order in the spacing
    }
}

TEST(FinanceVarianceSwapRealised, RealisedVarianceIsTheAnnualisedMeanSquare)
{
    const std::array<double, 5> prices{100, 101, 99.5, 100.2, 102};
    double sum = 0, squares = 0;
    for (std::size_t i = 1; i < prices.size(); ++i) {
        const double r = std::log(prices[i] / prices[i - 1]);
        sum += r;
        squares += r * r;
    }
    EXPECT_NEAR(finance::realized_variance(prices, 252.0), 252 * squares / 4, 1e-15);
    EXPECT_NEAR(finance::realized_variance(prices, 252.0, true), 252 * (squares - sum * sum / 4) / 3, 1e-14);
}

} // namespace
