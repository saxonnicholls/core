//
//  bachelier_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/finance/bachelier.hpp>: QuantLib 1.44 as the oracle (tests/fixtures/finance/bachelier.txt,
//  scripts/generate_pricing_fixtures.py: bachelierBlackFormula and bachelierBlackFormulaImpliedVol, negative forwards
//  included), every greek three ways, put-call parity, the small-volatility limit of Black-76 at the money, the
//  implied volatility's errors and its dual form, and the formula on the symbolic stand-in.
//

#include <snicholls/core/finance/bachelier.hpp>

#include <snicholls/core/finance/black76.hpp>

#include "../math/support/expr_standin.hpp"
#include "../math/support/lazy_dual.hpp"
#include "../support/fixture_file.hpp"
#include "../support/greeks_three_ways.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <type_traits>

namespace {

namespace finance = snicholls::finance;
namespace m = snicholls::math;
namespace op = m::op;
using finance::option_kind;

// ---- At compile time ---------------------------------------------------------------------------------------------------
constexpr double call0 = finance::bachelier<option_kind::call>(0.01, 0.015, 0.008, 2.0, 0.95);
constexpr double put0 = finance::bachelier<option_kind::put>(0.01, 0.015, 0.008, 2.0, 0.95);
static_assert(m::abs(call0 - put0 - 0.95 * (0.01 - 0.015)) < 1e-17);
static_assert(m::near(*finance::bachelier_implied_vol(option_kind::put, put0, 0.01, 0.015, 2.0, 0.95), 0.008, 1e-12));
// At the money the price is df vol sqrt(t / 2 pi)
static_assert(m::near(finance::bachelier<option_kind::call>(0.02, 0.02, 0.01, 4.0, 1.0), 0.01 * 2.0 / m::sqrt(2 * m::pi), 1e-15));
static_assert(noexcept(finance::bachelier<option_kind::call>(0.0, 0.0, 0.01, 1.0, 1.0)));

TEST(FinanceBachelierQuantLib, PricesAndImpliedVolatilitiesAgree)
{
    int rows = 0;
    for (const auto& row : snicholls::test::read_fixture("finance/bachelier.txt")) {
        const auto& f = row.fields;
        const auto d = [&](std::size_t i) { return std::stod(f.at(i)); };
        const bool call = f.at(1) == "call";
        const double fw = d(2), k = d(3), vol = d(4), t = d(5), df = d(6);
        const std::string where = "line " + std::to_string(row.line);
        const double price = call ? finance::bachelier<option_kind::call>(fw, k, vol, t, df) : finance::bachelier<option_kind::put>(fw, k, vol, t, df);
        EXPECT_NEAR(price, d(7), 1e-13 * std::max(1e-3, std::fabs(d(7)))) << where;
        const auto g = call ? finance::bachelier_greeks<option_kind::call>(fw, k, vol, t, df) : finance::bachelier_greeks<option_kind::put>(fw, k, vol, t, df);
        if (g.vega * vol > 1e-10 * std::max(1e-3, price)) {
            const auto iv = finance::bachelier_implied_vol(call ? option_kind::call : option_kind::put, price, fw, k, t, df);
            ASSERT_TRUE(iv.is_ok()) << where;
            EXPECT_NEAR(*iv, vol, 1e-8 * vol) << where;
            EXPECT_NEAR(*iv, d(8), 1e-8 * vol) << where << " QuantLib's";
        }
        ++rows;
    }
    EXPECT_EQ(rows, 240);
}

TEST(FinanceBachelierGreeks, EveryGreekIsTheDerivativeThreeWays)
{
    struct point { double f, k, vol, t, r; };
    for (const point p : {point{0.03, 0.025, 0.009, 2.0, 0.03}, point{-0.004, 0.001, 0.006, 0.5, -0.005}, point{100, 104, 15, 1.0, 0.04}}) {
        const auto check = [&]<option_kind Kind>() {
            const auto price = [&](const auto& f, const auto& vol, const auto& t, const auto& r) {
                return finance::bachelier<Kind>(f, p.k, vol, t, op::exp(-(r * t)));
            };
            snicholls::test::expect_greeks_three_ways(price, p.f, p.vol, p.t, p.r, finance::bachelier_greeks<Kind>(p.f, p.k, p.vol, p.t, m::exp(-p.r * p.t)),
                                                      "bachelier at f " + std::to_string(p.f), 1e-11);
        };
        check.template operator()<option_kind::call>();
        check.template operator()<option_kind::put>();
    }
}

TEST(FinanceBachelierLimits, AtTheMoneyItIsBlack76ForASmallVolatility)
{
    // Black-76 at the money with vol s equals Bachelier with normal vol s F, to O(s^3)
    for (const double s : {0.01, 0.001}) {
        const double black = finance::black76<option_kind::call>(100.0, 100.0, s, 1.0, 0.98);
        const double normal = finance::bachelier<option_kind::call>(100.0, 100.0, s * 100.0, 1.0, 0.98);
        EXPECT_NEAR(black / normal, 1.0, 2 * s * s);
    }
}

TEST(FinanceBachelierImpliedVol, ErrorsAreValuesAndTheDualFormCarriesTheSensitivities)
{
    using finance::implied_vol_errc;
    EXPECT_EQ(finance::bachelier_implied_vol(option_kind::call, 0.01, 0.0, 0.0, -1.0, 1.0).unwrap_err_unchecked(), implied_vol_errc::bad_input);
    EXPECT_EQ(finance::bachelier_implied_vol(option_kind::call, 0.001, 0.03, 0.02, 1.0, 1.0).unwrap_err_unchecked(), implied_vol_errc::below_intrinsic);
    EXPECT_EQ(*finance::bachelier_implied_vol(option_kind::put, 0.25, 0.25, 0.5, 1.0, 1.0), 0.0);   // at the intrinsic value
    EXPECT_TRUE(finance::bachelier_implied_vol(option_kind::call, 1e6, 0.0, 0.0, 1.0, 1.0).is_ok());   // no price is too high
    const auto g = finance::bachelier_greeks<option_kind::put>(0.01, 0.015, 0.008, 2.0, 0.95);
    const auto iv = finance::bachelier_implied_vol(option_kind::put, m::variable<0, 2>(put0), m::variable<1, 2>(0.01), 0.015, 2.0, 0.95);
    ASSERT_TRUE(iv.is_ok());
    EXPECT_NEAR(iv->d[0], 1 / g.vega, 1e-9 / g.vega);
    EXPECT_NEAR(iv->d[1], -g.delta / g.vega, 1e-9 * std::fabs(g.delta / g.vega));
}

TEST(FinanceBachelierSymbolic, TheClosedFormEvaluatesAsDoubleDoes)
{
    standin::env e;
    e['f'] = 0.021;
    e['k'] = 0.018;
    e['v'] = 0.007;
    e['t'] = 3.0;
    e['d'] = 0.91;
    const standin::sym<'f'> f;
    const standin::sym<'k'> k;
    const standin::sym<'v'> v;
    const standin::sym<'t'> t;
    const standin::sym<'d'> d;
    for (const double fw : {0.021, 0.012}) {
        e['f'] = fw;
        EXPECT_NEAR(standin::eval(finance::bachelier<option_kind::call>(f, k, v, t, d), e), finance::bachelier<option_kind::call>(fw, 0.018, 0.007, 3.0, 0.91), 1e-16);
        EXPECT_NEAR(standin::eval(finance::bachelier<option_kind::put>(f, k, v, t, d), e), finance::bachelier<option_kind::put>(fw, 0.018, 0.007, 3.0, 0.91), 1e-16);
    }
}

TEST(BachelierLazy, ALazyDualPriceIsADual)
{
    // An autodiff-shaped lazy dual: the price is an evaluated dual whose derivative in the forward is w df N(w d).
    const double f = 0.01, k = 0.012, vol = 0.008, t = 2.0, df = 0.97;
    const lazy::dual F{f, 1}, K{k, 0}, V{vol, 0}, T{t, 0}, D{df, 0};
    const auto price = finance::bachelier<finance::option_kind::put>(F, K, V, T, D);
    static_assert(std::is_same_v<decltype(price), const lazy::dual>);
    EXPECT_NEAR(price.val, (finance::bachelier<finance::option_kind::put>(f, k, vol, t, df)), 1e-15);
    EXPECT_NEAR(price.d, -df * m::normal_cdf(-(f - k) / (vol * std::sqrt(t))), 1e-13);
}

} // namespace
