//
//  black76_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/finance/black76.hpp>: QuantLib 1.44 as the oracle (tests/fixtures/finance/black76.txt,
//  scripts/generate_pricing_fixtures.py: blackFormula with and without displacement, BlackCalculator's forward delta,
//  gamma and vega, a cash-or-nothing digital, blackFormulaImpliedStdDev), every greek three ways (closed form, dual,
//  central differences), put-call parity, caplets and swaptions, the implied volatility's errors and its dual form,
//  and the formulae on the symbolic stand-in.
//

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

// ---- At compile time: parity, the digital pair, an implied volatility round trip ----------------------------------
constexpr double f0 = 100, k0 = 95, v0 = 0.25, t0 = 0.75, df0 = 0.97;
constexpr double call0 = finance::black76<option_kind::call>(f0, k0, v0, t0, df0);
constexpr double put0 = finance::black76<option_kind::put>(f0, k0, v0, t0, df0);
static_assert(m::abs(call0 - put0 - df0 * (f0 - k0)) < 1e-12);
static_assert(m::near(finance::black76_digital<option_kind::call>(f0, k0, v0, t0, df0) + finance::black76_digital<option_kind::put>(f0, k0, v0, t0, df0), df0, 1e-15));
static_assert(m::near(*finance::black76_implied_vol(option_kind::call, call0, f0, k0, t0, df0), v0, 1e-13));
static_assert(finance::displaced_black76<option_kind::call>(f0, k0, 0.0, v0, t0, df0) == call0);
static_assert(finance::caplet<option_kind::call>(0.03, 0.025, 0.2, 1.0, 0.5, 0.96) == 0.5 * finance::black76<option_kind::call>(0.03, 0.025, 0.2, 1.0, 0.96));
static_assert(finance::swaption_black<option_kind::put>(4.2, 0.031, 0.03, 0.2, 2.0) == 4.2 * finance::black76<option_kind::put>(0.031, 0.03, 0.2, 2.0, 1.0));
static_assert(noexcept(finance::black76<option_kind::call>(f0, k0, v0, t0, df0)));

// The digital is minus the strike-derivative of the call: d/dK of black76 = -df N(d2)
static_assert(m::near(-m::derivative([](const auto& k) { return finance::black76<option_kind::call>(f0, k, v0, t0, df0); }, k0),
                      finance::black76_digital<option_kind::call>(f0, k0, v0, t0, df0), 1e-15));

TEST(FinanceBlack76QuantLib, PricesGreeksDigitalsAndImpliedVolatilitiesAgree)
{
    int rows = 0;
    for (const auto& row : snicholls::test::read_fixture("finance/black76.txt")) {
        const auto& f = row.fields;
        const auto d = [&](std::size_t i) { return std::stod(f.at(i)); };
        const bool call = f.at(1) == "call";
        const double fw = d(2), k = d(3), vol = d(4), t = d(5), df = d(6), shift = d(7);
        const std::string where = "line " + std::to_string(row.line);
        const auto rel = [&](double a, double b, double tol, const char* what) { EXPECT_NEAR(a, b, tol * std::max(1.0, std::fabs(b))) << where << " " << what; };
        const double price = call ? finance::displaced_black76<option_kind::call>(fw, k, shift, vol, t, df)
                                  : finance::displaced_black76<option_kind::put>(fw, k, shift, vol, t, df);
        rel(price, d(8), 1e-13, "price");
        const auto g = call ? finance::black76_greeks<option_kind::call>(fw + shift, k + shift, vol, t, df)
                            : finance::black76_greeks<option_kind::put>(fw + shift, k + shift, vol, t, df);
        rel(g.delta, d(9), 1e-13, "delta");
        rel(g.gamma, d(10), 1e-12, "gamma");
        rel(g.vega, d(11), 1e-12, "vega");
        const double digital = call ? finance::black76_digital<option_kind::call>(fw + shift, k + shift, vol, t, df)
                                    : finance::black76_digital<option_kind::put>(fw + shift, k + shift, vol, t, df);
        rel(digital, d(12), 1e-13, "digital");
        // The implied volatility, where the price carries enough of it to recover (QuantLib's own search agrees)
        if (g.vega * vol > 1e-9 * std::max(1.0, fw)) {
            const auto iv = finance::black76_implied_vol(call ? option_kind::call : option_kind::put, price, fw + shift, k + shift, t, df);
            ASSERT_TRUE(iv.is_ok()) << where;
            rel(*iv, vol, 1e-8, "implied vol");
            rel(*iv, d(13), 1e-8, "QuantLib's implied vol");
        }
        ++rows;
    }
    EXPECT_EQ(rows, 360);
}

TEST(FinanceBlack76Greeks, EveryGreekIsTheDerivativeThreeWays)
{
    struct point { double f, k, vol, t, r; };
    for (const point p : {point{100, 95, 0.25, 0.75, 0.03}, point{0.035, 0.03, 0.4, 2.0, 0.02}, point{50, 80, 0.6, 5.0, 0.05}, point{1.3, 1.25, 0.1, 0.1, -0.01}}) {
        const auto check = [&]<option_kind Kind>() {
            const auto price = [&](const auto& f, const auto& vol, const auto& t, const auto& r) {
                return finance::black76<Kind>(f, p.k, vol, t, op::exp(-(r * t)));
            };
            snicholls::test::expect_greeks_three_ways(price, p.f, p.vol, p.t, p.r, finance::black76_greeks<Kind>(p.f, p.k, p.vol, p.t, m::exp(-p.r * p.t)),
                                                      "black76 at f " + std::to_string(p.f), 1e-11);
        };
        check.template operator()<option_kind::call>();
        check.template operator()<option_kind::put>();
    }
}

TEST(FinanceBlack76ImpliedVol, ErrorsAreValuesAndTheDualFormCarriesTheSensitivities)
{
    using finance::implied_vol_errc;
    EXPECT_EQ(finance::black76_implied_vol(option_kind::call, 1.0, -1.0, 1.0, 1.0, 1.0).unwrap_err_unchecked(), implied_vol_errc::bad_input);
    EXPECT_EQ(finance::black76_implied_vol(option_kind::call, 1.0, 100.0, 90.0, 0.0, 1.0).unwrap_err_unchecked(), implied_vol_errc::bad_input);
    EXPECT_EQ(finance::black76_implied_vol(option_kind::call, 5.0, 100.0, 90.0, 1.0, 1.0).unwrap_err_unchecked(), implied_vol_errc::below_intrinsic);
    EXPECT_EQ(finance::black76_implied_vol(option_kind::put, 95.0, 100.0, 90.0, 1.0, 1.0).unwrap_err_unchecked(), implied_vol_errc::above_maximum);
    EXPECT_EQ(*finance::black76_implied_vol(option_kind::call, 10.0, 100.0, 90.0, 1.0, 1.0), 0.0);   // at the intrinsic value
    // d vol / d price = 1 / vega, d vol / d f = -delta / vega, d vol / d df = -(V / df) / vega
    const auto g = finance::black76_greeks<option_kind::call>(f0, k0, v0, t0, df0);
    const auto iv = finance::black76_implied_vol(option_kind::call, m::variable<0, 3>(call0), m::variable<1, 3>(f0), k0, t0, m::variable<2, 3>(df0));
    ASSERT_TRUE(iv.is_ok());
    EXPECT_NEAR(iv->v, v0, 1e-13);
    EXPECT_NEAR(iv->d[0], 1 / g.vega, 1e-12);
    EXPECT_NEAR(iv->d[1], -g.delta / g.vega, 1e-12);
    EXPECT_NEAR(iv->d[2], -(call0 / df0) / g.vega, 1e-12);
}

TEST(FinanceBlack76Symbolic, EveryClosedFormEvaluatesAsDoubleDoes)
{
    using standin::sym;
    standin::env e;
    e['f'] = 102;
    e['k'] = 97;
    e['v'] = 0.3;
    e['t'] = 1.5;
    e['d'] = 0.95;
    e['s'] = 0.02;
    e['a'] = 4.1;
    constexpr sym<'f'> f{};
    constexpr sym<'k'> k{};
    constexpr sym<'v'> v{};
    constexpr sym<'t'> t{};
    constexpr sym<'d'> d{};
    constexpr sym<'s'> s{};
    constexpr sym<'a'> a{};
    const auto near = [](double x, double y) { EXPECT_NEAR(x, y, 1e-13 * std::max(1.0, std::fabs(y))); };
    near(standin::eval(finance::black76<option_kind::call>(f, k, v, t, d), e), finance::black76<option_kind::call>(102.0, 97.0, 0.3, 1.5, 0.95));
    near(standin::eval(finance::black76<option_kind::put>(f, k, v, t, d), e), finance::black76<option_kind::put>(102.0, 97.0, 0.3, 1.5, 0.95));
    near(standin::eval(finance::displaced_black76<option_kind::call>(f, k, s, v, t, d), e),
         finance::displaced_black76<option_kind::call>(102.0, 97.0, 0.02, 0.3, 1.5, 0.95));
    near(standin::eval(finance::black76_digital<option_kind::put>(f, k, v, t, d), e), finance::black76_digital<option_kind::put>(102.0, 97.0, 0.3, 1.5, 0.95));
    near(standin::eval(finance::caplet<option_kind::call>(f, k, v, t, s, d), e), finance::caplet<option_kind::call>(102.0, 97.0, 0.3, 1.5, 0.02, 0.95));
    near(standin::eval(finance::swaption_black<option_kind::call>(a, f, k, v, t), e), finance::swaption_black<option_kind::call>(4.1, 102.0, 97.0, 0.3, 1.5));
}

TEST(Black76Lazy, ALazyDualPriceIsADual)
{
    // An autodiff-shaped lazy dual: the price, the digital, a caplet and a swaption are evaluated duals, and the
    // derivative in the forward is the delta, df N(d1).
    const double f = 0.03, k = 0.025, vol = 0.2, t = 1.5, df = 0.96;
    const lazy::dual F{f, 1}, K{k, 0}, V{vol, 0}, T{t, 0}, D{df, 0};
    const auto price = finance::black76<finance::option_kind::call>(F, K, V, T, D);
    static_assert(std::is_same_v<decltype(price), const lazy::dual>);
    static_assert(std::is_same_v<decltype(finance::black76_digital<finance::option_kind::put>(F, K, V, T, D)), lazy::dual>);
    static_assert(std::is_same_v<decltype(finance::caplet<finance::option_kind::call>(F, K, V, T, D, D)), lazy::dual>);
    static_assert(std::is_same_v<decltype(finance::swaption_black<finance::option_kind::put>(D, F, K, V, T)), lazy::dual>);
    EXPECT_NEAR(price.val, (finance::black76<finance::option_kind::call>(f, k, vol, t, df)), 1e-15);
    const double d1 = (std::log(f / k) + 0.5 * vol * vol * t) / (vol * std::sqrt(t));
    EXPECT_NEAR(price.d, df * m::normal_cdf(d1), 1e-13);
    EXPECT_NEAR((finance::black76_digital<finance::option_kind::put>(F, K, V, T, D).val),
                (finance::black76_digital<finance::option_kind::put>(f, k, vol, t, df)), 1e-15);
}

} // namespace
