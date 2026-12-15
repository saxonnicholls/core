//
//  option_pricing_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/finance/option_pricing.hpp>: Hull's worked examples (Black-Scholes, an index option
//  with a dividend yield, the greeks of a 20-week call, the five-step American put tree), put-call parity, the greeks
//  against central differences of the price, the tree's convergence to the closed form, American against European,
//  and float. Most of it is proved by the compiler.
//

#include <snicholls/core/finance/option_pricing.hpp>

#include <snicholls/core/math/dual.hpp>
#include <snicholls/core/math/constexpr_math.hpp>

#include "../math/support/erf_only_dual.hpp"
#include "../math/support/lazy_dual.hpp"
#include "../math/support/expr_standin.hpp"
#include "../support/greeks_three_ways.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

namespace {

namespace finance = snicholls::finance;
namespace m = snicholls::math;
using finance::exercise_style;
using finance::option_kind;
using option = finance::vanilla_option<>;

// ---- Hull, Options, Futures and Other Derivatives ------------------------------------------------------------------
// Black-Scholes: S 42, K 40, r 10%, sigma 20%, six months: call 4.76, put 0.81
constexpr option hull_call{.kind = option_kind::call, .spot = 42, .strike = 40, .expiry = 0.5, .rate = 0.10, .vol = 0.20};
constexpr option hull_put{.kind = option_kind::put, .spot = 42, .strike = 40, .expiry = 0.5, .rate = 0.10, .vol = 0.20};
static_assert(m::near(finance::black_scholes(hull_call), 4.759422392871535, 1e-12));
static_assert(m::near(finance::black_scholes(hull_put), 0.8085993729000958, 1e-12));

// An index option with a dividend yield: S 930, K 900, r 8%, q 3%, sigma 20%, two months: 51.83
constexpr option index_call{.spot = 930, .strike = 900, .expiry = 2.0 / 12, .rate = 0.08, .yield = 0.03, .vol = 0.20};
static_assert(m::near(finance::black_scholes(index_call), 51.83295679649086, 1e-11));

// The greeks of a 20-week call: S 49, K 50, r 5%, sigma 20%: delta 0.522, gamma 0.066, vega 12.1, theta -4.31, rho 8.91
constexpr option twenty_weeks{.spot = 49, .strike = 50, .expiry = 0.3846, .rate = 0.05, .vol = 0.20};
constexpr auto hull_greeks = finance::black_scholes_greeks(twenty_weeks);
static_assert(m::near(finance::black_scholes(twenty_weeks), 2.4004610869656666, 1e-12));
static_assert(m::near(hull_greeks.delta, 0.5216016339715761, 1e-12) && m::near(hull_greeks.gamma, 0.06554537725247868, 1e-12));
static_assert(m::near(hull_greeks.vega, 12.105242754243845, 1e-11) && m::near(hull_greeks.theta, -4.305389964546105, 1e-11));
static_assert(m::near(hull_greeks.rho, 8.906574098800945, 1e-11));

// The five-step CRR tree for an American put: S 50, K 50, r 10%, sigma 40%, five months: 4.49
constexpr option five_months{.kind = option_kind::put, .spot = 50, .strike = 50, .expiry = 5.0 / 12, .rate = 0.10, .vol = 0.40};
constexpr auto hull_tree = finance::binomial<5>(five_months);
static_assert(m::near(hull_tree.value, 4.488458534725914, 1e-12));

// ---- Put-call parity: c - p = S e^{-qT} - K e^{-rT} ----------------------------------------------------------------
template <typename T>
constexpr T parity_gap(finance::vanilla_option<T> o)
{
    o.kind = option_kind::call;
    const T call = finance::black_scholes(o);
    o.kind = option_kind::put;
    return call - finance::black_scholes(o) - (o.spot * m::exp(-o.yield * o.expiry) - o.strike * m::exp(-o.rate * o.expiry));
}
static_assert(m::abs(parity_gap(hull_call)) < 1e-13 && m::abs(parity_gap(index_call)) < 1e-12);
static_assert(m::abs(parity_gap(option{.spot = 80, .strike = 120, .expiry = 3, .rate = 0.02, .yield = 0.05, .vol = 0.6})) < 1e-12);

// The greeks of a call and a put with the same inputs differ only by the forward's: gamma and vega equal
constexpr auto index_put_greeks = finance::black_scholes_greeks(option{.kind = option_kind::put, .spot = 930, .strike = 900, .expiry = 2.0 / 12,
                                                                       .rate = 0.08, .yield = 0.03, .vol = 0.20});
constexpr auto index_call_greeks = finance::black_scholes_greeks(index_call);
static_assert(m::near(index_call_greeks.delta - index_put_greeks.delta, m::exp(-0.03 * 2.0 / 12), 1e-14));
static_assert(index_call_greeks.gamma == index_put_greeks.gamma && index_call_greeks.vega == index_put_greeks.vega);

// ---- The tree: convergence to the closed form, and early exercise ----------------------------------------------------
constexpr option atm_put{.kind = option_kind::put, .spot = 100, .strike = 100, .expiry = 1, .rate = 0.05, .vol = 0.20};
constexpr double atm_put_bs = 5.573526022256971;
static_assert(m::near(finance::black_scholes(atm_put), atm_put_bs, 1e-12));
static_assert(m::abs(finance::binomial<50>(atm_put, exercise_style::european).value - atm_put_bs) < 0.05);
static_assert(m::abs(finance::binomial<200>(atm_put).value - 6.086382749916101) < 1e-10);   // the American premium, about 6.09

// The layout: a value, delta, gamma and one boundary per step; trivially copyable, nothing else
static_assert(std::is_trivially_copyable_v<finance::binomial_price<64>> && sizeof(finance::binomial_price<64>) == (3 + 64) * sizeof(double));
static_assert(std::is_trivially_copyable_v<option> && sizeof(finance::vanilla_option<float>) == 7 * sizeof(float));

// ---- The tree with run-time steps: the same tree as binomial<Steps>, rolled back in the caller's workspace ---------
template <std::size_t Steps>
constexpr finance::binomial_run<double> runtime_tree(const option& o, exercise_style style = exercise_style::american)
{
    std::array<double, Steps + 1> work{};
    return finance::binomial(o, std::span<double>(work), style);
}
static_assert(m::near(runtime_tree<5>(five_months).value, 4.488458534725914, 1e-12));   // Hull's five steps
static_assert(m::near(runtime_tree<64>(atm_put).value, finance::binomial<64>(atm_put).value, 1e-12));   // 64: MSVC's default step limit
static_assert(m::near(runtime_tree<100>(index_call, exercise_style::european).value,
                      finance::binomial<100>(index_call, exercise_style::european).value, 1e-11));
static_assert(m::near(runtime_tree<64>(atm_put).delta, finance::binomial<64>(atm_put).delta, 1e-13));
static_assert(m::near(runtime_tree<64>(atm_put).gamma, finance::binomial<64>(atm_put).gamma, 1e-13));
static_assert(runtime_tree<1>(atm_put).gamma == 0.0);
static_assert(m::near(runtime_tree<1>(atm_put).delta, finance::binomial<1>(atm_put).delta, 1e-15));   // the payoffs are step one
static_assert(m::near(runtime_tree<2>(atm_put).gamma, finance::binomial<2>(atm_put).gamma, 1e-15));   // and step two
static_assert(noexcept(finance::binomial(atm_put, std::span<double>{}, exercise_style::american)));

static_assert(!noexcept(finance::binomial(atm_put, std::size_t{})));   // the steps forms allocate
static_assert(m::near(finance::binomial(atm_put, std::size_t{5}).value, finance::binomial<5>(atm_put).value, 1e-13));   // constexpr
static_assert(m::near(finance::binomial_averaged(atm_put, std::size_t{4}),
                      (finance::binomial<4>(atm_put).value + finance::binomial<5>(atm_put).value) / 2, 1e-13));

TEST(OptionPricingBinomialRuntime, StepsChosenAtRunTimeMatchTheFixedTree)
{
    const auto check = [](const auto& run, const auto& fixed, const char* what) {
        EXPECT_NEAR(run.value, fixed.value, 1e-12 * std::max(1.0, std::abs(fixed.value))) << what;
        EXPECT_NEAR(run.delta, fixed.delta, 1e-12) << what;
        EXPECT_NEAR(run.gamma, fixed.gamma, 1e-12) << what;
    };
    check(finance::binomial(atm_put, std::size_t{1}), finance::binomial<1>(atm_put), "1 step");
    check(finance::binomial(atm_put, std::size_t{2}), finance::binomial<2>(atm_put), "2 steps");
    check(finance::binomial(atm_put, std::size_t{7}), finance::binomial<7>(atm_put), "7 steps");
    check(finance::binomial(atm_put, std::size_t{301}), finance::binomial<301>(atm_put), "301 steps");
    // an American call on an underlying paying a yield (early exercise before the dividends), European too
    const option paying{.spot = 100, .strike = 95, .expiry = 1.5, .rate = 0.03, .yield = 0.08, .vol = 0.3};
    check(finance::binomial(paying, std::size_t{300}), finance::binomial<300>(paying), "American call with yield");
    check(finance::binomial(paying, std::size_t{300}, exercise_style::european), finance::binomial<300>(paying, exercise_style::european),
          "European call with yield");
    // a std::vector is a workspace too (the span is deduced from T)
    std::vector<double> work(65);
    check(finance::binomial(atm_put, work), finance::binomial<64>(atm_put), "vector workspace");
}

TEST(OptionPricingBinomialRuntime, AFloatTreeOfTwentyThousandStepsKeepsItsDeepNodes)
{
    // vol 90%: spot x down^20000 is below a float's smallest normal number; restarting node prices from exp keeps the
    // deep puts' payoffs (multiplied up from there, they came out at half the price)
    const finance::vanilla_option<float> put{.kind = option_kind::put, .spot = 100.0F, .strike = 100.0F, .expiry = 1.0F, .rate = 0.0F, .vol = 0.9F};
    const float closed = finance::black_scholes(put);   // 100 (2 N(0.45) - 1) = 34.73
    for (const std::size_t n : {10000u, 20000u}) {
        const float tree = finance::binomial(put, n, exercise_style::european).value;
        EXPECT_NEAR(tree, closed, 0.05F) << n << " steps";   // a float rolled back 20,000 times: a cent of rounding
    }
}

TEST(OptionPricingBinomialRuntime, DualsCarryTheTreesDerivative)
{
    using d1 = snicholls::math::dual<double, 1>;
    // spot 101: off the lattice's kinks (at S = K the trees' one-sided derivatives can differ; see the header)
    const finance::vanilla_option<d1> put{.kind = option_kind::put, .spot = snicholls::math::variable<0, 1>(101.0), .strike = d1(100.0), .expiry = d1(1.0),
                                          .rate = d1(0.05), .vol = d1(0.2)};
    const auto run = finance::binomial(put, std::size_t{200});
    const auto fixed = finance::binomial<200>(put);
    EXPECT_NEAR(run.value.v, fixed.value.v, 1e-12);
    EXPECT_NEAR(run.value.d[0], fixed.value.d[0], 1e-10);   // d value / d spot through the tree
}

TEST(OptionPricingBinomialRuntime, AnAmericanPutAgreesWithQuantlibsHighPrecisionEngine)
{
    // S = K = 100, one year, r 5%, vol 25%: QuantLib 1.33 QdFpAmericanEngine (high precision) gives 7.9744823501742
    const option put{.kind = option_kind::put, .spot = 100, .strike = 100, .expiry = 1, .rate = 0.05, .vol = 0.25};
    EXPECT_NEAR(finance::binomial_averaged(put, 10000), 7.9744823501742, 1e-4);
}

TEST(OptionPricingBinomialRuntime, TooSmallAWorkspaceOrNoStepsGiveAnEmptyResult)
{
    EXPECT_EQ(finance::binomial(atm_put, std::size_t{0}).value, 0.0);
    EXPECT_EQ(finance::binomial(atm_put, std::numeric_limits<std::size_t>::max()).value, 0.0);
    EXPECT_EQ(finance::binomial_averaged(atm_put, 0), 0.0);
#ifdef NDEBUG
    std::array<double, 1> one{};   // in a debug build the assertion fires instead
    EXPECT_EQ(finance::binomial(atm_put, std::span<double>(one)).value, 0.0);
    EXPECT_EQ(finance::binomial(atm_put, std::span<double>{}).value, 0.0);
#endif
}

TEST(OptionPricingBinomialRuntime, TheAverageOfNAndNPlusOneStepsConvergesFaster)
{
    // European: the averaged tree is within a fraction of the single tree's error of the closed form
    const double single = std::abs(finance::binomial(atm_put, 500, exercise_style::european).value - atm_put_bs);
    const double averaged = std::abs(finance::binomial_averaged(atm_put, 500, exercise_style::european) - atm_put_bs);
    EXPECT_LT(averaged, 5e-4);   // CRR converges as 1/N; the average removes the oscillation, not that
    EXPECT_LT(averaged, single);
    // American: N = 2,000 averaged agrees with N = 4,000 averaged to 1e-4
    EXPECT_NEAR(finance::binomial_averaged(atm_put, 2000), finance::binomial_averaged(atm_put, 4000), 1e-4);
}

TEST(OptionPricingBlackScholes, TheGreeksAreTheCentralDifferencesOfThePrice)
{
    const option cases[] = {twenty_weeks, index_call, hull_put, atm_put,
                            option{.kind = option_kind::put, .spot = 80, .strike = 120, .expiry = 3, .rate = 0.02, .yield = 0.05, .vol = 0.6}};
    for (const option& o : cases) {
        const auto g = finance::black_scholes_greeks(o);
        const auto price = [&](double ds, double dvol, double dt, double dr) {
            option b = o;
            b.spot += ds;
            b.vol += dvol;
            b.expiry -= dt;   // calendar time passing
            b.rate += dr;
            return finance::black_scholes(b);
        };
        const double h = 1e-4 * o.spot, hv = 1e-4, ht = 1e-5, hr = 1e-5;
        EXPECT_NEAR(g.delta, (price(h, 0, 0, 0) - price(-h, 0, 0, 0)) / (2 * h), 1e-7);
        EXPECT_NEAR(g.gamma, (price(h, 0, 0, 0) - 2 * price(0, 0, 0, 0) + price(-h, 0, 0, 0)) / (h * h), 1e-5);
        EXPECT_NEAR(g.vega, (price(0, hv, 0, 0) - price(0, -hv, 0, 0)) / (2 * hv), 1e-5 * std::abs(g.vega) + 1e-7);
        EXPECT_NEAR(g.vanna, (price(h, hv, 0, 0) - price(h, -hv, 0, 0) - price(-h, hv, 0, 0) + price(-h, -hv, 0, 0)) / (4 * h * hv), 1e-4);
        EXPECT_NEAR(g.volga, (price(0, hv, 0, 0) - 2 * price(0, 0, 0, 0) + price(0, -hv, 0, 0)) / (hv * hv), 1e-3 * std::abs(g.volga) + 1e-3);
        EXPECT_NEAR(g.theta, (price(0, 0, ht, 0) - price(0, 0, -ht, 0)) / (2 * ht), 1e-5 * std::abs(g.theta) + 1e-6);
        EXPECT_NEAR(g.rho, (price(0, 0, 0, hr) - price(0, 0, 0, -hr)) / (2 * hr), 1e-5 * std::abs(g.rho) + 1e-6);
    }
}

TEST(OptionPricingBinomial, AEuropeanTreeConvergesToBlackScholes)
{
    const double e50 = std::abs(finance::binomial<50>(atm_put, exercise_style::european).value - atm_put_bs);
    const double e500 = std::abs(finance::binomial<500>(atm_put, exercise_style::european).value - atm_put_bs);
    EXPECT_LT(e500, 0.005);
    EXPECT_LT(e500 * 5, e50);   // the error falls as 1/steps
    const auto call = finance::binomial<500>(index_call, exercise_style::european);
    EXPECT_NEAR(call.value, finance::black_scholes(index_call), 0.05);
    const auto g = finance::black_scholes_greeks(index_call);
    EXPECT_NEAR(call.delta, g.delta, 0.01);
    EXPECT_NEAR(call.gamma, g.gamma, 0.001);
}

TEST(OptionPricingBinomial, EarlyExerciseIsWorthSomethingOnlyWhereTheoryHasIt)
{
    // A call on a stock paying nothing is never exercised early: American and European agree to the last bit
    constexpr option call{.spot = 100, .strike = 95, .expiry = 1, .rate = 0.05, .vol = 0.25};
    constexpr auto american = finance::binomial<100>(call), european = finance::binomial<100>(call, exercise_style::european);
    static_assert(american.value == european.value);
    for (const double b : american.boundary)
        EXPECT_EQ(b, 0.0);
    // With a dividend yield it is, from the top of the tree down
    option paying = call;
    paying.yield = 0.08;
    const auto early = finance::binomial<100>(paying), late = finance::binomial<100>(paying, exercise_style::european);
    EXPECT_GT(early.value, late.value);
    EXPECT_GT(early.boundary[99], paying.strike);
    // A put's boundary is below the strike and rises towards expiry
    constexpr auto put = finance::binomial<200>(atm_put);
    EXPECT_EQ(put.boundary[0], 0.0);
    EXPECT_GT(put.boundary[199], put.boundary[100]);
    EXPECT_LT(put.boundary[199], atm_put.strike);
    EXPECT_GT(put.value, finance::binomial<200>(atm_put, exercise_style::european).value);
}

TEST(OptionPricingTypes, FloatAndLongDoubleAgreeWithDouble)
{
    constexpr finance::vanilla_option<float> f{.kind = option_kind::put, .spot = 42, .strike = 40, .expiry = 0.5f, .rate = 0.10f, .vol = 0.20f};
    constexpr finance::vanilla_option<long double> l{.kind = option_kind::put, .spot = 42, .strike = 40, .expiry = 0.5L, .rate = 0.10L, .vol = 0.20L};
    static_assert(std::is_same_v<decltype(finance::black_scholes(f)), float>);
    EXPECT_NEAR(finance::black_scholes(f), 0.8085993729000958, 1e-5);
    EXPECT_NEAR(static_cast<double>(finance::black_scholes(l)), 0.8085993729000958, 1e-12);
    EXPECT_NEAR(finance::black_scholes_greeks(f).delta, finance::black_scholes_greeks(hull_put).delta, 1e-5);
    EXPECT_NEAR(finance::binomial<5>(finance::vanilla_option<float>{.kind = option_kind::put, .spot = 50, .strike = 50, .expiry = 5.0f / 12,
                                                                      .rate = 0.10f, .vol = 0.40f}).value,
                4.488458534725914, 1e-4);
    EXPECT_EQ(f.intrinsic(30), 10.0f);
    EXPECT_EQ(hull_call.intrinsic(30), 0.0);
}

// ---- Since 0.29.0: the flat form, generic numbers, greeks three ways, the symbolic stand-in ---------------------------
// The struct form calls the flat one: the same double to the bit, at compile time and at run time
static_assert(finance::black_scholes(hull_call) == finance::black_scholes<option_kind::call>(42.0, 40.0, 0.5, 0.10, 0.0, 0.20));
static_assert(finance::black_scholes(index_call) == finance::black_scholes<option_kind::call>(930.0, 900.0, 2.0 / 12, 0.08, 0.03, 0.20));
static_assert(m::scalar<m::dual<double, 2>> && std::is_same_v<decltype(finance::black_scholes(finance::vanilla_option<m::dual<double, 1>>{})), m::dual<double, 1>>);

TEST(OptionPricingFlat, TheFlatFormIsTheStructFormToTheBitAtRunTime)
{
    volatile double bump = 0;
    for (option o : {hull_call, hull_put, index_call, twenty_weeks, atm_put}) {
        o.spot += bump;
        const double flat = o.kind == option_kind::call ? finance::black_scholes<option_kind::call>(o.spot, o.strike, o.expiry, o.rate, o.yield, o.vol)
                                                        : finance::black_scholes<option_kind::put>(o.spot, o.strike, o.expiry, o.rate, o.yield, o.vol);
        EXPECT_EQ(finance::black_scholes(o), flat);
    }
}

TEST(OptionPricingGreeks, EveryGreekIsTheDerivativeThreeWays)
{
    for (const option& o : {twenty_weeks, index_call, hull_put, atm_put}) {
        const auto check = [&]<option_kind Kind>() {
            const auto price = [&](const auto& s, const auto& vol, const auto& t, const auto& r) {
                return finance::black_scholes<Kind>(s, o.strike, t, r, o.yield, vol);
            };
            option same = o;
            same.kind = Kind;
            snicholls::test::expect_greeks_three_ways(price, o.spot, o.vol, o.expiry, o.rate, finance::black_scholes_greeks(same), "black_scholes", 1e-11);
        };
        check.template operator()<option_kind::call>();
        check.template operator()<option_kind::put>();
    }
}

TEST(OptionPricingDual, TheTreeAndTheStructFormTakeDuals)
{
    // vega of the CRR tree by one dual pass, against the closed form's for a long European tree
    using d1 = m::dual<double, 1>;
    finance::vanilla_option<d1> o{.kind = option_kind::put, .spot = d1(100.0), .strike = d1(100.0), .expiry = d1(1.0), .rate = d1(0.05), .vol = m::variable<0, 1>(0.2)};
    const auto tree = finance::binomial<400>(o, exercise_style::european);
    EXPECT_NEAR(tree.value.d[0], finance::black_scholes_greeks(atm_put).vega, 0.05);
    EXPECT_NEAR(finance::black_scholes(o).d[0], finance::black_scholes_greeks(atm_put).vega, 1e-12);
    // the greeks of a dual option are the greeks' own sensitivities: d delta / d spot is gamma
    finance::vanilla_option<d1> s{.kind = option_kind::call, .spot = m::variable<0, 1>(49.0), .strike = d1(50.0), .expiry = d1(0.3846), .rate = d1(0.05), .vol = d1(0.2)};
    EXPECT_NEAR(finance::black_scholes_greeks(s).delta.d[0], hull_greeks.gamma, 1e-13);
}

TEST(OptionPricingSymbolic, TheFlatFormEvaluatesAsDoubleDoes)
{
    standin::env e;
    e['s'] = 42;
    e['k'] = 40;
    e['t'] = 0.5;
    e['r'] = 0.1;
    e['q'] = 0.01;
    e['v'] = 0.2;
    const standin::sym<'s'> s;
    const standin::sym<'k'> k;
    const standin::sym<'t'> t;
    const standin::sym<'r'> r;
    const standin::sym<'q'> q;
    const standin::sym<'v'> v;
    EXPECT_NEAR(standin::eval(finance::black_scholes<option_kind::call>(s, k, t, r, q, v), e), finance::black_scholes<option_kind::call>(42.0, 40.0, 0.5, 0.1, 0.01, 0.2), 1e-13);
    EXPECT_NEAR(standin::eval(finance::black_scholes<option_kind::put>(s, k, t, r, q, v), e), finance::black_scholes<option_kind::put>(42.0, 40.0, 0.5, 0.1, 0.01, 0.2), 1e-13);
}

TEST(OptionPricingDual, BlackScholesTakesADualWithErfAndExpOnly)
{
    // autodiff's shape: erf and exp, no normal_cdf; delta = e^{-qT} N(d1)
    const double s = 100, k = 95, t = 0.75, r = 0.03, q = 0.01, vol = 0.25;
    const erf_only::dual S{s, 1}, K{k, 0}, T{t, 0}, R{r, 0}, Q{q, 0}, V{vol, 0};
    const auto price = snicholls::finance::black_scholes<snicholls::finance::option_kind::call>(S, K, T, R, Q, V);
    EXPECT_NEAR(price.val, (snicholls::finance::black_scholes<snicholls::finance::option_kind::call>(s, k, t, r, q, vol)), 1e-12);
    const double d1 = (std::log(s / k) + (r - q + vol * vol / 2) * t) / (vol * std::sqrt(t));
    EXPECT_NEAR(price.d, std::exp(-q * t) * snicholls::math::normal_cdf(d1), 1e-12);
}

TEST(OptionPricingDual, BlackScholesOfALazyDualIsEvaluatedBeforeItIsReturned)
{
    // autodiff's shape with lazy expressions: every intermediate and the result go through op::eval, so the price is a
    // dual, not an expression holding references to black_scholes's locals.
    const double s = 100, k = 95, t = 0.75, r = 0.03, q = 0.01, vol = 0.25;
    const lazy::dual S{s, 1}, K{k, 0}, T{t, 0}, R{r, 0}, Q{q, 0}, V{vol, 0};
    const auto price = snicholls::finance::black_scholes<snicholls::finance::option_kind::put>(S, K, T, R, Q, V);
    static_assert(std::is_same_v<decltype(price), const lazy::dual>);
    EXPECT_NEAR(price.val, (snicholls::finance::black_scholes<snicholls::finance::option_kind::put>(s, k, t, r, q, vol)), 1e-12);
    const double d1 = (std::log(s / k) + (r - q + vol * vol / 2) * t) / (vol * std::sqrt(t));
    EXPECT_NEAR(price.d, std::exp(-q * t) * (snicholls::math::normal_cdf(d1) - 1), 1e-12);   // put delta
}

} // namespace
