//
//  scalar_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/math/scalar.hpp>: the concepts, every op:: function bit-identical to its math:: kernel
//  for double, float and long double (at compile time and at run time), the dispatch order (traits, then ADL, then
//  the kernel), select / max / min / positive_part, the comparisons and connectives, lit and the named constants, and
//  the symbolic stand-in through scalar_traits, and erfc / normal_cdf / normal_pdf derived for a class type that has
//  only erf and exp (an autodiff-shaped dual), and op::eval on every kind of number, a lazy autodiff-shaped dual among
//  them.
//

#include <snicholls/core/math/scalar.hpp>
#include <snicholls/core/math/dual.hpp>

#include "support/erf_only_dual.hpp"
#include "support/expr_standin.hpp"
#include "support/lazy_dual.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <type_traits>

namespace {

namespace m = snicholls::math;
namespace op = m::op;

// ---- The concepts ----------------------------------------------------------------------------------------------------
static_assert(m::scalar<double> && m::scalar<float> && m::scalar<long double>);
static_assert(!m::scalar<int> && !m::scalar<bool> && !m::scalar<standin::sym<'x'>>);
static_assert(m::formula_value<double> && m::formula_value<standin::sym<'x'>> && m::formula_value<standin::mul<standin::sym<'x'>, standin::cst<2.0>>>);
static_assert(m::symbolic_value<standin::sym<'x'>> && !m::symbolic_value<double>);

// ---- The kernels, to the bit, at compile time ------------------------------------------------------------------------
static_assert(op::exp(0.7) == m::exp(0.7) && op::log(3.0) == m::log(3.0) && op::sqrt(2.0) == m::sqrt(2.0));
static_assert(op::sin(0.3f) == m::sin(0.3f) && op::cos(0.3L) == m::cos(0.3L) && op::abs(-2.5) == 2.5);
static_assert(op::normal_cdf(0.4) == m::normal_cdf(0.4) && op::normal_pdf(-1.1) == m::normal_pdf(-1.1));
static_assert(op::pow(2.0, 10) == 1024.0 && op::atan2(1.0, -1.0) == m::atan2(1.0, -1.0) && op::erfc(1.5) == m::erfc(1.5));
static_assert(std::is_same_v<decltype(op::exp(1.0f)), float> && std::is_same_v<decltype(op::exp(1)), double>);

// The functions without a kernel, at compile time against their definitions
static_assert(m::near(op::cbrt(27.0), 3.0, 1e-15) && m::near(op::cbrt(-8.0), -2.0, 1e-15) && op::cbrt(0.0) == 0.0);
static_assert(m::near(op::asinh(1.0), 0.881373587019543025, 1e-15) && m::near(op::acosh(2.0), 1.316957896924816709, 1e-15));
static_assert(m::near(op::atanh(0.5), 0.549306144334054846, 1e-15) && m::near(op::hypot(3e200, 4e200), 5e200, 1e-15));

// ---- Branches, comparisons, constants --------------------------------------------------------------------------------
static_assert(op::select(true, 1.0, 2.0) == 1.0 && op::select(false, 1.0, 2.0) == 2.0 && op::select(false, 1, 2.0) == 2.0);
static_assert(op::max(1.0, 2.0) == 2.0 && op::min(1.0, 2.0) == 1.0 && op::positive_part(-3.0) == 0.0 && op::positive_part(3.0) == 3.0);
static_assert(op::less(1.0, 2.0) && op::greater_equal(2.0, 2.0) && !op::equal(1.0, 2.0) && op::less_equal(1, 1.0));
static_assert(op::both(true, op::greater(2.0, 1.0)) && op::either(false, true) && op::negate(false));
static_assert(op::lit<0.5>(1.0) == 0.5 && std::is_same_v<decltype(op::lit<0.5>(1.0f)), float> && op::lit<0.1>(1.0L) == static_cast<long double>(0.1));
static_assert(op::pi(1.0) == m::math_limits<double>::pi && op::pi(1.0L) == m::math_limits<long double>::pi && op::pi(1.0f) == static_cast<float>(m::pi));
static_assert(op::sqrt_2pi(1.0) == m::math_limits<double>::sqrt_2pi && op::inv_sqrt2(1.0) == m::math_limits<double>::inv_sqrt2);

// An unsupported type is not an error, only not invocable
static_assert(!std::is_invocable_v<decltype(op::exp), const char*> && std::is_invocable_v<decltype(op::exp), double>);

// ---- The dispatch order: traits, then ADL, then the kernel -----------------------------------------------------------
} // namespace

namespace probe {
    struct number {
        double v;
    };
    // Found by ADL
    constexpr number exp(number x) { return {x.v + 100}; }
    constexpr number log(number x) { return {x.v + 200}; }
} // namespace probe

template <>
struct snicholls::math::scalar_traits<probe::number> {
    static constexpr probe::number log(probe::number x) { return {x.v + 300}; }   // the traits win over ADL
};

namespace {

static_assert(op::exp(probe::number{1}).v == 101.0);   // ADL
static_assert(op::log(probe::number{1}).v == 301.0);   // traits first
static_assert(!std::is_invocable_v<decltype(op::sqrt), probe::number>);

TEST(MathScalarKernels, EveryFunctionIsTheKernelToTheBitAtRunTime)
{
    volatile double seed = 0.37;
    const double x = seed, y = seed + 1.0;
    EXPECT_EQ(op::exp(x), m::exp(x));
    EXPECT_EQ(op::expm1(x), m::expm1(x));
    EXPECT_EQ(op::log(y), m::log(y));
    EXPECT_EQ(op::log1p(x), m::log1p(x));
    EXPECT_EQ(op::sqrt(y), m::sqrt(y));
    EXPECT_EQ(op::sin(x), m::sin(x));
    EXPECT_EQ(op::cos(x), m::cos(x));
    EXPECT_EQ(op::tan(x), m::tan(x));
    EXPECT_EQ(op::asin(x), m::asin(x));
    EXPECT_EQ(op::acos(x), m::acos(x));
    EXPECT_EQ(op::atan(x), m::atan(x));
    EXPECT_EQ(op::atan2(x, y), m::atan2(x, y));
    EXPECT_EQ(op::sinh(x), m::sinh(x));
    EXPECT_EQ(op::cosh(x), m::cosh(x));
    EXPECT_EQ(op::tanh(x), m::tanh(x));
    EXPECT_EQ(op::erf(x), m::erf(x));
    EXPECT_EQ(op::erfc(x), m::erfc(x));
    EXPECT_EQ(op::pow(y, x), m::pow(y, x));
    EXPECT_EQ(op::normal_cdf(x), m::normal_cdf(x));
    EXPECT_EQ(op::normal_pdf(x), m::normal_pdf(x));
    EXPECT_EQ(op::abs(-x), m::abs(-x));
    // and <cmath>'s where core has no kernel
    EXPECT_EQ(op::cbrt(y), std::cbrt(y));
    EXPECT_EQ(op::asinh(x), std::asinh(x));
    EXPECT_EQ(op::acosh(y + 1), std::acosh(y + 1));
    EXPECT_EQ(op::atanh(x), std::atanh(x));
    EXPECT_EQ(op::hypot(x, y), std::hypot(x, y));
    const float f = static_cast<float>(x);
    EXPECT_EQ(op::exp(f), m::exp(f));
    const long double l = x;
    EXPECT_EQ(op::log1p(l), m::log1p(l));
}

TEST(MathScalarKernels, TheConstantsAgreeWithTheKernelsLimits)
{
    EXPECT_EQ(op::inv_sqrt_pi(1.0), m::math_limits<double>::inv_sqrt_pi);
    EXPECT_EQ(op::sqrt2(1.0f), static_cast<float>(m::math_limits<double>::sqrt2));
    EXPECT_EQ(op::sqrt_2pi(1.0L), m::math_limits<long double>::sqrt_2pi);
}

TEST(MathScalarSelect, BothBranchesAreEvaluatedAndTheChosenOneReturned)
{
    // A guard selects the argument of a logarithm, never its result: both branches are finite
    for (const double x : {-1.0, 0.0, 2.0}) {
        const double safe = op::select(op::greater(x, 0.0), x, 1.0);
        EXPECT_TRUE(std::isfinite(op::log(safe)));
        EXPECT_EQ(op::select(op::greater(x, 0.0), op::log(safe), 0.0), x > 0 ? std::log(x) : 0.0);
    }
    EXPECT_EQ(op::max(-0.0, 0.0), 0.0);
    EXPECT_EQ(op::min(std::numeric_limits<double>::infinity(), 1.0), 1.0);
}

// ---- The stand-in: each operation is a new type, the traits map log, comparisons and branches ----------------------
using standin::cst;
using standin::sym;
constexpr sym<'x'> x{};
constexpr sym<'y'> y{};
static_assert(std::is_same_v<decltype(op::log(x)), standin::fn<standin::ln_t, sym<'x'>>>);   // log is ln
static_assert(std::is_same_v<decltype(op::exp(x)), standin::fn<standin::exp_t, sym<'x'>>>);  // ADL
static_assert(std::is_same_v<decltype(op::pow(x, y)), standin::power<sym<'x'>, sym<'y'>>>);   // ^
static_assert(std::is_same_v<decltype(op::lit<2.0>(x)), cst<2.0>>);
static_assert(std::is_same_v<decltype(op::less(x, y)), standin::cond<standin::lt, sym<'x'>, sym<'y'>>>);
static_assert(std::is_same_v<decltype(op::select(op::less(x, y), x, y)), standin::piecewise<standin::cond<standin::lt, sym<'x'>, sym<'y'>>, sym<'x'>, sym<'y'>>>);
static_assert(!std::is_same_v<decltype(x * x), decltype(x)>);

TEST(MathScalarSymbolic, TheStandInEvaluatesAsDoubleDoes)
{
    standin::env e;
    e['x'] = 0.8;
    e['y'] = 2.5;
    const auto f = [](const auto& a, const auto& b) {
        return op::max(a, b) * op::log(b) + op::sqrt(a) * op::exp(-a) + op::pow(a, b) + op::lit<3.0>(a) * op::normal_cdf(a - b) +
               op::positive_part(a - b) + op::select(op::both(op::greater(a, op::lit<0.0>(a)), op::negate(op::less(b, a))), op::pi(a), a) +
               op::normal_pdf(b) + op::erf(a) + op::abs(a - b) + op::min(a, b) + op::sin(a) * op::cos(b);
    };
    const double expected = f(0.8, 2.5);
    EXPECT_NEAR(standin::eval(f(x, y), e), expected, 1e-14 * std::abs(expected));
    e['x'] = 3.0;   // the other branches
    EXPECT_NEAR(standin::eval(f(x, y), e), f(3.0, 2.5), 1e-13);
}

// ---- Derived for a class type with erf and exp only (autodiff's dual) ------------------------------------------------
static_assert(std::is_invocable_v<decltype(op::normal_cdf), erf_only::dual> && std::is_invocable_v<decltype(op::erfc), erf_only::dual>);
static_assert(std::is_invocable_v<decltype(op::normal_pdf), erf_only::dual>);
static_assert(!std::is_invocable_v<decltype(op::normal_cdf), probe::number>);   // no erf, no derived form

TEST(MathScalarDerived, NormalCdfPdfAndErfcComeFromErfAndExp)
{
    for (const double x : {-3.0, -0.7, 0.0, 0.4, 2.5}) {
        const erf_only::dual v{x, 1.0};
        const auto c = op::normal_cdf(v), p = op::normal_pdf(v), e = op::erfc(v);
        EXPECT_NEAR(c.val, m::normal_cdf(x), 1e-15) << x;
        EXPECT_NEAR(c.d, m::normal_pdf(x), 1e-15) << x;   // N'(x) = n(x)
        EXPECT_NEAR(p.val, m::normal_pdf(x), 1e-15) << x;
        EXPECT_NEAR(p.d, -x * m::normal_pdf(x), 1e-15) << x;   // n'(x) = -x n(x)
        EXPECT_NEAR(e.val, m::erfc(x), 1e-15) << x;
    }
}

} // namespace

namespace probe {
    struct with_cdf {
        double v;
    };
    constexpr with_cdf erf(with_cdf x) { return {x.v}; }
    constexpr with_cdf normal_cdf(with_cdf x) { return {x.v + 400}; }   // its own: wins over the derived form
    constexpr with_cdf operator*(with_cdf x, double y) { return {x.v * y}; }
    constexpr with_cdf operator*(double y, with_cdf x) { return {x.v * y}; }
    constexpr with_cdf operator-(with_cdf x) { return {-x.v}; }
    constexpr with_cdf operator-(double y, with_cdf x) { return {y - x.v}; }
} // namespace probe

namespace {

static_assert(op::normal_cdf(probe::with_cdf{1}).v == 401.0);   // the type's own normal_cdf
static_assert(op::erfc(probe::with_cdf{1}).v == 0.0);           // derived: 1 - erf

} // namespace

// ---- op::eval ------------------------------------------------------------------------------------------------------
namespace probe {
    // A symbolic value with a one-argument eval that gives a number, as an expression library's does: never taken.
    struct sym_with_eval {};
    constexpr double eval(sym_with_eval) { return 7.0; }
    // A type whose traits say how to evaluate it: the traits win over its ADL eval.
    struct traits_eval {
        double v;
    };
    constexpr double eval(traits_eval) { return -1.0; }
} // namespace probe

template <>
struct snicholls::math::scalar_traits<probe::sym_with_eval> {
    static constexpr bool symbolic = true;
};
template <>
struct snicholls::math::scalar_traits<probe::traits_eval> {
    static constexpr probe::traits_eval eval(probe::traits_eval x) { return {x.v * 2}; }
};

namespace {

static_assert(op::eval(2.5) == 2.5 && std::is_same_v<decltype(op::eval(2.5f)), float>);   // a number is itself
static_assert(std::is_same_v<decltype(op::eval(m::dual<double, 1>{})), m::dual<double, 1>>);
static_assert(std::is_same_v<decltype(op::eval(probe::sym_with_eval{})), probe::sym_with_eval>);   // not 7.0
static_assert(op::eval(probe::traits_eval{3}).v == 6.0);
static_assert(std::is_same_v<decltype(op::eval(standin::sym<'x'>{})), standin::sym<'x'>>);

TEST(MathScalarEval, ALazyExpressionBecomesItsDual)
{
    const lazy::dual a{1.5, 1}, b{0.5, 0};
    const auto expr = a * b + lazy::exp(a);
    static_assert(!std::is_same_v<decltype(expr), const lazy::dual>);
    const auto v = op::eval(expr);
    static_assert(std::is_same_v<decltype(v), const lazy::dual>);
    EXPECT_DOUBLE_EQ(v.val, 0.75 + std::exp(1.5));
    EXPECT_DOUBLE_EQ(v.d, 0.5 + std::exp(1.5));
    EXPECT_EQ(op::eval(a).val, 1.5);   // a dual is itself
}

TEST(MathScalarEval, DerivedFunctionsOfALazyDualAreDuals)
{
    // erfc(-x/sqrt2) inside normal_cdf is built on a temporary: evaluated, so nothing dangles.
    static_assert(std::is_same_v<decltype(op::normal_cdf(lazy::dual{})), lazy::dual>);
    static_assert(std::is_same_v<decltype(op::normal_pdf(lazy::dual{})), lazy::dual>);
    static_assert(std::is_same_v<decltype(op::erfc(lazy::dual{})), lazy::dual>);
    for (const double x : {-2.0, 0.3, 1.7}) {
        const lazy::dual v{x, 1.0};
        EXPECT_NEAR(op::normal_cdf(v).val, m::normal_cdf(x), 1e-15) << x;
        EXPECT_NEAR(op::normal_cdf(v).d, m::normal_pdf(x), 1e-15) << x;
        EXPECT_NEAR(op::normal_pdf(v).d, -x * m::normal_pdf(x), 1e-15) << x;
    }
}

} // namespace
