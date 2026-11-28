//
//  compounding_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/finance/compounding.hpp>: discount factors against their closed forms, the round trips
//  through zero_rate, rate conversion, the simple forward, the run-time forms equal to the template ones, a dual rate,
//  and every form on the symbolic stand-in.
//

#include <snicholls/core/finance/compounding.hpp>

#include <snicholls/core/math/dual.hpp>

#include "../math/support/expr_standin.hpp"

#include <gtest/gtest.h>

#include <cmath>

namespace {

namespace finance = snicholls::finance;
namespace m = snicholls::math;
using finance::compounding;

static_assert(finance::discount_factor<compounding::simple>(0.05, 2.0) == 1.0 / 1.1);
static_assert(finance::discount_factor<compounding::continuous>(0.05, 2.0) == m::exp(-0.1));
static_assert(m::near(finance::discount_factor<compounding::periodic>(0.04, 1.0, 2), 1.0 / (1.02 * 1.02), 1e-15));
static_assert(m::near(finance::zero_rate<compounding::periodic>(finance::discount_factor<compounding::periodic>(0.04, 3.5, 4), 3.5, 4), 0.04, 1e-14));
static_assert(m::near(finance::zero_rate<compounding::simple>(finance::discount_factor<compounding::simple>(0.04, 0.7), 0.7), 0.04, 1e-15));
static_assert(m::near(finance::zero_rate<compounding::continuous>(finance::discount_factor<compounding::continuous>(0.04, 9.0), 9.0), 0.04, 1e-15));
static_assert(finance::discount_factor(0.04, 3.0, compounding::periodic, 2) == finance::discount_factor<compounding::periodic>(0.04, 3.0, 2));
static_assert(finance::zero_rate(0.9, 3.0, compounding::simple) == finance::zero_rate<compounding::simple>(0.9, 3.0));
static_assert(m::near(finance::forward_rate(0.98, 0.96, 0.5), (0.98 / 0.96 - 1) / 0.5, 1e-15));

TEST(FinanceCompoundingConvert, AConvertedRateDiscountsAlike)
{
    // Periodic to continuous: f ln(1 + r / f), independent of the horizon
    EXPECT_NEAR(finance::convert_rate(0.06, 5.0, compounding::periodic, 2, compounding::continuous, 1), 2 * std::log(1.03), 1e-15);
    EXPECT_NEAR(finance::convert_rate(2 * std::log(1.03), 1.0, compounding::continuous, 1, compounding::periodic, 2), 0.06, 1e-15);
    for (const compounding to : {compounding::simple, compounding::periodic, compounding::continuous}) {
        const double r = finance::convert_rate(0.05, 2.5, compounding::periodic, 4, to, 12);
        EXPECT_NEAR(finance::discount_factor(r, 2.5, to, 12), finance::discount_factor(0.05, 2.5, compounding::periodic, 4), 1e-14);
    }
}

TEST(FinanceCompoundingDual, ARatesSensitivityIsTheDerivative)
{
    // d df / dr = -t df continuous, -t df / (1 + r / f) periodic, -t df^2 simple
    const double r = 0.04, t = 3.0;
    const auto x = m::variable<0, 1>(r);
    EXPECT_NEAR(finance::discount_factor<compounding::continuous>(x, t).d[0], -t * std::exp(-r * t), 1e-15);
    const double p = std::pow(1.02, -6.0), s = 1.0 / (1 + r * t);
    EXPECT_NEAR(finance::discount_factor<compounding::periodic>(x, t, 2).d[0], -t * p / 1.02, 1e-15);
    EXPECT_NEAR(finance::discount_factor<compounding::simple>(x, t).d[0], -t * s * s, 1e-15);
}

TEST(FinanceCompoundingSymbolic, EveryFormEvaluatesAsDoubleDoes)
{
    standin::env e;
    e['r'] = 0.045;
    e['t'] = 2.5;
    e['f'] = 4;
    e['d'] = 0.9;
    const standin::sym<'r'> r;
    const standin::sym<'t'> t;
    const standin::sym<'f'> f;
    const standin::sym<'d'> d;
    EXPECT_NEAR(standin::eval(finance::discount_factor<compounding::simple>(r, t), e), finance::discount_factor<compounding::simple>(0.045, 2.5), 1e-15);
    EXPECT_NEAR(standin::eval(finance::discount_factor<compounding::periodic>(r, t, f), e), finance::discount_factor<compounding::periodic>(0.045, 2.5, 4), 1e-15);
    EXPECT_NEAR(standin::eval(finance::discount_factor<compounding::continuous>(r, t), e), finance::discount_factor<compounding::continuous>(0.045, 2.5), 1e-15);
    EXPECT_NEAR(standin::eval(finance::zero_rate<compounding::periodic>(d, t, f), e), finance::zero_rate<compounding::periodic>(0.9, 2.5, 4), 1e-15);
    EXPECT_NEAR(standin::eval(finance::zero_rate<compounding::simple>(d, t), e), finance::zero_rate<compounding::simple>(0.9, 2.5), 1e-15);
    EXPECT_NEAR(standin::eval(finance::zero_rate<compounding::continuous>(d, t), e), finance::zero_rate<compounding::continuous>(0.9, 2.5), 1e-15);
    EXPECT_NEAR(standin::eval(finance::forward_rate(d, r, t), e), finance::forward_rate(0.9, 0.045, 2.5), 1e-14);
}

} // namespace
