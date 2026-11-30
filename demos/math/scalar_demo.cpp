//
//  scalar_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/math/scalar.hpp>: one formula written on op:: and lit, run in double, float and long
//  double (each the kernels' own result), with a branch written as select, and the concepts that say which numbers a
//  formula takes. Exits non-zero if any figure is not the one documented.
//

#include <snicholls/core/math/scalar.hpp>

#include <cstdio>
#include <limits>

namespace {

namespace math = snicholls::math;

//! [formula]
// A formula, once: every function an op:: object, every constant lit<V>, every branch select. It compiles for any
// closed scalar (double, float, a dual) and for symbolic values; the result type is whatever the arguments make.
template <typename X, typename K>
constexpr auto soft_call(const X& x, const K& k)
{
    namespace op = math::op;
    const auto excess = x - k;
    // max(x - k, 0) smoothed near the strike: log(1 + e^z) for z below 30, z itself above, both branches finite
    const auto z = op::select(op::less(excess, op::lit<30.0>(x)), excess, op::lit<0.0>(x));
    return op::select(op::less(excess, op::lit<30.0>(x)), op::log1p(op::exp(z)), excess);
}
static_assert(math::scalar<double> && math::scalar<float> && !math::scalar<int>);
static_assert(soft_call(100.0, 100.0) == math::log1p(1.0));   // the kernels' result, to the bit
static_assert(soft_call(200.0, 100.0) == 100.0);
//! [formula]

} // namespace

int main()
{
    std::printf("snicholls-core scalar demo\n");
    namespace op = math::op;
    bool ok = true;
    const double d = soft_call(101.0, 100.0);
    const float f = soft_call(101.0f, 100.0f);
    const long double l = soft_call(101.0L, 100.0L);
    std::printf("  soft call at 101 / 100: double %.15f, float %.7f, long double %.18Lf\n", d, static_cast<double>(f), l);
    // At run time the formula and a direct call both reach the standard library; MSVC may fold the direct call at compile
    // time a bit away from its run-time result, so they agree to a few ulps (to the bit at compile time, above).
    const auto near = [](auto a, auto b) { return math::abs(a - b) <= 4 * std::numeric_limits<decltype(a)>::epsilon() * math::abs(b); };
    ok &= near(d, math::log1p(math::exp(1.0))) && near(f, math::log1p(math::exp(1.0f))) && near(l, math::log1p(math::exp(1.0L)));
    std::printf("  pi in float %.7f and long double %.18Lf; positive_part(-2) = %g, max(1, 3) = %g, min = %g\n", static_cast<double>(op::pi(1.0f)),
                op::pi(1.0L), op::positive_part(-2.0), op::max(1.0, 3.0), op::min(1.0, 3.0));
    ok &= op::positive_part(-2.0) == 0.0 && op::max(1.0, 3.0) == 3.0 && op::min(1.0, 3.0) == 1.0;
    ok &= op::both(op::greater(2.0, 1.0), op::negate(op::equal(1.0, 2.0))) && op::either(op::less_equal(1.0, 1.0), false) && op::greater_equal(1.0, 1.0);
    ok &= op::sqrt_2pi(1.0) == math::math_limits<double>::sqrt_2pi && op::inv_sqrt_pi(1.0) == math::math_limits<double>::inv_sqrt_pi &&
          op::sqrt2(1.0) * op::inv_sqrt2(1.0) > 0.999999;
    std::printf("  cbrt(27) %g, hypot(3, 4) %g, asinh(1) %.6f, acosh(2) %.6f, atanh(0.5) %.6f, atan2(1, 1) %.6f\n", op::cbrt(27.0), op::hypot(3.0, 4.0),
                op::asinh(1.0), op::acosh(2.0), op::atanh(0.5), op::atan2(1.0, 1.0));
    ok &= op::hypot(3.0, 4.0) == 5.0 && op::abs(op::cbrt(27.0) - 3.0) < 1e-15;
    ok &= op::pow(2.0, 3.0) == 8.0 && op::normal_cdf(0.0) == 0.5 && op::erf(0.0) == 0.0 && op::erfc(0.0) == 1.0 && op::normal_pdf(0.0) > 0.39;
    ok &= op::sin(0.0) == 0.0 && op::cos(0.0) == 1.0 && op::tan(0.0) == 0.0 && op::asin(0.0) == 0.0 && op::acos(1.0) == 0.0 && op::atan(0.0) == 0.0;
    ok &= op::sinh(0.0) == 0.0 && op::cosh(0.0) == 1.0 && op::tanh(0.0) == 0.0 && op::expm1(0.0) == 0.0 && op::log(1.0) == 0.0 && op::sqrt(4.0) == 2.0;
    ok &= op::abs(-1.5) == 1.5;
    std::printf(ok ? "scalar demo: ok\n" : "scalar demo: FAILED\n");
    return ok ? 0 : 1;
}
