#define main demo_main
#include "../../demos/math/scalar_demo.cpp"
#undef main
#include <cmath>
int main()
{
    namespace op = math::op;
    std::printf("long double size %zu\n", sizeof(long double));
#define P(e) std::printf("%-80s %d\n", #e, (int)(e))
    const double d = soft_call(101.0, 100.0); const float f = soft_call(101.0f, 100.0f); const long double l = soft_call(101.0L, 100.0L);
    P(d == math::log1p(math::exp(1.0))); P(f == math::log1p(math::exp(1.0f))); P(l == math::log1p(math::exp(1.0L)));
    std::printf("d %a vs %a\n", d, math::log1p(math::exp(1.0)));
    P(op::positive_part(-2.0) == 0.0); P(op::max(1.0, 3.0) == 3.0); P(op::min(1.0, 3.0) == 1.0);
    P(op::both(op::greater(2.0, 1.0), op::negate(op::equal(1.0, 2.0)))); P(op::either(op::less_equal(1.0, 1.0), false)); P(op::greater_equal(1.0, 1.0));
    P(op::sqrt_2pi(1.0) == math::math_limits<double>::sqrt_2pi); P(op::inv_sqrt_pi(1.0) == math::math_limits<double>::inv_sqrt_pi); P(op::sqrt2(1.0) * op::inv_sqrt2(1.0) > 0.999999);
    P(op::hypot(3.0, 4.0) == 5.0); P(op::abs(op::cbrt(27.0) - 3.0) < 1e-15);
    P(op::pow(2.0, 3.0) == 8.0); P(op::normal_cdf(0.0) == 0.5); P(op::erf(0.0) == 0.0); P(op::erfc(0.0) == 1.0); P(op::normal_pdf(0.0) > 0.39);
    P(op::sin(0.0) == 0.0); P(op::cos(0.0) == 1.0); P(op::tan(0.0) == 0.0); P(op::asin(0.0) == 0.0); P(op::acos(1.0) == 0.0); P(op::atan(0.0) == 0.0);
    P(op::sinh(0.0) == 0.0); P(op::cosh(0.0) == 1.0); P(op::tanh(0.0) == 0.0); P(op::expm1(0.0) == 0.0); P(op::log(1.0) == 0.0); P(op::sqrt(4.0) == 2.0);
    P(op::abs(-1.5) == 1.5);
    std::printf("normal_cdf(0) %a erf(0) %a\n", op::normal_cdf(0.0), op::erf(0.0));
    return 0;
}
