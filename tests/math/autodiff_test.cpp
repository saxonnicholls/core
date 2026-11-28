//
//  autodiff_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/math/autodiff.hpp>: the drivers (seed, gradient, jacobian, linearise, hessian,
//  jacobian_fd, gradient_fd) on functions whose derivatives are known, most of it at compile time, a 6-state
//  measurement Jacobian against central differences, and duals inside fixed_matrix algebra.
//

#include <snicholls/core/math/autodiff.hpp>

#include <snicholls/core/linalg/fixed.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

namespace m = snicholls::math;
namespace op = m::op;
namespace la = snicholls::linalg;
using d1 = m::dual<double, 1>;

// ---- Drivers, at compile time ----------------------------------------------------------------------------------------
constexpr auto rosenbrock = [](const auto& p) { return (1.0 - p[0]) * (1.0 - p[0]) + 100.0 * (p[1] - p[0] * p[0]) * (p[1] - p[0] * p[0]); };
constexpr la::fixed_vector<double, 2> p0{{-1.2, 1.0}};
constexpr auto grad = m::gradient(rosenbrock, p0);
static_assert(m::near(grad[0], -2 * (1 + 1.2) - 400 * -1.2 * (1.0 - 1.44)) && m::near(grad[1], 200 * (1.0 - 1.44)));
constexpr auto hess = m::hessian(rosenbrock, p0);
static_assert(m::near(hess(0, 0), 2 - 400 * (1.0 - 1.44) + 800 * 1.44) && m::near(hess(0, 1), 480.0) && m::near(hess(1, 0), 480.0) && hess(1, 1) == 200.0);

// Polar to Cartesian: the Jacobian [[cos, -r sin], [sin, r cos]], value and Jacobian in one pass
constexpr auto polar = [](const auto& v) { return la::make_vector(v[0] * op::cos(v[1]), v[0] * op::sin(v[1])); };
constexpr la::fixed_vector<double, 2> rp{{2.0, 0.6}};
constexpr auto lin = m::linearise(polar, rp);
static_assert(lin.value[0] == 2.0 * m::cos(0.6) && lin.jacobian(0, 1) == -2.0 * m::sin(0.6) && lin.jacobian(1, 0) == m::sin(0.6));
static_assert(m::jacobian(polar, rp) == lin.jacobian);
constexpr auto jfd = m::jacobian_fd(polar, rp, 1e-6);
static_assert(m::near(jfd(1, 1), 2.0 * m::cos(0.6), 1e-9) && m::near(jfd(0, 0), m::cos(0.6), 1e-9));
static_assert(m::near(m::gradient_fd(rosenbrock, p0, 1e-6)[1], grad[1], 1e-7));
static_assert(m::seed(p0)[1].d[1] == 1.0 && m::seed(p0)[1].d[0] == 0.0 && m::seed(p0)[0].v == -1.2);
constexpr auto quiet = [](const auto& x) noexcept { return x[0] * x[1]; };
static_assert(noexcept(m::gradient(quiet, p0)));


TEST(MathAutodiffDrivers, ASixStateJacobianMatchesCentralDifferences)
{
    // A bearing-range-elevation measurement of a 6-state (position, velocity) target, and a nonlinear transition
    const auto h = [](const auto& s) {
        const auto range = op::sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
        return la::make_vector(op::atan2(s[1], s[0]), range, op::asin(s[2] / range), (s[0] * s[3] + s[1] * s[4] + s[2] * s[5]) / range);
    };
    const la::fixed_vector<double, 6> s{{1200.0, -800.0, 300.0, 15.0, 22.0, -3.0}};
    const auto j = m::jacobian(h, s);
    const auto fd = m::jacobian_fd(h, s, 1e-3);
    for (std::size_t r = 0; r < 4; ++r)
        for (std::size_t c = 0; c < 6; ++c)
            EXPECT_NEAR(j(r, c), fd(r, c), 1e-8 * std::max(1.0, std::fabs(j(r, c)))) << r << "," << c;
    EXPECT_EQ(j(0, 3), 0.0);   // bearing does not depend on velocity
}

TEST(MathAutodiffDrivers, DualsGoThroughFixedMatrixAlgebra)
{
    // d/dx of log det([[x, 1], [1, 3]]) through a Cholesky factor: (3) / (3x - 1)
    const d1 x = m::variable<0, 1>(4.0);
    const la::fixed_matrix<d1, 2, 2> a{{x, d1(1.0), d1(1.0), d1(3.0)}};
    const auto l = la::cholesky(a);
    ASSERT_TRUE(l.is_ok());
    const d1 logdet = la::cholesky_log_det(*l);
    EXPECT_NEAR(logdet.v, std::log(11.0), 1e-15);
    EXPECT_NEAR(logdet.d[0], 3.0 / 11.0, 1e-15);
}

} // namespace
