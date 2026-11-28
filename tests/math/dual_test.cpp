//
//  dual_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/math/dual.hpp>: the layout and concepts of dual, its arithmetic and every op:: function's
//  tangent against the closed-form derivative and central differences, derivative, the kinks, and solve_tangent
//  against the implicit-function theorem, much of it at compile time.
//

#include <snicholls/core/math/dual.hpp>

#include <snicholls/core/linalg/types.hpp>
#include <snicholls/core/math/roots.hpp>

#include <gtest/gtest.h>

#include <algorithm>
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
using d3 = m::dual<double, 3>;

// ---- Layout and concepts ---------------------------------------------------------------------------------------------
static_assert(std::is_trivially_copyable_v<d3> && std::is_standard_layout_v<d3> && std::is_trivially_default_constructible_v<d3>);
static_assert(sizeof(d3) == 4 * sizeof(double) && alignof(d3) == alignof(double) && sizeof(m::dual<float, 6>) == 7 * sizeof(float));
static_assert(sizeof(m::dual<d3, 3>) == 16 * sizeof(double));
static_assert(m::scalar<d3> && la::scalar<d3> && la::scalar<m::dual<d3, 3>> && std::regular<d3>);
static_assert(std::numeric_limits<d3>::is_specialized && std::numeric_limits<d3>::epsilon().v == std::numeric_limits<double>::epsilon());
static_assert(std::is_same_v<d3::scalar_type, double> && std::is_same_v<m::dual<d3, 3>::scalar_type, double>);

// Equality is member-wise; ordering reads values only
static_assert(d3(1.0) == d3(1.0) && !(m::variable<0, 3>(1.0) == d3(1.0)));
static_assert(!(m::variable<0, 3>(1.0) < d3(1.0)) && d3(1.0) < 2.0 && 0.5 < d3(1.0) && d3(1.0) <= 1 && d3(2.0) > d3(1.0));
static_assert(d3{} == d3(0.0) && m::constant<3>(2.0) == d3(2.0));

// ---- Arithmetic: the product and quotient rules, at compile time -----------------------------------------------------
constexpr d1 x2 = m::variable<0, 1>(2.0);
static_assert((x2 * x2).d[0] == 4.0 && (x2 / x2).d[0] == 0.0 && (1.0 / x2).d[0] == -0.25 && (x2 - 3).d[0] == 1.0);
static_assert((3 - x2).v == 1.0 && (3 - x2).d[0] == -1.0 && (-x2).d[0] == -1.0 && (+x2).d[0] == 1.0);
static_assert((x2 * 3.0f).d[0] == 3.0 && (x2 / 4).d[0] == 0.25 && (2 * x2 + x2 * x2).d[0] == 6.0);
static_assert([] {
    d1 a = x2;
    a += 1.0;
    a *= x2;
    a -= x2;
    a /= 2;
    return a.v == 2.0 && a.d[0] == 2.0;   // ((x + 1) x - x) / 2 = x^2 / 2: derivative x
}());
static_assert(op::pow(x2, 3).d[0] == 12.0 && op::pow(x2, -1).d[0] == -0.25 && op::pow(x2, 0).d[0] == 0.0);

// ---- Every function against its closed-form derivative and central differences -------------------------------------
struct case_ {
    std::string name;
    std::function<d1(d1)> f;
    std::function<double(double)> g;
    std::function<double(double)> slope;
    double at;
};

TEST(MathDualFunctions, EveryTangentIsTheDerivativeThreeWays)
{
    const std::vector<case_> cases = {
        {"abs", [](d1 x) { return op::abs(x); }, [](double x) { return std::fabs(x); }, [](double x) { return x < 0 ? -1.0 : 1.0; }, -0.7},
        {"sqrt", [](d1 x) { return op::sqrt(x); }, [](double x) { return std::sqrt(x); }, [](double x) { return 0.5 / std::sqrt(x); }, 2.3},
        {"cbrt", [](d1 x) { return op::cbrt(x); }, [](double x) { return std::cbrt(x); }, [](double x) { return 1 / (3 * std::cbrt(x * x)); }, 1.7},
        {"exp", [](d1 x) { return op::exp(x); }, [](double x) { return std::exp(x); }, [](double x) { return std::exp(x); }, 0.4},
        {"expm1", [](d1 x) { return op::expm1(x); }, [](double x) { return std::expm1(x); }, [](double x) { return std::exp(x); }, 0.01},
        {"log", [](d1 x) { return op::log(x); }, [](double x) { return std::log(x); }, [](double x) { return 1 / x; }, 1.9},
        {"log1p", [](d1 x) { return op::log1p(x); }, [](double x) { return std::log1p(x); }, [](double x) { return 1 / (1 + x); }, 0.2},
        {"sin", [](d1 x) { return op::sin(x); }, [](double x) { return std::sin(x); }, [](double x) { return std::cos(x); }, 0.9},
        {"cos", [](d1 x) { return op::cos(x); }, [](double x) { return std::cos(x); }, [](double x) { return -std::sin(x); }, 0.9},
        {"tan", [](d1 x) { return op::tan(x); }, [](double x) { return std::tan(x); }, [](double x) { return 1 / (std::cos(x) * std::cos(x)); }, 0.6},
        {"asin", [](d1 x) { return op::asin(x); }, [](double x) { return std::asin(x); }, [](double x) { return 1 / std::sqrt(1 - x * x); }, 0.3},
        {"acos", [](d1 x) { return op::acos(x); }, [](double x) { return std::acos(x); }, [](double x) { return -1 / std::sqrt(1 - x * x); }, 0.3},
        {"atan", [](d1 x) { return op::atan(x); }, [](double x) { return std::atan(x); }, [](double x) { return 1 / (1 + x * x); }, 1.3},
        {"sinh", [](d1 x) { return op::sinh(x); }, [](double x) { return std::sinh(x); }, [](double x) { return std::cosh(x); }, 0.8},
        {"cosh", [](d1 x) { return op::cosh(x); }, [](double x) { return std::cosh(x); }, [](double x) { return std::sinh(x); }, 0.8},
        {"tanh", [](d1 x) { return op::tanh(x); }, [](double x) { return std::tanh(x); }, [](double x) { return 1 - std::tanh(x) * std::tanh(x); }, 0.8},
        {"asinh", [](d1 x) { return op::asinh(x); }, [](double x) { return std::asinh(x); }, [](double x) { return 1 / std::sqrt(x * x + 1); }, 0.8},
        {"acosh", [](d1 x) { return op::acosh(x); }, [](double x) { return std::acosh(x); }, [](double x) { return 1 / std::sqrt(x * x - 1); }, 1.8},
        {"atanh", [](d1 x) { return op::atanh(x); }, [](double x) { return std::atanh(x); }, [](double x) { return 1 / (1 - x * x); }, 0.4},
        {"erf", [](d1 x) { return op::erf(x); }, [](double x) { return std::erf(x); }, [](double x) { return 2 / std::sqrt(m::pi) * std::exp(-x * x); }, 0.5},
        {"erfc", [](d1 x) { return op::erfc(x); }, [](double x) { return std::erfc(x); }, [](double x) { return -2 / std::sqrt(m::pi) * std::exp(-x * x); }, 0.5},
        {"normal_cdf", [](d1 x) { return op::normal_cdf(x); }, [](double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); },
         [](double x) { return std::exp(-x * x / 2) / std::sqrt(2 * m::pi); }, -0.6},
        {"normal_pdf", [](d1 x) { return op::normal_pdf(x); }, [](double x) { return std::exp(-x * x / 2) / std::sqrt(2 * m::pi); },
         [](double x) { return -x * std::exp(-x * x / 2) / std::sqrt(2 * m::pi); }, -0.6},
        {"pow(x, 2.5)", [](d1 x) { return op::pow(x, 2.5); }, [](double x) { return std::pow(x, 2.5); }, [](double x) { return 2.5 * std::pow(x, 1.5); }, 1.4},
        {"pow(3, x)", [](d1 x) { return op::pow(3.0, x); }, [](double x) { return std::pow(3.0, x); }, [](double x) { return std::pow(3.0, x) * std::log(3.0); }, 1.4},
        {"pow(x, x)", [](d1 x) { return op::pow(x, x); }, [](double x) { return std::pow(x, x); }, [](double x) { return std::pow(x, x) * (std::log(x) + 1); }, 1.4},
        {"pow(x, 5)", [](d1 x) { return op::pow(x, 5); }, [](double x) { return std::pow(x, 5); }, [](double x) { return 5 * std::pow(x, 4); }, 1.4},
        {"atan2(x, 2)", [](d1 x) { return op::atan2(x, 2.0); }, [](double x) { return std::atan2(x, 2.0); }, [](double x) { return 2 / (4 + x * x); }, 0.7},
        {"atan2(1, x)", [](d1 x) { return op::atan2(1.0, x); }, [](double x) { return std::atan2(1.0, x); }, [](double x) { return -1 / (1 + x * x); }, 0.7},
        {"hypot(x, 2)", [](d1 x) { return op::hypot(x, d1(2.0)); }, [](double x) { return std::hypot(x, 2.0); }, [](double x) { return x / std::hypot(x, 2.0); }, 0.7},
    };
    for (const auto& c : cases) {
        const d1 y = c.f(m::variable<0, 1>(c.at));
        const double h = 1e-6 * std::max(1.0, std::fabs(c.at));
        const double fd = (c.g(c.at + h) - c.g(c.at - h)) / (2 * h);
        EXPECT_NEAR(y.v, c.g(c.at), 1e-15 * std::max(1.0, std::fabs(y.v))) << c.name;
        EXPECT_NEAR(y.d[0], c.slope(c.at), 1e-14 * std::max(1.0, std::fabs(y.d[0]))) << c.name;
        EXPECT_NEAR(y.d[0], fd, 1e-7 * std::max(1.0, std::fabs(fd))) << c.name;
    }
}

TEST(MathDualFunctions, KinksTakeTheChosenBranchAndSqrtAtZeroIsInfinite)
{
    EXPECT_EQ(op::abs(m::variable<0, 1>(0.0)).d[0], 1.0);
    EXPECT_EQ(op::positive_part(m::variable<0, 1>(-1.0)).d[0], 0.0);
    EXPECT_EQ(op::positive_part(m::variable<0, 1>(1.0)).d[0], 1.0);
    EXPECT_EQ(op::max(m::variable<0, 1>(1.0), 0.5).d[0], 1.0);
    EXPECT_TRUE(std::isinf(op::sqrt(m::variable<0, 1>(0.0)).d[0]));
}

// ---- solve_tangent: the implicit-function theorem through a solver ---------------------------------------------------
TEST(MathDualSolveTangent, ARootsDerivativeIsMinusFThetaOverFx)
{
    // x^3 + a x - b = 0: dx/da = -x / (3x^2 + a), dx/db = 1 / (3x^2 + a)
    const double a = 2.0, b = 5.0;
    const auto f = [](const auto& x, const auto& aa, const auto& bb) { return x * x * x + aa * x - bb; };
    const auto r = m::brent([&](double x) { return f(x, a, b); }, 0.0, 3.0);
    ASSERT_EQ(r.status, m::root_status::converged);
    const auto x = m::solve_tangent<2>(f, r.x, m::variable<0, 2>(a), m::variable<1, 2>(b));
    const double fx = 3 * r.x * r.x + a;
    EXPECT_NEAR(x.v, r.x, 1e-15);
    EXPECT_NEAR(x.d[0], -r.x / fx, 1e-15);
    EXPECT_NEAR(x.d[1], 1 / fx, 1e-15);
    // A constant parameter carries no tangent
    const auto only_b = m::solve_tangent<1>(f, r.x, a, m::variable<0, 1>(b));
    EXPECT_NEAR(only_b.d[0], 1 / fx, 1e-15);
}

static_assert([] {
    const auto f = [](const auto& x, const auto& c) { return x * x - c; };   // sqrt(c): derivative 1 / (2 sqrt c)
    const auto x = m::solve_tangent<1>(f, 3.0, m::variable<0, 1>(9.0));
    return x.v == 3.0 && x.d[0] == 1.0 / 6.0;
}());

static_assert(m::derivative([](const auto& x) { return op::sin(x) * x; }, 0.5) == m::sin(0.5) + 0.5 * m::cos(0.5));
constexpr auto throwing = [](const auto& x) { return x; };
constexpr auto quiet = [](const auto& x) noexcept { return x; };
static_assert(noexcept(m::derivative(quiet, 1.0)) && !noexcept(m::derivative(throwing, 1.0)));

} // namespace
