//
//  chain_rule_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/math/chain_rule.hpp>: chain, fanout and parallel against linearise of the fused formula and
//  against central differences; J_g evaluated at f(x); associativity and det(J_{g∘f}) = det J_g · det J_f at compile
//  time; jvp against J v; linearise_inverse and its singular error; the adapters on core's tracking models; noexcept
//  propagation.
//

#include <snicholls/core/math/chain_rule.hpp>

#include <snicholls/core/functional/combinators.hpp>
#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/tracking/measurement.hpp>
#include <snicholls/core/tracking/transition.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <type_traits>

namespace {

namespace m = snicholls::math;
namespace op = m::op;
namespace la = snicholls::linalg;
namespace fn = snicholls::fn;
namespace tr = snicholls::tracking;
using v2 = la::fixed_vector<double, 2>;
using v3 = la::fixed_vector<double, 3>;

template <std::size_t R, std::size_t C>
bool near_all(const la::fixed_matrix<double, R, C>& a, const la::fixed_matrix<double, R, C>& b, double tol)
{
    for (std::size_t i = 0; i < R; ++i)
        for (std::size_t j = 0; j < C; ++j)
            if (!m::near(a(i, j), b(i, j), tol)) return false;
    return true;
}

// ---- Compile time: exact arithmetic on linear maps -------------------------------------------------------------------
constexpr la::fixed_matrix<double, 2, 3> A{{1, 2, 0, -1, 0, 3}};
constexpr la::fixed_matrix<double, 3, 2> B{{2, 0, 1, 1, 0, -2}};
constexpr la::fixed_matrix<double, 2, 2> C{{0.5, 1, -1, 2}};
constexpr v2 x2{{1.5, -0.25}};

// chain of linear maps is the product, in mathematical order
constexpr auto ab = m::chain(m::linear(A), m::linear(B));
static_assert(std::is_same_v<decltype(ab(x2)), m::value_and_jacobian<double, 2, 2>>);
static_assert(ab(x2).jacobian == A * B && ab(x2).value == A * (B * x2));
static_assert(m::chain(m::linear(C))(x2).jacobian == C);

// Associativity: the three-way fold, both bracketings, and the left-nested chain agree (exact: dyadic products)
constexpr auto cab = m::chain(m::linear(C), m::linear(A), m::linear(B));
constexpr auto left = m::chain(m::chain(m::linear(C), m::linear(A)), m::linear(B));
constexpr auto right = m::chain(m::linear(C), m::chain(m::linear(A), m::linear(B)));
static_assert(cab(x2).jacobian == left(x2).jacobian && left(x2).jacobian == right(x2).jacobian && cab(x2).value == left(x2).value);

// det(J_{g∘f}) = det J_g · det J_f, at a nonlinear point
constexpr auto polar = [](const auto& v) { return la::make_vector(v[0] * op::cos(v[1]), v[0] * op::sin(v[1])); };
constexpr auto squash = [](const auto& v) { return la::make_vector(v[0] * v[1], v[0] + v[1] * v[1]); };
constexpr auto sp = m::chain(m::by_duals(squash), m::by_duals(polar));
constexpr v2 rp{{2.0, 0.6}};
static_assert(m::near(la::determinant(sp(rp).jacobian),
                      la::determinant(m::linearise(squash, m::linearise(polar, rp).value).jacobian) * la::determinant(m::linearise(polar, rp).jacobian), 1e-12));
// ... and equals linearise of the fused formula
static_assert(m::near(sp(rp).jacobian(1, 1), m::linearise(fn::compose(squash, polar), rp).jacobian(1, 1), 1e-12));

// fanout and parallel: shapes and blocks
constexpr auto fan = m::fanout(m::linear(A), m::linear(C * A), m::linear(B * A));
static_assert(std::is_same_v<decltype(fan(v3{})), m::value_and_jacobian<double, 7, 3>>);
static_assert(la::block<2, 0, 2, 3>(fan(v3{{1, 2, 3}}).jacobian) == C * A && la::block<4, 0, 3, 3>(fan(v3{{1, 2, 3}}).jacobian) == B * A);
constexpr auto par = m::parallel<2>(m::linear(C), m::linear(A));
static_assert(std::is_same_v<decltype(par(la::fixed_vector<double, 5>{})), m::value_and_jacobian<double, 4, 5>>);
static_assert(la::block<0, 0, 2, 2>(par(la::fixed_vector<double, 5>{}).jacobian) == C && la::block<2, 2, 2, 3>(par(la::fixed_vector<double, 5>{}).jacobian) == A);
static_assert(la::block<0, 2, 2, 3>(par(la::fixed_vector<double, 5>{}).jacobian) == la::fixed_matrix<double, 2, 3>{});

// affine, from_parts, the concept
static_assert(m::affine(C, v2{{1, -1}})(x2).value == C * x2 + v2{{1, -1}} && m::affine(C, v2{{1, -1}})(x2).jacobian == C);
constexpr auto sq_parts = m::from_parts([](const v2& v) { return squash(v); }, [](const v2& v) { return la::fixed_matrix<double, 2, 2>{{v[1], v[0], 1, 2 * v[1]}}; });
static_assert(sq_parts(x2).jacobian == m::linearise(squash, x2).jacobian && sq_parts(x2).value == squash(x2));
static_assert(m::linearised_map<decltype(ab), double, 2> && m::linearised_map<decltype(m::by_duals(polar)), double, 2>);
static_assert(!m::linearised_map<decltype(polar), double, 2>);

// jvp: J v without J
constexpr auto tangent = m::jvp(fn::compose(squash, polar), rp, v2{{0.25, -1.0}});
static_assert(m::near(tangent.tangent[0], (sp(rp).jacobian * v2{{0.25, -1.0}})[0], 1e-12) && tangent.value == fn::compose(squash, polar)(rp));

// linearise_inverse at compile time
constexpr auto inv = m::linearise_inverse(m::by_duals(polar), rp);
static_assert(inv.is_ok() && inv->value == rp);

TEST(MathChainCompose, JacobianOfOuterMapIsEvaluatedAtTheInnerValue)
{
    // g(y) = y0^2: J_g at f(x) = (2 f(x)), not at x
    const auto g = m::by_duals([](const auto& y) { return la::make_vector(y[0] * y[0]); });
    const auto f = m::affine(la::fixed_matrix<double, 1, 1>{{1}}, la::fixed_vector<double, 1>{{10}});
    const auto h = m::chain(g, f)(la::fixed_vector<double, 1>{{1}});
    EXPECT_EQ(h.value[0], 121.0);
    EXPECT_EQ(h.jacobian(0, 0), 22.0);  // 2 (x + 10); at x it would be 2
}

TEST(MathChainCompose, MatchesTheFusedFormulaAndCentralDifferences)
{
    // Translation into a sensor frame, then range-bearing, then a nonlinear squash: three links of different kinds
    const auto to_sensor = m::affine(la::fixed_matrix<double, 2, 2>::identity(), v2{{-100.0, 50.0}});
    const auto rb = [](const auto& p) { return la::make_vector(op::hypot(p[0], p[1]), op::atan2(p[1], p[0])); };
    const auto fused = [&](const auto& p) { return squash(rb(la::make_vector(p[0] - 100.0, p[1] + 50.0))); };
    const auto h = m::chain(m::by_duals(squash), m::by_duals(rb), to_sensor);
    for (const v2 p : {v2{{300.0, 400.0}}, v2{{-20.0, 7.5}}, v2{{1e3, -1e3}}}) {
        const auto got = h(p);
        const auto want = m::linearise(fused, p);
        EXPECT_TRUE(near_all(got.value, want.value, 1e-12 * (1 + m::abs(want.value[0]))));
        EXPECT_TRUE(near_all(got.jacobian, want.jacobian, 1e-9));
        EXPECT_TRUE(near_all(got.jacobian, m::jacobian_fd(fused, p, 1e-4), 1e-5));
    }
}

TEST(MathChainAdapters, MeasurementAfterTransitionMatchesTheHandWrittenProduct)
{
    // Predict a 4-state constant-velocity target 2 s ahead, then measure bearing and range from a translated sensor
    using cv = tr::combined<tr::constant_velocity<double>, tr::constant_velocity<double>>;
    const tr::bearing_range<double, 4, std::array<std::size_t, 2>{0, 2}> radar{{{1e-4, 0, 0, 4}}, {{-100.0, 50.0}}};
    const cv motion{};
    const la::fixed_vector<double, 4> x{{300.0, 3.0, 400.0, -2.0}};
    const auto h = m::chain(m::linearised(radar), m::linearised(motion, 2.0))(x);
    const auto pred = motion.apply(x, 2.0);
    EXPECT_EQ(h.value, radar.measure(pred));
    EXPECT_EQ(h.jacobian, radar.jacobian(pred) * motion.jacobian(x, 2.0));
    const auto fused = [&](const auto& s) { return radar.h(motion.f(s, 2.0)); };
    EXPECT_TRUE(near_all(h.jacobian, m::linearise(fused, x).jacobian, 1e-12));
    static_assert(m::linearised_map<decltype(m::linearised(radar)), double, 4>);
}

TEST(MathChainFanout, StacksTwoSensorsOfOneState)
{
    using rb = tr::bearing_range<double, 4, std::array<std::size_t, 2>{0, 2}>;
    const rb a{{{1e-4, 0, 0, 4}}, {{-100.0, 50.0}}}, b{{{1e-4, 0, 0, 4}}, {{250.0, -75.0}}};
    const la::fixed_vector<double, 4> x{{300.0, 3.0, 400.0, -2.0}};
    const auto z = m::fanout(m::linearised(a), m::linearised(b))(x);
    EXPECT_EQ(z.value, la::stack(a.measure(x), b.measure(x)));
    EXPECT_EQ(z.jacobian, la::stack(a.jacobian(x), b.jacobian(x)));
}

TEST(MathChainInverse, IsTheInverseJacobianAndReportsASingularPoint)
{
    const auto pol = m::by_duals(polar);
    const auto r = m::linearise_inverse(pol, rp);
    ASSERT_TRUE(r.is_ok());
    EXPECT_TRUE(near_all(r->jacobian * pol(rp).jacobian, la::fixed_matrix<double, 2, 2>::identity(), 1e-14));
    // The inverse map (Cartesian to polar), differentiated directly at f(x), agrees
    const auto cart_to_polar = [](const auto& c) { return la::make_vector(op::hypot(c[0], c[1]), op::atan2(c[1], c[0])); };
    EXPECT_TRUE(near_all(r->jacobian, m::linearise(cart_to_polar, pol(rp).value).jacobian, 1e-12));
    // At r = 0 polar coordinates are singular
    const auto s = m::linearise_inverse(pol, v2{{0.0, 0.6}});
    ASSERT_FALSE(s.is_ok());
    EXPECT_EQ(s.unwrap_err_unchecked(), la::error::singular);
}

TEST(MathChainNoexcept, PropagatesFromTheParts)
{
    constexpr auto quiet = [](const auto& v) noexcept { return la::make_vector(v[0] * v[1]); };
    constexpr auto loud = [](const auto& v) { return la::make_vector(v[0] * v[1]); };
    static_assert(noexcept(m::chain(m::by_duals(quiet), m::linear(C))(x2)));
    static_assert(!noexcept(m::chain(m::by_duals(loud), m::linear(C))(x2)));
    static_assert(noexcept(m::fanout(m::by_duals(quiet), m::linear(C))(x2)));
    static_assert(!noexcept(m::parallel<1>(m::by_duals(loud), m::by_duals(quiet))(x2)));
    static_assert(noexcept(m::jvp(quiet, x2, x2)) && !noexcept(m::jvp(loud, x2, x2)));
    SUCCEED();
}

} // namespace
