//
//  quaternion_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/geometry/quaternion.hpp>: the algebra's identities at compile time; rotate against the
//  matrix and against rotation_x/y/z; from_euler against R_z R_y R_x; every conversion round trip, near the identity
//  and near a half turn; slerp against the axis-angle path; integrate; a Jacobian through duals against central
//  differences and finite at the identity; noexcept.
//

#include <snicholls/core/geometry/quaternion.hpp>

#include <snicholls/core/geometry/coordinates.hpp>
#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/math/autodiff.hpp>
#include <snicholls/core/math/chain_rule.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <type_traits>

namespace {

namespace g = snicholls::geometry;
namespace la = snicholls::linalg;
namespace m = snicholls::math;
using q = g::quaternion<double>;
using v3 = la::fixed_vector<double, 3>;
constexpr double pi = std::numbers::pi;

template <std::size_t R, std::size_t C>
constexpr bool near_all(const la::fixed_matrix<double, R, C>& a, const la::fixed_matrix<double, R, C>& b, double tol)
{
    for (std::size_t i = 0; i < R; ++i)
        for (std::size_t j = 0; j < C; ++j)
            if (!m::near(a(i, j), b(i, j), tol)) return false;
    return true;
}
constexpr bool same_rotation(const q& a, const q& b, double tol) { return m::near(m::abs(g::dot(a, b)), 1.0, tol); }

// ---- Algebra, at compile time ----------------------------------------------------------------------------------------
constexpr q i{0, 1, 0, 0}, j{0, 0, 1, 0}, k{0, 0, 0, 1}, one{};
static_assert(i * i == -one && j * j == -one && k * k == -one && i * j * k == -one);  // Hamilton's rule
static_assert(i * j == k && j * k == i && k * i == j && j * i == -k);
static_assert(one == q{1, 0, 0, 0} && g::conjugate(q{1, 2, 3, 4}) == q{1, -2, -3, -4} && g::squared_norm(q{1, 2, 3, 4}) == 30.0);
static_assert(q{1, 1, -1, 1} * g::inverse(q{1, 1, -1, 1}) == one && g::inverse(q{1, 1, -1, 1}) * q{1, 1, -1, 1} == one);  // exact: |q|² = 4
static_assert(g::as_vector(q{1, 2, 3, 4}) == la::fixed_vector<double, 4>{{1, 2, 3, 4}} && g::from_vector(g::as_vector(q{1, 2, 3, 4})) == q{1, 2, 3, 4});
static_assert(2.0 * q{1, 2, 3, 4} == q{1, 2, 3, 4} + q{1, 2, 3, 4} && q{1, 2, 3, 4} - q{1, 2, 3, 4} == q{0, 0, 0, 0});
static_assert(q{1, 2, 3, 4}.vector() == v3{{2, 3, 4}});

// A quarter turn about z takes x to y; the matrix agrees
constexpr auto qz = g::from_axis_angle(v3{{0, 0, 1}}, pi / 2);
static_assert(near_all(g::rotate(qz, v3{{1, 0, 0}}), v3{{0, 1, 0}}, 1e-15));
static_assert(near_all(g::to_rotation_matrix(qz), g::rotation_z(pi / 2), 1e-15));
static_assert(near_all(g::to_euler(g::from_euler(0.1, -0.4, 2.5)), v3{{0.1, -0.4, 2.5}}, 1e-14));
static_assert(noexcept(g::rotate(qz, v3{})) && noexcept(g::slerp(qz, one, 0.5)) && std::is_trivially_copyable_v<q> && sizeof(q) == 4 * sizeof(double));

TEST(GeometryQuaternionRotation, MatchesTheMatrixAndTheAxisRotations)
{
    for (const double t : {-2.9, -0.7, 0.0, 0.3, 1.9, pi}) {
        EXPECT_TRUE(near_all(g::to_rotation_matrix(g::from_axis_angle(v3{{1, 0, 0}}, t)), g::rotation_x(t), 1e-15));
        EXPECT_TRUE(near_all(g::to_rotation_matrix(g::from_axis_angle(v3{{0, 1, 0}}, t)), g::rotation_y(t), 1e-15));
        EXPECT_TRUE(near_all(g::to_rotation_matrix(g::from_axis_angle(v3{{0, 0, 1}}, t)), g::rotation_z(t), 1e-15));
    }
    const q r = g::normalised(q{0.3, -0.5, 0.7, 0.2});
    const v3 v{{1.5, -2.0, 0.25}};
    EXPECT_TRUE(near_all(g::rotate(r, v), g::to_rotation_matrix(r) * v, 1e-14));
    EXPECT_TRUE(near_all(g::rotate(r * qz, v), g::rotate(r, g::rotate(qz, v)), 1e-14));  // a b: b first
    const auto rm = g::to_rotation_matrix(r);
    EXPECT_TRUE(near_all(la::transpose(rm) * rm, la::fixed_matrix<double, 3, 3>::identity(), 1e-15));
    EXPECT_NEAR(la::determinant(rm), 1.0, 1e-15);
}

TEST(GeometryQuaternionConversions, EulerIsZYXBodyToWorld)
{
    const double roll = 0.3, pitch = -1.1, yaw = 2.2;
    EXPECT_TRUE(near_all(g::to_rotation_matrix(g::from_euler(roll, pitch, yaw)), g::rotation_z(yaw) * g::rotation_y(pitch) * g::rotation_x(roll), 1e-15));
    // Gimbal lock: pitch +90 degrees; the angles differ but the rotation is the same
    const q locked = g::from_euler(0.4, pi / 2, -0.2);
    const auto e = g::to_euler(locked);
    EXPECT_EQ(e[0], 0.0);
    EXPECT_NEAR(e[1], pi / 2, 1e-15);
    EXPECT_NEAR(e[2], -0.6, 1e-14);  // yaw - roll
    EXPECT_TRUE(same_rotation(g::from_euler(e[0], e[1], e[2]), locked, 1e-14));
    const q down = g::from_euler(0.4, -pi / 2, -0.2);
    const auto f = g::to_euler(down);
    EXPECT_NEAR(f[1], -pi / 2, 1e-15);
    EXPECT_NEAR(f[2], 0.2, 1e-14);  // yaw + roll
    EXPECT_TRUE(same_rotation(g::from_euler(f[0], f[1], f[2]), down, 1e-14));
    // Near the lock, the rotation still comes back
    const q near_lock = g::from_euler(0.4, pi / 2 - 1e-7, -0.2);
    const auto n = g::to_euler(near_lock);
    EXPECT_TRUE(same_rotation(g::from_euler(n[0], n[1], n[2]), near_lock, 1e-14));
}

TEST(GeometryQuaternionConversions, RoundTripEverywhereIncludingTheHardCases)
{
    // Every Shepperd branch: small angles, half turns about each axis, and a generic rotation
    for (const v3 rv : {v3{{0, 0, 0}}, v3{{1e-9, -2e-9, 5e-10}}, v3{{1e-5, 0, 0}}, v3{{pi, 0, 0}}, v3{{0, pi, 0}}, v3{{0, 0, pi}},
                        v3{{0.0, 3.0, 0.5}}, v3{{-1.2, 0.4, 2.0}}}) {
        const q r = g::from_rotation_vector(rv);
        EXPECT_NEAR(g::norm(r), 1.0, 1e-15);
        EXPECT_TRUE(same_rotation(g::from_rotation_matrix(g::to_rotation_matrix(r)), r, 1e-14));
        EXPECT_GE(g::from_rotation_matrix(g::to_rotation_matrix(r)).w, 0.0);
        if (la::norm(rv) < pi - 1e-9) {
            EXPECT_TRUE(near_all(g::to_rotation_vector(r), rv, 1e-14 * (1 + la::norm(rv))));
        }
        EXPECT_TRUE(near_all(g::rotate(r, v3{{0.5, -1, 2}}), g::to_rotation_matrix(r) * v3{{0.5, -1, 2}}, 1e-14));
    }
    // The logarithm chooses the short way: -q is the same rotation, and the same vector
    const q r = g::from_rotation_vector(v3{{0.3, -0.2, 0.9}});
    EXPECT_TRUE(near_all(g::to_rotation_vector(-r), g::to_rotation_vector(r), 1e-15));
    // The series and the closed form meet at the switch: either side is sin(θ/2) to rounding
    const double edge = std::sqrt(1e-8);
    for (const double t : {edge * (1 - 1e-12), edge * (1 + 1e-12), 1e-6, 1e-12}) {
        EXPECT_NEAR(g::from_rotation_vector(v3{{t, 0, 0}}).x, std::sin(t / 2), 2e-16 * std::sin(t / 2));
        EXPECT_NEAR(g::to_rotation_vector(g::from_rotation_vector(v3{{t, 0, 0}}))[0], t, 4e-16 * t);
    }
}

TEST(GeometryQuaternionInterpolation, SlerpFollowsTheGreatCircleAtConstantSpeed)
{
    const q a = g::from_euler(0.1, 0.2, 0.3), b = g::from_euler(-0.5, 0.9, 2.0);
    const double total = g::angle_between(a, b);
    EXPECT_TRUE(same_rotation(g::slerp(a, b, 0.0), a, 1e-15));
    EXPECT_TRUE(same_rotation(g::slerp(a, b, 1.0), b, 1e-15));
    for (const double t : {0.25, 0.5, 0.8}) {
        EXPECT_NEAR(g::angle_between(a, g::slerp(a, b, t)), t * total, 1e-13);
        EXPECT_NEAR(g::angle_between(g::slerp(a, b, t), b), (1 - t) * total, 1e-13);
    }
    // The shorter arc even when b is given with the opposite sign
    EXPECT_TRUE(same_rotation(g::slerp(a, -b, 0.5), g::slerp(a, b, 0.5), 1e-14));
    EXPECT_NEAR(g::angle_between(one, g::power(qz, 0.5)), pi / 4, 1e-15);
}

TEST(GeometryQuaternionIntegration, ConstantRatesTurnByRateTimesTime)
{
    // 100 steps of 0.01 s at 0.5 rad/s about the body z axis of a pitched platform: 0.5 rad about its own z
    const q start = g::from_euler(0.0, 0.3, 0.0);
    q att = start;
    for (int s = 0; s < 100; ++s) att = g::integrate(att, v3{{0, 0, 0.5}}, 0.01);
    EXPECT_TRUE(same_rotation(att, start * g::from_axis_angle(v3{{0, 0, 1}}, 0.5), 1e-14));
    EXPECT_NEAR(g::norm(att), 1.0, 1e-14);
}

TEST(GeometryQuaternionDerivatives, DualsGiveTheJacobianOfARotationInTheQuaternion)
{
    // d rotate(q, v) / d q, through duals and against central differences; and finite through the series at zero
    const v3 v{{1.5, -2.0, 0.25}};
    const auto f = [&](const auto& s) {
        using T = typename std::remove_cvref_t<decltype(s)>::value_type;
        return g::rotate(g::from_vector(s), la::element_cast<T>(v));
    };
    const auto qv = g::as_vector(g::normalised(q{0.3, -0.5, 0.7, 0.2}));
    EXPECT_TRUE(near_all(m::jacobian(f, qv), m::jacobian_fd(f, qv, 1e-6), 1e-8));
    const auto expj = m::jacobian([](const auto& r) { return g::as_vector(g::from_rotation_vector(r)); }, v3{});
    EXPECT_TRUE(near_all(expj, la::fixed_matrix<double, 4, 3>{{0, 0, 0, 0.5, 0, 0, 0, 0.5, 0, 0, 0, 0.5}}, 1e-15));
    // In a chain: a known rotation is a linear map
    const auto chained = m::chain(m::linear(g::to_rotation_matrix(qz)), m::by_duals([](const auto& p) { return p * p[0]; }))(v);
    EXPECT_TRUE(near_all(chained.value, g::rotate(qz, v * v[0]), 1e-14));
}

TEST(GeometryQuaternionDerivatives, AttitudeJacobianOfAPlatformMountedSensorComesFromByDuals)
{
    // State (q, p): the platform's attitude and a target's position in the world. The sensor sees the target in the
    // body frame, then measures range and bearing. by_duals of each piece, chained, gives d(range, bearing) / d(q, p).
    using v7 = la::fixed_vector<double, 7>;
    const auto to_body = m::by_duals([](const auto& s) {
        using T = typename std::remove_cvref_t<decltype(s)>::value_type;
        const g::quaternion<T> att{s[0], s[1], s[2], s[3]};
        return g::rotate(g::conjugate(att), la::fixed_vector<T, 3>{{s[4], s[5], s[6]}});
    });
    const auto range_bearing = m::by_duals([](const auto& b) { return la::make_vector(m::op::hypot(b[0], b[1]), m::op::atan2(b[1], b[0])); });
    const auto h = m::chain(range_bearing, to_body);
    const auto fused = [](const auto& s) {
        using T = typename std::remove_cvref_t<decltype(s)>::value_type;
        const auto b = g::rotate(g::conjugate(g::quaternion<T>{s[0], s[1], s[2], s[3]}), la::fixed_vector<T, 3>{{s[4], s[5], s[6]}});
        return la::make_vector(m::op::hypot(b[0], b[1]), m::op::atan2(b[1], b[0]));
    };
    const auto att = g::from_euler(0.05, -0.1, 0.7);
    const v7 x{{att.w, att.x, att.y, att.z, 300.0, 400.0, 20.0}};
    const auto got = h(x);
    EXPECT_TRUE(near_all(got.value, fused(x), 1e-12));
    EXPECT_TRUE(near_all(got.jacobian, m::linearise(fused, x).jacobian, 1e-12));
    EXPECT_TRUE(near_all(got.jacobian, m::jacobian_fd(fused, x, 1e-6), 1e-6));
    // A yaw of the platform turns the bearing one for one: d bearing / d yaw = -1, through dq / d yaw
    const auto dq = m::jacobian([](const auto& e) { return g::as_vector(g::from_euler(e[0], e[1], e[2])); }, v3{{0.05, -0.1, 0.7}});
    const auto dbearing_dyaw = la::block<1, 0, 1, 4>(got.jacobian) * la::block<0, 2, 4, 1>(dq);
    EXPECT_NEAR(dbearing_dyaw(0, 0), -1.0, 5e-3);  // exact only for a level platform; this one is pitched and rolled
}

TEST(GeometryQuaternionFloat, WorksInSinglePrecision)
{
    const auto r = g::from_axis_angle(la::fixed_vector<float, 3>{{0, 0, 1}}, 0.5f);
    const auto back = g::to_rotation_vector(r);
    EXPECT_NEAR(back[2], 0.5f, 1e-6f);
    EXPECT_NEAR(g::norm(g::from_euler(0.1f, 0.2f, 0.3f)), 1.0f, 1e-6f);
}

} // namespace
