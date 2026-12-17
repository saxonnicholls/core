//
//  coordinates_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/geometry/coordinates.hpp>: polar, spherical and radar-face coordinates against Stone
//  Soup's formulas (cart2pol, cart2sphere, cart2az_el_rg), their inverses and round trips, the zero angles at the
//  origin and on the poles, the edge of the radar face, the rotations' orthogonality and known values, and
//  sensor_rotation and sensor_axes against Stone Soup 1.9.1's build_rotation_matrix and build_rotation_matrix_xyz.
//

#include <snicholls/core/geometry/coordinates.hpp>

#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/math/autodiff.hpp>
#include <snicholls/core/stats/random.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <numbers>
#include <utility>

namespace {

namespace geo = snicholls::geometry;
namespace la = snicholls::linalg;
using m33 = la::fixed_matrix<double, 3, 3>;
constexpr double pi = std::numbers::pi;

static_assert(noexcept(geo::cart_to_polar(1.0, 2.0)) && noexcept(geo::cart_to_sphere(1.0, 2.0, 3.0)) && noexcept(geo::cart_to_az_el_range(1.0f, 2.0f, 3.0f)));
static_assert(noexcept(geo::sensor_rotation(1.0, 2.0, 3.0)) && noexcept(geo::rotation_2d(1.0L)) && noexcept(geo::az_el_range_to_cart(1.0, 2.0, 3.0)));

// Constant evaluation
static_assert(geo::cart_to_polar(3.0, 4.0)[0] == 5.0);
static_assert(geo::cart_to_polar(0.0, 0.0) == la::make_vector(0.0, 0.0));
static_assert(geo::cart_to_sphere(0.0, 0.0, 0.0) == la::make_vector(0.0, 0.0, 0.0));
static_assert(geo::cart_to_sphere(1.0, 2.0, 2.0)[0] == 3.0);
static_assert(geo::cart_to_az_el_range(0.0, 0.0, 5.0) == la::make_vector(0.0, 0.0, 5.0));
static_assert(geo::rotation_x(0.0) == m33::identity() && geo::rotation_y(0.0) == m33::identity() && geo::rotation_z(0.0) == m33::identity());
static_assert(geo::sensor_rotation(0.0, 0.0, 0.0) == m33::identity() && geo::sensor_axes(0.0, 0.0, 0.0) == m33::identity());
static_assert(noexcept(geo::sensor_axes(1.0, 2.0, 3.0)));
static_assert(geo::polar_to_cart(2.0, 0.0) == la::make_vector(2.0, 0.0));
constexpr auto rz = geo::rotation_z(pi / 2);
static_assert(rz(0, 1) == -1.0 && rz(1, 0) == 1.0 && rz(0, 0) < 1e-15 && rz(0, 0) > -1e-15);

template <std::size_t R, std::size_t C>
void expect_near(const la::fixed_matrix<double, R, C>& a, const la::fixed_matrix<double, R, C>& b, double tol)
{
    for (std::size_t i = 0; i < R; ++i)
        for (std::size_t j = 0; j < C; ++j)
            EXPECT_NEAR(a(i, j), b(i, j), tol) << "(" << i << ", " << j << ")";
}

void expect_rotation(const m33& r)
{
    expect_near(r * la::transpose(r), m33::identity(), 1e-15);
    EXPECT_NEAR(la::determinant(r), 1.0, 1e-15);
}

TEST(GeometryCoordinatesPolar, IsHypotAndAtan2)
{
    const auto p = geo::cart_to_polar(3.0, 4.0);
    EXPECT_EQ(p[0], 5.0);
    EXPECT_DOUBLE_EQ(p[1], std::atan2(4.0, 3.0));
    EXPECT_DOUBLE_EQ(geo::cart_to_polar(-1.0, 0.0)[1], pi);
    EXPECT_DOUBLE_EQ(geo::cart_to_polar(0.0, -2.0)[1], -pi / 2);
    EXPECT_DOUBLE_EQ(geo::cart_to_polar(-1.0, -1.0)[1], -0.75 * pi);
    EXPECT_EQ(geo::cart_to_polar(0.0, 0.0), la::make_vector(0.0, 0.0));
}

TEST(GeometryCoordinatesPolar, RoundTrips)
{
    for (double x = -5; x <= 5; x += 1.25)
        for (double y = -5; y <= 5; y += 1.25) {
            const auto p = geo::cart_to_polar(x, y);
            const auto c = geo::polar_to_cart(p[0], p[1]);
            EXPECT_NEAR(c[0], x, 1e-14);
            EXPECT_NEAR(c[1], y, 1e-14);
        }
    const auto c = geo::polar_to_cart(2.0, pi / 2);
    EXPECT_NEAR(c[0], 0.0, 1e-15);
    EXPECT_DOUBLE_EQ(c[1], 2.0);
    EXPECT_EQ(geo::polar_to_cart(0.0, 1.0), la::make_vector(0.0, 0.0));
}

TEST(GeometryCoordinatesSphere, IsStoneSoupCart2Sphere)
{
    const auto s = geo::cart_to_sphere(1.0, 2.0, 2.0);
    EXPECT_EQ(s[0], 3.0);
    EXPECT_DOUBLE_EQ(s[1], std::atan2(2.0, 1.0));
    EXPECT_DOUBLE_EQ(s[2], std::asin(2.0 / 3.0));
    const auto below = geo::cart_to_sphere(-3.0, 0.0, -4.0);
    EXPECT_EQ(below[0], 5.0);
    EXPECT_DOUBLE_EQ(below[1], pi);
    EXPECT_DOUBLE_EQ(below[2], std::asin(-0.8));
}

TEST(GeometryCoordinatesSphere, OriginAndPolesHaveZeroBearing)
{
    EXPECT_EQ(geo::cart_to_sphere(0.0, 0.0, 0.0), la::make_vector(0.0, 0.0, 0.0));
    const auto up = geo::cart_to_sphere(0.0, 0.0, 5.0);
    EXPECT_EQ(up[0], 5.0);
    EXPECT_EQ(up[1], 0.0);
    EXPECT_DOUBLE_EQ(up[2], pi / 2);
    const auto down = geo::cart_to_sphere(0.0, 0.0, -2.0);
    EXPECT_EQ(down[1], 0.0);
    EXPECT_DOUBLE_EQ(down[2], -pi / 2);
}

TEST(GeometryCoordinatesSphere, RoundTripsAndAnglesAgree)
{
    for (double x = -3; x <= 3; x += 1.5)
        for (double y = -3; y <= 3; y += 1.5)
            for (double z = -3; z <= 3; z += 1.5) {
                const auto s = geo::cart_to_sphere(x, y, z);
                const auto c = geo::sphere_to_cart(s[0], s[1], s[2]);
                EXPECT_NEAR(c[0], x, 1e-14);
                EXPECT_NEAR(c[1], y, 1e-14);
                EXPECT_NEAR(c[2], z, 1e-14);
                const auto a = geo::cart_to_angles(x, y, z);
                EXPECT_EQ(a[0], s[1]);
                EXPECT_EQ(a[1], s[2]);
            }
    EXPECT_EQ(geo::cart_to_angles(0.0, 0.0, 0.0), la::make_vector(0.0, 0.0));
    const auto c = geo::sphere_to_cart(2.0, 0.0, pi / 2);
    EXPECT_NEAR(c[0], 0.0, 1e-15);
    EXPECT_DOUBLE_EQ(c[2], 2.0);
}

TEST(GeometryCoordinatesAzElRange, BoresightIsZ)
{
    EXPECT_EQ(geo::cart_to_az_el_range(0.0, 0.0, 5.0), la::make_vector(0.0, 0.0, 5.0));
    const auto a = geo::cart_to_az_el_range(3.0, 0.0, 4.0);
    EXPECT_DOUBLE_EQ(a[0], std::asin(0.6));
    EXPECT_EQ(a[1], 0.0);
    EXPECT_EQ(a[2], 5.0);
    const auto b = geo::cart_to_az_el_range(0.0, -3.0, 4.0);
    EXPECT_EQ(b[0], 0.0);
    EXPECT_DOUBLE_EQ(b[1], std::asin(-0.6));
    EXPECT_EQ(geo::cart_to_az_el_range(0.0, 0.0, 0.0), la::make_vector(0.0, 0.0, 0.0));
}

TEST(GeometryCoordinatesAzElRange, RoundTripsInFrontOfTheFace)
{
    for (double x = -2; x <= 2; x += 1)
        for (double y = -2; y <= 2; y += 1)
            for (double z = 0.5; z <= 3; z += 1.25) {
                const auto a = geo::cart_to_az_el_range(x, y, z);
                const auto c = geo::az_el_range_to_cart(a[0], a[1], a[2]);
                EXPECT_NEAR(c[0], x, 1e-14);
                EXPECT_NEAR(c[1], y, 1e-14);
                EXPECT_NEAR(c[2], z, 1e-14);
            }
}

TEST(GeometryCoordinatesAzElRange, ImpossibleAnglesMapToTheFaceEdge)
{
    const auto c = geo::az_el_range_to_cart(1.2, 1.2, 10.0);   // sin^2 1.2 * 2 = 1.74 > 1
    EXPECT_EQ(c[2], 0.0);
    EXPECT_FALSE(std::isnan(c[0]) || std::isnan(c[1]) || std::isnan(c[2]));
    EXPECT_DOUBLE_EQ(c[0], 10 * std::sin(1.2));
    const auto edge = geo::az_el_range_to_cart(pi / 2, 0.0, 3.0);
    EXPECT_DOUBLE_EQ(edge[0], 3.0);
    EXPECT_NEAR(edge[2], 0.0, 1e-7);
}

TEST(GeometryCoordinatesRotation, AxisRotationsHaveTheDocumentedSigns)
{
    const double t = 0.7, c = std::cos(t), s = std::sin(t);
    expect_near(geo::rotation_x(t), m33{{1, 0, 0, 0, c, -s, 0, s, c}}, 1e-16);
    expect_near(geo::rotation_y(t), m33{{c, 0, s, 0, 1, 0, -s, 0, c}}, 1e-16);
    expect_near(geo::rotation_z(t), m33{{c, -s, 0, s, c, 0, 0, 0, 1}}, 1e-16);
    expect_near(geo::rotation_2d(t), la::fixed_matrix<double, 2, 2>{{c, -s, s, c}}, 1e-16);
    // Anticlockwise: x goes to y about z, y to z about x, z to x about y
    expect_near(geo::rotation_z(pi / 2) * la::make_vector(1.0, 0.0, 0.0), la::make_vector(0.0, 1.0, 0.0), 1e-15);
    expect_near(geo::rotation_x(pi / 2) * la::make_vector(0.0, 1.0, 0.0), la::make_vector(0.0, 0.0, 1.0), 1e-15);
    expect_near(geo::rotation_y(pi / 2) * la::make_vector(0.0, 0.0, 1.0), la::make_vector(1.0, 0.0, 0.0), 1e-15);
    expect_near(geo::rotation_2d(pi / 2) * la::make_vector(1.0, 0.0), la::make_vector(0.0, 1.0), 1e-15);
}

TEST(GeometryCoordinatesRotation, AreOrthogonalWithDeterminantOne)
{
    for (double t = -4; t <= 4; t += 0.37) {
        expect_rotation(geo::rotation_x(t));
        expect_rotation(geo::rotation_y(t));
        expect_rotation(geo::rotation_z(t));
        expect_rotation(geo::sensor_rotation(t, 0.5 * t, -0.3 * t));
        const auto r2 = geo::rotation_2d(t);
        expect_near(r2 * la::transpose(r2), la::fixed_matrix<double, 2, 2>::identity(), 1e-15);
    }
}

TEST(GeometryCoordinatesRotation, SensorRotationIsStoneSoupBuildRotationMatrix)
{
    // Stone Soup 1.9.1, build_rotation_matrix([[roll], [pitch], [yaw]]) = rotx(-roll) @ roty(pitch) @ rotz(-yaw), and
    // build_rotation_matrix_xyz = rotz(-yaw) @ roty(pitch) @ rotx(-roll), computed by stonesoup itself. Before 0.39.1
    // sensor_rotation computed the second (stone-soup's port found it: they differ once roll or pitch is non-zero)
    struct reference {
        double roll, pitch, yaw;
        m33 build, xyz;
    };
    const reference refs[] = {
        {0.1, 0.2, 0.3,
         {{0.9362933635841992, 0.28962947762551555, 0.19866933079506122, -0.31299182578546797, 0.9447024859948943, 0.09784339500725571,
           -0.1593450793079779, -0.1537919979889642, 0.975170327201816}},
         {{0.9362933635841992, 0.2750958473182437, 0.21835066314633444, -0.28962947762551555, 0.9564250858492325, 0.03695701352462508,
           -0.19866933079506122, -0.09784339500725571, 0.975170327201816}}},
        {-0.7, 1.1, 2.9,
         {{-0.44042285777834944, 0.10852256778513349, 0.8912073600614354, -0.7404456911169903, -0.605269179928903, -0.2922146442847723,
           0.5077084644287848, -0.7885886583698212, 0.34692944965489897}},
         {{-0.44042285777834944, -0.37446973059225236, -0.8159657635075861, -0.10852256778513349, -0.8799903536605899, 0.4624281887446214,
           -0.8912073600614354, 0.2922146442847723, 0.34692944965489897}}},
        {0.4, -1.3, -2.2,
         {{-0.15742335951006595, -0.2162718409689317, -0.963558185417193, 0.5238528565150984, -0.8454152911385808, 0.10416895041249259,
           -0.8371356345309501, -0.48836408171872936, 0.24638273698756985}},
         {{-0.15742335951006595, -0.9654961461845608, 0.2074489758550898, 0.2162718409689317, -0.2386755569234537, -0.9467103407754605,
           0.963558185417193, -0.10416895041249259, 0.24638273698756985}}},
    };
    for (const reference& r : refs) {
        expect_near(geo::sensor_rotation(r.roll, r.pitch, r.yaw), r.build, 1e-15);
        expect_near(geo::sensor_axes(r.roll, r.pitch, r.yaw), r.xyz, 1e-15);
        expect_near(geo::sensor_rotation(r.roll, r.pitch, r.yaw), geo::rotation_x(-r.roll) * geo::rotation_y(r.pitch) * geo::rotation_z(-r.yaw), 1e-16);
        expect_near(geo::sensor_axes(r.roll, r.pitch, r.yaw), geo::rotation_z(-r.yaw) * geo::rotation_y(r.pitch) * geo::rotation_x(-r.roll), 1e-16);
        EXPECT_GT(la::norm(geo::sensor_rotation(r.roll, r.pitch, r.yaw) - geo::sensor_axes(r.roll, r.pitch, r.yaw)), 0.05);   // not the same
    }
    // A sensor yawed 90 degrees sees the world's y axis ahead, along its own x
    expect_near(geo::sensor_rotation(0.0, 0.0, pi / 2) * la::make_vector(0.0, 1.0, 0.0), la::make_vector(1.0, 0.0, 0.0), 1e-15);
}

TEST(GeometryCoordinatesRotation, SensorAxesAndSensorRotationAgreeOnYawAlone)
{
    for (double yaw = -3.1; yaw <= 3.1; yaw += 0.29) {
        EXPECT_EQ(geo::sensor_rotation(0.0, 0.0, yaw), geo::rotation_z(-yaw));
        EXPECT_EQ(geo::sensor_axes(0.0, 0.0, yaw), geo::rotation_z(-yaw));
        expect_rotation(geo::sensor_axes(yaw, -0.4 * yaw, 0.7 * yaw));
    }
}

TEST(GeometryCoordinatesFloat, WorksInFloat)
{
    const auto p = geo::cart_to_polar(3.0f, 4.0f);
    EXPECT_FLOAT_EQ(p[0], 5.0f);
    const auto s = geo::cart_to_sphere(1.0f, 2.0f, 2.0f);
    EXPECT_FLOAT_EQ(s[0], 3.0f);
    EXPECT_NEAR(la::determinant(geo::sensor_rotation(0.1f, 0.2f, 0.3f)), 1.0f, 1e-6f);
}

// ---- Jacobians, three ways: closed form, dual numbers, central differences --------------------------------------------
namespace sm = snicholls::math;
using m22 = la::fixed_matrix<double, 2, 2>;

template <std::size_t R, std::size_t C>
double max_abs(const la::fixed_matrix<double, R, C>& a)
{
    double m = 0;
    for (double e : a.elements) m = std::fabs(e) > m ? std::fabs(e) : m;
    return m;
}

constexpr auto polar_f = [](const auto& v) { return geo::cart_to_polar(v[0], v[1]); };
constexpr auto polar_inv_f = [](const auto& v) { return geo::polar_to_cart(v[0], v[1]); };
constexpr auto sphere_f = [](const auto& v) { return geo::cart_to_sphere(v[0], v[1], v[2]); };
constexpr auto sphere_inv_f = [](const auto& v) { return geo::sphere_to_cart(v[0], v[1], v[2]); };

// at compile time, the closed form equals the dual Jacobian
constexpr auto jp = geo::polar_to_cart_jacobian(2.0, 0.6);
static_assert(sm::jacobian(polar_inv_f, la::make_vector(2.0, 0.6)) == jp);
static_assert(noexcept(geo::cart_to_sphere_jacobian(1.0, 2.0, 3.0)) && noexcept(geo::polar_to_cart_covariance(1.0, 2.0, m22{})));

TEST(GeometryCoordinatesJacobian, ClosedFormDualAndDifferencesAgreeAtRandomPoints)
{
    snicholls::stats::wyrand rng(29);
    const auto u = [&](double lo, double hi) { return lo + (hi - lo) * snicholls::stats::uniform_real(rng); };
    for (int k = 0; k < 200; ++k) {
        const auto xy = la::make_vector(u(-100, 100), u(-100, 100));
        const auto rb = la::make_vector(u(0.1, 100), u(-pi, pi));
        const auto xyz = la::make_vector(u(-100, 100), u(-100, 100), u(-100, 100));
        const auto rbe = la::make_vector(u(0.1, 100), u(-pi, pi), u(-1.5, 1.5));

        const auto c1 = geo::cart_to_polar_jacobian(xy[0], xy[1]);
        EXPECT_LE(max_abs(c1 - sm::jacobian(polar_f, xy)), 1e-15 * (1 + max_abs(c1)));
        EXPECT_LE(max_abs(c1 - sm::jacobian_fd(polar_f, xy, 1e-5)), 1e-7);

        const auto c2 = geo::polar_to_cart_jacobian(rb[0], rb[1]);
        EXPECT_LE(max_abs(c2 - sm::jacobian(polar_inv_f, rb)), 1e-13);
        EXPECT_LE(max_abs(c2 - sm::jacobian_fd(polar_inv_f, rb, 1e-5)), 1e-6);

        const auto c3 = geo::cart_to_sphere_jacobian(xyz[0], xyz[1], xyz[2]);
        EXPECT_LE(max_abs(c3 - sm::jacobian(sphere_f, xyz)), 1e-15 * (1 + max_abs(c3)));
        EXPECT_LE(max_abs(c3 - sm::jacobian_fd(sphere_f, xyz, 1e-5)), 1e-7);

        const auto c4 = geo::sphere_to_cart_jacobian(rbe[0], rbe[1], rbe[2]);
        EXPECT_LE(max_abs(c4 - sm::jacobian(sphere_inv_f, rbe)), 1e-13);
        EXPECT_LE(max_abs(c4 - sm::jacobian_fd(sphere_inv_f, rbe, 1e-5)), 1e-6);
    }
}

TEST(GeometryCoordinatesJacobian, PairsAreInversesAndZeroAtTheOriginAndAxis)
{
    const auto c = geo::polar_to_cart(5.0, 0.9);
    const auto prod = geo::cart_to_polar_jacobian(c[0], c[1]) * geo::polar_to_cart_jacobian(5.0, 0.9);
    EXPECT_LE(max_abs(prod - m22::identity()), 1e-15);
    const auto s = geo::sphere_to_cart(3.0, -2.0, 0.7);
    EXPECT_LE(max_abs(geo::cart_to_sphere_jacobian(s[0], s[1], s[2]) * geo::sphere_to_cart_jacobian(3.0, -2.0, 0.7) - m33::identity()), 1e-15);
    EXPECT_EQ(geo::cart_to_polar_jacobian(0.0, 0.0), m22{});
    EXPECT_EQ(geo::cart_to_sphere_jacobian(0.0, 0.0, 0.0), m33{});
    // on the z axis the range row stays, the angle rows are zero
    const auto axis = geo::cart_to_sphere_jacobian(0.0, 0.0, 2.0);
    EXPECT_EQ(axis(0, 2), 1.0);
    EXPECT_EQ(axis(1, 0), 0.0);
    EXPECT_EQ(axis(2, 2), 0.0);
}

TEST(GeometryCoordinatesCovariance, IsTheSandwichOfTheJacobian)
{
    const m22 p{{4.0, 0.1, 0.1, 1e-4}};
    EXPECT_EQ(geo::polar_to_cart_covariance(100.0, 0.3, p), la::sandwich(geo::polar_to_cart_jacobian(100.0, 0.3), p));
    EXPECT_EQ(geo::cart_to_polar_covariance(3.0, -4.0, p), la::sandwich(geo::cart_to_polar_jacobian(3.0, -4.0), p));
    const m33 q{{1.0, 0.0, 0.0, 0.0, 2e-4, 0.0, 0.0, 0.0, 3e-4}};
    EXPECT_EQ(geo::sphere_to_cart_covariance(10.0, 0.5, -0.2, q), la::sandwich(geo::sphere_to_cart_jacobian(10.0, 0.5, -0.2), q));
    EXPECT_EQ(geo::cart_to_sphere_covariance(1.0, 2.0, 3.0, q), la::sandwich(geo::cart_to_sphere_jacobian(1.0, 2.0, 3.0), q));
    // range variance is unchanged along the line of sight, cross-range grows with r²
    const auto pc = geo::polar_to_cart_covariance(100.0, 0.0, m22{{4.0, 0.0, 0.0, 1e-4}});
    EXPECT_DOUBLE_EQ(pc(0, 0), 4.0);
    EXPECT_DOUBLE_EQ(pc(1, 1), 1.0);
}

TEST(GeometryCoordinatesDual, ConversionsInDualKeepTheDoubleValues)
{
    const auto x = sm::seed(la::make_vector(3.0, 4.0, 12.0));
    const auto s = geo::cart_to_sphere(x[0], x[1], x[2]);
    const auto d = geo::cart_to_sphere(3.0, 4.0, 12.0);
    for (std::size_t i = 0; i < 3; ++i)
        EXPECT_EQ(s[i].v, d[i]);
    const auto o = geo::cart_to_polar(sm::dual<double, 1>(0.0), sm::dual<double, 1>(0.0));
    EXPECT_EQ(o[1].v, 0.0);
}


// The modified-polar state
using v4 = la::fixed_vector<double, 4>;
using m44 = la::fixed_matrix<double, 4, 4>;
static_assert(noexcept(geo::cart_to_modified_polar(v4{})) && noexcept(geo::modified_polar_to_cart(v4{{0, 0, 0, 1}})));
static_assert(geo::cart_to_modified_polar(v4{{3, 0, 4, 0}})[3] == 0.2 && geo::cart_to_modified_polar(v4{{3, 0, 4, 0}})[1] == 0);
static_assert(geo::cart_to_modified_polar(v4{{0, 1, 0, 1}}) == v4{});
static_assert(geo::modified_polar_to_cart(v4{{0, 0, 0, 0.5}}) == v4{{2, 0, 0, 0}});
// at compile time, the generated Jacobian (one dual pass)
static_assert(geo::cart_to_modified_polar_jacobian(v4{{2, 0, 0, 0}})(3, 0) == -0.25);   // ∂(1/r)/∂x = -x / r³

TEST(GeometryCoordinatesModifiedPolar, IsBearingRateAndRelativeRangeRate)
{
    // a target 5 out at atan2(4, 3), closing radially at 1 and crossing at 2
    const double ux = 0.6, uy = 0.8;
    const v4 s{{3, -1 * ux - 2 * uy, 4, -1 * uy + 2 * ux}};
    const v4 m = geo::cart_to_modified_polar(s);
    EXPECT_DOUBLE_EQ(m[0], std::atan2(4.0, 3.0));
    EXPECT_NEAR(m[1], 2.0 / 5, 1e-15);    // tangential speed over range
    EXPECT_NEAR(m[2], -1.0 / 5, 1e-15);   // range rate over range
    EXPECT_DOUBLE_EQ(m[3], 1.0 / 5);
}

TEST(GeometryCoordinatesModifiedPolar, RoundTripsAndItsJacobiansAreInversesAndDifferences)
{
    snicholls::stats::wyrand g(48);
    const auto u = [&g](double lo, double hi) { return lo + (hi - lo) * static_cast<double>(g() >> 11) * 0x1p-53; };
    for (int i = 0; i < 200; ++i) {
        const v4 s{{u(-5e3, 5e3), u(-30, 30), u(-5e3, 5e3), u(-30, 30)}};
        const v4 m = geo::cart_to_modified_polar(s);
        EXPECT_LE(la::norm(geo::modified_polar_to_cart(m) - s), 1e-9 * (1 + la::norm(s)));
        const m44 j = geo::cart_to_modified_polar_jacobian(s), k = geo::modified_polar_to_cart_jacobian(m);
        const m44 jk = j * k;
        for (std::size_t r = 0; r < 4; ++r)
            for (std::size_t c = 0; c < 4; ++c) EXPECT_NEAR(jk(r, c), r == c ? 1.0 : 0.0, 1e-9);
        const auto f = [](const auto& v) { return geo::cart_to_modified_polar(v); };
        const m44 fd = sm::jacobian_fd(f, s, 1e-4);
        for (std::size_t e = 0; e < 16; ++e) EXPECT_NEAR(j.elements[e], fd.elements[e], 1e-7 * (1 + std::fabs(j.elements[e])));
    }
}

TEST(GeometryCoordinatesModifiedPolar, IsZeroAtTheOrigin)
{
    EXPECT_EQ(geo::cart_to_modified_polar(v4{{0, 3, 0, 4}}), v4{});
    EXPECT_EQ(geo::cart_to_modified_polar_jacobian(v4{{0, 3, 0, 4}}), m44{});
}

} // namespace
