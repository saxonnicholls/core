//
//  quaternion_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/geometry/quaternion.hpp>: a platform's attitude from Euler angles, a sensor mounted on
//  it, a point turned into the world, the attitude integrated from body rates, interpolated by slerp, and the Jacobian
//  of a rotation with respect to the quaternion through dual numbers. Exits non-zero if any figure is not the one
//  documented.
//

#include <snicholls/core/geometry/quaternion.hpp>

#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/math/autodiff.hpp>

#include <cstdio>
#include <numbers>
#include <type_traits>

int main()
{
    std::printf("snicholls-core quaternion demo\n");
    namespace geometry = snicholls::geometry;
    namespace linalg = snicholls::linalg;
    namespace math = snicholls::math;
    using q = geometry::quaternion<double>;
    using v3 = linalg::fixed_vector<double, 3>;
    constexpr double pi = std::numbers::pi;
    bool ok = true;

    //! [quaternion]
    // A platform heading east (yaw 90 degrees); a sensor on it looking 90 degrees to its left
    const q platform = geometry::from_euler(0.0, 0.0, pi / 2);
    const q mount = geometry::from_axis_angle(v3{{0, 0, 1}}, pi / 2);
    const q sensor = platform * mount;                                // the mount first, then the platform
    const v3 boresight = geometry::rotate(sensor, v3{{1, 0, 0}});      // the sensor's x axis in the world: west

    // Body rates integrated over a second, and halfway between two attitudes
    q att = platform;
    for (int s = 0; s < 10; ++s) att = geometry::integrate(att, v3{{0, 0, pi / 4}}, 0.1);  // 45 deg/s about body z
    const q half = geometry::slerp(platform, sensor, 0.5);
    const auto euler = geometry::to_euler(half);                       // (roll, pitch, yaw)

    // The rotation vector and the matrix: the same rotation three ways
    const v3 rv = geometry::to_rotation_vector(mount);                 // (0, 0, pi/2)
    const auto r = geometry::to_rotation_matrix(sensor);
    //! [quaternion]
    std::printf("  boresight (%.3f, %.3f, %.3f); after 1 s yaw %.4f rad; halfway yaw %.4f rad\n", boresight[0], boresight[1], boresight[2],
                geometry::to_euler(att)[2], euler[2]);
    std::printf("  mount's rotation vector (%.4f, %.4f, %.4f); R(0, 0) %.3f\n", rv[0], rv[1], rv[2], r(0, 0));
    ok &= math::near(boresight[0], -1.0, 1e-15) && math::near(boresight[1], 0.0, 1e-15);
    ok &= math::near(geometry::to_euler(att)[2], 3 * pi / 4, 1e-14) && math::near(euler[2], 3 * pi / 4, 1e-14);
    ok &= math::near(rv[2], pi / 2, 1e-15) && math::near(r(0, 0), -1.0, 1e-15);
    ok &= geometry::angle_between(geometry::from_rotation_matrix(r), sensor) < 1e-12;

    //! [jacobian]
    // d rotate(q, v) / d q: the quaternion as four numbers, through dual numbers
    const v3 v{{1.0, 2.0, 0.0}};
    const auto turn = [&](const auto& s) {
        using T = typename std::remove_cvref_t<decltype(s)>::value_type;
        return geometry::rotate(geometry::from_vector(s), linalg::element_cast<T>(v));
    };
    const auto j = math::jacobian(turn, geometry::as_vector(q{}));     // at the identity: 2 [0 | -[v]x]
    //! [jacobian]
    std::printf("  d rotate / d q at the identity: row x (%.1f, %.1f, %.1f, %.1f)\n", j(0, 0), j(0, 1), j(0, 2), j(0, 3));
    ok &= j(0, 0) == 0.0 && j(0, 1) == 0.0 && j(0, 2) == 0.0 && j(0, 3) == -4.0 && j(2, 1) == 4.0 && j(2, 2) == -2.0;

    std::printf(ok ? "quaternion demo: ok\n" : "quaternion demo: FAILED\n");
    return ok ? 0 : 1;
}
