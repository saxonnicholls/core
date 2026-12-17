//
//  coordinates.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::geometry::cart_to_polar`, `cart_to_sphere`, `rotation_z` and friends: Cartesian, polar and spherical coordinates, and rotations, in Stone Soup's conventions.
/// \ingroup core
///
/// **Overview.** Sensors measure range and angles; targets move in Cartesian space. These convert between the two,
/// each returning a `fixed_vector`:
///
/// - `cart_to_polar(x, y)` → `(range, bearing)`, bearing `atan2(y, x)`; `polar_to_cart(range, bearing)` → `(x, y)`.
/// - `cart_to_sphere(x, y, z)` → `(range, bearing, elevation)`, elevation `asin(z / range)` from the x-y plane;
///   `sphere_to_cart(range, bearing, elevation)`; `cart_to_angles(x, y, z)` → `(bearing, elevation)`.
/// - `cart_to_az_el_range(x, y, z)` → `(azimuth, elevation, range)`, the radar-face convention in which the boresight
///   is `z`: azimuth `asin(x / r)`, elevation `asin(y / r)`; `az_el_range_to_cart`.
/// - `rotation_x`, `rotation_y`, `rotation_z(θ)`: the 3 x 3 rotations about each axis; `rotation_2d(θ)`;
///   `sensor_rotation(roll, pitch, yaw)` = `R_x(-roll) R_y(pitch) R_z(-yaw)`, the map from the world into a
///   sensor's frame (Stone Soup's `build_rotation_matrix`); `sensor_axes(roll, pitch, yaw)` =
///   `R_z(-yaw) R_y(pitch) R_x(-roll)` (Stone Soup's `build_rotation_matrix_xyz`), which turns a sensor's x axis into
///   its pointing direction when a mounting offset is composed with a platform's orientation. The two agree when
///   roll and pitch are 0; before 0.39.1 `sensor_rotation` computed `sensor_axes` by mistake.
///
/// - Jacobians, closed form (they are the hot path of a filter): `cart_to_polar_jacobian`, `polar_to_cart_jacobian`,
///   `cart_to_sphere_jacobian`, `sphere_to_cart_jacobian`; and the first-order covariance transforms `J P Jᵀ` through
///   `linalg::sandwich`: `polar_to_cart_covariance`, `cart_to_polar_covariance`, `sphere_to_cart_covariance`,
///   `cart_to_sphere_covariance` (Gaussians and debiased conversions are tracking's).
/// - The modified-polar state of bearings-only tracking (Aidala and Hammel, 1983): `cart_to_modified_polar(s)` takes
///   a relative Cartesian state `(x, vx, y, vy)`, Stone Soup's order, to `(β, β̇, ṙ / r, 1 / r)`, and
///   `modified_polar_to_cart(m)` takes it back. In these coordinates the bearing and its rate are observable from
///   bearings alone and the unobservable range sits in one component, so the filter does not diverge before the
///   observer manoeuvres. Their Jacobians, `cart_to_modified_polar_jacobian` and `modified_polar_to_cart_jacobian`,
///   are generated from the formulae by `math::jacobian` (one dual pass), so a filter can run in either frame and
///   convert, the covariance by `linalg::sandwich(J, P)`.
///
/// At the origin, range is 0 and the angles are 0 (not NaN), and so are the Jacobians' rows. Every function is a
/// template on the number, through `math::op`, so `math::jacobian` of a conversion in `math::dual` gives the same
/// Jacobian as the closed form (the tests check the two, and central differences, against each other).
///
/// \snippet geometry/coordinates_demo.cpp coordinates
///
/// \snippet geometry/coordinates_demo.cpp jacobians
///
/// \snippet geometry/coordinates_demo.cpp modified_polar
///
/// **Relationships.** `linalg/fixed.hpp` (`sandwich`), `math/scalar.hpp`, `math/autodiff.hpp` (which checks the
/// Jacobians); `geometry/angle.hpp` for wrapping;
/// `tracking/measurement.hpp` builds its sensor models on these. Group: \ref core.
///
/// **Guarantees.** `constexpr`, `noexcept` for the standard floating-point types, no allocation. The rotations are
/// orthogonal with determinant 1 to rounding.
///
/// **Errors.** None. A point exactly at the origin has zero angles (and a zero modified-polar state, whose `1 / r`
/// would be infinite; `modified_polar_to_cart` needs `1 / r > 0`); `az_el_range_to_cart` takes the square root of
/// `max(0, 1 - sin² az - sin² el)`, so an impossible pair of angles maps onto the face's edge rather than to NaN.
///
/// **Performance.** Not benchmarked: a square root and one or two trigonometric functions each; a Jacobian costs about
/// as much as its conversion (the dual pass about N + 1 times that, `benchmarks/math/autodiff_benchmark.cpp`).
///
/// **Tests and demos.** `tests/geometry/coordinates_test.cpp` (the Jacobians three ways: closed form, dual, central
/// differences), `demos/geometry/coordinates_demo.cpp`.
///
/// **Dependencies.** `linalg/fixed.hpp`, `math/autodiff.hpp` (for the modified-polar Jacobians), `math/constexpr_math.hpp`,
/// `math/scalar.hpp`.
///
/// **Known issues.** The polar and spherical angles are not differentiable at the origin and the bearing not on the
/// z axis; there the closed-form Jacobians are zero by convention (as `tracking/measurement.hpp`'s), while a dual
/// gives whatever the chain rule gives (NaN or infinity at the origin). `cart_to_az_el_range` has no Jacobian yet:
/// take it from `math::jacobian`.
///
/// **Status.** Experimental, new in 0.19.0; generic over `math::scalar`, with Jacobians and covariance transforms, in
/// 0.29.0; the modified-polar state in 0.48.0.

#ifndef snicholls_core_geometry_coordinates_hpp
#define snicholls_core_geometry_coordinates_hpp

#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/math/autodiff.hpp>
#include <snicholls/core/math/constexpr_math.hpp>
#include <snicholls/core/math/scalar.hpp>

namespace snicholls::geometry {

    /// \cond SNICHOLLS_DETAIL
    namespace detail::coordinates {
        // x == 0 on the value alone: a dual's tangents do not count (for double, exactly x == 0, NaN included)
        template <typename T>
        constexpr bool is_zero(const T& x) noexcept(linalg::detail::nothrow_scalar<T>)
        {
            return x <= T(0) && x >= T(0);
        }
    } // namespace detail::coordinates
    /// \endcond

    /// \brief `(range, bearing)` of a point in the plane. \tparam T The number type.
    /// \ingroup core
    /// \param x The x coordinate. \param y The y coordinate. \return `(√(x² + y²), atan2(y, x))`.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_vector<T, 2> cart_to_polar(T x, T y) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T r = static_cast<T>(math::op::sqrt(x * x + y * y));
        return {{r, detail::coordinates::is_zero(r) ? T(0) : static_cast<T>(math::op::atan2(y, x))}};
    }

    /// \brief `(x, y)` of a range and bearing. \tparam T The number type.
    /// \ingroup core
    /// \param range The range. \param bearing The bearing from the x axis, radians. \return The point.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_vector<T, 2> polar_to_cart(T range, T bearing) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        return {{range * static_cast<T>(math::op::cos(bearing)), range * static_cast<T>(math::op::sin(bearing))}};
    }

    /// \brief `(range, bearing, elevation)` of a point. \tparam T The number type.
    /// \ingroup core
    /// \param x The x coordinate. \param y The y coordinate. \param z The z coordinate.
    /// \return `(r, atan2(y, x), asin(z / r))`.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_vector<T, 3> cart_to_sphere(T x, T y, T z) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T r = static_cast<T>(math::op::sqrt(x * x + y * y + z * z));
        if (detail::coordinates::is_zero(r))
            return {{T(0), T(0), T(0)}};
        const T h = static_cast<T>(math::op::sqrt(x * x + y * y));
        return {{r, detail::coordinates::is_zero(h) ? T(0) : static_cast<T>(math::op::atan2(y, x)), static_cast<T>(math::op::asin(z / r))}};
    }

    /// \brief `(x, y, z)` of a range, bearing and elevation. \tparam T The number type.
    /// \ingroup core
    /// \param range The range. \param bearing The bearing, radians. \param elevation The elevation, radians. \return The point.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_vector<T, 3> sphere_to_cart(T range, T bearing, T elevation) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T ce = static_cast<T>(math::op::cos(elevation));
        return {{range * static_cast<T>(math::op::cos(bearing)) * ce, range * static_cast<T>(math::op::sin(bearing)) * ce, range * static_cast<T>(math::op::sin(elevation))}};
    }

    /// \brief `(bearing, elevation)` of a point. \tparam T The number type.
    /// \ingroup core
    /// \param x The x coordinate. \param y The y coordinate. \param z The z coordinate. \return The two angles.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_vector<T, 2> cart_to_angles(T x, T y, T z) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const auto s = cart_to_sphere(x, y, z);
        return {{s[1], s[2]}};
    }

    /// \brief `(azimuth, elevation, range)` in the radar-face convention (boresight `z`). \ingroup core
    /// \tparam T The number type. \param x The x coordinate. \param y The y coordinate. \param z The z coordinate.
    /// \return `(asin(x / r), asin(y / r), r)`.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_vector<T, 3> cart_to_az_el_range(T x, T y, T z) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T r = static_cast<T>(math::op::sqrt(x * x + y * y + z * z));
        if (detail::coordinates::is_zero(r))
            return {{T(0), T(0), T(0)}};
        return {{static_cast<T>(math::op::asin(x / r)), static_cast<T>(math::op::asin(y / r)), r}};
    }

    /// \brief `(x, y, z)` of an azimuth, elevation and range in the radar-face convention. \ingroup core
    /// \tparam T The number type. \param azimuth The azimuth, radians. \param elevation The elevation, radians.
    /// \param range The range. \return The point, `z ≥ 0`.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_vector<T, 3> az_el_range_to_cart(T azimuth, T elevation, T range) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T sa = static_cast<T>(math::op::sin(azimuth)), se = static_cast<T>(math::op::sin(elevation));
        const T q = T(1) - sa * sa - se * se;
        return {{range * sa, range * se, range * static_cast<T>(math::op::sqrt(q > T(0) ? q : T(0)))}};
    }

    /// \brief The Jacobian of `cart_to_polar`: `d(range, bearing) / d(x, y)` = `[[x/r, y/r], [-y/r², x/r²]]`; zero at the origin.
    /// \ingroup core
    /// \tparam T The number type. \param x The x coordinate. \param y The y coordinate.
    /// \return The 2 x 2 Jacobian, rows (range, bearing).
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_matrix<T, 2, 2> cart_to_polar_jacobian(T x, T y) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T r2 = x * x + y * y;
        if (detail::coordinates::is_zero(r2))
            return {};
        const T r = static_cast<T>(math::op::sqrt(r2));
        return {{x / r, y / r, -y / r2, x / r2}};
    }

    /// \brief The Jacobian of `polar_to_cart`: `d(x, y) / d(range, bearing)` = `[[cos b, -r sin b], [sin b, r cos b]]`.
    /// \ingroup core
    /// \tparam T The number type. \param range The range. \param bearing The bearing, radians.
    /// \return The 2 x 2 Jacobian, columns (range, bearing).
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_matrix<T, 2, 2> polar_to_cart_jacobian(T range, T bearing) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T c = static_cast<T>(math::op::cos(bearing)), s = static_cast<T>(math::op::sin(bearing));
        return {{c, -range * s, s, range * c}};
    }

    /// \brief The Jacobian of `cart_to_sphere`: `d(range, bearing, elevation) / d(x, y, z)`.
    ///
    /// Rows: `(x, y, z) / r`; `(-y, x, 0) / h²`; `(-x z / (r² h), -y z / (r² h), h / r²)`, with `h = √(x² + y²)`.
    /// The bearing and elevation rows are zero on the z axis (where the bearing is undefined), every row at the origin.
    /// \ingroup core
    /// \tparam T The number type. \param x The x coordinate. \param y The y coordinate. \param z The z coordinate.
    /// \return The 3 x 3 Jacobian.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_matrix<T, 3, 3> cart_to_sphere_jacobian(T x, T y, T z) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T h2 = x * x + y * y, r2 = h2 + z * z;
        linalg::fixed_matrix<T, 3, 3> j{};
        if (detail::coordinates::is_zero(r2))
            return j;
        const T r = static_cast<T>(math::op::sqrt(r2));
        j(0, 0) = x / r;
        j(0, 1) = y / r;
        j(0, 2) = z / r;
        if (detail::coordinates::is_zero(h2))
            return j;
        const T h = static_cast<T>(math::op::sqrt(h2));
        j(1, 0) = -y / h2;
        j(1, 1) = x / h2;
        j(2, 0) = -x * z / (r2 * h);
        j(2, 1) = -y * z / (r2 * h);
        j(2, 2) = h / r2;
        return j;
    }

    /// \brief The Jacobian of `sphere_to_cart`: `d(x, y, z) / d(range, bearing, elevation)`.
    /// \ingroup core
    /// \tparam T The number type. \param range The range. \param bearing The bearing. \param elevation The elevation.
    /// \return `[[cb ce, -r sb ce, -r cb se], [sb ce, r cb ce, -r sb se], [se, 0, r ce]]`.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_matrix<T, 3, 3> sphere_to_cart_jacobian(T range, T bearing, T elevation) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T cb = static_cast<T>(math::op::cos(bearing)), sb = static_cast<T>(math::op::sin(bearing));
        const T ce = static_cast<T>(math::op::cos(elevation)), se = static_cast<T>(math::op::sin(elevation));
        return {{cb * ce, -range * sb * ce, -range * cb * se, sb * ce, range * cb * ce, -range * sb * se, se, T(0), range * ce}};
    }

    /// \brief A polar covariance carried into Cartesian coordinates to first order: `J P Jᵀ` with J of `polar_to_cart` at the mean.
    /// \ingroup core
    /// \tparam T The number type. \param range The mean range. \param bearing The mean bearing.
    /// \param p The covariance of (range, bearing). \return The covariance of (x, y), by `linalg::sandwich`.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_matrix<T, 2, 2> polar_to_cart_covariance(T range, T bearing, const linalg::fixed_matrix<T, 2, 2>& p) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        return linalg::sandwich(polar_to_cart_jacobian(range, bearing), p);
    }

    /// \brief A Cartesian covariance carried into polar coordinates to first order: `J P Jᵀ` with J of `cart_to_polar` at the mean.
    /// \ingroup core
    /// \tparam T The number type. \param x The mean x. \param y The mean y.
    /// \param p The covariance of (x, y). \return The covariance of (range, bearing).
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_matrix<T, 2, 2> cart_to_polar_covariance(T x, T y, const linalg::fixed_matrix<T, 2, 2>& p) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        return linalg::sandwich(cart_to_polar_jacobian(x, y), p);
    }

    /// \brief A spherical covariance carried into Cartesian coordinates to first order: `J P Jᵀ` with J of `sphere_to_cart`.
    /// \ingroup core
    /// \tparam T The number type. \param range The mean range. \param bearing The mean bearing.
    /// \param elevation The mean elevation. \param p The covariance of (range, bearing, elevation).
    /// \return The covariance of (x, y, z).
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_matrix<T, 3, 3> sphere_to_cart_covariance(T range, T bearing, T elevation, const linalg::fixed_matrix<T, 3, 3>& p) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        return linalg::sandwich(sphere_to_cart_jacobian(range, bearing, elevation), p);
    }

    /// \brief A Cartesian covariance carried into spherical coordinates to first order: `J P Jᵀ` with J of `cart_to_sphere`.
    /// \ingroup core
    /// \tparam T The number type. \param x The mean x. \param y The mean y. \param z The mean z.
    /// \param p The covariance of (x, y, z). \return The covariance of (range, bearing, elevation).
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_matrix<T, 3, 3> cart_to_sphere_covariance(T x, T y, T z, const linalg::fixed_matrix<T, 3, 3>& p) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        return linalg::sandwich(cart_to_sphere_jacobian(x, y, z), p);
    }

    /// \brief The modified-polar state `(β, β̇, ṙ / r, 1 / r)` of a relative Cartesian state `(x, vx, y, vy)`.
    ///
    /// `β = atan2(y, x)`, `β̇ = (x vy - y vx) / r²`, `ṙ / r = (x vx + y vy) / r²`, `r = √(x² + y²)`.
    /// \ingroup core
    /// \tparam T The number type.
    /// \param s `(x, vx, y, vy)`: the target's position and velocity relative to the observer.
    /// \return `(bearing, bearing rate, range rate / range, 1 / range)`; zero at the origin.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_vector<T, 4> cart_to_modified_polar(const linalg::fixed_vector<T, 4>& s) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T x = s[0], vx = s[1], y = s[2], vy = s[3];
        const T r2 = x * x + y * y;
        if (detail::coordinates::is_zero(r2))
            return {};
        return {{static_cast<T>(math::op::atan2(y, x)), (x * vy - y * vx) / r2, (x * vx + y * vy) / r2, T(1) / static_cast<T>(math::op::sqrt(r2))}};
    }

    /// \brief The relative Cartesian state `(x, vx, y, vy)` of a modified-polar state `(β, β̇, ṙ / r, 1 / r)`.
    ///
    /// `r = 1 / m₃`, `(x, y) = r (cos β, sin β)`, `(vx, vy) = r (m₂ cos β - β̇ sin β, m₂ sin β + β̇ cos β)`.
    /// \ingroup core
    /// \tparam T The number type.
    /// \param m `(bearing, bearing rate, range rate / range, 1 / range)`, with `1 / range > 0`.
    /// \return `(x, vx, y, vy)`.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_vector<T, 4> modified_polar_to_cart(const linalg::fixed_vector<T, 4>& m) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T c = static_cast<T>(math::op::cos(m[0])), s = static_cast<T>(math::op::sin(m[0]));
        const T r = T(1) / m[3];
        return {{r * c, r * (m[2] * c - m[1] * s), r * s, r * (m[2] * s + m[1] * c)}};
    }

    /// \brief The Jacobian of `cart_to_modified_polar`, generated from its formula in one dual pass.
    /// \ingroup core
    /// \tparam T The number type. \param s `(x, vx, y, vy)`.
    /// \return `∂(β, β̇, ṙ / r, 1 / r) / ∂(x, vx, y, vy)`; zero at the origin.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_matrix<T, 4, 4> cart_to_modified_polar_jacobian(const linalg::fixed_vector<T, 4>& s) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        return math::jacobian([](const auto& v) { return cart_to_modified_polar(v); }, s);
    }

    /// \brief The Jacobian of `modified_polar_to_cart`, generated from its formula in one dual pass.
    /// \ingroup core
    /// \tparam T The number type. \param m `(β, β̇, ṙ / r, 1 / r)`, with `1 / r > 0`.
    /// \return `∂(x, vx, y, vy) / ∂(β, β̇, ṙ / r, 1 / r)`, the inverse of `cart_to_modified_polar_jacobian` there.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_matrix<T, 4, 4> modified_polar_to_cart_jacobian(const linalg::fixed_vector<T, 4>& m) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        return math::jacobian([](const auto& v) { return modified_polar_to_cart(v); }, m);
    }

    /// \brief The rotation by `theta` about the x axis. \tparam T The number type.
    /// \ingroup core
    /// \param theta The angle, radians. \return `[[1, 0, 0], [0, c, -s], [0, s, c]]`.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_matrix<T, 3, 3> rotation_x(T theta) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T c = static_cast<T>(math::op::cos(theta)), s = static_cast<T>(math::op::sin(theta));
        return {{T(1), T(0), T(0), T(0), c, -s, T(0), s, c}};
    }

    /// \brief The rotation by `theta` about the y axis. \tparam T The number type.
    /// \ingroup core
    /// \param theta The angle, radians. \return `[[c, 0, s], [0, 1, 0], [-s, 0, c]]`.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_matrix<T, 3, 3> rotation_y(T theta) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T c = static_cast<T>(math::op::cos(theta)), s = static_cast<T>(math::op::sin(theta));
        return {{c, T(0), s, T(0), T(1), T(0), -s, T(0), c}};
    }

    /// \brief The rotation by `theta` about the z axis. \tparam T The number type.
    /// \ingroup core
    /// \param theta The angle, radians. \return `[[c, -s, 0], [s, c, 0], [0, 0, 1]]`.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_matrix<T, 3, 3> rotation_z(T theta) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T c = static_cast<T>(math::op::cos(theta)), s = static_cast<T>(math::op::sin(theta));
        return {{c, -s, T(0), s, c, T(0), T(0), T(0), T(1)}};
    }

    /// \brief The rotation by `theta` in the plane. \tparam T The number type.
    /// \ingroup core
    /// \param theta The angle, radians, anticlockwise. \return `[[c, -s], [s, c]]`.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_matrix<T, 2, 2> rotation_2d(T theta) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T c = static_cast<T>(math::op::cos(theta)), s = static_cast<T>(math::op::sin(theta));
        return {{c, -s, s, c}};
    }

    /// \brief The rotation from the world into a sensor's frame, given the sensor's roll, pitch and yaw:
    /// `R_x(-roll) R_y(pitch) R_z(-yaw)` (Stone Soup's `build_rotation_matrix`, which every Stone Soup measurement
    /// model applies as `R (x - t)`).
    /// \ingroup core
    /// \tparam T The number type.
    /// \param roll The rotation about x, radians.
    /// \param pitch The rotation about y (elevation), radians.
    /// \param yaw The rotation about z (azimuth), radians.
    /// \return The rotation.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_matrix<T, 3, 3> sensor_rotation(T roll, T pitch, T yaw) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        return rotation_x(-roll) * rotation_y(pitch) * rotation_z(-yaw);
    }

    /// \brief The same three angles composed the other way round: `R_z(-yaw) R_y(pitch) R_x(-roll)` (Stone Soup's
    /// `build_rotation_matrix_xyz`). Stone Soup uses it to turn a sensor's x axis into its pointing direction when it
    /// composes a platform's orientation with a mounting offset (`PlatformMountable.orientation`). Equal to
    /// `sensor_rotation` when roll and pitch are 0, and different otherwise.
    /// \ingroup core
    /// \tparam T The number type.
    /// \param roll The rotation about x, radians.
    /// \param pitch The rotation about y (elevation), radians.
    /// \param yaw The rotation about z (azimuth), radians.
    /// \return The rotation.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_matrix<T, 3, 3> sensor_axes(T roll, T pitch, T yaw) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        return rotation_z(-yaw) * rotation_y(pitch) * rotation_x(-roll);
    }

} // namespace snicholls::geometry

#endif /* snicholls_core_geometry_coordinates_hpp */
