//
//  quaternion.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::geometry::quaternion`: rotations in space as unit quaternions, generic in the number, so a dual number differentiates through them.
/// \ingroup core
///
/// **Overview.** A Hamilton quaternion `w + xi + yj + zk`, scalar first. A unit quaternion is a rotation: it composes
/// by one product (16 multiplications, against 27 for 3 x 3 matrices), interpolates without gimbal lock, and
/// renormalises by one square root where a matrix drifts off orthogonality. The rotations are *active*: `rotate(q, v)`
/// turns `v` and equals `to_rotation_matrix(q) * v`; `a * b` is "b, then a".
///
/// - Construction: `quaternion<T>{}` is the identity; `from_axis_angle(axis, θ)`; `from_rotation_vector(v)`
///   (the exponential map, `θ = |v|`); `from_rotation_matrix(R)` (Shepperd's method); `from_euler(roll, pitch,
///   yaw)` (aerospace Z-Y-X: `R_z(yaw) R_y(pitch) R_x(roll)`, the body-to-world attitude).
/// - Back: `to_rotation_matrix(q)`, `to_rotation_vector(q)` (the logarithm map, in `[0, π]`), `to_euler(q)`.
/// - Algebra: `a * b` (Hamilton), `+`, `-`, by a scalar, `conjugate`, `norm`, `squared_norm`, `normalised`,
///   `inverse`, `dot`.
/// - Rotation: `rotate(q, v)`, `angle_between(a, b)`, `slerp(a, b, t)` (shortest path, constant angular speed),
///   `power(q, t)`, and `integrate(q, ω, dt)`, an attitude advanced by body rates held over a step.
/// - `as_vector(q)` / `from_vector(v)`: the four numbers as a `fixed_vector<T, 4>`, `(w, x, y, z)`, for a filter's state.
///
/// Every function is a template on the number through `math::op`, so `math::linearise` or `math::by_duals` of a
/// formula over quaternions gives its Jacobian, with respect to the point or the quaternion; a rotation by a known
/// `q` is `math::linear(to_rotation_matrix(q))` in a chain (`math/chain_rule.hpp`).
///
/// \snippet geometry/quaternion_demo.cpp quaternion
///
/// Use it for attitude: a platform's orientation, a sensor's mounting, an IMU's integration, and interpolating
/// between them. For a fixed rotation applied to many points, convert once with `to_rotation_matrix` (9
/// multiplications a point, against 15 for `rotate`). Stone Soup's `sensor_rotation(roll, pitch, yaw)` in
/// `geometry/coordinates.hpp` is a different convention (world into sensor, roll and yaw negated); do not mix them.
///
/// **Relationships.** `linalg/fixed.hpp` (the vectors and matrices), `math/scalar.hpp` (`op::`),
/// `geometry/coordinates.hpp` (`rotation_x`, `rotation_y`, `rotation_z`, which `from_euler` matches),
/// `geometry/alignment.hpp` (Horn's method, which finds a rotation by its quaternion), `math/chain_rule.hpp`. Group:
/// \ref core.
///
/// **Guarantees.** `constexpr`, allocation-free, `noexcept` for the standard floating-point types and `math::dual`.
/// `q` and `-q` are the same rotation: `from_rotation_matrix` and `to_rotation_vector` choose `w >= 0`, `slerp` the
/// shorter arc. The exponential and logarithm maps switch to their Taylor series below `θ² < 1e-8`, so they are
/// exact to rounding near the identity and a dual through them has a finite derivative at zero.
///
/// **Errors.** None. \pre The rotation functions (`rotate`, `to_rotation_matrix`, `to_rotation_vector`, `to_euler`,
/// `slerp`, `power`, `angle_between`) take unit quaternions; `normalised` makes one. `inverse` of zero divides by zero.
/// `to_euler` at pitch ±90° (gimbal lock, `|sin pitch| >= 1 - 1e-12`) returns roll 0 and the one yaw that gives
/// the same rotation. Within about 1e-6 rad of the lock, roll and yaw separately lose accuracy (as
/// `1e-16 / cos pitch`); their sum or difference, and so the rotation, does not.
///
/// **Performance.** Not benchmarked: `rotate` is 15 multiplications, a product 16, the maps a square root and a
/// sine or arc tangent.
///
/// **Tests and demos.** `tests/geometry/quaternion_test.cpp` (the algebra's identities at compile time, every
/// conversion round trip, against `rotation_x/y/z`, `slerp` against the axis-angle path, a Jacobian through duals
/// against central differences), `demos/geometry/quaternion_demo.cpp`.
///
/// **Dependencies.** `<cstddef>`, `linalg/fixed.hpp` (which brings `result.hpp`), `math/scalar.hpp`.
///
/// **Status.** New in 0.38.0, experimental.

#ifndef snicholls_core_geometry_quaternion_hpp
#define snicholls_core_geometry_quaternion_hpp

#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/math/scalar.hpp>

#include <cstddef>

namespace snicholls::geometry {

    /// \brief A Hamilton quaternion `w + xi + yj + zk`, scalar first; a unit one is a rotation. The default is the identity.
    /// \ingroup core
    /// \tparam T The number type: `float`, `double`, `long double`, `math::dual`.
    template <linalg::scalar T>
    struct quaternion {
        using value_type = T;  ///< The number type.
        T w = T(1);            ///< The scalar part.
        T x = T(0);            ///< The `i` part.
        T y = T(0);            ///< The `j` part.
        T z = T(0);            ///< The `k` part.

        /// \brief The vector part `(x, y, z)`. \return The vector part.
        [[nodiscard]] constexpr linalg::fixed_vector<T, 3> vector() const noexcept(linalg::detail::nothrow_scalar<T>) { return {{x, y, z}}; }

        /// \brief Component-wise equality (so `q != -q` though both are the same rotation).
        friend constexpr bool operator==(const quaternion&, const quaternion&) = default;

        /// \brief The Hamilton product: the rotation `b`, then `a`. \param a The left. \param b The right. \return `a b`.
        [[nodiscard]] friend constexpr quaternion operator*(const quaternion& a, const quaternion& b) noexcept(linalg::detail::nothrow_scalar<T>)
        {
            return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z, a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
                    a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x, a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
        }
        /// \brief The sum. \param a The left. \param b The right. \return `a + b`.
        [[nodiscard]] friend constexpr quaternion operator+(const quaternion& a, const quaternion& b) noexcept(linalg::detail::nothrow_scalar<T>)
        {
            return {a.w + b.w, a.x + b.x, a.y + b.y, a.z + b.z};
        }
        /// \brief The difference. \param a The left. \param b The right. \return `a - b`.
        [[nodiscard]] friend constexpr quaternion operator-(const quaternion& a, const quaternion& b) noexcept(linalg::detail::nothrow_scalar<T>)
        {
            return {a.w - b.w, a.x - b.x, a.y - b.y, a.z - b.z};
        }
        /// \brief The negation, the same rotation. \param a The quaternion. \return `-a`.
        [[nodiscard]] friend constexpr quaternion operator-(const quaternion& a) noexcept(linalg::detail::nothrow_scalar<T>) { return {-a.w, -a.x, -a.y, -a.z}; }
        /// \brief By a scalar. \param a The quaternion. \param s The scalar. \return `s a`.
        [[nodiscard]] friend constexpr quaternion operator*(const quaternion& a, const T& s) noexcept(linalg::detail::nothrow_scalar<T>)
        {
            return {a.w * s, a.x * s, a.y * s, a.z * s};
        }
        /// \brief By a scalar. \param s The scalar. \param a The quaternion. \return `s a`.
        [[nodiscard]] friend constexpr quaternion operator*(const T& s, const quaternion& a) noexcept(linalg::detail::nothrow_scalar<T>) { return a * s; }
    };

    /// \brief The conjugate `w - xi - yj - zk`: the inverse rotation of a unit quaternion.
    /// \ingroup core
    /// \param q The quaternion. \return `q*`.
    template <linalg::scalar T>
    [[nodiscard]] constexpr quaternion<T> conjugate(const quaternion<T>& q) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        return {q.w, -q.x, -q.y, -q.z};
    }

    /// \brief The four-dimensional dot product. \ingroup core
    /// \param a The left. \param b The right. \return `a.w b.w + a.x b.x + a.y b.y + a.z b.z`.
    template <linalg::scalar T>
    [[nodiscard]] constexpr T dot(const quaternion<T>& a, const quaternion<T>& b) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        return a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
    }

    /// \brief `|q|²`. \ingroup core
    /// \param q The quaternion. \return The squared norm.
    template <linalg::scalar T>
    [[nodiscard]] constexpr T squared_norm(const quaternion<T>& q) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        return dot(q, q);
    }

    /// \brief `|q|`. \ingroup core
    /// \param q The quaternion. \return The norm.
    template <linalg::scalar T>
    [[nodiscard]] constexpr T norm(const quaternion<T>& q) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        return math::op::sqrt(squared_norm(q));
    }

    /// \brief `q / |q|`, a rotation. \ingroup core
    /// \param q A non-zero quaternion. \return The unit quaternion.
    template <linalg::scalar T>
    [[nodiscard]] constexpr quaternion<T> normalised(const quaternion<T>& q) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        return q * (T(1) / norm(q));
    }

    /// \brief `q⁻¹ = q* / |q|²`; for a unit quaternion, the conjugate. \ingroup core
    /// \param q A non-zero quaternion. \return The inverse.
    template <linalg::scalar T>
    [[nodiscard]] constexpr quaternion<T> inverse(const quaternion<T>& q) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        return conjugate(q) * (T(1) / squared_norm(q));
    }

    /// \brief The four numbers `(w, x, y, z)` as a vector, for a filter's state or a dual pass. \ingroup core
    /// \param q The quaternion. \return The vector.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_vector<T, 4> as_vector(const quaternion<T>& q) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        return {{q.w, q.x, q.y, q.z}};
    }

    /// \brief The quaternion of four numbers `(w, x, y, z)`; not normalised. \ingroup core
    /// \param v The vector. \return The quaternion.
    template <linalg::scalar T>
    [[nodiscard]] constexpr quaternion<T> from_vector(const linalg::fixed_vector<T, 4>& v) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        return {v[0], v[1], v[2], v[3]};
    }

    /// \brief The rotation by `angle` about `axis`, right-handed. \ingroup core
    /// \param axis A unit vector. \param angle Radians. \return The unit quaternion `(cos θ/2, sin θ/2 axis)`.
    template <linalg::scalar T>
    [[nodiscard]] constexpr quaternion<T> from_axis_angle(const linalg::fixed_vector<T, 3>& axis, const T& angle) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T h = angle / T(2), s = math::op::sin(h);
        return {math::op::cos(h), s * axis[0], s * axis[1], s * axis[2]};
    }

    /// \brief The exponential map: the rotation by `|v|` about `v / |v|`. \ingroup core
    /// \param v The rotation vector, radians. \return The unit quaternion; the identity for `v = 0`.
    template <linalg::scalar T>
    [[nodiscard]] constexpr quaternion<T> from_rotation_vector(const linalg::fixed_vector<T, 3>& v) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T t2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        T c, k;  // cos(θ/2), sin(θ/2) / θ
        if (t2 < T(1e-8)) {
            c = T(1) - t2 / T(8) + t2 * t2 / T(384);
            k = T(0.5) - t2 / T(48) + t2 * t2 / T(3840);
        } else {
            const T t = math::op::sqrt(t2);
            c = math::op::cos(t / T(2));
            k = math::op::sin(t / T(2)) / t;
        }
        return {c, k * v[0], k * v[1], k * v[2]};
    }

    /// \brief The logarithm map: the rotation vector `θ axis`, `θ` in `[0, π]`. \ingroup core
    /// \param q A unit quaternion. \return The rotation vector; zero for the identity.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_vector<T, 3> to_rotation_vector(const quaternion<T>& q) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const quaternion<T> p = q.w < T(0) ? -q : q;  // the shorter of the two
        const T s2 = p.x * p.x + p.y * p.y + p.z * p.z;
        T k;  // θ / sin(θ/2)
        if (s2 < T(1e-8)) {
            const T r = s2 / (p.w * p.w);
            k = T(2) / p.w * (T(1) - r / T(3) + r * r / T(5));
        } else {
            const T s = math::op::sqrt(s2);
            k = T(2) * math::op::atan2(s, p.w) / s;
        }
        return {{k * p.x, k * p.y, k * p.z}};
    }

    /// \brief The rotation matrix `R` with `R v = rotate(q, v)`. \ingroup core
    /// \param q A unit quaternion. \return `R`, orthogonal with determinant 1 to rounding.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_matrix<T, 3, 3> to_rotation_matrix(const quaternion<T>& q) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z, xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z, wx = q.w * q.x, wy = q.w * q.y,
                wz = q.w * q.z, one(1), two(2);
        return {{one - two * (yy + zz), two * (xy - wz), two * (xz + wy),  //
                 two * (xy + wz), one - two * (xx + zz), two * (yz - wx),  //
                 two * (xz - wy), two * (yz + wx), one - two * (xx + yy)}};
    }

    /// \brief The unit quaternion of a rotation matrix, by Shepperd's method (the largest of four pivots), `w >= 0`. \ingroup core
    /// \param r A rotation matrix. \return Its quaternion.
    template <linalg::scalar T>
    [[nodiscard]] constexpr quaternion<T> from_rotation_matrix(const linalg::fixed_matrix<T, 3, 3>& r) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T tr = r(0, 0) + r(1, 1) + r(2, 2), one(1), two(2), quarter(0.25);
        quaternion<T> q;
        if (tr > T(0)) {
            const T s = math::op::sqrt(tr + one) * two;
            q = {quarter * s, (r(2, 1) - r(1, 2)) / s, (r(0, 2) - r(2, 0)) / s, (r(1, 0) - r(0, 1)) / s};
        } else if (r(0, 0) > r(1, 1) && r(0, 0) > r(2, 2)) {
            const T s = math::op::sqrt(one + r(0, 0) - r(1, 1) - r(2, 2)) * two;
            q = {(r(2, 1) - r(1, 2)) / s, quarter * s, (r(0, 1) + r(1, 0)) / s, (r(0, 2) + r(2, 0)) / s};
        } else if (r(1, 1) > r(2, 2)) {
            const T s = math::op::sqrt(one + r(1, 1) - r(0, 0) - r(2, 2)) * two;
            q = {(r(0, 2) - r(2, 0)) / s, (r(0, 1) + r(1, 0)) / s, quarter * s, (r(1, 2) + r(2, 1)) / s};
        } else {
            const T s = math::op::sqrt(one + r(2, 2) - r(0, 0) - r(1, 1)) * two;
            q = {(r(1, 0) - r(0, 1)) / s, (r(0, 2) + r(2, 0)) / s, (r(1, 2) + r(2, 1)) / s, quarter * s};
        }
        return q.w < T(0) ? -q : q;
    }

    /// \brief The attitude `R_z(yaw) R_y(pitch) R_x(roll)` (aerospace Z-Y-X, body to world). \ingroup core
    /// \param roll About x, radians. \param pitch About y. \param yaw About z. \return The unit quaternion.
    template <linalg::scalar T>
    [[nodiscard]] constexpr quaternion<T> from_euler(const T& roll, const T& pitch, const T& yaw) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T h(0.5), cr = math::op::cos(roll * h), sr = math::op::sin(roll * h), cp = math::op::cos(pitch * h), sp = math::op::sin(pitch * h),
                cy = math::op::cos(yaw * h), sy = math::op::sin(yaw * h);
        return {cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy};
    }

    /// \brief `(roll, pitch, yaw)` of `from_euler`, pitch in `[-π/2, π/2]`, the others in `(-π, π]`; roll 0 at gimbal lock. \ingroup core
    /// \param q A unit quaternion. \return The angles, radians.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_vector<T, 3> to_euler(const quaternion<T>& q) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T one(1), two(2), zero(0);
        const T sp = two * (q.w * q.y - q.z * q.x);
        // Gimbal lock: only yaw - roll (pitch +90°) or yaw + roll (-90°) is determined, and 2 atan2(z, w) is it
        if (sp >= one - T(1e-12))
            return {{zero, math::op::asin(one), two * math::op::atan2(q.z, q.w)}};
        if (sp <= T(1e-12) - one)
            return {{zero, -math::op::asin(one), two * math::op::atan2(q.z, q.w)}};
        return {{math::op::atan2(two * (q.w * q.x + q.y * q.z), one - two * (q.x * q.x + q.y * q.y)), math::op::asin(sp),
                 math::op::atan2(two * (q.w * q.z + q.x * q.y), one - two * (q.y * q.y + q.z * q.z))}};
    }

    /// \brief `q v q*`: `v` turned by the rotation `q`, as `v + w t + u × t` with `t = 2 u × v`. \ingroup core
    /// \param q A unit quaternion. \param v The vector. \return The rotated vector.
    template <linalg::scalar T>
    [[nodiscard]] constexpr linalg::fixed_vector<T, 3> rotate(const quaternion<T>& q, const linalg::fixed_vector<T, 3>& v) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T two(2);
        const T tx = two * (q.y * v[2] - q.z * v[1]), ty = two * (q.z * v[0] - q.x * v[2]), tz = two * (q.x * v[1] - q.y * v[0]);
        return {{v[0] + q.w * tx + (q.y * tz - q.z * ty), v[1] + q.w * ty + (q.z * tx - q.x * tz), v[2] + q.w * tz + (q.x * ty - q.y * tx)}};
    }

    /// \brief `q^t`: the rotation about the same axis by `t` times the angle. \ingroup core
    /// \param q A unit quaternion. \param t The exponent. \return The unit quaternion.
    template <linalg::scalar T>
    [[nodiscard]] constexpr quaternion<T> power(const quaternion<T>& q, const T& t) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        return from_rotation_vector(to_rotation_vector(q) * t);
    }

    /// \brief Spherical linear interpolation, the shorter arc at constant angular speed: `a` at `t = 0`, `b` (or `-b`) at `t = 1`. \ingroup core
    /// \param a A unit quaternion. \param b A unit quaternion. \param t The fraction. \return `a (a* b)^t`.
    template <linalg::scalar T>
    [[nodiscard]] constexpr quaternion<T> slerp(const quaternion<T>& a, const quaternion<T>& b, const T& t) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        return a * power(conjugate(a) * b, t);
    }

    /// \brief The angle of the rotation taking `a` to `b`, in `[0, π]`. \ingroup core
    /// \param a A unit quaternion. \param b A unit quaternion. \return Radians.
    template <linalg::scalar T>
    [[nodiscard]] constexpr T angle_between(const quaternion<T>& a, const quaternion<T>& b) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        return linalg::norm(to_rotation_vector(conjugate(a) * b));
    }

    /// \brief An attitude advanced by body rates `ω` held over `dt`: `q exp(ω dt)`. \ingroup core
    /// \param q The body-to-world attitude. \param omega The body rates, radians per second. \param dt The step, seconds.
    /// \return The new attitude, unit to rounding.
    template <linalg::scalar T>
    [[nodiscard]] constexpr quaternion<T> integrate(const quaternion<T>& q, const linalg::fixed_vector<T, 3>& omega, const T& dt) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        return q * from_rotation_vector(omega * dt);
    }

} // namespace snicholls::geometry

#endif // snicholls_core_geometry_quaternion_hpp
