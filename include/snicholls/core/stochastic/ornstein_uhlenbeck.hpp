//
//  ornstein_uhlenbeck.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::stochastic::ornstein_uhlenbeck`: the scalar mean-reverting process dX = κ(θ - X)dt + σ dW, its exact transition over any step, its stationary law and an exact sampling step.
/// \ingroup core
///
/// **Overview.** A level that is pulled back to a long-run mean: a basis, a spread, the logarithm of an arrival
/// intensity. Its transition over a step `dt` is Gaussian and known in closed form, so it is simulated and filtered
/// without discretisation error:
///
/// - `mean(x, dt)` = `θ + (x - θ) e^(-κ dt)`; `variance(dt)` = `σ² (1 - e^(-2κ dt)) / (2κ)` (`σ² dt` at `κ = 0`);
/// - `stationary_mean()` = `θ`, `stationary_variance()` = `σ² / (2κ)`, `half_life()` = `log 2 / κ`;
/// - `step(x, dt, z)` = `mean(x, dt) + sqrt(variance(dt)) z` for the caller's standard normal `z`: an exact draw from
///   the transition, for any `dt` (Euler-Maruyama's `x + κ(θ - x)dt + σ sqrt(dt) z` is exact only as `dt → 0`);
/// - `transition(dt)`: the step as a linear-Gaussian transition, `x' = f x + offset + N(0, q)`, with
///   `f = e^(-κ dt)`, `offset = θ (1 - f)`, `q = variance(dt)`: what a Kalman filter predicts with.
///   `tracking::mean_reverting` (`tracking/transition.hpp`) is this process as a `transition_model`, so
///   `tracking::predict` and the particle filter step it directly.
///
/// Not to be confused with `tracking::ornstein_uhlenbeck`, Stone Soup's model of a position whose *velocity* decays
/// to zero; this is a level that reverts to `θ`. Stone Soup has no model of a mean-reverting level.
///
/// \snippet stochastic/ornstein_uhlenbeck_demo.cpp ornstein_uhlenbeck
///
/// **Relationships.** `math/constexpr_math.hpp` (`exp`, `expm1`, `sqrt`); `stats/normal.hpp` for the draws;
/// `tracking/transition.hpp` (`mean_reverting`), `tracking/kalman.hpp`, `tracking/particle.hpp`;
/// `stochastic/jacobi.hpp`, the same drift with a state-dependent diffusion on an interval. Group: \ref core.
///
/// **Implementations.** `1 - e^(-r dt)` is formed as `-expm1(-r dt)`, so the variance keeps every digit when `κ dt`
/// is small, and tends to `σ² dt` as `κ → 0` without a special case beyond `κ = 0` itself.
///
/// **Guarantees.** `constexpr`, `noexcept` for the standard floating-point types, no allocation, no state: an
/// aggregate of `κ`, `θ`, `σ`, trivially copyable. Templates on the number type, computed in that type with `math`'s
/// functions: `float` for a device table, `double`, `long double`.
///
/// **Errors.** None. \pre `kappa >= 0`, `sigma >= 0`, `dt >= 0`. `stationary_variance()` and `half_life()` are
/// infinite at `κ = 0`.
///
/// **Performance.** Not benchmarked: `mean` is one `exp`, `variance` one `expm1`, `step` both and a square root. Form
/// `transition(dt)` once for many paths stepped over the same `dt`.
///
/// **Tests and demos.** `tests/stochastic/ornstein_uhlenbeck_test.cpp`,
/// `demos/stochastic/ornstein_uhlenbeck_demo.cpp`.
///
/// **Dependencies.** `<type_traits>`, `math/constexpr_math.hpp`.
///
/// **Known issues.** A negative `κ` (an explosive process) is outside the contract: the variance formula still holds
/// but `stationary_variance` is meaningless.
///
/// **Status.** Experimental, new in 0.47.0.

#ifndef snicholls_core_stochastic_ornstein_uhlenbeck_hpp
#define snicholls_core_stochastic_ornstein_uhlenbeck_hpp

#include <snicholls/core/math/constexpr_math.hpp>

#include <type_traits>

namespace snicholls::stochastic {

    namespace detail::ou {
        // Whether the arithmetic cannot throw: the standard floating-point types; a type of the caller's may allocate.
        template <typename T>
        inline constexpr bool nothrow = std::is_floating_point_v<T>;

        // ∫₀^t e^(-r s) ds = (1 - e^(-r t)) / r, t at r = 0, without cancellation for small r t
        template <typename T>
        constexpr T decay_integral(T r, T t) noexcept(nothrow<T>)
        {
            if (r == T(0))
                return t;
            return -static_cast<T>(math::expm1(-r * t)) / r;
        }
    } // namespace detail::ou

    /// \brief One step of a scalar linear-Gaussian model: `x' = f x + offset + N(0, q)`.
    /// \ingroup core
    /// \tparam T The number type.
    template <math::math_number T>
    struct linear_gaussian_step {
        T f{};       ///< The transition coefficient.
        T offset{};  ///< The constant added.
        T q{};       ///< The variance of the noise added.

        /// \brief The mean after the step. \param x The value now. \return `f x + offset`.
        [[nodiscard]] constexpr T mean(T x) const noexcept(detail::ou::nothrow<T>) { return f * x + offset; }
    };

    /// \brief The Ornstein-Uhlenbeck process dX = κ(θ - X)dt + σ dW: a level reverting to `θ` at rate `κ`.
    /// \ingroup core
    /// \tparam T The number type.
    template <math::math_number T = double>
    struct ornstein_uhlenbeck {
        T kappa{};  ///< κ, the rate of mean reversion, per unit of time; at least zero.
        T theta{};  ///< θ, the long-run mean.
        T sigma{};  ///< σ, the volatility; at least zero.

        /// \brief `E[X(t + dt) | X(t) = x]`. \param x The value now. \param dt The step, at least zero.
        /// \return `θ + (x - θ) e^(-κ dt)`.
        [[nodiscard]] constexpr T mean(T x, T dt) const noexcept(detail::ou::nothrow<T>)
        {
            return theta + (x - theta) * static_cast<T>(math::exp(-kappa * dt));
        }

        /// \brief `Var[X(t + dt) | X(t)]`, the same from every starting value. \param dt The step, at least zero.
        /// \return `σ² (1 - e^(-2κ dt)) / (2κ)`, `σ² dt` at `κ = 0`.
        [[nodiscard]] constexpr T variance(T dt) const noexcept(detail::ou::nothrow<T>)
        {
            return sigma * sigma * detail::ou::decay_integral(T(2) * kappa, dt);
        }

        /// \brief The stationary law's mean. \return `θ`.
        [[nodiscard]] constexpr T stationary_mean() const noexcept(detail::ou::nothrow<T>) { return theta; }

        /// \brief The stationary law's variance. \return `σ² / (2κ)`; infinite at `κ = 0`.
        [[nodiscard]] constexpr T stationary_variance() const noexcept(detail::ou::nothrow<T>) { return sigma * sigma / (T(2) * kappa); }

        /// \brief The time for a deviation from `θ` to halve in expectation. \return `log 2 / κ`.
        [[nodiscard]] constexpr T half_life() const noexcept(detail::ou::nothrow<T>) { return static_cast<T>(math::log(T(2))) / kappa; }

        /// \brief The step as a linear-Gaussian transition. \param dt The step, at least zero.
        /// \return `{e^(-κ dt), θ (1 - e^(-κ dt)), variance(dt)}`.
        [[nodiscard]] constexpr linear_gaussian_step<T> transition(T dt) const noexcept(detail::ou::nothrow<T>)
        {
            return {static_cast<T>(math::exp(-kappa * dt)), -theta * static_cast<T>(math::expm1(-kappa * dt)), variance(dt)};
        }

        /// \brief An exact draw of `X(t + dt)` given `X(t) = x`.
        /// \param x The value now. \param dt The step, at least zero. \param z A standard normal draw.
        /// \return `mean(x, dt) + sqrt(variance(dt)) z`.
        [[nodiscard]] constexpr T step(T x, T dt, T z) const noexcept(detail::ou::nothrow<T>)
        {
            return mean(x, dt) + static_cast<T>(math::sqrt(variance(dt))) * z;
        }
    };

} // namespace snicholls::stochastic

#endif /* snicholls_core_stochastic_ornstein_uhlenbeck_hpp */
