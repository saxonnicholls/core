//
//  jacobi.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::stochastic::jacobi`: the Jacobi diffusion dX = κ(θ - X)dt + σ sqrt((X - a)(b - X)) dW on [a, b], its exact conditional mean and variance, its stationary Beta law, the boundary condition, and two simulation steps that never leave [a, b].
/// \ingroup core
///
/// **Overview.** A mean-reverting state that cannot leave an interval: a fraction (of a ladder sold, of a book
/// filled), a correlation, a basis held inside a band. The diffusion vanishes at both ends, so the process stays in
/// `[a, b]`. It is a polynomial diffusion: the drift is affine and the squared diffusion quadratic, so its
/// conditional moments solve linear equations and are known in closed form for any step.
///
/// - `mean(x, dt)` = `θ + (x - θ) e^(-κ dt)`, the Ornstein-Uhlenbeck mean.
/// - `variance(x, dt)`: with `d = x - θ`, `g₀ = (θ - a)(b - θ)`, `g₁ = a + b - 2θ`, `λ = 2κ + σ²` and
///   `φ(r) = (1 - e^(-r dt)) / r`,
///   `σ² g₀ φ(λ) + σ² g₁ d e^(-κ dt) φ(κ + σ²) - d² e^(-2κ dt) (1 - e^(-σ² dt))`. It solves
///   `v' = -λ v + σ² (m - a)(b - m)` from `v(0) = 0`, `m` the mean, and is `σ² (x - a)(b - x) dt` to first order.
/// - The stationary law: `(X - a) / (b - a) ~ Beta(α, β)`, `α = 2κ(θ - a) / (σ²(b - a))`,
///   `β = 2κ(b - θ) / (σ²(b - a))` (`stationary_beta()`); its mean `θ` and variance `σ² g₀ / (2κ + σ²)`.
/// - `boundaries()`: the Feller-type condition. The lower end is never reached from inside when `α >= 1`, that is
///   `2κ(θ - a) >= σ² (b - a)`; the upper when `β >= 1`. Otherwise the process touches the end and is reflected
///   by the drift.
/// - `beta_step(g, x, dt)`: a draw from the scaled Beta law with the exact conditional mean and variance (moment
///   matching). It is inside `[a, b]` by construction, exact in the first two conditional moments for any `dt`,
///   and exact in law at stationarity (as `dt → ∞` the matched Beta is the stationary one). Its bias is in the third
///   and higher conditional moments, which are not matched; it vanishes as `dt` grows and is `O(dt)` in the
///   skewness as `dt → 0`, where both laws tend to the same Gaussian.
/// - `euler_step(x, dt, z)`: Euler-Maruyama, `x + κ(θ - x)dt + σ sqrt((x - a)(b - x)) sqrt(dt) z`, clipped to
///   `[a, b]`: one normal, the cheapest, weak order one, but the clip adds mass at the ends that the process does
///   not have (a bias of order `sqrt(dt)` near a reachable end). For a quick path or a device kernel, not for
///   pricing.
///
/// \snippet stochastic/jacobi_demo.cpp jacobi
///
/// **Relationships.** `stochastic/ornstein_uhlenbeck.hpp` (the same drift on the line), `stats/gamma.hpp`
/// (`beta`, the step's draw and a stationary draw: `a + (b - a) beta(g, α, β)`), `stats/normal.hpp` (the Euler
/// step's normal). Group: \ref core.
///
/// **Implementations.** The variance is derived from the moment equations, not from a series: every `1 - e^(-r dt)`
/// is `-expm1(-r dt)`, so small steps and small `σ` keep their digits, and `κ = 0` (a martingale on `[a, b]`) needs
/// no special case. The Beta step's shapes are `p = ν μ`, `q = ν (1 - μ)` with `μ = (m - a) / (b - a)`,
/// `ν = μ(1 - μ)(b - a)² / v - 1`.
///
/// **Guarantees.** `constexpr`, `noexcept` for the standard floating-point types and when the generator is, no
/// allocation: an aggregate of `κ`, `θ`, `σ`, `a`, `b`, trivially copyable. `beta_step` and `euler_step` return a
/// value in `[a, b]`. The moments are computed in `T` with `math`'s functions; `beta_step` draws in `double`.
///
/// **Errors.** None. \pre `a < b`, `a <= θ <= b`, `κ >= 0`, `σ >= 0`, `a <= x <= b`, `dt >= 0`.
///
/// **Performance.** Not benchmarked: `mean` is one `exp`, `variance` three `expm1` and an `exp`; `beta_step` adds two
/// Gamma draws (`stats/gamma.hpp`, benchmarked there).
///
/// **Tests and demos.** `tests/stochastic/jacobi_test.cpp`, `demos/stochastic/jacobi_demo.cpp`.
///
/// **Dependencies.** `<type_traits>`, `math/constexpr_math.hpp`, `stats/gamma.hpp`,
/// `stats/random.hpp`, `stochastic/ornstein_uhlenbeck.hpp`.
///
/// **Known issues.** Where the process is absorbed (`κ = 0` and `dt` large, or `κ / σ²` tiny) the matched Beta's shapes
/// tend to zero and the law to two points at the ends; the step floors `ν` at `1e-12`, so it stays a Beta draw.
///
/// **Status.** Experimental, new in 0.47.0.

#ifndef snicholls_core_stochastic_jacobi_hpp
#define snicholls_core_stochastic_jacobi_hpp

#include <snicholls/core/math/constexpr_math.hpp>
#include <snicholls/core/stats/gamma.hpp>
#include <snicholls/core/stats/random.hpp>
#include <snicholls/core/stochastic/ornstein_uhlenbeck.hpp>

#include <type_traits>

namespace snicholls::stochastic {

    namespace detail::jacobi {
        // x clipped to [a, b]
        template <typename T>
        constexpr T clip(T x, T a, T b) noexcept(ou::nothrow<T>)
        {
            return x < a ? a : (b < x ? b : x);
        }
    } // namespace detail::jacobi

    /// \brief The two shapes of a Beta law. \tparam T The number type.
    /// \ingroup core
    template <math::math_number T>
    struct beta_shapes {
        T alpha{};  ///< α, the shape at the lower end.
        T beta{};   ///< β, the shape at the upper end.
    };

    /// \brief Whether each end of a Jacobi diffusion's interval is unattainable from inside (the Feller-type
    /// condition). \ingroup core
    struct jacobi_boundaries {
        bool lower_unattainable = false;  ///< `2κ(θ - a) >= σ² (b - a)`: `a` is never reached.
        bool upper_unattainable = false;  ///< `2κ(b - θ) >= σ² (b - a)`: `b` is never reached.

        /// \brief Two conditions are equal when both ends agree. \return Whether they are equal.
        friend constexpr bool operator==(const jacobi_boundaries&, const jacobi_boundaries&) noexcept = default;
    };

    /// \brief The Jacobi diffusion dX = κ(θ - X)dt + σ sqrt((X - a)(b - X)) dW on `[a, b]`.
    /// \ingroup core
    /// \tparam T The number type.
    template <math::math_number T = double>
    struct jacobi {
        T kappa{};      ///< κ, the rate of mean reversion; at least zero.
        T theta{};      ///< θ, the long-run mean, in `[a, b]`.
        T sigma{};      ///< σ, the volatility scale; at least zero.
        T lower{0};     ///< a, the lower end.
        T upper{1};     ///< b, the upper end, above `a`.

        /// \brief `E[X(t + dt) | X(t) = x]`. \param x The value now. \param dt The step, at least zero.
        /// \return `θ + (x - θ) e^(-κ dt)`.
        [[nodiscard]] constexpr T mean(T x, T dt) const noexcept(detail::ou::nothrow<T>)
        {
            return ornstein_uhlenbeck<T>{kappa, theta, T(0)}.mean(x, dt);
        }

        /// \brief `Var[X(t + dt) | X(t) = x]`, in closed form. \param x The value now. \param dt The step, at least zero.
        /// \return The variance (see the file's overview).
        [[nodiscard]] constexpr T variance(T x, T dt) const noexcept(detail::ou::nothrow<T>)
        {
            using detail::ou::decay_integral;
            const T s2 = sigma * sigma, d = x - theta;
            const T g0 = (theta - lower) * (upper - theta), g1 = lower + upper - T(2) * theta;
            const T e = static_cast<T>(math::exp(-kappa * dt));
            const T v = s2 * g0 * decay_integral(T(2) * kappa + s2, dt) + s2 * g1 * d * e * decay_integral(kappa + s2, dt) +
                        d * d * e * e * static_cast<T>(math::expm1(-s2 * dt));
            return v > T(0) ? v : T(0);
        }

        /// \brief The stationary law's mean. \return `θ`.
        [[nodiscard]] constexpr T stationary_mean() const noexcept(detail::ou::nothrow<T>) { return theta; }

        /// \brief The stationary law's variance. \return `σ² (θ - a)(b - θ) / (2κ + σ²)`.
        [[nodiscard]] constexpr T stationary_variance() const noexcept(detail::ou::nothrow<T>)
        {
            return sigma * sigma * (theta - lower) * (upper - theta) / (T(2) * kappa + sigma * sigma);
        }

        /// \brief The stationary law of `(X - a) / (b - a)`, a Beta law.
        /// \return `{2κ(θ - a) / (σ²(b - a)), 2κ(b - θ) / (σ²(b - a))}`; infinite at `σ = 0`.
        [[nodiscard]] constexpr beta_shapes<T> stationary_beta() const noexcept(detail::ou::nothrow<T>)
        {
            const T c = T(2) * kappa / (sigma * sigma * (upper - lower));
            return {c * (theta - lower), c * (upper - theta)};
        }

        /// \brief Which ends the process never reaches from inside. \return The Feller-type conditions.
        [[nodiscard]] constexpr jacobi_boundaries boundaries() const noexcept(detail::ou::nothrow<T>)
        {
            const T s = sigma * sigma * (upper - lower);
            return {T(2) * kappa * (theta - lower) >= s, T(2) * kappa * (upper - theta) >= s};
        }

        /// \brief A draw of `X(t + dt)` from the scaled Beta law with the exact conditional mean and variance.
        /// \tparam G A `full_range_generator`.
        /// \param g The generator: one `stats::beta` draw, none when the variance is zero.
        /// \param x The value now, in `[a, b]`. \param dt The step, at least zero.
        /// \return The draw, in `[a, b]`.
        template <stats::full_range_generator G>
        [[nodiscard]] constexpr T beta_step(G& g, T x, T dt) const noexcept(detail::ou::nothrow<T> && noexcept(g()))
        {
            const T m = mean(x, dt), v = variance(x, dt), w = upper - lower;
            const T mu = (m - lower) / w;
            if (!(v > T(0)) || !(mu > T(0)) || !(mu < T(1)))
                return detail::jacobi::clip(m, lower, upper);
            T nu = mu * (T(1) - mu) * w * w / v - T(1);
            if (!(nu > T(1e-12)))
                nu = T(1e-12);
            const double y = stats::beta(g, static_cast<double>(nu * mu), static_cast<double>(nu * (T(1) - mu)));
            return detail::jacobi::clip(lower + w * static_cast<T>(y), lower, upper);
        }

        /// \brief An Euler-Maruyama step clipped to `[a, b]`: cheap and biased near a reachable end.
        /// \param x The value now, in `[a, b]`. \param dt The step, at least zero. \param z A standard normal draw.
        /// \return `x + κ(θ - x)dt + σ sqrt((x - a)(b - x) dt) z`, clipped to `[a, b]`.
        [[nodiscard]] constexpr T euler_step(T x, T dt, T z) const noexcept(detail::ou::nothrow<T>)
        {
            const T g = (x - lower) * (upper - x);
            const T y = x + kappa * (theta - x) * dt + sigma * static_cast<T>(math::sqrt((g > T(0) ? g : T(0)) * dt)) * z;
            return detail::jacobi::clip(y, lower, upper);
        }
    };

} // namespace snicholls::stochastic

#endif /* snicholls_core_stochastic_jacobi_hpp */
