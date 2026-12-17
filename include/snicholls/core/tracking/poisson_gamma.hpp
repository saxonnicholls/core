//
//  poisson_gamma.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::tracking::gamma_intensity` with `intensity_predict`, `intensity_update` and the negative-binomial predictive: West and Harrison's dynamic Poisson-gamma filter for an arrival rate seen only through counts.
/// \ingroup core
///
/// **Overview.** An intensity λ (buyers a minute, detections a scan, faults a day) is never observed; counts of
/// events over known exposures are. With a Gamma prior the Poisson update is conjugate, and West and Harrison's
/// discount (*Bayesian Forecasting and Dynamic Models*, 2nd ed., 1997, §14.4; Harvey and Fernandes, *Time series
/// models for count or qualitative observations*, JBES 7(4), 1989) lets λ drift without a model of how:
///
/// - `gamma_intensity<T>{α, β}`: λ ~ Gamma(shape α, rate β); `mean()` = `α / β`, `variance()` = `α / β²`.
/// - `intensity_predict(s, ω)`: `α ← ω α`, `β ← ω β`, discount `ω` in `(0, 1]`. The mean is kept and the variance
///   divided by `ω`: old evidence is worth `ω` of new. `ω = 1` is a constant rate. For steps of unequal length, take
///   `ω = ω₁^dt` with `ω₁` the discount per unit of time.
/// - `intensity_update(s, k, e)`: `k` events over exposure `e` (time, or time times size): `α ← α + k`,
///   `β ← β + e`. Exact, by conjugacy.
/// - `intensity_log_predictive(s, k, e)`, `intensity_predictive(s, k, e)`: the probability of `k` events over `e`
///   before seeing them, the negative binomial
///   `Γ(α + k) / (Γ(α) k!) (β / (β + e))^α (e / (β + e))^k`, for a likelihood, a test of the model, or the
///   chance of no fill in the next minute.
///
/// The filter's state is the arrival rate of a Cox process (a Poisson process with a random intensity): between
/// updates the counts are negative binomial, overdispersed by the uncertainty in λ.
///
/// \snippet tracking/poisson_gamma_demo.cpp poisson_gamma
///
/// **Relationships.** The filters beside it: `tracking/kalman.hpp` (a Gaussian state), `tracking/discrete.hpp` (a
/// category), `tracking/particle.hpp` (a particle filter, for a rate with a model: `log λ` an Ornstein-Uhlenbeck
/// process, `tracking::mean_reverting`, with a Poisson likelihood). `stats/gamma.hpp` and `stats/poisson.hpp` draw
/// from the prior and the predictive. Not a Stone Soup port: Stone Soup has no count filter. Group: \ref core.
///
/// **Implementations.** The predictive is computed in logarithms, `math::lgamma` and `math::log1p`, so it is finite
/// for any `α`, `β`, `k` and `e` and accurate in the tails.
///
/// **Guarantees.** `constexpr`, `noexcept` for the standard floating-point types, no allocation. The state is an
/// aggregate of two numbers, trivially copyable. `intensity_update` is exact; the discount keeps the mean.
///
/// **Errors.** None. \pre `α > 0`, `β > 0`, `0 < ω <= 1`, `k >= 0`, `e >= 0` (asserted). With `e = 0` the
/// predictive is 1 at `k = 0` and 0 elsewhere.
///
/// **Performance.** Not benchmarked: predict and update are two operations each; the predictive is three `lgamma`
/// and two logarithms.
///
/// **Tests and demos.** `tests/tracking/poisson_gamma_test.cpp`, `demos/tracking/poisson_gamma_demo.cpp`.
///
/// **Dependencies.** `<cassert>`, `<cstdint>`, `<limits>`, `<type_traits>`, `math/constexpr_math.hpp`.
///
/// **Known issues.** The discount is the whole dynamic model: it says how fast λ may move, not where it tends. A rate
/// that reverts to a level is better filtered by particles over `log λ` (Relationships).
///
/// **Status.** Experimental, new in 0.47.0.

#ifndef snicholls_core_tracking_poisson_gamma_hpp
#define snicholls_core_tracking_poisson_gamma_hpp

#include <snicholls/core/math/constexpr_math.hpp>

#include <cassert>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace snicholls::tracking {

    namespace detail::poisson_gamma {
        // Whether the arithmetic cannot throw: the standard floating-point types.
        template <typename T>
        inline constexpr bool nothrow = std::is_floating_point_v<T>;
    } // namespace detail::poisson_gamma

    /// \brief A Gamma(shape α, rate β) belief about an intensity λ.
    /// \ingroup core
    /// \tparam T The number type.
    template <math::math_number T = double>
    struct gamma_intensity {
        T alpha{1};  ///< α, the shape: the prior's worth in events.
        T beta{1};   ///< β, the rate: the prior's worth in exposure.

        /// \brief The posterior mean of λ. \return `α / β`.
        [[nodiscard]] constexpr T mean() const noexcept(detail::poisson_gamma::nothrow<T>) { return alpha / beta; }
        /// \brief The posterior variance of λ. \return `α / β²`.
        [[nodiscard]] constexpr T variance() const noexcept(detail::poisson_gamma::nothrow<T>) { return alpha / (beta * beta); }

        /// \brief Two beliefs are equal when both parameters are. \return Whether they are equal.
        friend constexpr bool operator==(const gamma_intensity&, const gamma_intensity&) = default;
    };

    /// \brief The discounted prediction: `α ← ω α`, `β ← ω β`; the mean is kept, the variance divided by `ω`.
    /// \ingroup core
    /// \tparam T The number type.
    /// \param s The belief now.
    /// \param discount `ω`, in `(0, 1]`; 1 keeps the belief.
    /// \return The belief one step on.
    template <math::math_number T>
    [[nodiscard]] constexpr gamma_intensity<T> intensity_predict(const gamma_intensity<T>& s, std::type_identity_t<T> discount) noexcept(detail::poisson_gamma::nothrow<T>)
    {
        assert(discount > T(0) && discount <= T(1) && "snicholls::tracking::intensity_predict: the discount is in (0, 1]");
        return {discount * s.alpha, discount * s.beta};
    }

    /// \brief The conjugate update with `k` events over exposure `e`: `α ← α + k`, `β ← β + e`.
    /// \ingroup core
    /// \tparam T The number type.
    /// \param s The predicted belief.
    /// \param count `k`, the events seen.
    /// \param exposure `e`, at least zero: the time (or time times size) they were seen over.
    /// \return The posterior belief.
    template <math::math_number T>
    [[nodiscard]] constexpr gamma_intensity<T> intensity_update(const gamma_intensity<T>& s, std::uint64_t count, std::type_identity_t<T> exposure) noexcept(detail::poisson_gamma::nothrow<T>)
    {
        assert(exposure >= T(0) && "snicholls::tracking::intensity_update: the exposure is at least zero");
        return {s.alpha + static_cast<T>(count), s.beta + exposure};
    }

    /// \brief The log-probability of `k` events over exposure `e` under the belief: the negative binomial.
    /// \ingroup core
    /// \tparam T The number type.
    /// \param s The predicted belief.
    /// \param count `k`.
    /// \param exposure `e`, at least zero.
    /// \return `log Γ(α + k) - log Γ(α) - log k! - α log(1 + e/β) + k log(e / (β + e))`; at `e = 0`, 0 for `k = 0`
    ///         and minus infinity otherwise.
    template <math::math_number T>
    [[nodiscard]] constexpr T intensity_log_predictive(const gamma_intensity<T>& s, std::uint64_t count, std::type_identity_t<T> exposure) noexcept(detail::poisson_gamma::nothrow<T>)
    {
        assert(exposure >= T(0) && "snicholls::tracking::intensity_log_predictive: the exposure is at least zero");
        if (exposure == T(0))
            return count == 0 ? T(0) : -std::numeric_limits<T>::infinity();
        const T k = static_cast<T>(count);
        T l = static_cast<T>(math::lgamma(s.alpha + k)) - static_cast<T>(math::lgamma(s.alpha)) - static_cast<T>(math::lgamma(k + T(1))) -
              s.alpha * static_cast<T>(math::log1p(exposure / s.beta));
        if (count != 0)
            l += k * static_cast<T>(math::log(exposure / (s.beta + exposure)));
        return l;
    }

    /// \brief The probability of `k` events over exposure `e` under the belief: the negative binomial.
    /// \ingroup core
    /// \tparam T The number type.
    /// \param s The predicted belief. \param count `k`. \param exposure `e`, at least zero.
    /// \return `exp(intensity_log_predictive(s, k, e))`.
    template <math::math_number T>
    [[nodiscard]] constexpr T intensity_predictive(const gamma_intensity<T>& s, std::uint64_t count, std::type_identity_t<T> exposure) noexcept(detail::poisson_gamma::nothrow<T>)
    {
        return static_cast<T>(math::exp(intensity_log_predictive(s, count, exposure)));
    }

} // namespace snicholls::tracking

#endif /* snicholls_core_tracking_poisson_gamma_hpp */
