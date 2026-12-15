//
//  variance_swap.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief Variance and volatility swaps: realised variance, the fair variance strike by replication, the value of a seasoned swap, and the volatility swap's convexity correction.
/// \ingroup core
///
/// **Overview.** A variance swap pays `N_var (sigma_realised^2 - K_var)` at expiry. Its fair strike is the price of a
/// log contract, replicated by out-of-the-money options (Demeterfi, Derman, Kamal and Zou, "More than you ever
/// wanted to know about volatility swaps", 1999):
///
/// - `realized_variance(prices, periods_per_year, demean)`: the annualised variance of log returns, with or without
///   the mean taken out;
/// - `fair_variance_strike(call_strikes, call_prices, put_strikes, put_prices, forward, df, t)`: the discrete
///   strip. Both strikes run outwards from the boundary `S*` (the calls up, the puts down); the payoff
///   `f(K) = (2 / t) ((K - S*) / S* - ln(K / S*))` is approximated piecewise linearly between strikes, so each
///   option's weight is the change in slope at its strike and the last strike of each strip only closes the last
///   segment (its price is not used). Then `K_var = (2 / t)(ln(F / S*) - F / S* + 1) + sum w Q / df`;
/// - `variance_swap_value(variance_notional, strike, realized, elapsed, implied_remaining, df)`: a seasoned swap,
///   the realised and the implied remaining variance weighted by time;
/// - `vega_to_variance_notional(vega_notional, strike_vol)` (`N_var = N_vega / (2 K_vol)`), and
///   `volatility_swap_strike(expected_variance, variance_of_variance)`: Brockhaus and Long's convexity correction
///   `sqrt(E V) - Var V / (8 (E V)^(3/2))`, an approximation from a second-order expansion of the square root.
///
/// \snippet finance/variance_swap_demo.cpp variance_swap
///
/// **Relationships.** `finance/black76.hpp` (the strip's option prices, in a test or a demo),
/// `stats/accumulators.hpp` (live variance of returns), `math/scalar.hpp`. Group: \ref core.
///
/// **Guarantees.** `constexpr`, no allocation, O(prices) and O(strikes). The strip's weights are computed in one
/// pass over each strip.
///
/// **Errors.** None: \pre at least two prices, positive prices and strikes, strikes strictly monotone outwards from
/// `S*` and the two strips starting at the same `S*`; outside them the arithmetic gives NaN or infinities.
///
/// **Performance.** Not benchmarked: one logarithm per price or strike.
///
/// **Tests and demos.** `tests/finance/variance_swap_test.cpp` (QuantLib 1.44's `ReplicatingVarianceSwapEngine` on a
/// smile as a fixture; the strip converging to a flat volatility's square; realised variance by hand; the
/// seasoned value; the convexity correction below the square root), `demos/finance/variance_swap_demo.cpp`.
///
/// **Dependencies.** `<cstddef>`, `<span>`, `<type_traits>`, `math/scalar.hpp`.
///
/// **Known issues.** The strip's error is that of the piecewise-linear payoff: second order in the strike spacing,
/// and the tails beyond the strips are not replicated. QuantLib's engine uses `2 r` in place of `2 ln(F / S0) / t`,
/// which differs with a dividend yield; this header uses the forward.
///
/// **Status.** New in 0.29.0, experimental.

#ifndef snicholls_core_finance_variance_swap_hpp
#define snicholls_core_finance_variance_swap_hpp

#include <snicholls/core/math/scalar.hpp>

#include <cstddef>
#include <span>
#include <type_traits>

namespace snicholls::finance {

    /// \brief The annualised realised variance of log returns.
    /// \ingroup core
    /// \tparam T The number type.
    /// \param prices The observed prices, oldest first, at least two.
    /// \param periods_per_year The observations a year (252 for daily closes).
    /// \param demean Take the mean return out (dividing by `n - 1`), or not (dividing by `n`, the market's convention).
    /// \return `A / n sum ln(S_i / S_{i-1})^2`, or `A / (n - 1) sum (r_i - mean)^2`.
    template <math::scalar T>
    [[nodiscard]] constexpr T realized_variance(std::type_identity_t<std::span<const T>> prices, const T& periods_per_year, bool demean = false) noexcept
    {
        namespace op = math::op;
        const std::size_t n = prices.size() < 2 ? 0 : prices.size() - 1;
        T sum(0), squares(0);
        for (std::size_t i = 1; i <= n; ++i) {
            const T r = op::log(prices[i] / prices[i - 1]);
            sum += r;
            squares += r * r;
        }
        const T count = T(static_cast<double>(n));
        if (!demean) return periods_per_year * squares / count;
        const T mean = sum / count;
        return periods_per_year * (squares - count * mean * mean) / (count - T(1));
    }

    namespace detail {
        // Sum of weight * price over one strip, weights the changes in slope of the log payoff between strikes
        template <typename T>
        constexpr T strip(std::span<const T> strikes, std::span<const T> prices, const T& boundary, const T& t) noexcept
        {
            namespace op = math::op;
            const auto payoff = [&](const T& k) { return T(2) / t * ((k - boundary) / boundary - op::log(k / boundary)); };
            T total(0), previous(0);
            for (std::size_t i = 0; i + 1 < strikes.size(); ++i) {
                const T slope = op::abs((payoff(strikes[i + 1]) - payoff(strikes[i])) / (strikes[i + 1] - strikes[i]));
                total += (slope - previous) * prices[i];
                previous = slope;
            }
            return total;
        }
    } // namespace detail

    /// \brief The fair variance strike, replicated by out-of-the-money options (the DDKZ discrete strip).
    /// \ingroup core
    /// \tparam T The number type.
    /// \param call_strikes Call strikes, ascending from `S*`. \param call_prices Their prices.
    /// \param put_strikes Put strikes, descending from the same `S*`. \param put_prices Their prices.
    /// \param forward The forward to expiry. \param df The discount factor to expiry. \param t Years to expiry.
    /// \return `K_var`, annualised variance.
    template <math::scalar T>
    [[nodiscard]] constexpr T fair_variance_strike(std::type_identity_t<std::span<const T>> call_strikes, std::type_identity_t<std::span<const T>> call_prices,
                                                   std::type_identity_t<std::span<const T>> put_strikes, std::type_identity_t<std::span<const T>> put_prices,
                                                   const T& forward,
                                                   const std::type_identity_t<T>& df, const std::type_identity_t<T>& t) noexcept
    {
        const T boundary = call_strikes.front(), ratio = forward / boundary;
        const T options = detail::strip(call_strikes, call_prices, boundary, t) + detail::strip(put_strikes, put_prices, boundary, t);
        return T(2) / t * (math::op::log(ratio) - ratio + T(1)) + options / df;
    }

    /// \brief A variance swap's value before expiry, per unit of variance notional times `variance_notional`.
    /// \ingroup core
    /// \param variance_notional `N_var`, paid per unit of variance. \param strike `K_var`.
    /// \param realized The annualised variance realised so far. \param elapsed The fraction of the swap's life elapsed, in [0, 1].
    /// \param implied_remaining The fair variance of the remaining life. \param df The discount factor to expiry.
    /// \return `N_var df (elapsed realized + (1 - elapsed) implied_remaining - K_var)`.
    template <typename N, typename K, typename R, typename E, typename I, typename D>
    [[nodiscard]] constexpr auto variance_swap_value(const N& variance_notional, const K& strike, const R& realized, const E& elapsed,
                                                     const I& implied_remaining, const D& df) noexcept
    {
        return math::op::eval(variance_notional * df * (elapsed * realized + (math::op::lit<1.0>(elapsed) - elapsed) * implied_remaining - strike));
    }

    /// \brief The variance notional of a swap quoted in vega: `N_vega / (2 K_vol)`.
    /// \ingroup core
    /// \param vega_notional The P&L per volatility point (per unit of volatility). \param strike_vol The volatility strike, `sqrt(K_var)`.
    /// \return `N_var`.
    template <typename V, typename K>
    [[nodiscard]] constexpr auto vega_to_variance_notional(const V& vega_notional, const K& strike_vol) noexcept
    {
        return math::op::eval(vega_notional / (math::op::lit<2.0>(strike_vol) * strike_vol));
    }

    /// \brief A volatility swap's fair strike from the variance's mean and variance (Brockhaus and Long, 2000), an approximation.
    /// \ingroup core
    /// \param expected_variance `E[V]`, the fair variance strike. \param variance_of_variance `Var[V]`.
    /// \return `sqrt(E V) - Var V / (8 (E V)^(3/2))`, below `sqrt(E V)` by the convexity of the square root.
    template <typename E, typename W>
    [[nodiscard]] constexpr auto volatility_swap_strike(const E& expected_variance, const W& variance_of_variance) noexcept
    {
        const auto root = math::op::eval(math::op::sqrt(expected_variance));
        return math::op::eval(root - variance_of_variance / (math::op::lit<8.0>(root) * expected_variance * root));
    }

} // namespace snicholls::finance

#endif // snicholls_core_finance_variance_swap_hpp
