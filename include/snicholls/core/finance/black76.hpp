//
//  black76.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief Black-76: options on a forward, its greeks, the displaced and digital forms, caplets, swaptions and the implied volatility.
/// \ingroup core
///
/// **Overview.** Black's model prices an option on a forward `F` (a future, a forward rate, a forward swap rate)
/// with a lognormal volatility and a discount factor to the payment date:
/// `df * w * (F N(w d1) - K N(w d2))`, `d1 = (ln(F/K) + vol^2 t / 2) / (vol sqrt t)`, `w` +1 for a call, -1 for a
/// put. The closed forms are tier A of `math/scalar.hpp`: each argument its own type, the kind a template argument,
/// so one definition runs on `double`, on `math::dual` (exact greeks of anything) and on symbolic values.
///
/// - `black76<kind>(f, k, vol, t, df)`, `displaced_black76<kind>(f, k, shift, vol, t, df)` (shifted lognormal,
///   for negative rates), `black76_digital<kind>(f, k, vol, t, df)` (cash-or-nothing: `df N(w d2)`);
/// - `caplet<kind>(f, k, vol, t_fix, accrual, df_pay)` (a floorlet with `put`), `swaption_black<kind>(annuity,
///   forward_swap_rate, k, vol, t)` (a payer with `call`);
/// - `black76_greeks<kind>(f, k, vol, t, df)`: delta and gamma to the forward, vega, vanna, volga, theta and rho
///   as a `finance::greeks`, closed form;
/// - `black76_implied_vol(kind, price, f, k, t, df)` (tier B): the volatility that reprices, a `result`; with a
///   dual price (or dual inputs) the volatility comes back as a dual, its tangents exact by `math::solve_tangent`.
///
/// Garman-Kohlhagen (an FX option on spot) is `black_scholes` in `option_pricing.hpp` with the yield set to the
/// foreign rate; on the FX forward it is `black76` with the domestic discount factor.
///
/// \snippet finance/black76_demo.cpp black76
///
/// \snippet finance/black76_demo.cpp implied
///
/// **Relationships.** `finance/bachelier.hpp` (the normal model), `finance/option_pricing.hpp` (Black-Scholes on
/// spot, `option_kind`), `finance/attribution.hpp` (`greeks`), `math/scalar.hpp`, `math/dual.hpp`,
/// `math/roots.hpp`. Group: \ref core.
///
/// **Guarantees.** `constexpr`, no allocation, O(1): one logarithm, one square root, two normal distribution
/// functions; the implied volatility a bounded safeguarded Newton search. The greeks are in the units of the inputs:
/// delta and gamma per unit of forward, vega per unit of volatility. Theta and rho read the discount factor as
/// `df = e^{-r t}` at a fixed rate with the forward held (the futures-option convention): `rho = dV/dr = -t V`,
/// `theta = dV/d(calendar time) = -dV/dt = -df F n(d1) vol / (2 sqrt t) + r V`, `r = -ln(df) / t`.
///
/// **Errors.** The closed forms return what the arithmetic gives (\pre positive `f`, `k`, `vol`, `t`; `f + shift`
/// and `k + shift` positive). `black76_implied_vol` returns `implied_vol_errc`: `bad_input` (a non-positive or NaN
/// input), `below_intrinsic`, `above_maximum` (no volatility reprices), `did_not_converge`.
///
/// **Performance.** Not benchmarked: the closed form is `option_pricing`'s `black_scholes` on a forward (63 ns there,
/// per option, Release, 2026-11-26).
///
/// **Tests and demos.** `tests/finance/black76_test.cpp` (QuantLib 1.44's `blackFormula`, `BlackCalculator` and
/// `blackFormulaImpliedStdDev` as fixtures, every greek three ways: closed form, dual and central differences,
/// put-call parity, the symbolic stand-in), `demos/finance/black76_demo.cpp`.
///
/// **Dependencies.** `<concepts>`, `<cstddef>`, `<cstdint>`, `<limits>`, `<utility>`, `finance/attribution.hpp`, `finance/option_kind.hpp`,
/// `math/dual.hpp`, `math/roots.hpp`, `math/scalar.hpp`, `result.hpp`.
///
/// **Known issues.** Far from the money the vega is tiny and the implied volatility is ill-conditioned: the search
/// still brackets and bisects, but a price at the edge of its rounding gives a volatility good to a few digits only.
///
/// **Status.** New in 0.29.0, experimental.

#ifndef snicholls_core_finance_black76_hpp
#define snicholls_core_finance_black76_hpp

#include <snicholls/core/finance/attribution.hpp>
#include <snicholls/core/finance/option_kind.hpp>
#include <snicholls/core/math/dual.hpp>
#include <snicholls/core/math/roots.hpp>
#include <snicholls/core/math/scalar.hpp>
#include <snicholls/core/result.hpp>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace snicholls::finance {

    /// \brief Why no implied volatility was found.
    /// \ingroup core
    enum class implied_vol_errc : std::uint8_t {
        bad_input = 1,         ///< A forward, strike, expiry or discount factor not positive, or a NaN.
        below_intrinsic = 2,   ///< The price is below the option's intrinsic value: no volatility reprices it.
        above_maximum = 3,     ///< The price is at or above the model's limit (the discounted forward for a call).
        did_not_converge = 4,  ///< The search used its budget.
    };

    namespace detail {
        // `+1` or `-1` for the kind, in the family of `like`
        template <option_kind Kind, typename L>
        constexpr auto kind_sign(const L& like)
        {
            return math::op::lit<Kind == option_kind::call ? 1.0 : -1.0>(like);
        }
    } // namespace detail

    /// \brief The Black-76 price of a European option on a forward.
    /// \ingroup core
    /// \tparam Kind Call or put.
    /// \param f The forward. \param k The strike. \param vol The lognormal volatility. \param t Years to expiry.
    /// \param df The discount factor to payment.
    /// \return `w df (F N(w d1) - K N(w d2))`.
    template <option_kind Kind, typename F, typename K, typename V, typename Tm, typename D>
    [[nodiscard]] constexpr auto black76(const F& f, const K& k, const V& vol, const Tm& t, const D& df) noexcept
    {
        namespace op = math::op;
        const auto sd = op::eval(vol * op::sqrt(t));
        const auto d1 = op::eval((op::log(f / k) + op::lit<0.5>(f) * sd * sd) / sd);
        const auto d2 = op::eval(d1 - sd);
        const auto w = op::eval(detail::kind_sign<Kind>(f));
        return op::eval(w * df * (f * op::normal_cdf(w * d1) - k * op::normal_cdf(w * d2)));
    }

    /// \brief The shifted-lognormal Black-76 price: `black76` on `f + shift` and `k + shift`.
    /// \ingroup core
    /// \tparam Kind Call or put.
    /// \param f The forward. \param k The strike. \param shift The displacement. \param vol The volatility of `f + shift`.
    /// \param t Years to expiry. \param df The discount factor to payment.
    /// \return The price.
    template <option_kind Kind, typename F, typename K, typename S, typename V, typename Tm, typename D>
    [[nodiscard]] constexpr auto displaced_black76(const F& f, const K& k, const S& shift, const V& vol, const Tm& t, const D& df) noexcept
    {
        return math::op::eval(black76<Kind>(f + shift, k + shift, vol, t, df));
    }

    /// \brief A cash-or-nothing digital under Black-76: one unit paid if the forward ends beyond the strike.
    /// \ingroup core
    /// \tparam Kind Call (pays above the strike) or put (below).
    /// \param f The forward. \param k The strike. \param vol The volatility. \param t Years to expiry.
    /// \param df The discount factor to payment.
    /// \return `df N(w d2)`.
    template <option_kind Kind, typename F, typename K, typename V, typename Tm, typename D>
    [[nodiscard]] constexpr auto black76_digital(const F& f, const K& k, const V& vol, const Tm& t, const D& df) noexcept
    {
        namespace op = math::op;
        const auto sd = op::eval(vol * op::sqrt(t));
        const auto d2 = op::eval((op::log(f / k) - op::lit<0.5>(f) * sd * sd) / sd);
        return op::eval(df * op::normal_cdf(detail::kind_sign<Kind>(f) * d2));
    }

    /// \brief A caplet (`call`) or floorlet (`put`) on a forward rate, per unit of notional.
    /// \ingroup core
    /// \tparam Kind Call for a caplet, put for a floorlet.
    /// \param f The forward rate. \param k The strike rate. \param vol The volatility. \param t_fix Years to the fixing.
    /// \param accrual The period's year fraction. \param df_pay The discount factor to the payment date.
    /// \return `accrual * black76(f, k, vol, t_fix, df_pay)`.
    template <option_kind Kind, typename F, typename K, typename V, typename Tm, typename A, typename D>
    [[nodiscard]] constexpr auto caplet(const F& f, const K& k, const V& vol, const Tm& t_fix, const A& accrual, const D& df_pay) noexcept
    {
        return math::op::eval(accrual * black76<Kind>(f, k, vol, t_fix, df_pay));
    }

    /// \brief A European swaption under Black: `call` a payer, `put` a receiver, per unit of notional.
    /// \ingroup core
    /// \tparam Kind Call for a payer, put for a receiver.
    /// \param annuity The swap's annuity (`sum accrual * df`). \param s The forward swap rate. \param k The strike.
    /// \param vol The volatility. \param t Years to expiry.
    /// \return `annuity * black76(s, k, vol, t, 1)`.
    template <option_kind Kind, typename A, typename S, typename K, typename V, typename Tm>
    [[nodiscard]] constexpr auto swaption_black(const A& annuity, const S& s, const K& k, const V& vol, const Tm& t) noexcept
    {
        return math::op::eval(annuity * black76<Kind>(s, k, vol, t, math::op::lit<1.0>(s)));
    }

    /// \brief The Black-76 greeks in closed form: delta and gamma to the forward, vega, vanna, volga, theta, rho.
    /// \ingroup core
    /// \tparam Kind Call or put.
    /// \tparam T The number type, a closed scalar.
    /// \param f The forward. \param k The strike. \param vol The volatility. \param t Years to expiry.
    /// \param df The discount factor, read as `e^{-r t}` for theta and rho (the file's Guarantees).
    /// \return The greeks per unit of the option.
    template <option_kind Kind, math::scalar T>
    [[nodiscard]] constexpr greeks<T> black76_greeks(const T& f, const std::type_identity_t<T>& k, const std::type_identity_t<T>& vol,
                                                     const std::type_identity_t<T>& t, const std::type_identity_t<T>& df) noexcept
    {
        namespace op = math::op;
        const T root_t = op::sqrt(t), sd = vol * root_t;
        const T d1 = (op::log(f / k) + T(0.5) * sd * sd) / sd, d2 = d1 - sd;
        const T w = detail::kind_sign<Kind>(f), n1 = op::normal_pdf(d1);
        const T value = black76<Kind>(f, k, vol, t, df);
        const T vega = df * f * n1 * root_t;
        const T rate = -op::log(df) / t;
        return {.delta = w * df * op::normal_cdf(w * d1),
                .gamma = df * n1 / (f * sd),
                .vega = vega,
                .vanna = -df * n1 * d2 / vol,
                .volga = vega * d1 * d2 / vol,
                .theta = -df * f * n1 * vol / (T(2) * root_t) + rate * value,
                .rho = -t * value};
    }

    namespace detail {
        // The Black-76 volatility of an undiscounted price p, by a safeguarded Newton search on [0, vol_max] with the
        // vega from one dual evaluation.
        template <std::floating_point T>
        constexpr result<T, implied_vol_errc> black76_vol(option_kind kind, T price, T f, T k, T t, T df) noexcept
        {
            if (!(f > T(0)) || !(k > T(0)) || !(t > T(0)) || !(df > T(0)) || math::is_nan(price))
                return err(implied_vol_errc::bad_input);
            const bool call = kind == option_kind::call;
            const T p = price / df, intrinsic = math::op::positive_part(call ? f - k : k - f), limit = call ? f : k;
            if (p < intrinsic * (T(1) - T(4) * std::numeric_limits<T>::epsilon()))
                return err(implied_vol_errc::below_intrinsic);
            if (!(p < limit))
                return err(implied_vol_errc::above_maximum);
            if (!(p > intrinsic))
                return ok(T(0));
            const auto value_and_vega = [&](T v) {
                const auto y = call ? black76<option_kind::call>(f, k, math::variable<0, 1>(v), t, T(1))
                                    : black76<option_kind::put>(f, k, math::variable<0, 1>(v), t, T(1));
                return std::pair<T, T>{y.v - p, y.d[0]};
            };
            // Brenner-Subrahmanyam's at-the-money guess, and a top where the price is all but its limit
            const T guess = math::op::sqrt(T(2) * math::pi / t) * p / f;
            T hi = T(4) / math::op::sqrt(t);
            for (int i = 0; i < 16 && value_and_vega(hi).first < T(0); ++i) hi *= T(2);
            const auto r = math::newton_safeguarded(value_and_vega, std::numeric_limits<T>::epsilon(), hi, guess, T(0));
            if (r.status != math::root_status::converged)
                return err(implied_vol_errc::did_not_converge);
            return ok(r.x);
        }
    } // namespace detail

    /// \brief The Black-76 implied volatility: the `vol` with `black76(f, k, vol, t, df) == price`.
    /// \ingroup core
    /// \tparam T A floating type.
    /// \param kind Call or put. \param price The option's price. \param f The forward. \param k The strike.
    /// \param t Years to expiry. \param df The discount factor.
    /// \return The volatility, or why there is none; zero for a price equal to the intrinsic value.
    template <std::floating_point T>
    [[nodiscard]] constexpr result<T, implied_vol_errc> black76_implied_vol(option_kind kind, T price, std::type_identity_t<T> f, std::type_identity_t<T> k,
                                                                            std::type_identity_t<T> t, std::type_identity_t<T> df) noexcept
    {
        return detail::black76_vol(kind, price, f, k, t, df);
    }

    /// \brief The Black-76 implied volatility as a dual: its tangents follow those of the price and of any dual input.
    /// \ingroup core
    /// \tparam T A floating type. \tparam N The tangents.
    /// \param kind Call or put. \param price The price, a dual. \param f The forward. \param k The strike.
    /// \param t Years to expiry. \param df The discount factor; each a `T` or a `dual<T, N>`.
    /// \return The volatility with `d vol = (d price - dV) / vega` along every tangent (implicit-function theorem).
    template <std::floating_point T, std::size_t N, math::dual_or_value<T, N> F, math::dual_or_value<T, N> K, math::dual_or_value<T, N> Tm,
              math::dual_or_value<T, N> D>
    [[nodiscard]] constexpr result<math::dual<T, N>, implied_vol_errc> black76_implied_vol(option_kind kind, const math::dual<T, N>& price, const F& f,
                                                                                          const K& k, const Tm& t, const D& df) noexcept
    {
        const auto v = detail::black76_vol(kind, price.v, math::value_of(f), math::value_of(k), math::value_of(t), math::value_of(df));
        if (!v.is_ok())
            return err(v.unwrap_err_unchecked());
        if (!(*v > T(0)))
            return ok(math::dual<T, N>(*v));   // at the intrinsic value: no vega to divide by
        const auto g = [kind](const auto& vol, const auto& pr, const auto& ff, const auto& kk, const auto& tt, const auto& dd) {
            return kind == option_kind::call ? black76<option_kind::call>(ff, kk, vol, tt, dd) - pr : black76<option_kind::put>(ff, kk, vol, tt, dd) - pr;
        };
        return ok(math::solve_tangent<N>(g, *v, price, f, k, t, df));
    }

} // namespace snicholls::finance

#endif // snicholls_core_finance_black76_hpp
