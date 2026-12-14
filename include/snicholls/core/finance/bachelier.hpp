//
//  bachelier.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief The Bachelier (normal) model: options on a forward with an absolute volatility, its greeks and the implied normal volatility.
/// \ingroup core
///
/// **Overview.** Under Bachelier the forward moves by `normal_vol * sqrt(t)` in absolute terms, so it may go
/// negative: the model of rates desks since negative rates. A European option on the forward is worth
/// `df (w (F - K) N(w d) + vol sqrt(t) n(d))`, `d = (F - K) / (vol sqrt t)`. The closed forms are tier A of
/// `math/scalar.hpp` (each argument its own type, the kind a template argument), so they run on `double`, on
/// `math::dual` and on symbolic values.
///
/// - `bachelier<kind>(f, k, normal_vol, t, df)`;
/// - `bachelier_greeks<kind>(f, k, normal_vol, t, df)`: delta, gamma, vega (per unit of normal vol), vanna, volga,
///   theta and rho, closed form, with the conventions of `black76_greeks`;
/// - `bachelier_implied_vol(kind, price, f, k, t, df)` (tier B): the normal volatility that reprices, by the
///   safeguarded Newton search of `math/roots.hpp` on a bracket that grows until it holds the root; a dual price
///   (or dual inputs) gives a dual volatility through `math::solve_tangent`.
///
/// \snippet finance/bachelier_demo.cpp bachelier
///
/// **Relationships.** `finance/black76.hpp` (the lognormal model, `implied_vol_errc`; at the money and for a small
/// volatility, `bachelier` with `vol_n = vol F` agrees with it), `math/scalar.hpp`, `math/dual.hpp`,
/// `math/roots.hpp`. Group: \ref core.
///
/// **Guarantees.** `constexpr`, no allocation, O(1); the implied volatility a bounded search (60 doublings, then
/// the Newton search's budget). Theta and rho read `df = e^{-r t}` at a fixed rate, the forward held:
/// `rho = -t V`, `theta = -df vol n(d) / (2 sqrt t) + r V`, `r = -ln(df) / t`.
///
/// **Errors.** \pre positive `vol`, `t` and `df` for the closed forms. `bachelier_implied_vol` returns
/// `implied_vol_errc::bad_input` (a non-positive `t` or `df`, a NaN), `below_intrinsic`, `did_not_converge`; no
/// price is too high, since the normal model's price grows without bound in the volatility.
///
/// **Performance.** Not benchmarked: one square root, one normal distribution function and one density.
///
/// **Tests and demos.** `tests/finance/bachelier_test.cpp` (QuantLib 1.44's `bachelierBlackFormula` and
/// `bachelierBlackFormulaImpliedVol` as fixtures, every greek three ways, put-call parity, the small-volatility
/// limit of Black-76, the symbolic stand-in), `demos/finance/bachelier_demo.cpp`.
///
/// **Dependencies.** `<concepts>`, `<cstddef>`, `<limits>`, `<utility>`, `finance/attribution.hpp`, `finance/black76.hpp`,
/// `math/dual.hpp`, `math/roots.hpp`, `math/scalar.hpp`, `result.hpp`.
///
/// **Known issues.** Jaeckel's 2017 near-closed-form inversion is faster; the safeguarded Newton search was chosen
/// because `roots.hpp` already has it and it converges in a handful of steps from the at-the-money guess.
///
/// **Status.** New in 0.29.0, experimental.

#ifndef snicholls_core_finance_bachelier_hpp
#define snicholls_core_finance_bachelier_hpp

#include <snicholls/core/finance/attribution.hpp>
#include <snicholls/core/finance/black76.hpp>
#include <snicholls/core/math/dual.hpp>
#include <snicholls/core/math/roots.hpp>
#include <snicholls/core/math/scalar.hpp>
#include <snicholls/core/result.hpp>

#include <concepts>
#include <cstddef>
#include <limits>
#include <utility>

namespace snicholls::finance {

    /// \brief The Bachelier price of a European option on a forward.
    /// \ingroup core
    /// \tparam Kind Call or put.
    /// \param f The forward. \param k The strike. \param vol The normal (absolute) volatility. \param t Years to expiry.
    /// \param df The discount factor to payment.
    /// \return `df (w (F - K) N(w d) + vol sqrt(t) n(d))`.
    template <option_kind Kind, typename F, typename K, typename V, typename Tm, typename D>
    [[nodiscard]] constexpr auto bachelier(const F& f, const K& k, const V& vol, const Tm& t, const D& df) noexcept
    {
        namespace op = math::op;
        const auto sd = op::eval(vol * op::sqrt(t));
        const auto d = op::eval((f - k) / sd);
        const auto w = op::eval(detail::kind_sign<Kind>(f));
        return op::eval(df * (w * (f - k) * op::normal_cdf(w * d) + sd * op::normal_pdf(d)));
    }

    /// \brief The Bachelier greeks in closed form.
    /// \ingroup core
    /// \tparam Kind Call or put. \tparam T A closed scalar.
    /// \param f The forward. \param k The strike. \param vol The normal volatility. \param t Years to expiry.
    /// \param df The discount factor, read as `e^{-r t}` for theta and rho.
    /// \return delta `w df N(w d)`, gamma `df n(d) / (vol sqrt t)`, vega `df sqrt(t) n(d)`, vanna `-df n(d) d / vol`,
    /// volga `vega d^2 / vol`, theta and rho.
    template <option_kind Kind, math::scalar T>
    [[nodiscard]] constexpr greeks<T> bachelier_greeks(const T& f, const std::type_identity_t<T>& k, const std::type_identity_t<T>& vol,
                                                       const std::type_identity_t<T>& t, const std::type_identity_t<T>& df) noexcept
    {
        namespace op = math::op;
        const T root_t = op::sqrt(t), sd = vol * root_t, d = (f - k) / sd;
        const T w = detail::kind_sign<Kind>(f), n = op::normal_pdf(d);
        const T value = bachelier<Kind>(f, k, vol, t, df);
        const T vega = df * root_t * n;
        const T rate = -op::log(df) / t;
        return {.delta = w * df * op::normal_cdf(w * d),
                .gamma = df * n / sd,
                .vega = vega,
                .vanna = -df * n * d / vol,
                .volga = vega * d * d / vol,
                .theta = -df * vol * n / (T(2) * root_t) + rate * value,
                .rho = -t * value};
    }

    namespace detail {
        template <std::floating_point T>
        constexpr result<T, implied_vol_errc> bachelier_vol(option_kind kind, T price, T f, T k, T t, T df) noexcept
        {
            if (!(t > T(0)) || !(df > T(0)) || math::is_nan(price) || math::is_nan(f) || math::is_nan(k))
                return err(implied_vol_errc::bad_input);
            const bool call = kind == option_kind::call;
            const T p = price / df, intrinsic = math::op::positive_part(call ? f - k : k - f);
            const T scale = math::op::abs(f) + math::op::abs(k) + T(1);
            if (p < intrinsic - T(4) * std::numeric_limits<T>::epsilon() * scale)
                return err(implied_vol_errc::below_intrinsic);
            if (!(p > intrinsic))
                return ok(T(0));
            const auto value_and_vega = [&](T v) {
                const auto y = call ? bachelier<option_kind::call>(f, k, math::variable<0, 1>(v), t, T(1))
                                    : bachelier<option_kind::put>(f, k, math::variable<0, 1>(v), t, T(1));
                return std::pair<T, T>{y.v - p, y.d[0]};
            };
            // At the money the price is vol sqrt(t / 2 pi): a guess from the time value, and a top that doubles until it holds
            const T guess = (p - intrinsic) * math::op::sqrt(T(2) * math::pi / t);
            T hi = T(2) * guess + std::numeric_limits<T>::min();
            for (int i = 0; i < 60 && value_and_vega(hi).first < T(0); ++i) hi *= T(2);
            const auto r = math::newton_safeguarded(value_and_vega, hi * std::numeric_limits<T>::epsilon(), hi, guess, T(0));
            if (r.status != math::root_status::converged)
                return err(implied_vol_errc::did_not_converge);
            return ok(r.x);
        }
    } // namespace detail

    /// \brief The implied normal volatility: the `vol` with `bachelier(f, k, vol, t, df) == price`.
    /// \ingroup core
    /// \tparam T A floating type.
    /// \param kind Call or put. \param price The price. \param f The forward. \param k The strike.
    /// \param t Years to expiry. \param df The discount factor.
    /// \return The normal volatility, or why there is none; zero for a price equal to the intrinsic value.
    template <std::floating_point T>
    [[nodiscard]] constexpr result<T, implied_vol_errc> bachelier_implied_vol(option_kind kind, T price, std::type_identity_t<T> f, std::type_identity_t<T> k,
                                                                              std::type_identity_t<T> t, std::type_identity_t<T> df) noexcept
    {
        return detail::bachelier_vol(kind, price, f, k, t, df);
    }

    /// \brief The implied normal volatility as a dual, its tangents by the implicit-function theorem.
    /// \ingroup core
    /// \tparam T A floating type. \tparam N The tangents.
    /// \param kind Call or put. \param price The price, a dual. \param f The forward. \param k The strike.
    /// \param t Years to expiry. \param df The discount factor; each a `T` or a `dual<T, N>`.
    /// \return The normal volatility.
    template <std::floating_point T, std::size_t N, math::dual_or_value<T, N> F, math::dual_or_value<T, N> K, math::dual_or_value<T, N> Tm,
              math::dual_or_value<T, N> D>
    [[nodiscard]] constexpr result<math::dual<T, N>, implied_vol_errc> bachelier_implied_vol(option_kind kind, const math::dual<T, N>& price, const F& f,
                                                                                            const K& k, const Tm& t, const D& df) noexcept
    {
        const auto v = detail::bachelier_vol(kind, price.v, math::value_of(f), math::value_of(k), math::value_of(t), math::value_of(df));
        if (!v.is_ok())
            return err(v.unwrap_err_unchecked());
        if (!(*v > T(0)))
            return ok(math::dual<T, N>(*v));
        const auto g = [kind](const auto& vol, const auto& pr, const auto& ff, const auto& kk, const auto& tt, const auto& dd) {
            return kind == option_kind::call ? bachelier<option_kind::call>(ff, kk, vol, tt, dd) - pr : bachelier<option_kind::put>(ff, kk, vol, tt, dd) - pr;
        };
        return ok(math::solve_tangent<N>(g, *v, price, f, k, t, df));
    }

} // namespace snicholls::finance

#endif // snicholls_core_finance_bachelier_hpp
