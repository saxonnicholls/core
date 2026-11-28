//
//  swap.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief Interest-rate and cross-currency swap legs from the caller's discount curves: annuities, par rates, leg and swap values, FX forwards and the cross-currency basis.
/// \ingroup core
///
/// **Overview.** A leg is a sequence of `accrual_period`s (start, end and payment times in years, and the accrual
/// fraction), made by the caller's schedule; a curve is a callable `t -> discount factor`. Everything is a sum over
/// periods:
///
/// - `annuity(leg, df)`, `fixed_leg_pv(leg, rate, df)`, `float_leg_pv(leg, projection, discount, spread)` (the
///   forward of each period from the projection curve, `(P(s) / P(e) - 1) / accrual`, paid on the discount curve);
/// - `par_swap_rate(fixed, df)` on one curve, `(P(t0) - P(tn)) / annuity`, and `par_swap_rate(fixed, floating,
///   projection, discount)` with projection and discounting separate; `swap_pv(notional, rate, fixed, floating,
///   projection, discount, spread)`, the value to the payer of the fixed rate;
/// - cross-currency: `fx_forward(spot, df_domestic, df_foreign)`, `xccy_leg_pv` (a foreign floating leg in domestic
///   terms, with or without the exchange of notionals), `xccy_resetting_leg_pv` (the mark-to-market leg whose
///   notional resets to a fixed domestic amount at each period's FX forward) and `xccy_par_basis` (the spread on the
///   foreign leg that makes it worth what the domestic leg is).
///
/// Curves are the caller's: a swap's DV01 is the derivative of `swap_pv` with a curve whose parameters are
/// `math::dual`s (every function is generic in what the curve returns).
///
/// \snippet finance/swap_demo.cpp swap
///
/// **Relationships.** `finance/compounding.hpp` (`forward_rate`), `finance/black76.hpp` (`swaption_black` takes
/// `annuity` and `par_swap_rate`), `finance/day_count.hpp` (accrual fractions), `math/autodiff.hpp`. Group:
/// \ref core.
///
/// **Guarantees.** `constexpr`, no allocation, O(periods) per call, one curve evaluation per date used. The
/// curves are called, never stored.
///
/// **Errors.** None: \pre positive discount factors and accruals; an empty leg's annuity is zero, so its par rate
/// is a division by zero.
///
/// **Performance.** Not benchmarked: a few curve evaluations per period.
///
/// **Tests and demos.** `tests/finance/swap_test.cpp` (QuantLib 1.44's `VanillaSwap` fair rate and NPV on a flat
/// curve and on two curves as fixtures; the single-curve identity; a swap at its par rate worth nothing; DV01 by
/// dual against central differences; the resetting leg at zero spread worth its notional exchange),
/// `demos/finance/swap_demo.cpp`.
///
/// **Dependencies.** `<span>`, `<type_traits>`, `<utility>`, `finance/compounding.hpp`, `math/scalar.hpp`.
///
/// **Known issues.** The float leg's forward is accrued with the leg's own fraction (QuantLib's par coupons): an
/// index with a different day count or fixing lag is the caller's schedule to express.
///
/// **Status.** New in 0.29.0, experimental.

#ifndef snicholls_core_finance_swap_hpp
#define snicholls_core_finance_swap_hpp

#include <snicholls/core/finance/compounding.hpp>
#include <snicholls/core/math/scalar.hpp>

#include <span>
#include <type_traits>
#include <utility>

namespace snicholls::finance {

    /// \brief One period of a leg: times in years from the valuation date, and the accrual fraction.
    /// \ingroup core
    /// \tparam T The number type.
    template <math::scalar T>
    struct accrual_period {
        using value_type = T;   ///< The number type.
        T start{};     ///< The accrual start.
        T end{};       ///< The accrual end.
        T pay{};       ///< The payment.
        T accrual{};   ///< The year fraction the coupon accrues over.
        /// \brief Member-wise equality. \return Whether every member is equal.
        friend constexpr bool operator==(const accrual_period&, const accrual_period&) = default;
    };

    namespace detail {
        template <typename X>
        struct is_accrual_period : std::false_type {};
        template <typename T>
        struct is_accrual_period<accrual_period<T>> : std::true_type {};
        template <typename Leg>
        using period_element_t = std::remove_cv_t<typename decltype(std::span(std::declval<const Leg&>()))::element_type>;
    } // namespace detail

    /// \brief A contiguous sequence of `accrual_period`s: a span, an array, a vector.
    /// \ingroup core
    /// \tparam Leg The sequence's type.
    template <typename Leg>
    concept leg_sequence = requires(const Leg& l) { std::span(l); } && detail::is_accrual_period<detail::period_element_t<Leg>>::value;

    /// \brief The number type of a leg's times.
    /// \ingroup core
    /// \tparam Leg The sequence's type.
    template <leg_sequence Leg>
    using leg_value_t = typename detail::period_element_t<Leg>::value_type;

    namespace detail {
        // A sum in the type the curve and the leg's numbers combine to
        template <typename Leg, typename F>
        constexpr auto sum_periods(const Leg& leg, F&& term)
        {
            using R = decltype(term(std::declval<const period_element_t<Leg>&>()));
            R s(0);
            for (const auto& p : std::span(leg)) s += term(p);
            return s;
        }
    } // namespace detail

    /// \brief The annuity: `sum accrual * df(pay)`, the value of one unit of fixed rate.
    /// \ingroup core
    /// \param leg The periods. \param df The discount curve.
    /// \return The annuity.
    template <leg_sequence Leg, typename Df>
    [[nodiscard]] constexpr auto annuity(const Leg& leg, Df&& df)
    {
        return detail::sum_periods(leg, [&](const auto& p) { return p.accrual * df(p.pay); });
    }

    /// \brief A fixed leg's value per unit of notional: `rate * annuity`.
    /// \ingroup core
    /// \param leg The periods. \param rate The fixed rate. \param df The discount curve.
    /// \return The value.
    template <leg_sequence Leg, typename R, typename Df>
    [[nodiscard]] constexpr auto fixed_leg_pv(const Leg& leg, const R& rate, Df&& df)
    {
        return rate * annuity(leg, df);
    }

    /// \brief A floating leg's value per unit of notional: `sum accrual (F + spread) P_d(pay)`, `F` from the projection curve.
    /// \ingroup core
    /// \param leg The periods. \param projection The curve the forwards come from. \param discount The curve paid on.
    /// \param spread The spread over the forward.
    /// \return The value.
    template <leg_sequence Leg, typename P, typename D, typename S = leg_value_t<Leg>>
    [[nodiscard]] constexpr auto float_leg_pv(const Leg& leg, P&& projection, D&& discount, const S& spread = S(0))
    {
        return detail::sum_periods(leg, [&](const auto& p) {
            return p.accrual * (forward_rate(projection(p.start), projection(p.end), p.accrual) + spread) * discount(p.pay);
        });
    }

    /// \brief The par swap rate on one curve: `(P(t0) - P(tn)) / annuity`, the float leg worth its notional's change.
    /// \ingroup core
    /// \param fixed The fixed leg's periods, from `t0` to `tn`. \param df The curve.
    /// \return The par rate.
    template <leg_sequence Leg, typename Df>
    [[nodiscard]] constexpr auto par_swap_rate(const Leg& fixed, Df&& df)
    {
        const std::span legs(fixed);
        return (df(legs.front().start) - df(legs.back().end)) / annuity(fixed, df);
    }

    /// \brief The par swap rate with projection and discounting separate: the float leg's value over the fixed annuity.
    /// \ingroup core
    /// \param fixed The fixed leg. \param floating The floating leg. \param projection The forwards' curve.
    /// \param discount The discount curve.
    /// \return The par rate.
    template <leg_sequence Fixed, leg_sequence Floating, typename P, typename D>
    [[nodiscard]] constexpr auto par_swap_rate(const Fixed& fixed, const Floating& floating, P&& projection, D&& discount)
    {
        return float_leg_pv(floating, projection, discount) / annuity(fixed, discount);
    }

    /// \brief A swap's value to the payer of the fixed rate: `notional (float leg - fixed leg)`.
    /// \ingroup core
    /// \param notional The notional. \param rate The fixed rate. \param fixed The fixed leg. \param floating The floating leg.
    /// \param projection The forwards' curve. \param discount The discount curve. \param spread The float leg's spread.
    /// \return The value; negate it for the receiver.
    template <typename N, typename R, leg_sequence Fixed, leg_sequence Floating, typename P, typename D, typename S = leg_value_t<Fixed>>
    [[nodiscard]] constexpr auto swap_pv(const N& notional, const R& rate, const Fixed& fixed, const Floating& floating, P&& projection, D&& discount,
                                         const S& spread = S(0))
    {
        return notional * (float_leg_pv(floating, projection, discount, spread) - fixed_leg_pv(fixed, rate, discount));
    }

    /// \brief The FX forward: `spot * df_foreign / df_domestic`, in domestic units per foreign unit.
    /// \ingroup core
    /// \param spot Domestic per foreign today. \param df_domestic The domestic discount factor to the date.
    /// \param df_foreign The foreign one.
    /// \return The forward.
    template <typename S, typename Dd, typename Df>
    [[nodiscard]] constexpr auto fx_forward(const S& spot, const Dd& df_domestic, const Df& df_foreign) noexcept
    {
        return spot * df_foreign / df_domestic;
    }

    /// \brief A foreign floating leg with a constant notional, valued in domestic currency at spot.
    /// \ingroup core
    /// \param leg The periods. \param spread The spread over the foreign forward. \param notional The foreign notional.
    /// \param projection The foreign forwards' curve. \param discount The foreign leg's discount curve (cross-currency adjusted).
    /// \param fx_spot Domestic per foreign. \param exchange Whether notionals are exchanged: paid at the first start, received at the last end.
    /// \return `fx_spot * notional * (sum accrual (F + s) P(pay) + [P(tn) - P(t0)])`, the value of receiving the leg.
    template <leg_sequence Leg, typename S, typename N, typename P, typename D, typename X>
    [[nodiscard]] constexpr auto xccy_leg_pv(const Leg& leg, const S& spread, const N& notional, P&& projection, D&& discount, const X& fx_spot,
                                             bool exchange = true)
    {
        const std::span legs(leg);
        const auto coupons = float_leg_pv(leg, projection, discount, spread);
        const auto exchanged = discount(legs.back().end) - discount(legs.front().start);
        return fx_spot * notional * (exchange ? coupons + exchanged : coupons);
    }

    /// \brief A mark-to-market cross-currency leg: each period's foreign notional is a fixed domestic amount at that period's FX forward.
    ///
    /// Period i's notional is `N_i = domestic_notional / X(start_i)`, `X(t) = fx_spot P_f(t) / P_d(t)`; it is paid at
    /// the period's start and received at its end with the coupon, so the leg is a strip of one-period exchanges.
    /// \ingroup core
    /// \param leg The periods. \param spread The spread. \param domestic_notional The domestic amount the notional resets to.
    /// \param projection The foreign forwards' curve. \param discount The foreign discount curve. \param domestic The domestic discount curve.
    /// \param fx_spot Domestic per foreign.
    /// \return The value of receiving the leg, in domestic currency.
    template <leg_sequence Leg, typename S, typename N, typename P, typename D, typename Dd, typename X>
    [[nodiscard]] constexpr auto xccy_resetting_leg_pv(const Leg& leg, const S& spread, const N& domestic_notional, P&& projection, D&& discount, Dd&& domestic,
                                                       const X& fx_spot)
    {
        return detail::sum_periods(leg, [&](const auto& p) {
            const auto period_notional = domestic_notional / fx_forward(fx_spot, domestic(p.start), discount(p.start));
            const auto coupon = p.accrual * (forward_rate(projection(p.start), projection(p.end), p.accrual) + spread) * discount(p.pay);
            return fx_spot * period_notional * (coupon + discount(p.end) - discount(p.start));
        });
    }

    /// \brief The cross-currency basis: the spread on the foreign leg (constant notional) that makes it worth `target`.
    /// \ingroup core
    /// \param target The domestic leg's value, in domestic currency. \param leg The foreign periods.
    /// \param notional The foreign notional. \param projection The foreign forwards' curve. \param discount The foreign discount curve.
    /// \param fx_spot Domestic per foreign. \param exchange Whether notionals are exchanged.
    /// \return The spread `s` with `xccy_leg_pv(leg, s, ...) == target`.
    template <typename V, leg_sequence Leg, typename N, typename P, typename D, typename X>
    [[nodiscard]] constexpr auto xccy_par_basis(const V& target, const Leg& leg, const N& notional, P&& projection, D&& discount, const X& fx_spot,
                                                bool exchange = true)
    {
        const auto at_zero = xccy_leg_pv(leg, leg_value_t<Leg>(0), notional, projection, discount, fx_spot, exchange);
        return (target - at_zero) / (fx_spot * notional * annuity(leg, discount));
    }

} // namespace snicholls::finance

#endif // snicholls_core_finance_swap_hpp
