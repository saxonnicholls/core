//
//  bond.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief Bond arithmetic over the caller's cash flows: price and yield in any compounding, durations, convexity, DV01, accrued interest and the z-spread.
/// \ingroup core
///
/// **Overview.** A bond here is its remaining cash flows, each a time in years from settlement and an amount:
/// `timed_flow<T>`. `flow_times` makes them from dated `cash_flow`s with a day count (`accrual_fraction`, an exact
/// `ratio`, converted once), so the conventions of a market live in the caller's schedule, not here. Then:
///
/// - `price(flows, y, c, freq)`: the dirty price at yield `y` compounded as `c` (`compounding.hpp`); generic in the
///   yield's type, so a `math::dual` yield gives exact derivatives;
/// - `yield(flows, dirty_price, c, freq)`: the yield that reprices, a `result`, by a safeguarded Newton search on a
///   bracket; with a dual price, a dual yield whose tangents come from `math::solve_tangent`;
/// - `macaulay_duration`, `modified_duration` (`-dP/dy / P`), `convexity` (`d2P/dy2 / P`) and `dv01` (the price
///   fall for a one basis point rise), closed form;
/// - `accrued_interest(coupon, last, next, settle, basis)` (a `result`: a day count may need more than the
///   dates), `clean_price`, `dirty_price`;
/// - `price_on_curve(flows, df, spread)` with a caller's discount curve `t -> df` and a continuously compounded
///   spread, and `z_spread(flows, dirty_price, df)`.
///
/// \snippet finance/bond_demo.cpp bond
///
/// Instruments (schedules, conventions by market, calendars), curves and their bootstrapping belong to the
/// libraries above core; this is the arithmetic they share.
///
/// **Relationships.** `finance/compounding.hpp`, `finance/day_count.hpp` (`day_count_basis`, `accrual_fraction`),
/// `finance/cash_flow.hpp` (what `flow_times` reads), `finance/ratio.hpp`, `math/roots.hpp` (`bracket`, `newton_safeguarded`),
/// `math/dual.hpp`, `finance/returns.hpp` (`irr`, a yield of the investor's flows). Group: \ref core.
///
/// **Guarantees.** `constexpr`, no allocation: everything reads spans of the caller's flows, O(flows) per price and
/// per duration; a yield is a bounded search (60 expansions of the bracket, then the Newton search's budget). Flows
/// at or before settlement are not part of the price (`flow_times` skips them).
///
/// **Errors.** `yield` and `z_spread` return `bond_errc`: `no_flows` (nothing after settlement), `not_bracketed` (no
/// yield or spread reprices, for example a price above the undiscounted sum), `did_not_converge`. `flow_times` and
/// `accrued_interest` return `day_count_errc` for a basis they cannot apply (`flow_times`: ACT/ACT ICMA, ACT/365
/// Canadian and BUS/252, which need a schedule or a calendar; `accrued_interest`: BUS/252), never a zero time or
/// amount. The closed forms return what the arithmetic gives.
///
/// **Performance.** Not benchmarked: a price is one `pow` or `exp` per flow.
///
/// **Tests and demos.** `tests/finance/bond_test.cpp` (QuantLib 1.44's `BondFunctions` as fixtures: dirty and clean
/// price, accrued (30/360, and ACT/ACT ICMA on `tests/fixtures/finance/bond_accrued_icma.txt`), yield, Macaulay and
/// modified duration, convexity, basis-point value, z-spread; duration and
/// convexity equal to the dual's `-dP/dy / P` and second derivative and to central differences),
/// `demos/finance/bond_demo.cpp`.
///
/// **Dependencies.** `<chrono>`, `<concepts>`, `<cstddef>`, `<cstdint>`, `<span>`, `<type_traits>`, `<utility>`,
/// `finance/compounding.hpp`, `finance/day_count.hpp`, `math/dual.hpp`,
/// `math/roots.hpp`, `result.hpp`.
///
/// **Known issues.** `flow_times` converts each `money` amount with `to_double()`: pricing is floating-point
/// arithmetic, so the exact amount ends there. Accrued interest is the coupon times the exact fraction of its
/// period elapsed, which is QuantLib's `accruedAmount` for 30/360 and for any day count whose period fraction is
/// the coupon's; for an irregular (stub) ACT/ACT ICMA coupon, whose reference period is not `(last, next)`, give
/// the accrued from `act_act_icma` with the schedule instead.
///
/// **Status.** New in 0.29.0, experimental; `flow_times` and `accrued_interest` return a `result` from 0.37.0 (they
/// gave zero for a day count that needs more than two dates).

#ifndef snicholls_core_finance_bond_hpp
#define snicholls_core_finance_bond_hpp

#include <snicholls/core/finance/compounding.hpp>
#include <snicholls/core/finance/day_count.hpp>
#include <snicholls/core/math/dual.hpp>
#include <snicholls/core/math/roots.hpp>
#include <snicholls/core/result.hpp>

#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>

namespace snicholls::finance {

    /// \brief One remaining cash flow: when, in years from settlement, and how much.
    /// \ingroup core
    /// \tparam T The number type.
    template <math::scalar T>
    struct timed_flow {
        using value_type = T;   ///< The number type.
        T time{};     ///< Years from settlement.
        T amount{};   ///< The amount, positive received.
        /// \brief Member-wise equality. \return Whether both members are equal.
        friend constexpr bool operator==(const timed_flow&, const timed_flow&) = default;
    };

    /// \brief Why no yield or spread was found.
    /// \ingroup core
    enum class bond_errc : std::uint8_t {
        no_flows = 1,          ///< No flow after settlement.
        not_bracketed = 2,     ///< No value reprices: the price is out of the flows' reach.
        did_not_converge = 3,  ///< The search used its budget.
    };

    namespace detail {
        template <typename T>
        constexpr T ratio_as(const ratio& r) noexcept
        {
            return T(static_cast<double>(r.numerator())) / T(static_cast<double>(r.denominator()));
        }
    } // namespace detail

    namespace detail {
        template <typename X>
        struct is_timed_flow : std::false_type {};
        template <typename T>
        struct is_timed_flow<timed_flow<T>> : std::true_type {};
        template <typename Flows>
        using flow_element_t = std::remove_cv_t<typename decltype(std::span(std::declval<const Flows&>()))::element_type>;
    } // namespace detail

    /// \brief A contiguous sequence of `timed_flow`s: a `std::span`, a `std::array`, a `std::vector`, a C array.
    /// \ingroup core
    /// \tparam Flows The sequence's type.
    template <typename Flows>
    concept flow_sequence = requires(const Flows& f) { std::span(f); } && detail::is_timed_flow<detail::flow_element_t<Flows>>::value;

    /// \brief The number type of a flow sequence's times and amounts.
    /// \ingroup core
    /// \tparam Flows The sequence's type.
    template <flow_sequence Flows>
    using flow_value_t = typename detail::flow_element_t<Flows>::value_type;

    /// \brief Times and amounts from dated cash flows: the flows after `settle`, timed by a day count.
    /// \ingroup core
    /// \tparam T The number type. \tparam Extent The output span's extent.
    /// \param flows The dated flows: any range of elements with a `sys_days on` and an `amount` with `to_double()`,
    ///              such as `finance::cash_flow` (so this header need not include money).
    /// \param settle The settlement day. \param basis The day count from settlement.
    /// \param out Where to write; at most `out.size()` flows are written.
    /// \return The flows written: those strictly after `settle`, in the order given; or the day count's error, with
    /// nothing written, for a basis that needs more than two dates (`needs_reference_period` for ACT/ACT ICMA and
    /// ACT/365 Canadian, whose times need the coupon schedule; `needs_calendar` for BUS/252) or is not an enumerator.
    template <math::scalar T, std::size_t Extent, typename Dated>
        requires requires(const Dated& d) {
            { std::span(d).front().on } -> std::convertible_to<std::chrono::sys_days>;
            std::span(d).front().amount.to_double();
        }
    constexpr result<std::size_t, day_count_errc> flow_times(const Dated& flows, std::chrono::sys_days settle, day_count_basis basis,
                                                             std::span<timed_flow<T>, Extent> out) noexcept
    {
        if (const auto probe = accrual_fraction(basis, settle, settle); !probe)
            return err(probe.unwrap_err_unchecked());
        std::size_t n = 0;
        for (const auto& f : std::span(flows))
            if (f.on > settle && n < out.size())
                out[n++] = {detail::ratio_as<T>(*accrual_fraction(basis, settle, f.on)), T(f.amount.to_double())};
        return ok(n);
    }

    /// \brief The dirty price of the flows at a yield.
    /// \ingroup core
    /// \param flows The flows. \param y The yield, a `T` or a dual. \param c Its compounding. \param freq Compoundings a year.
    /// \return `sum amount * discount_factor(y, time)`.
    template <flow_sequence Flows, math::scalar Y>
    [[nodiscard]] constexpr auto price(const Flows& flows, const Y& y, compounding c = compounding::periodic, int freq = 2) noexcept
    {
        using T = flow_value_t<Flows>;
        using R = decltype(discount_factor(y, T{}, c, freq) * T{});
        R sum(0);
        for (const timed_flow<T>& f : std::span(flows)) sum += discount_factor(y, f.time, c, freq) * f.amount;
        return sum;
    }

    namespace detail {
        // d(df)/dy and d2(df)/dy2 over df, for one time
        template <typename T>
        constexpr std::pair<T, T> df_slopes(T y, T t, compounding c, int freq) noexcept
        {
            const T f = T(freq);
            if (c == compounding::continuous) return {-t, t * t};
            if (c == compounding::periodic) {
                const T g = T(1) + y / f;
                return {-t / g, t * (t + T(1) / f) / (g * g)};
            }
            const T g = T(1) + y * t;   // simple: df = 1 / g
            return {-t / g, T(2) * t * t / (g * g)};
        }
    } // namespace detail

    /// \brief Macaulay duration: the present-value-weighted mean time of the flows.
    /// \ingroup core
    /// \param flows The flows. \param y The yield. \param c Its compounding. \param freq Compoundings a year.
    /// \return `sum t PV / sum PV`, in years.
    template <flow_sequence Flows, typename T = flow_value_t<Flows>>
    [[nodiscard]] constexpr T macaulay_duration(const Flows& flows, const std::type_identity_t<T>& y, compounding c = compounding::periodic, int freq = 2) noexcept
    {
        T pv(0), weighted(0);
        for (const auto& f : std::span(flows)) {
            const T v = discount_factor(y, f.time, c, freq) * f.amount;
            pv += v;
            weighted += f.time * v;
        }
        return weighted / pv;
    }

    /// \brief Modified duration: `-dP/dy / P`, in closed form for the compounding.
    /// \ingroup core
    /// \param flows The flows. \param y The yield. \param c Its compounding. \param freq Compoundings a year.
    /// \return The relative price fall per unit rise in yield.
    template <flow_sequence Flows, typename T = flow_value_t<Flows>>
    [[nodiscard]] constexpr T modified_duration(const Flows& flows, const std::type_identity_t<T>& y, compounding c = compounding::periodic, int freq = 2) noexcept
    {
        T pv(0), slope(0);
        for (const auto& f : std::span(flows)) {
            const T v = discount_factor(y, f.time, c, freq) * f.amount;
            pv += v;
            slope += detail::df_slopes(y, f.time, c, freq).first * v;
        }
        return -slope / pv;
    }

    /// \brief Convexity: `d2P/dy2 / P`, in closed form for the compounding.
    /// \ingroup core
    /// \param flows The flows. \param y The yield. \param c Its compounding. \param freq Compoundings a year.
    /// \return The convexity, in years squared.
    template <flow_sequence Flows, typename T = flow_value_t<Flows>>
    [[nodiscard]] constexpr T convexity(const Flows& flows, const std::type_identity_t<T>& y, compounding c = compounding::periodic, int freq = 2) noexcept
    {
        T pv(0), curve(0);
        for (const auto& f : std::span(flows)) {
            const T v = discount_factor(y, f.time, c, freq) * f.amount;
            pv += v;
            curve += detail::df_slopes(y, f.time, c, freq).second * v;
        }
        return curve / pv;
    }

    /// \brief DV01: the price fall for a one basis point rise in yield, `-dP/dy / 10000`.
    /// \ingroup core
    /// \param flows The flows. \param y The yield. \param c Its compounding. \param freq Compoundings a year.
    /// \return `modified_duration * price / 10000`, in the flows' units.
    template <flow_sequence Flows, typename T = flow_value_t<Flows>>
    [[nodiscard]] constexpr T dv01(const Flows& flows, const std::type_identity_t<T>& y, compounding c = compounding::periodic, int freq = 2) noexcept
    {
        return modified_duration(flows, y, c, freq) * price(flows, y, c, freq) / T(10000);
    }

    namespace detail {
        // The value of f with f(lo) and f(hi) of opposite signs, by math::bracket then a safeguarded Newton search
        // whose derivative is one dual evaluation of g(dual) = f.
        template <std::floating_point T, typename G>
        constexpr result<T, bond_errc> solve_monotone(G&& g, T x0, T step) noexcept
        {
            const auto value = [&](T x) { return g(x); };
            const auto b = math::bracket(value, x0, step);
            if (b.status != math::root_status::converged)
                return err(bond_errc::not_bracketed);
            const auto fdf = [&](T x) {
                const auto y = g(math::variable<0, 1>(x));
                return std::pair<T, T>{y.v, y.d[0]};
            };
            const auto r = math::newton_safeguarded(fdf, b.lo, b.hi, x0, T(0));
            if (r.status == math::root_status::not_bracketed)
                return err(bond_errc::not_bracketed);
            if (r.status != math::root_status::converged)
                return err(bond_errc::did_not_converge);
            return ok(r.x);
        }
    } // namespace detail

    /// \brief The yield that reprices the flows at a dirty price.
    /// \ingroup core
    /// \tparam T A floating type.
    /// \param flows The flows. \param dirty The dirty price. \param c The compounding. \param freq Compoundings a year.
    /// \return The yield, or why there is none.
    template <flow_sequence Flows, std::floating_point T = flow_value_t<Flows>>
    [[nodiscard]] constexpr result<T, bond_errc> yield(const Flows& flows, std::type_identity_t<T> dirty, compounding c = compounding::periodic,
                                                       int freq = 2) noexcept
    {
        if (std::span(flows).empty())
            return err(bond_errc::no_flows);
        return detail::solve_monotone([&](const auto& y) { return price(flows, y, c, freq) - dirty; }, T(0.05), T(0.02));
    }

    /// \brief The yield as a dual: its tangents follow the dual price's, by the implicit-function theorem.
    /// \ingroup core
    /// \tparam T A floating type. \tparam N The tangents.
    /// \param flows The flows. \param dirty The dirty price, a dual. \param c The compounding. \param freq Compoundings a year.
    /// \return The yield, with `dy = dP / (dP/dy)` along every tangent.
    template <flow_sequence Flows, std::floating_point T, std::size_t N>
        requires std::same_as<T, flow_value_t<Flows>>
    [[nodiscard]] constexpr result<math::dual<T, N>, bond_errc> yield(const Flows& flows, const math::dual<T, N>& dirty,
                                                                      compounding c = compounding::periodic, int freq = 2) noexcept
    {
        const auto y = yield(flows, dirty.v, c, freq);
        if (!y.is_ok())
            return err(y.unwrap_err_unchecked());
        return ok(math::solve_tangent<N>([&](const auto& x, const auto& p) { return price(flows, x, c, freq) - p; }, *y, dirty));
    }

    /// \brief The interest accrued since the last coupon: the coupon times the exact fraction of its period elapsed.
    /// \ingroup core
    /// \tparam T The number type.
    /// \param coupon The coupon paid at `next`. \param last The period's start. \param next Its end (the payment).
    /// \param settle The settlement day. \param basis The day count.
    /// \return `coupon * yf(last, settle) / yf(last, next)`, the fraction exact before it is converted, each `yf` taken
    /// with the coupon period `(last, next)` as its reference period (`accrual_fraction`'s five-date form), so ACT/ACT
    /// ICMA and ACT/365 Canadian accrue as QuantLib's `accruedAmount` does for a regular coupon; zero for a period of no
    /// length; or the day count's error (`needs_calendar` for BUS/252, `not_a_basis`, or ICMA's or Canadian's
    /// `invalid_reference_period`).
    template <math::scalar T>
    [[nodiscard]] constexpr result<T, day_count_errc> accrued_interest(const T& coupon, std::chrono::sys_days last, std::chrono::sys_days next,
                                                                      std::chrono::sys_days settle, day_count_basis basis) noexcept
    {
        const auto elapsed = accrual_fraction(basis, last, settle, last, next);
        if (!elapsed)
            return err(elapsed.unwrap_err_unchecked());
        const auto period = accrual_fraction(basis, last, next, last, next);
        if (!period)
            return err(period.unwrap_err_unchecked());
        if (period->is_zero()) return ok(T(0));
        const auto inv = period->inverse();
        const auto exact = inv ? multiply(*elapsed, *inv) : std::nullopt;
        return ok(exact ? coupon * detail::ratio_as<T>(*exact) : coupon * detail::ratio_as<T>(*elapsed) / detail::ratio_as<T>(*period));
    }

    /// \brief The clean price: dirty less accrued. \ingroup core
    /// \param dirty The dirty price. \param accrued The accrued interest. \return `dirty - accrued`.
    template <math::scalar T>
    [[nodiscard]] constexpr T clean_price(const T& dirty, const std::type_identity_t<T>& accrued) noexcept { return dirty - accrued; }

    /// \brief The dirty price: clean plus accrued. \ingroup core
    /// \param clean The clean price. \param accrued The accrued interest. \return `clean + accrued`.
    template <math::scalar T>
    [[nodiscard]] constexpr T dirty_price(const T& clean, const std::type_identity_t<T>& accrued) noexcept { return clean + accrued; }

    /// \brief The price on a discount curve with a continuously compounded spread: `sum amount * df(t) * e^{-s t}`.
    /// \ingroup core
    /// \param flows The flows. \param df The curve, a callable `t -> discount factor`. \param spread The spread, a `T` or a dual.
    /// \return The dirty price.
    template <flow_sequence Flows, typename Df, math::scalar S = flow_value_t<Flows>>
    [[nodiscard]] constexpr auto price_on_curve(const Flows& flows, Df&& df, const S& spread = S(0))
    {
        using T = flow_value_t<Flows>;
        using R = decltype(df(T{}) * math::op::exp(-(spread * T{})) * T{});
        R sum(0);
        for (const auto& f : std::span(flows)) sum += df(f.time) * math::op::exp(-(spread * f.time)) * f.amount;
        return sum;
    }

    /// \brief The z-spread: the continuously compounded spread over the curve that reprices the flows.
    /// \ingroup core
    /// \tparam T A floating type.
    /// \param flows The flows. \param dirty The dirty price. \param df The curve, `t -> discount factor`.
    /// \return The spread, or why there is none.
    template <flow_sequence Flows, typename Df, std::floating_point T = flow_value_t<Flows>>
    [[nodiscard]] constexpr result<T, bond_errc> z_spread(const Flows& flows, std::type_identity_t<T> dirty, Df&& df)
    {
        if (std::span(flows).empty())
            return err(bond_errc::no_flows);
        return detail::solve_monotone([&](const auto& s) { return price_on_curve(flows, df, s) - dirty; }, T(0), T(0.01));
    }

} // namespace snicholls::finance

#endif // snicholls_core_finance_bond_hpp
