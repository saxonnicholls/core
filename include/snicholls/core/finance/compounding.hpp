//
//  compounding.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief Interest-rate compounding: discount factors from rates and back, rate conversion, and simple forward rates.
/// \ingroup core
///
/// **Overview.** A rate `r` over `t` years discounts by `1 / (1 + r t)` (simple), `(1 + r / f)^(-f t)` (periodic,
/// `f` times a year) or `e^{-r t}` (continuous). `discount_factor<c>(r, t, f)` and `zero_rate<c>(df, t, f)` are
/// each other's inverse and tier A of `math/scalar.hpp`: the convention is a template argument, so each compiles to
/// one expression, on `double`, on `math::dual` (a rate's sensitivities) and on symbolic values. The forms that
/// take the convention as a run-time `compounding` value are for closed scalars (a bond's data names its
/// convention); `convert_rate` turns a rate in one convention into the rate in another that discounts alike over
/// `t`; `forward_rate(df1, df2, tau)` is the simple forward between two discount factors.
///
/// \snippet finance/compounding_demo.cpp compounding
///
/// **Relationships.** `finance/bond.hpp` (yields in any convention), `finance/swap.hpp` (forwards),
/// `finance/day_count.hpp` (the year fractions `t`). Group: \ref core.
///
/// **Guarantees.** `constexpr`, O(1), no allocation. The periodic forms raise to the power `f t` with `op::pow`.
///
/// **Errors.** None: \pre `t > 0` for the rate from a discount factor, `f >= 1`; outside them the arithmetic gives
/// infinities or NaN.
///
/// **Performance.** Not benchmarked: one `exp`, `log` or `pow`.
///
/// **Tests and demos.** `tests/finance/compounding_test.cpp` (the round trips, the conversions against their
/// closed forms, the symbolic stand-in), `demos/finance/compounding_demo.cpp`.
///
/// **Dependencies.** `<cstdint>`, `<type_traits>`, `math/scalar.hpp`.
///
/// **Known issues.** Simple compounding's equivalent rate depends on the horizon, so `convert_rate` takes `t`.
///
/// **Status.** New in 0.29.0, experimental.

#ifndef snicholls_core_finance_compounding_hpp
#define snicholls_core_finance_compounding_hpp

#include <snicholls/core/math/scalar.hpp>

#include <cstdint>
#include <type_traits>

namespace snicholls::finance {

    /// \brief How interest compounds.
    /// \ingroup core
    enum class compounding : std::uint8_t {
        simple,      ///< `1 + r t`.
        periodic,    ///< `(1 + r / f)^(f t)`, `f` times a year.
        continuous,  ///< `e^{r t}`.
    };

    /// \brief The discount factor of a rate over `t` years under one convention.
    /// \ingroup core
    /// \tparam C The convention.
    /// \param r The rate. \param t The years. \param freq Compoundings a year (periodic only; ignored otherwise).
    /// \return `1 / (1 + r t)`, `(1 + r / f)^(-f t)` or `e^{-r t}`.
    template <compounding C, typename R, typename Tm, typename F = int>
    [[nodiscard]] constexpr auto discount_factor(const R& r, const Tm& t, const F& freq = 1) noexcept
    {
        namespace op = math::op;
        if constexpr (C == compounding::simple)
            return op::eval(op::lit<1.0>(r) / (op::lit<1.0>(r) + r * t));
        else if constexpr (C == compounding::periodic)
            return op::eval(op::pow(op::lit<1.0>(r) + r / freq, -(freq * t)));
        else
            return op::eval(op::exp(-(r * t)));
    }

    /// \brief The rate that discounts by `df` over `t` years under one convention: `discount_factor`'s inverse.
    /// \ingroup core
    /// \tparam C The convention.
    /// \param df The discount factor. \param t The years, positive. \param freq Compoundings a year (periodic only).
    /// \return `(1 / df - 1) / t`, `f (df^(-1 / (f t)) - 1)` or `-ln(df) / t`.
    template <compounding C, typename D, typename Tm, typename F = int>
    [[nodiscard]] constexpr auto zero_rate(const D& df, const Tm& t, const F& freq = 1) noexcept
    {
        namespace op = math::op;
        if constexpr (C == compounding::simple)
            return op::eval((op::lit<1.0>(df) / df - op::lit<1.0>(df)) / t);
        else if constexpr (C == compounding::periodic)
            return op::eval(freq * (op::pow(df, -(op::lit<1.0>(df) / (freq * t))) - op::lit<1.0>(df)));
        else
            return op::eval(-op::log(df) / t);
    }

    /// \brief The discount factor with the convention a run-time value, for closed scalars.
    /// \ingroup core
    /// \param r The rate. \param t The years. \param c The convention. \param freq Compoundings a year (periodic).
    /// \return As `discount_factor<c>`, in the type `r` and `t` combine to.
    template <math::scalar R, math::scalar Tm>
    [[nodiscard]] constexpr auto discount_factor(const R& r, const Tm& t, compounding c, int freq = 1) noexcept
    {
        return c == compounding::simple ? discount_factor<compounding::simple>(r, t)
               : c == compounding::periodic ? discount_factor<compounding::periodic>(r, t, freq)
                                             : discount_factor<compounding::continuous>(r, t);
    }

    /// \brief The zero rate with the convention a run-time value, for closed scalars.
    /// \ingroup core
    /// \param df The discount factor. \param t The years. \param c The convention. \param freq Compoundings a year.
    /// \return As `zero_rate<c>`.
    template <math::scalar D, math::scalar Tm>
    [[nodiscard]] constexpr auto zero_rate(const D& df, const Tm& t, compounding c, int freq = 1) noexcept
    {
        return c == compounding::simple ? zero_rate<compounding::simple>(df, t)
               : c == compounding::periodic ? zero_rate<compounding::periodic>(df, t, freq)
                                             : zero_rate<compounding::continuous>(df, t);
    }

    /// \brief The rate in one convention that discounts over `t` exactly as `r` does in another.
    /// \ingroup core
    /// \param r The rate. \param t The horizon (it matters only for simple compounding).
    /// \param from `r`'s convention. \param from_freq Its compoundings a year.
    /// \param to The wanted convention. \param to_freq Its compoundings a year.
    /// \return `zero_rate(discount_factor(r, t, from, from_freq), t, to, to_freq)`.
    template <math::scalar T>
    [[nodiscard]] constexpr T convert_rate(const T& r, const std::type_identity_t<T>& t, compounding from, int from_freq, compounding to, int to_freq) noexcept
    {
        return zero_rate(discount_factor(r, t, from, from_freq), t, to, to_freq);
    }

    /// \brief The simple forward rate between two discount factors: `(df1 / df2 - 1) / tau`.
    /// \ingroup core
    /// \param df1 The discount factor to the start. \param df2 To the end. \param tau The period's year fraction.
    /// \return The forward rate.
    template <typename D1, typename D2, typename Tau>
    [[nodiscard]] constexpr auto forward_rate(const D1& df1, const D2& df2, const Tau& tau) noexcept
    {
        return math::op::eval((df1 / df2 - math::op::lit<1.0>(df1)) / tau);
    }

} // namespace snicholls::finance

#endif // snicholls_core_finance_compounding_hpp
