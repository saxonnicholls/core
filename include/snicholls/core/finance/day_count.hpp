//
//  day_count.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief Day-count conventions as types: the ISDA, ICMA, SIA and market conventions QuantLib names, each with an
/// exact year fraction.
/// \ingroup core
///
/// **Overview.** Each convention a money-market, swap or bond leg names is an empty type. Those of two dates model
/// `snicholls::day_count_convention`:
/// - `act_360` (ISDA 2006 4.16(e)): actual days / 360; `act_360_inclusive`: the last day counted too;
/// - `act_365_fixed` (4.16(d)): actual days / 365; `act_365_no_leap`: a 29 February never counts;
/// - `act_366`, `act_365_25`, `act_364`: actual days over that many (`act_366_inclusive`, `act_365_25_inclusive`
///   count the last day too);
/// - `thirty_360` (4.16(f), "30/360, 360/360, Bond Basis"): a start on the 31st counts from the 30th; an end on
///   the 31st counts to the 30th when the start is the 30th or 31st;
/// - `thirty_e_360` (4.16(g), "30E/360, Eurobond Basis"): either date on the 31st counts as the 30th;
/// - `thirty_e_360_isda` (4.16(h), "30E/360 (ISDA)", German): as 30E/360, and the last day of February counts as
///   the 30th, except at the end when that is the termination date;
/// - `thirty_360_us` (SIA, "30/360 US"): 30/360 with the end-of-February rule; `thirty_360_nasd`: an end on the
///   31st after a start before the 30th is the 1st of the next month; `thirty_360_italian`: a day of February
///   after the 27th counts as the 30th; `thirty_365`: the 30E/360 count over 365;
/// - `act_act_isda` (4.16(b)): the days in common years / 365 plus the days in leap years / 366;
/// - `act_act_afb` (AFB / FBF, "ACT/ACT Euro"): whole years back from the end, then the rest over 365, or 366 when
///   it spans a 29 February;
/// - `simple_day_count`: a twelfth per whole month between like days of the month (or month ends), else 30/360;
/// - `one_day_count` (4.16(a), "1/1"): every period is one year.
///
/// Two need the coupon period as well, and so do not model the two-date concept: `act_act_icma` (ICMA Rule 251,
/// "ACT/ACT ICMA", "Bond") takes the reference (coupon) period, or the coupon dates of the whole schedule, and
/// `act_365_canadian` (Canadian bond convention) the reference period, from which it reads the coupon frequency.
/// BUS/252 needs a calendar: `business_252<C>` in `finance/business_252.hpp`.
///
/// `day_count(start, end)` is the days the convention counts, `year_fraction(start, end)` the exact
/// `finance::year_fraction`. A convention is chosen at compile time by naming its type, or at run time through
/// `day_count_interface` (`interfaces/day_count.hpp`). Data that names a convention (a repo's terms in a
/// `security_fact`, a bond's) holds a `day_count_basis`, one stable enumerator per type (`is_day_count_basis` checks
/// a value read from outside): `accrual_fraction(basis, start, end)` gives a two-date convention's fraction, and
/// `accrual_fraction(basis, start, end, ref_start, ref_end)` every convention's but BUS/252, ICMA and Canadian
/// included.
///
/// \snippet finance/day_count_demo.cpp day_count
///
/// \snippet finance/day_count_demo.cpp basis
///
/// \snippet finance/day_count_demo.cpp icma
///
/// \snippet finance/day_count_demo.cpp more
///
/// **Relationships.** `concepts/day_count.hpp`, `interfaces/day_count.hpp`, `finance/year_fraction.hpp`,
/// `finance/business_252.hpp` (BUS/252 over a calendar), `finance/business_day.hpp` (rolling a date onto a business
/// day before counting), `finance/bond.hpp` (accrued interest by a basis), `time/civil.hpp`,
/// `time/business_days.hpp` (`add_months`). Group: \ref core.
///
/// **Implementations.** The twenty-two above: QuantLib 1.44's day counters, one type each (QuantLib's aliases,
/// such as Historical, Actual365, Bond, Euro, ISMA, Eurobond and German, name the same type). `act_act_icma` has
/// QuantLib's two forms: with a reference period, QuantLib's `ActualActual(ISMA)` without a schedule (the coupon
/// periods before and after found by stepping the reference period's length in months); with the coupon dates,
/// `ActualActual(ISMA, schedule)`, the caller giving the dates in order with the quasi-coupon dates of irregular
/// first and last periods already in place.
///
/// **Guarantees.** constexpr, `noexcept`, O(1) (ACT/ACT AFB and ICMA: O(years or periods)), no allocation; every
/// convention is an empty, trivially copyable type. `day_count(a, a)` and `year_fraction(a, a)` are zero, except for
/// the inclusive conventions (one day) and `one_day_count` (one year). The ACT conventions are antisymmetric
/// (`f(b, a) == -f(a, b)`); the 30/360 family applies its rules to the dates as given, start first, as ISDA and
/// QuantLib do, and so is not.
///
/// **Errors.** `act_act_icma`, `act_365_canadian` and `accrual_fraction` return `result<year_fraction,
/// day_count_errc>`, never a zero in place of an answer: `invalid_reference_period` where QuantLib throws (ICMA: a
/// reference period that is empty, reversed or ends before the first date, or a start before it with an end after
/// it; Canadian: a period that rounds to no month), and where it would divide by zero (a Canadian reference period
/// over a year) or return infinity (an ICMA coupon period of 746 days or more, which rounds to 25 months or more and
/// so to no coupons a year); `outside_schedule` for coupon dates out of order or dates outside them; `overflow` when
/// the exact sum does not fit in 64 bits; and from `accrual_fraction`, `needs_reference_period` (ICMA or Canadian
/// with two dates), `needs_calendar` (BUS/252) and `not_a_basis`. A reversed Canadian reference period is computed,
/// not refused, as QuantLib does.
///
/// **Performance.** `benchmarks/finance/day_count_benchmark.cpp`: 4,096 date pairs up to 30 years apart, Release,
/// Apple clang 17, Xeon W-3245, 2026-11-23: `act_act_isda::year_fraction` 273 us against 260 us for the same
/// arithmetic written by hand, `thirty_360::year_fraction` 193 us against 203 us (about 65 and 47 ns a pair). The
/// conventions added in 0.37.0 are not benchmarked.
///
/// **Tests and demos.** `tests/finance/day_count_test.cpp`, against QuantLib 1.44 (`scripts/generate_finance_fixtures.py`,
/// never core's own output): `tests/fixtures/finance/day_count.txt` for the first five;
/// `day_count_quantlib.txt`, 200 rows a convention for the rest (month ends, February ends, 30ths and random dates;
/// ICMA and Canadian with regular, stub, short, reversed and missing reference periods, and QuantLib's throws as
/// errors; 30E/360 ISDA with and without the termination date; the single divisions bit for bit, the sums to
/// 1e-15); `day_count_icma_schedule.txt`, ACT/ACT ICMA over 30 QuantLib schedules with stubs and tenors to three
/// years (within as many ulps as coupon periods; QuantLib's throws and infinities as errors);
/// `demos/finance/day_count_demo.cpp`.
///
/// **Dependencies.** `<chrono>`, `<cstddef>`, `<cstdint>`, `<span>`, `<string_view>`, `concepts/day_count.hpp`,
/// `finance/year_fraction.hpp`, `result.hpp`, `time/business_days.hpp`, `time/civil.hpp`.
///
/// **Known issues.** QuantLib's `Thirty360(ISDA)` and `Thirty360(German)` are `thirty_e_360_isda`, not this header's
/// `thirty_360`; QuantLib's `Thirty360(BondBasis)` is. `thirty_e_360_isda` with two dates treats no date as the
/// termination date (QuantLib's default), so a last period ending on the last day of February counts it as the
/// 30th: pass the termination date for a schedule's final period. QuantLib's `ActualActual(ISMA)` without a
/// reference period uses `(start, end)`, which gives a whole number of months / 12 for any period over a fortnight:
/// give the coupon period. `act_365_canadian` also needs it; QuantLib throws without one.
///
/// **Status.** New in 0.23.0; `day_count_basis` and `accrual_fraction` new in 0.27.0; new in 0.37.0: the conventions
/// after the first five, `day_count_errc`, `is_day_count_basis`, the reference-period `accrual_fraction`, and the
/// two-date `accrual_fraction` returning a `result` (it returned zero for a basis it could not serve).

#ifndef snicholls_core_finance_day_count_hpp
#define snicholls_core_finance_day_count_hpp

#include <snicholls/core/concepts/day_count.hpp>
#include <snicholls/core/finance/year_fraction.hpp>
#include <snicholls/core/result.hpp>
#include <snicholls/core/time/business_days.hpp>
#include <snicholls/core/time/civil.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace snicholls::finance {

    /// \brief Why a convention that needs a coupon period could not give a year fraction.
    /// \ingroup core
    enum class day_count_errc : std::uint8_t {
        invalid_reference_period = 1,  ///< where QuantLib throws or divides by zero: ICMA's period empty, reversed or not suiting the dates; Canadian's rounding to no month or to more than twelve; an ICMA coupon period of 25 months or more
        outside_schedule = 2,          ///< a date is outside the coupon dates, or the coupon dates are out of order
        needs_calendar = 3,            ///< BUS/252 named by a `day_count_basis`: it needs its calendar (`finance/business_252.hpp`)
        overflow = 4,                  ///< the exact fraction does not fit in 64 bits
        not_a_basis = 5,               ///< the `day_count_basis` is not an enumerator
        needs_reference_period = 6,    ///< ACT/ACT ICMA or ACT/365 Canadian named by a `day_count_basis` with two dates: it needs the coupon period
    };

    namespace detail {
        constexpr std::int64_t serial(std::chrono::sys_days d) noexcept
        {
            return static_cast<std::int64_t>(d.time_since_epoch().count());
        }
        constexpr std::int64_t actual(std::chrono::sys_days a, std::chrono::sys_days b) noexcept { return serial(b) - serial(a); }
        // 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1), after a convention has adjusted d1 and d2
        constexpr std::int64_t thirty(const civil_date& a, std::int64_t d1, const civil_date& b, std::int64_t d2) noexcept
        {
            return 360 * (b.year - a.year) + 30 * (static_cast<std::int64_t>(b.month) - static_cast<std::int64_t>(a.month)) + (d2 - d1);
        }
        constexpr civil_date civil(std::chrono::sys_days d) noexcept { return civil_from_days(serial(d)); }
        // a day number in a calendar of 365-day years, a 29 February counting as the 28th
        constexpr std::int64_t no_leap_serial(std::chrono::sys_days d) noexcept
        {
            constexpr std::int64_t before[12] = {0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334};
            const civil_date c = civil(d);
            return 365 * c.year + before[c.month - 1] + c.day - (c.month == 2 && c.day == 29 ? 1 : 0);
        }
        constexpr bool last_of_february(const civil_date& c) noexcept { return c.month == 2 && c.day == last_day_of_month(c.year, 2); }
        constexpr bool end_of_month(const civil_date& c) noexcept { return c.day == last_day_of_month(c.year, c.month); }
        // x / d rounded, halves away from zero (QuantLib's std::lround of the same quotient), d > 0
        constexpr std::int64_t round_div(std::int64_t x, std::int64_t d) noexcept
        {
            return x >= 0 ? (2 * x + d) / (2 * d) : -((-2 * x + d) / (2 * d));
        }
        // QuantLib's Date + n Months: the day clamped to the end of the target month
        constexpr std::chrono::sys_days plus_months(std::chrono::sys_days d, std::int64_t n) noexcept
        {
            return std::chrono::sys_days{add_months(std::chrono::year_month_day{d}, static_cast<int>(n))};
        }

        using fraction_result = result<year_fraction, day_count_errc>;
        constexpr fraction_result plus(const fraction_result& a, const fraction_result& b) noexcept
        {
            if (!a)
                return a;
            if (!b)
                return b;
            if (const auto s = add(*a, *b))
                return ok(*s);
            return err(day_count_errc::overflow);
        }
        constexpr fraction_result negated(const fraction_result& a) noexcept
        {
            if (!a)
                return a;
            return ok(-*a);
        }
    } // namespace detail

    /// \brief ACT/360 (ISDA 2006 4.16(e)): actual days / 360.
    /// \ingroup core
    struct act_360 {
        /// \brief The convention's name.
        /// \return `"ACT/360"`.
        static constexpr std::string_view name() noexcept { return "ACT/360"; }
        /// \brief The days from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `end - start`, negative when `end` is earlier.
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return detail::actual(start, end);
        }
        /// \brief The fraction of a year from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `day_count / 360`, exactly.
        static constexpr finance::year_fraction year_fraction(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return {day_count(start, end), 360};
        }
    };

    /// \brief ACT/360 inclusive (QuantLib `Actual360(true)`): actual days plus the last day / 360.
    /// \ingroup core
    struct act_360_inclusive {
        /// \brief The convention's name.
        /// \return `"ACT/360 incl"`.
        static constexpr std::string_view name() noexcept { return "ACT/360 incl"; }
        /// \brief The days from `start` to `end`, both counted.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `end - start + 1`: one for a period of no days.
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return detail::actual(start, end) + 1;
        }
        /// \brief The fraction of a year from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `day_count / 360`, exactly.
        static constexpr finance::year_fraction year_fraction(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return {day_count(start, end), 360};
        }
    };

    /// \brief ACT/365 Fixed (ISDA 2006 4.16(d)): actual days / 365.
    /// \ingroup core
    struct act_365_fixed {
        /// \brief The convention's name.
        /// \return `"ACT/365F"`.
        static constexpr std::string_view name() noexcept { return "ACT/365F"; }
        /// \brief The days from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `end - start`, negative when `end` is earlier.
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return detail::actual(start, end);
        }
        /// \brief The fraction of a year from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `day_count / 365`, exactly.
        static constexpr finance::year_fraction year_fraction(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return {day_count(start, end), 365};
        }
    };

    /// \brief ACT/365 No Leap (QuantLib `Actual365Fixed(NoLeap)`): actual days without any 29 February / 365.
    /// \ingroup core
    struct act_365_no_leap {
        /// \brief The convention's name.
        /// \return `"ACT/365 NL"`.
        static constexpr std::string_view name() noexcept { return "ACT/365 NL"; }
        /// \brief The days from `start` to `end`, as if no year had a 29 February (a date on it counts as the 28th).
        /// \param start The first day.
        /// \param end   The last day.
        /// \return The count, negative when `end` is earlier.
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return detail::no_leap_serial(end) - detail::no_leap_serial(start);
        }
        /// \brief The fraction of a year from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `day_count / 365`, exactly.
        static constexpr finance::year_fraction year_fraction(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return {day_count(start, end), 365};
        }
    };

    /// \brief ACT/365 Canadian (QuantLib `Actual365Fixed(Canadian)`): ACT/365 within a coupon period shorter than
    /// the period's share of a year, else that share less the remaining days / 365.
    /// \ingroup core
    ///
    /// The coupon frequency f is 12 / (the reference period's length in months, rounded). A period of fewer than
    /// 365 / f days (integer division) is `days / 365`; a longer one is `1 / f - (reference days - days) / 365`. It
    /// does not model `day_count_convention`: the fraction needs the reference period.
    struct act_365_canadian {
        /// \brief The convention's name.
        /// \return `"ACT/365 Canadian"`.
        static constexpr std::string_view name() noexcept { return "ACT/365 Canadian"; }
        /// \brief The days from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `end - start`, negative when `end` is earlier.
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return detail::actual(start, end);
        }
        /// \brief The fraction of a year from `start` to `end`, in the coupon period `[ref_start, ref_end]`.
        /// \param start     The first day.
        /// \param end       The last day.
        /// \param ref_start The start of the coupon (reference) period.
        /// \param ref_end   Its end.
        /// \return The exact fraction (zero when `start == end`), or `invalid_reference_period` when the reference
        /// period rounds to no month or to more than twelve. As in QuantLib, a reversed reference period (`ref_end`
        /// before `ref_start`) is not refused: its negative length gives a negative frequency, and the fraction is what
        /// the formula gives (`(ref_start, ref_end)` swapped is the meaningful period).
        static constexpr result<finance::year_fraction, day_count_errc> year_fraction(std::chrono::sys_days start, std::chrono::sys_days end,
                                                                                      std::chrono::sys_days ref_start,
                                                                                      std::chrono::sys_days ref_end) noexcept
        {
            if (start == end)
                return ok(finance::year_fraction{});
            const std::int64_t days = detail::actual(start, end), reference = detail::actual(ref_start, ref_end);
            const std::int64_t months = detail::round_div(12 * reference, 365);
            if (months == 0 || 12 / months == 0)   // QuantLib throws on the first and divides by zero on the second
                return err(day_count_errc::invalid_reference_period);
            const std::int64_t frequency = 12 / months;
            if (days < 365 / frequency)
                return ok(finance::year_fraction{days, 365});
            return ok(finance::year_fraction{365 - frequency * (reference - days), 365 * frequency});
        }
    };

    /// \brief ACT/366 (QuantLib `Actual366()`): actual days / 366.
    /// \ingroup core
    struct act_366 {
        /// \brief The convention's name.
        /// \return `"ACT/366"`.
        static constexpr std::string_view name() noexcept { return "ACT/366"; }
        /// \brief The days from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `end - start`, negative when `end` is earlier.
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return detail::actual(start, end);
        }
        /// \brief The fraction of a year from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `day_count / 366`, exactly.
        static constexpr finance::year_fraction year_fraction(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return {day_count(start, end), 366};
        }
    };

    /// \brief ACT/366 inclusive (QuantLib `Actual366(true)`): actual days plus the last day / 366.
    /// \ingroup core
    struct act_366_inclusive {
        /// \brief The convention's name.
        /// \return `"ACT/366 incl"`.
        static constexpr std::string_view name() noexcept { return "ACT/366 incl"; }
        /// \brief The days from `start` to `end`, both counted.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `end - start + 1`.
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return detail::actual(start, end) + 1;
        }
        /// \brief The fraction of a year from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `day_count / 366`, exactly.
        static constexpr finance::year_fraction year_fraction(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return {day_count(start, end), 366};
        }
    };

    /// \brief ACT/365.25 (QuantLib `Actual36525()`): actual days / 365.25.
    /// \ingroup core
    struct act_365_25 {
        /// \brief The convention's name.
        /// \return `"ACT/365.25"`.
        static constexpr std::string_view name() noexcept { return "ACT/365.25"; }
        /// \brief The days from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `end - start`, negative when `end` is earlier.
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return detail::actual(start, end);
        }
        /// \brief The fraction of a year from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `4 day_count / 1461`, exactly.
        static constexpr finance::year_fraction year_fraction(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return {4 * day_count(start, end), 1461};
        }
    };

    /// \brief ACT/365.25 inclusive (QuantLib `Actual36525(true)`): actual days plus the last day / 365.25.
    /// \ingroup core
    struct act_365_25_inclusive {
        /// \brief The convention's name.
        /// \return `"ACT/365.25 incl"`.
        static constexpr std::string_view name() noexcept { return "ACT/365.25 incl"; }
        /// \brief The days from `start` to `end`, both counted.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `end - start + 1`.
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return detail::actual(start, end) + 1;
        }
        /// \brief The fraction of a year from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `4 day_count / 1461`, exactly.
        static constexpr finance::year_fraction year_fraction(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return {4 * day_count(start, end), 1461};
        }
    };

    /// \brief ACT/364 (QuantLib `Actual364()`): actual days / 364.
    /// \ingroup core
    struct act_364 {
        /// \brief The convention's name.
        /// \return `"ACT/364"`.
        static constexpr std::string_view name() noexcept { return "ACT/364"; }
        /// \brief The days from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `end - start`, negative when `end` is earlier.
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return detail::actual(start, end);
        }
        /// \brief The fraction of a year from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `day_count / 364`, exactly.
        static constexpr finance::year_fraction year_fraction(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return {day_count(start, end), 364};
        }
    };

    /// \brief 30/360, Bond Basis (ISDA 2006 4.16(f)): a day of 31 counts as 30, at the end only after a start on the
    /// 30th or 31st.
    /// \ingroup core
    struct thirty_360 {
        /// \brief The convention's name.
        /// \return `"30/360"`.
        static constexpr std::string_view name() noexcept { return "30/360"; }
        /// \brief The days the convention counts from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `360 (Y2 - Y1) + 30 (M2 - M1) + (D2 - D1)` with D1 = min(D1, 30), and D2 = 30 when it is 31 and
        /// D1 is then 30.
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            const civil_date a = detail::civil(start), b = detail::civil(end);
            const std::int64_t d1 = a.day == 31 ? 30 : a.day;
            const std::int64_t d2 = b.day == 31 && d1 == 30 ? 30 : b.day;
            return detail::thirty(a, d1, b, d2);
        }
        /// \brief The fraction of a year from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `day_count / 360`, exactly.
        static constexpr finance::year_fraction year_fraction(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return {day_count(start, end), 360};
        }
    };

    /// \brief 30E/360, Eurobond Basis (ISDA 2006 4.16(g)): a day of 31 counts as 30, at either end.
    /// \ingroup core
    struct thirty_e_360 {
        /// \brief The convention's name.
        /// \return `"30E/360"`.
        static constexpr std::string_view name() noexcept { return "30E/360"; }
        /// \brief The days the convention counts from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `360 (Y2 - Y1) + 30 (M2 - M1) + (D2 - D1)` with D1 = min(D1, 30) and D2 = min(D2, 30).
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            const civil_date a = detail::civil(start), b = detail::civil(end);
            return detail::thirty(a, a.day == 31 ? 30 : a.day, b, b.day == 31 ? 30 : b.day);
        }
        /// \brief The fraction of a year from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `day_count / 360`, exactly.
        static constexpr finance::year_fraction year_fraction(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return {day_count(start, end), 360};
        }
    };

    /// \brief 30E/360 ISDA (ISDA 2006 4.16(h), German): 30E/360, and the last day of February counts as the 30th,
    /// except at the end of the period when that is the termination date.
    /// \ingroup core
    struct thirty_e_360_isda {
        /// \brief The convention's name.
        /// \return `"30E/360 ISDA"`.
        static constexpr std::string_view name() noexcept { return "30E/360 ISDA"; }
        /// \brief The days the convention counts from `start` to `end`, `end` not being the termination date.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `360 (Y2 - Y1) + 30 (M2 - M1) + (D2 - D1)`, a 31st or a last day of February counting as the 30th.
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return count(start, end, false);
        }
        /// \brief The days the convention counts from `start` to `end` in a schedule ending on `termination`.
        /// \param start       The first day.
        /// \param end         The last day.
        /// \param termination The schedule's termination date: an `end` on it keeps a last day of February.
        /// \return As the two-date form, except that an `end` equal to `termination` is not moved from February's end.
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end,
                                                std::chrono::sys_days termination) noexcept
        {
            return count(start, end, end == termination);
        }
        /// \brief The fraction of a year from `start` to `end`, `end` not being the termination date.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `day_count / 360`, exactly.
        static constexpr finance::year_fraction year_fraction(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return {day_count(start, end), 360};
        }
        /// \brief The fraction of a year from `start` to `end` in a schedule ending on `termination`.
        /// \param start       The first day.
        /// \param end         The last day.
        /// \param termination The schedule's termination date.
        /// \return `day_count(start, end, termination) / 360`, exactly.
        static constexpr finance::year_fraction year_fraction(std::chrono::sys_days start, std::chrono::sys_days end,
                                                              std::chrono::sys_days termination) noexcept
        {
            return {day_count(start, end, termination), 360};
        }

    private:
        static constexpr std::int64_t count(std::chrono::sys_days start, std::chrono::sys_days end, bool end_is_termination) noexcept
        {
            const civil_date a = detail::civil(start), b = detail::civil(end);
            const std::int64_t d1 = a.day == 31 || detail::last_of_february(a) ? 30 : a.day;
            const std::int64_t d2 = b.day == 31 || (!end_is_termination && detail::last_of_february(b)) ? 30 : b.day;
            return detail::thirty(a, d1, b, d2);
        }
    };

    /// \brief 30/360 US (SIA Standard Securities Calculation Methods; QuantLib `Thirty360(USA)`): 30/360 with the
    /// end-of-February rule, a start at February's end counting as the 30th before the 31st rule is applied.
    /// \ingroup core
    struct thirty_360_us {
        /// \brief The convention's name.
        /// \return `"30/360 US"`.
        static constexpr std::string_view name() noexcept { return "30/360 US"; }
        /// \brief The days the convention counts from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return SIA's rules, in order: when D1 is the last day of February, D2 counts as 30 if it is too, and D1
        /// counts as 30; then D2 31 counts as 30 when D1 is 30 or 31; then D1 31 counts as 30. So 2023-02-28 to
        /// 2023-03-31 is 30 days, not 31.
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            const civil_date a = detail::civil(start), b = detail::civil(end);
            std::int64_t d1 = a.day, d2 = b.day;
            if (detail::last_of_february(a)) {
                if (detail::last_of_february(b))
                    d2 = 30;
                d1 = 30;
            }
            if (d2 == 31 && d1 >= 30)
                d2 = 30;
            if (d1 == 31)
                d1 = 30;
            return detail::thirty(a, d1, b, d2);
        }
        /// \brief The fraction of a year from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `day_count / 360`, exactly.
        static constexpr finance::year_fraction year_fraction(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return {day_count(start, end), 360};
        }
    };

    /// \brief 30/360 Italian (QuantLib `Thirty360(Italian)`): 30E/360, and a day of February after the 27th counts as
    /// the 30th.
    /// \ingroup core
    struct thirty_360_italian {
        /// \brief The convention's name.
        /// \return `"30/360 Italian"`.
        static constexpr std::string_view name() noexcept { return "30/360 Italian"; }
        /// \brief The days the convention counts from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `360 (Y2 - Y1) + 30 (M2 - M1) + (D2 - D1)`, a 31st, or a 28th or 29th of February, counting as 30.
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            const civil_date a = detail::civil(start), b = detail::civil(end);
            const auto adjusted = [](const civil_date& c) noexcept -> std::int64_t { return c.day == 31 || (c.month == 2 && c.day > 27) ? 30 : c.day; };
            return detail::thirty(a, adjusted(a), b, adjusted(b));
        }
        /// \brief The fraction of a year from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `day_count / 360`, exactly.
        static constexpr finance::year_fraction year_fraction(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return {day_count(start, end), 360};
        }
    };

    /// \brief 30/360 NASD (QuantLib `Thirty360(NASD)`): 30/360, and an end on the 31st after a start before the
    /// 30th counts as the 1st of the next month.
    /// \ingroup core
    struct thirty_360_nasd {
        /// \brief The convention's name.
        /// \return `"30/360 NASD"`.
        static constexpr std::string_view name() noexcept { return "30/360 NASD"; }
        /// \brief The days the convention counts from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `360 (Y2 - Y1) + 30 (M2 - M1) + (D2 - D1)` with D1 = min(D1, 30); D2 31 counts as 30 after a D1
        /// of 30, else as the 1st of the next month.
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            const civil_date a = detail::civil(start), b = detail::civil(end);
            const std::int64_t d1 = a.day == 31 ? 30 : a.day;
            if (b.day != 31)
                return detail::thirty(a, d1, b, b.day);
            return d1 == 30 ? detail::thirty(a, d1, b, 30) : detail::thirty(a, d1, b, 1) + 30;
        }
        /// \brief The fraction of a year from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `day_count / 360`, exactly.
        static constexpr finance::year_fraction year_fraction(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return {day_count(start, end), 360};
        }
    };

    /// \brief 30/365 (QuantLib `Thirty365()`, ISO 20022's adjustment): the 30E/360 count / 365, a 31st at either end
    /// counting as the 30th.
    /// \ingroup core
    struct thirty_365 {
        /// \brief The convention's name.
        /// \return `"30/365"`.
        static constexpr std::string_view name() noexcept { return "30/365"; }
        /// \brief The days the convention counts from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `360 (Y2 - Y1) + 30 (M2 - M1) + (D2 - D1)` with D1 = min(D1, 30) and D2 = min(D2, 30): 2024-09-30
        /// to 2024-10-31 is 30 days.
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return thirty_e_360::day_count(start, end);
        }
        /// \brief The fraction of a year from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `day_count / 365`, exactly.
        static constexpr finance::year_fraction year_fraction(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return {day_count(start, end), 365};
        }
    };

    /// \brief ACT/ACT ISDA (ISDA 2006 4.16(b)): the days in common years / 365 plus the days in leap years / 366.
    /// \ingroup core
    struct act_act_isda {
        /// \brief The convention's name.
        /// \return `"ACT/ACT ISDA"`.
        static constexpr std::string_view name() noexcept { return "ACT/ACT ISDA"; }
        /// \brief The days from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `end - start`, negative when `end` is earlier.
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return detail::actual(start, end);
        }
        /// \brief The fraction of a year from `start` to `end`, over the common denominator 365 * 366.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return The exact fraction; `-year_fraction(end, start)` when `end` is earlier.
        static constexpr finance::year_fraction year_fraction(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            std::int64_t a = detail::serial(start), b = detail::serial(end), sign = 1;
            if (b < a) {
                const std::int64_t t = a;
                a = b;
                b = t;
                sign = -1;
            }
            // 365 * 366 = 133590: a common-year day is 366 / 133590 of a year, a leap-year day 365 / 133590
            const auto weight = [](std::int64_t year) noexcept { return is_leap_year(year) ? std::int64_t{365} : std::int64_t{366}; };
            const std::int64_t y1 = civil_from_days(a).year, y2 = civil_from_days(b).year;
            if (y1 == y2)
                return {sign * (b - a) * weight(y1), 133590};
            const std::int64_t first = days_from_civil(y1 + 1, 1, 1) - a;    // to the end of the first year
            const std::int64_t last = b - days_from_civil(y2, 1, 1);         // from the start of the last year
            return {sign * ((y2 - y1 - 1) * 133590 + first * weight(y1) + last * weight(y2)), 133590};
        }
    };

    /// \brief ACT/ACT AFB (the French AFB / FBF master agreement; QuantLib `ActualActual(AFB)`, "Euro"): whole years
    /// counted back from the end, then the remaining days / 365, or / 366 when they span a 29 February.
    /// \ingroup core
    struct act_act_afb {
        /// \brief The convention's name.
        /// \return `"ACT/ACT AFB"`.
        static constexpr std::string_view name() noexcept { return "ACT/ACT AFB"; }
        /// \brief The days from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `end - start`, negative when `end` is earlier.
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return detail::actual(start, end);
        }
        /// \brief The fraction of a year from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return The exact fraction; `-year_fraction(end, start)` when `end` is earlier.
        static constexpr finance::year_fraction year_fraction(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            if (start == end)
                return {};
            if (end < start)
                return -year_fraction(end, start);
            // step back a year at a time from the end; a year back from a 29 February is the 28th, moved on to the
            // 29th when that year is a leap year too (QuantLib's order of the same steps)
            std::chrono::sys_days rest_end = end, back = end;
            std::int64_t years = 0;
            while (back > start) {
                back = detail::plus_months(rest_end, -12);
                const civil_date b = detail::civil(back);
                if (b.day == 28 && b.month == 2 && is_leap_year(b.year))
                    back += std::chrono::days(1);
                if (back >= start) {
                    ++years;
                    rest_end = back;
                }
            }
            const std::int64_t s = detail::serial(start), e = detail::serial(rest_end);
            const auto spans_29_february = [s, e](std::int64_t year) noexcept {
                const std::int64_t feb29 = days_from_civil(year, 2, 29);
                return e > feb29 && s <= feb29;
            };
            const std::int64_t y_end = detail::civil(rest_end).year, y_start = detail::civil(start).year;
            std::int64_t denominator = 365;
            if (is_leap_year(y_end) ? spans_29_february(y_end) : is_leap_year(y_start) && spans_29_february(y_start))
                denominator = 366;
            return {years * denominator + (e - s), denominator};
        }
    };

    /// \brief ACT/ACT ICMA (ICMA Rule 251; QuantLib `ActualActual(ISMA)`, "Bond"): each day of a coupon period is
    /// a year's fraction of `1 / (frequency * days in the period)`.
    /// \ingroup core
    ///
    /// It does not model `day_count_convention`: the fraction needs the coupon period. Two forms:
    /// - with a reference period `[ref_start, ref_end]`, QuantLib's `ActualActual(ISMA)` without a schedule: the
    ///   period's length rounds to m months (a period under a fortnight becomes the year from `start`), the
    ///   fraction is `(m / 12) * days / reference days`, and dates outside the reference period fall in the periods
    ///   m months before or after it (an irregular first or last coupon);
    /// - with the coupon dates of the schedule, QuantLib's `ActualActual(ISMA, schedule)`: the sum over the coupon
    ///   periods `[dates[i], dates[i + 1]]` the dates overlap of `days / (reference days * coupons a year)`, the
    ///   coupons a year being 12 / (the period's length in months, rounded), rounded; a period under 16 days counts
    ///   against the year from its start. The caller gives the dates in order, with an irregular first or last
    ///   period's quasi-coupon (notional) dates in place: one tenor before the second date (and one more when that is
    ///   after the first), one after the second-to-last.
    struct act_act_icma {
        /// \brief The convention's name.
        /// \return `"ACT/ACT ICMA"`.
        static constexpr std::string_view name() noexcept { return "ACT/ACT ICMA"; }
        /// \brief The days from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `end - start`, negative when `end` is earlier.
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return detail::actual(start, end);
        }
        /// \brief The fraction of a year from `start` to `end` in the coupon period `[ref_start, ref_end]`.
        /// \param start     The first day.
        /// \param end       The last day.
        /// \param ref_start The start of the coupon (reference) period.
        /// \param ref_end   Its end.
        /// \return The exact fraction; its negation when `end` is earlier; `invalid_reference_period` unless
        /// `ref_end` is after both `ref_start` and the earlier date, and, when the later date is after `ref_end`,
        /// `ref_start` is not after the earlier date.
        static constexpr result<finance::year_fraction, day_count_errc> year_fraction(std::chrono::sys_days start, std::chrono::sys_days end,
                                                                                      std::chrono::sys_days ref_start,
                                                                                      std::chrono::sys_days ref_end) noexcept
        {
            if (start == end)
                return ok(finance::year_fraction{});
            if (end < start)
                return detail::negated(year_fraction(end, start, ref_start, ref_end));
            if (!(ref_end > ref_start && ref_end > start))
                return err(day_count_errc::invalid_reference_period);
            std::int64_t months = detail::round_div(12 * detail::actual(ref_start, ref_end), 365);
            if (months == 0) {
                ref_start = start;
                ref_end = detail::plus_months(start, 12);
                months = 12;
            }
            if (end <= ref_end) {
                if (start >= ref_start)
                    return ok(finance::year_fraction{months * detail::actual(start, end), 12 * detail::actual(ref_start, ref_end)});
                const std::chrono::sys_days previous = detail::plus_months(ref_start, -months);
                if (end > ref_start)
                    return detail::plus(year_fraction(start, ref_start, previous, ref_start), year_fraction(ref_start, end, ref_start, ref_end));
                return year_fraction(start, end, previous, ref_start);
            }
            if (ref_start > start)
                return err(day_count_errc::invalid_reference_period);
            detail::fraction_result sum = year_fraction(start, ref_end, ref_start, ref_end);
            std::int64_t i = 0;
            std::chrono::sys_days period_start = ref_end, period_end = detail::plus_months(ref_end, months);
            while (end >= period_end) {   // whole coupon periods
                sum = detail::plus(sum, ok(finance::year_fraction{months, 12}));
                ++i;
                period_start = period_end;
                period_end = detail::plus_months(ref_end, months * (i + 1));
            }
            return detail::plus(sum, year_fraction(period_start, end, period_start, period_end));
        }
        /// \brief The fraction of a year from `start` to `end` over a schedule's coupon dates.
        /// \param coupon_dates The schedule's dates, in order, an irregular first or last period's quasi-coupon dates
        /// in place (see the type's description).
        /// \param start        The first day.
        /// \param end          The last day.
        /// \return The exact fraction; its negation when `end` is earlier; `outside_schedule` when the coupon dates
        /// are not in order (checked first, whatever the dates) or a date is outside them; `invalid_reference_period`
        /// for an overlapped coupon period of 746 days or more, whose 25 months or more round to no coupons a year
        /// (QuantLib returns infinity; 745 days round to 24 months, one coupon a year).
        static constexpr result<finance::year_fraction, day_count_errc> year_fraction(std::span<const std::chrono::sys_days> coupon_dates,
                                                                                      std::chrono::sys_days start,
                                                                                      std::chrono::sys_days end) noexcept
        {
            for (std::size_t i = 1; i < coupon_dates.size(); ++i)
                if (coupon_dates[i] < coupon_dates[i - 1])
                    return err(day_count_errc::outside_schedule);
            if (start == end)
                return ok(finance::year_fraction{});
            if (end < start)
                return detail::negated(year_fraction(coupon_dates, end, start));
            if (coupon_dates.empty() || start < coupon_dates.front() || end > coupon_dates.back())
                return err(day_count_errc::outside_schedule);
            detail::fraction_result sum = ok(finance::year_fraction{});
            for (std::size_t i = 0; i + 1 < coupon_dates.size(); ++i) {
                const std::chrono::sys_days period_start = coupon_dates[i], period_end = coupon_dates[i + 1];
                if (!(start < period_end && end > period_start))
                    continue;
                const std::chrono::sys_days a = start > period_start ? start : period_start, b = end < period_end ? end : period_end;
                std::int64_t reference = detail::actual(period_start, period_end), per_year = 1;
                if (reference < 16) {
                    reference = detail::actual(a, detail::plus_months(a, 12));
                } else {
                    const std::int64_t months = detail::round_div(12 * reference, 365);
                    per_year = detail::round_div(12, months);
                    if (per_year == 0)
                        return err(day_count_errc::invalid_reference_period);
                }
                sum = detail::plus(sum, ok(finance::year_fraction{detail::actual(a, b), reference * per_year}));
            }
            return sum;
        }
    };

    /// \brief Simple (QuantLib `SimpleDayCounter`): a twelfth of a year per whole month between like days of the
    /// month, or between month ends, else 30/360 Bond Basis.
    /// \ingroup core
    struct simple_day_count {
        /// \brief The convention's name.
        /// \return `"Simple"`.
        static constexpr std::string_view name() noexcept { return "Simple"; }
        /// \brief The days the convention counts from `start` to `end`: 30/360 Bond Basis.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `thirty_360::day_count(start, end)`.
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return thirty_360::day_count(start, end);
        }
        /// \brief The fraction of a year from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `(12 (Y2 - Y1) + M2 - M1) / 12` when the days of the month are equal, or the later one's date is a
        /// month end; else `thirty_360::year_fraction(start, end)`.
        static constexpr finance::year_fraction year_fraction(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            const civil_date a = detail::civil(start), b = detail::civil(end);
            if (a.day == b.day || (a.day > b.day && detail::end_of_month(b)) || (a.day < b.day && detail::end_of_month(a)))
                return {12 * (b.year - a.year) + static_cast<std::int64_t>(b.month) - static_cast<std::int64_t>(a.month), 12};
            return thirty_360::year_fraction(start, end);
        }
    };

    /// \brief 1/1 (ISDA 2006 4.16(a); QuantLib `OneDayCounter`): every period is one year.
    /// \ingroup core
    struct one_day_count {
        /// \brief The convention's name.
        /// \return `"1/1"`.
        static constexpr std::string_view name() noexcept { return "1/1"; }
        /// \brief One period, signed.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `1`, or `-1` when `end` is earlier (one for a period of no days).
        static constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return end >= start ? 1 : -1;
        }
        /// \brief One year, signed.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `day_count / 1`.
        static constexpr finance::year_fraction year_fraction(std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            return {day_count(start, end), 1};
        }
    };

    static_assert(day_count_convention<act_360> && day_count_convention<act_365_fixed> && day_count_convention<thirty_360> &&
                      day_count_convention<thirty_e_360> && day_count_convention<act_act_isda> &&
                      day_count_convention<act_360_inclusive> && day_count_convention<act_365_no_leap> &&
                      day_count_convention<act_366> && day_count_convention<act_366_inclusive> && day_count_convention<act_365_25> &&
                      day_count_convention<act_365_25_inclusive> && day_count_convention<act_364> &&
                      day_count_convention<act_act_afb> && day_count_convention<thirty_360_us> &&
                      day_count_convention<thirty_360_italian> && day_count_convention<thirty_e_360_isda> &&
                      day_count_convention<thirty_360_nasd> && day_count_convention<thirty_365> &&
                      day_count_convention<simple_day_count> && day_count_convention<one_day_count>,
                  "snicholls::finance: every two-date day-count convention must model snicholls::day_count_convention");

    /// \brief A day-count convention as a value, for data that names one: each enumerator is one of the types above.
    /// Values are stable; new ones are appended.
    /// \ingroup core
    enum class day_count_basis : std::uint8_t {
        act_360 = 1,                ///< `act_360`
        act_365_fixed = 2,          ///< `act_365_fixed`
        thirty_360 = 3,             ///< `thirty_360`
        thirty_e_360 = 4,           ///< `thirty_e_360`
        act_act_isda = 5,           ///< `act_act_isda`
        act_360_inclusive = 6,      ///< `act_360_inclusive`
        act_365_no_leap = 7,        ///< `act_365_no_leap`
        act_366 = 8,                ///< `act_366`
        act_366_inclusive = 9,      ///< `act_366_inclusive`
        act_365_25 = 10,            ///< `act_365_25`
        act_365_25_inclusive = 11,  ///< `act_365_25_inclusive`
        act_364 = 12,               ///< `act_364`
        act_act_afb = 13,           ///< `act_act_afb`
        thirty_360_us = 14,         ///< `thirty_360_us`
        thirty_360_italian = 15,    ///< `thirty_360_italian`
        thirty_e_360_isda = 16,     ///< `thirty_e_360_isda`, with no termination date
        thirty_360_nasd = 17,       ///< `thirty_360_nasd`
        thirty_365 = 18,            ///< `thirty_365`
        simple = 19,                ///< `simple_day_count`
        one = 20,                   ///< `one_day_count`
        act_365_canadian = 21,      ///< `act_365_canadian`: needs the reference period
        act_act_icma = 22,          ///< `act_act_icma`: needs the reference period
        business_252 = 23,          ///< `business_252` (`finance/business_252.hpp`): needs its calendar
    };

    namespace detail {
        // the twenty conventions of two dates; `ok` is false for the three that need more and for a non-enumerator
        struct basis_fraction {
            finance::year_fraction fraction;
            bool ok;
        };
        constexpr basis_fraction two_date_fraction(day_count_basis basis, std::chrono::sys_days start, std::chrono::sys_days end) noexcept
        {
            switch (basis) {
            case day_count_basis::act_360: return {act_360::year_fraction(start, end), true};
            case day_count_basis::act_365_fixed: return {act_365_fixed::year_fraction(start, end), true};
            case day_count_basis::thirty_360: return {thirty_360::year_fraction(start, end), true};
            case day_count_basis::thirty_e_360: return {thirty_e_360::year_fraction(start, end), true};
            case day_count_basis::act_act_isda: return {act_act_isda::year_fraction(start, end), true};
            case day_count_basis::act_360_inclusive: return {act_360_inclusive::year_fraction(start, end), true};
            case day_count_basis::act_365_no_leap: return {act_365_no_leap::year_fraction(start, end), true};
            case day_count_basis::act_366: return {act_366::year_fraction(start, end), true};
            case day_count_basis::act_366_inclusive: return {act_366_inclusive::year_fraction(start, end), true};
            case day_count_basis::act_365_25: return {act_365_25::year_fraction(start, end), true};
            case day_count_basis::act_365_25_inclusive: return {act_365_25_inclusive::year_fraction(start, end), true};
            case day_count_basis::act_364: return {act_364::year_fraction(start, end), true};
            case day_count_basis::act_act_afb: return {act_act_afb::year_fraction(start, end), true};
            case day_count_basis::thirty_360_us: return {thirty_360_us::year_fraction(start, end), true};
            case day_count_basis::thirty_360_italian: return {thirty_360_italian::year_fraction(start, end), true};
            case day_count_basis::thirty_e_360_isda: return {thirty_e_360_isda::year_fraction(start, end), true};
            case day_count_basis::thirty_360_nasd: return {thirty_360_nasd::year_fraction(start, end), true};
            case day_count_basis::thirty_365: return {thirty_365::year_fraction(start, end), true};
            case day_count_basis::simple: return {simple_day_count::year_fraction(start, end), true};
            case day_count_basis::one: return {one_day_count::year_fraction(start, end), true};
            case day_count_basis::act_365_canadian:
            case day_count_basis::act_act_icma:
            case day_count_basis::business_252: break;
            }
            return {{}, false};
        }
    } // namespace detail

    /// \brief Whether `basis` is one of `day_count_basis`'s enumerators (data read from outside may hold any value).
    /// \ingroup core
    /// \param basis The value.
    /// \return `true` for `act_360` to `business_252`.
    [[nodiscard]] constexpr bool is_day_count_basis(day_count_basis basis) noexcept
    {
        return static_cast<std::uint8_t>(basis) >= static_cast<std::uint8_t>(day_count_basis::act_360) &&
               static_cast<std::uint8_t>(basis) <= static_cast<std::uint8_t>(day_count_basis::business_252);
    }

    /// \brief The exact year fraction from `start` to `end` under the two-date convention `basis` names.
    /// \ingroup core
    /// \param basis The convention.
    /// \param start The first day.
    /// \param end   The last day.
    /// \return That convention's `year_fraction(start, end)`; `needs_reference_period` for `act_365_canadian` and
    /// `act_act_icma` (the overload with the reference period serves them), `needs_calendar` for `business_252`
    /// (`finance/business_252.hpp`), `not_a_basis` for a value that is not an enumerator. Never a zero in place of an
    /// answer.
    [[nodiscard]] constexpr result<finance::year_fraction, day_count_errc> accrual_fraction(day_count_basis basis, std::chrono::sys_days start,
                                                                                            std::chrono::sys_days end) noexcept
    {
        if (const detail::basis_fraction f = detail::two_date_fraction(basis, start, end); f.ok)
            return ok(f.fraction);
        switch (basis) {
        case day_count_basis::act_365_canadian:
        case day_count_basis::act_act_icma: return err(day_count_errc::needs_reference_period);
        case day_count_basis::business_252: return err(day_count_errc::needs_calendar);
        default: return err(day_count_errc::not_a_basis);
        }
    }

    /// \brief The exact year fraction from `start` to `end` in the coupon period `[ref_start, ref_end]` under the
    /// convention `basis` names: every convention but `business_252`.
    /// \ingroup core
    /// \param basis     The convention.
    /// \param start     The first day.
    /// \param end       The last day.
    /// \param ref_start The start of the coupon (reference) period, which only `act_365_canadian` and `act_act_icma`
    /// read.
    /// \param ref_end   Its end.
    /// \return That convention's fraction; `needs_calendar` for `business_252`, `not_a_basis` for a value that is not
    /// an enumerator, or the error of `act_365_canadian` or `act_act_icma`.
    [[nodiscard]] constexpr result<finance::year_fraction, day_count_errc> accrual_fraction(day_count_basis basis, std::chrono::sys_days start,
                                                                                            std::chrono::sys_days end,
                                                                                            std::chrono::sys_days ref_start,
                                                                                            std::chrono::sys_days ref_end) noexcept
    {
        switch (basis) {
        case day_count_basis::act_365_canadian: return act_365_canadian::year_fraction(start, end, ref_start, ref_end);
        case day_count_basis::act_act_icma: return act_act_icma::year_fraction(start, end, ref_start, ref_end);
        default: return accrual_fraction(basis, start, end);
        }
    }

} // namespace snicholls::finance

#endif // snicholls_core_finance_day_count_hpp
