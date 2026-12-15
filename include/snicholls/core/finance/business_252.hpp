//
//  business_252.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief BUS/252 (QuantLib `Business252`): the business days of a holiday calendar / 252, Brazil's day count.
/// \ingroup core
///
/// **Overview.** Brazilian rates (CDI, DI futures, government bonds) accrue per business day: a year is 252 of them.
/// `business_252<C>` holds the calendar whose business days count, any `holiday_calendar` (`brazil_settlement` from
/// `finance/holiday_calendars.hpp` for the Brazilian market, the caller's own, a `joint_calendar`), and models
/// `day_count_convention`: `day_count(start, end)` is `count_business_days(start, end, calendar)` (`[start, end)`,
/// negative when `end` is earlier), `year_fraction` that over 252, exactly. Use it where a contract says BUS/252;
/// every other convention is in `finance/day_count.hpp`, which this header keeps free of calendars.
///
/// \snippet finance/business_252_demo.cpp business_252
///
/// **Relationships.** `finance/day_count.hpp` (the other conventions, and `day_count_basis::business_252`, which
/// `accrual_fraction` refuses with `needs_calendar`), `finance/business_day.hpp` (`count_business_days`),
/// `finance/holiday_calendars.hpp` (market calendars), `concepts/day_count.hpp`, `concepts/holiday_calendar.hpp`.
/// Group: \ref core.
///
/// **Implementations.** One template; `business_252{calendar}` deduces the calendar.
///
/// **Guarantees.** constexpr, no allocation; `noexcept` exactly when the calendar's `is_business_day` is; trivially
/// copyable when the calendar is; empty calendars (every type of `finance/holiday_calendars.hpp`) make it empty
/// too. O(days between the dates) calls of the calendar.
///
/// **Errors.** None of its own; whatever the calendar's `is_business_day` throws.
///
/// **Performance.** One calendar query a day of the period; not benchmarked.
///
/// **Tests and demos.** `tests/finance/business_252_test.cpp`, against QuantLib 1.44's
/// `Business252(Brazil(Settlement))` on 200 date pairs (`scripts/generate_finance_fixtures.py`,
/// `tests/fixtures/finance/business_252.txt`), every fraction bit for bit; `demos/finance/business_252_demo.cpp`.
///
/// **Dependencies.** `<chrono>`, `<cstdint>`, `<string_view>`, `concepts/day_count.hpp`,
/// `concepts/holiday_calendar.hpp`, `finance/business_day.hpp`, `finance/year_fraction.hpp`.
///
/// **Known issues.** QuantLib's `Business252` caches its counts per month; the count here is the same, recomputed
/// each call.
///
/// **Status.** New in 0.37.0, experimental.

#ifndef snicholls_core_finance_business_252_hpp
#define snicholls_core_finance_business_252_hpp

#include <snicholls/core/concepts/day_count.hpp>
#include <snicholls/core/concepts/holiday_calendar.hpp>
#include <snicholls/core/finance/business_day.hpp>
#include <snicholls/core/finance/year_fraction.hpp>

#include <chrono>
#include <cstdint>
#include <string_view>

namespace snicholls::finance {

    /// \brief BUS/252 (Brazil; QuantLib `Business252`): the business days of a calendar / 252.
    /// \ingroup core
    /// \tparam C The calendar, a `snicholls::holiday_calendar`.
    template <holiday_calendar C>
    struct business_252 {
        C calendar{};   ///< the calendar whose business days count

        /// \brief The convention's name.
        /// \return `"BUS/252"`.
        static constexpr std::string_view name() noexcept { return "BUS/252"; }
        /// \brief The business days of `[start, end)`, negative when `end` is earlier.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `count_business_days(start, end, calendar)`.
        constexpr std::int64_t day_count(std::chrono::sys_days start, std::chrono::sys_days end) const
            noexcept(noexcept(static_cast<bool>(calendar.is_business_day(start))))
        {
            return count_business_days(start, end, calendar);
        }
        /// \brief The fraction of a year from `start` to `end`.
        /// \param start The first day.
        /// \param end   The last day.
        /// \return `day_count / 252`, exactly.
        constexpr finance::year_fraction year_fraction(std::chrono::sys_days start, std::chrono::sys_days end) const
            noexcept(noexcept(static_cast<bool>(calendar.is_business_day(start))))
        {
            return {day_count(start, end), 252};
        }
    };

    /// \brief Deduces the calendar: `business_252{calendar}`.
    /// \ingroup core
    template <typename C>
    business_252(C) -> business_252<C>;

    static_assert(day_count_convention<business_252<weekend_calendar>>,
                  "snicholls::finance::business_252 must model snicholls::day_count_convention");

} // namespace snicholls::finance

#endif // snicholls_core_finance_business_252_hpp
