//
//  holiday_calendars.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The holiday rules and date tables below are derived from QuantLib 1.44 (ql/time/calendars/):
//  Copyright (C) 2000-2026 the QuantLib authors (RiskMap srl, StatPro Italia srl, Ferdinando Ametrano and others;
//  the full list is in THIRD_PARTY_NOTICES.md). Redistributed under QuantLib's modified BSD licence, whose
//  conditions and disclaimer are reproduced in THIRD_PARTY_NOTICES.md at the root of this repository.
//

/// \file
/// \brief Market holiday calendars as types, with QuantLib 1.44's rules: the United States, the United Kingdom,
/// TARGET, South Korea, Germany, Switzerland, Canada, Australia, Brazil, Japan, Hong Kong, Singapore and China.
/// \ingroup core
///
/// **Overview.** Each market is an empty type with `static constexpr` `is_business_day(day)` and `name()`, so it
/// models `holiday_calendar` and every function of `finance/business_day.hpp` (`adjust`, `advance_business_days`,
/// `advance_months`, `count_business_days`, `holidays_between`, `joint_calendar`, `adjusted_calendar`) works with
/// it. The rules are QuantLib 1.44's (`ql/time/calendars/`): fixed and moving holidays as `constexpr` rules over the
/// date, Easter by the Gregorian computus (`easter_sunday`), and the dates QuantLib records as data (South Korea's
/// lunar holidays and elections 2004 to 2050; Hong Kong's, Singapore's and the Shanghai exchange's lunar and one-off
/// closures; the China interbank market's working weekends) as sorted compile-time tables, searched in O(log n).
///
/// | Type | QuantLib | Name |
/// |---|---|---|
/// | `us_settlement`, `us_nyse`, `us_government_bond`, `us_sofr`, `us_federal_reserve` | `UnitedStates(...)` | settlement, NYSE, bond market, SOFR fixings, Fedwire |
/// | `uk_settlement`, `uk_exchange`, `uk_metals` | `UnitedKingdom(...)` | the three share one rule |
/// | `target` | `TARGET` | euro settlement |
/// | `south_korea_settlement`, `south_korea_krx` | `SouthKorea(...)` | KRX adds the year-end closing |
/// | `germany_settlement`, `germany_frankfurt_stock_exchange`, `germany_xetra`, `germany_eurex`, `germany_euwax` | `Germany(...)` | |
/// | `switzerland`, `japan` | `Switzerland`, `Japan` | |
/// | `canada_settlement`, `canada_tsx`, `australia_settlement`, `australia_asx`, `brazil_settlement`, `brazil_exchange` | `Canada`, `Australia`, `Brazil` | |
/// | `hong_kong`, `singapore` | `HongKong(HKEx)`, `Singapore(SGX)` | |
/// | `china_sse`, `china_ib` | `China(SSE)`, `China(IB)` | IB opens on listed weekends |
/// | `null_calendar` | `NullCalendar` | every day open |
///
/// QuantLib's `WeekendsOnly` is `weekend_calendar` in `finance/business_day.hpp`.
///
/// Use them for settlement, fixing and payment dates under QuantLib's conventions. Do not use them as an exchange's
/// session calendar: QuantLib's rules are a published reference, not the exchange's announcements, and announcements
/// later than QuantLib 1.44 (KRX's 2026-06-03 closure, Hong Kong and China after 2026, Singapore after 2027) are not
/// here. A closure the rules miss is added with `adjusted_calendar`.
///
/// \snippet finance/holiday_calendars_demo.cpp holiday_calendars
///
/// **Relationships.** `concepts/holiday_calendar.hpp` (the concept every type here models),
/// `interfaces/holiday_calendar.hpp` (one chosen at run time), `finance/business_day.hpp` (the operations over
/// them), `finance/business_252.hpp` (BUS/252 over any of them), `time/business_days.hpp` (the weekend). Group:
/// \ref core.
///
/// **Implementations.** The twenty-nine types in the table; each is one rule of the form "a weekday and not a holiday",
/// except `china_ib` (a Shanghai business day, or a listed working day) and `null_calendar`.
///
/// **Guarantees.** Every type is empty and trivially copyable; `is_business_day` and `name()` are `static`,
/// `constexpr` and `noexcept`, allocate nothing and hold no state, so they are safe from any thread. One query is a
/// date split, the Easter computus and a few comparisons, plus a binary search of at most a few hundred dates for the
/// markets with tables.
///
/// **Errors.** None: every `sys_days` has an answer. The tables end where QuantLib's do (South Korea 2050; Hong Kong
/// 2026; Singapore 2027; Shanghai and the interbank market 2026), so lunar holidays after those years are open days,
/// as they are in QuantLib.
///
/// **Performance.** Not benchmarked.
///
/// **Tests and demos.** `tests/finance/holiday_calendars_test.cpp`, against QuantLib 1.44's own output
/// (`scripts/generate_finance_fixtures.py`, `tests/fixtures/finance/holiday_calendars_*.txt`, never computed from this
/// code): every weekday holiday 1990 to 2060 of every calendar, every weekend day a calendar opens, 2,048 counts of
/// business days, 2,048 adjustments with QuantLib's end of month and `advance` by months, Easter 1901 to 2199, and
/// holidays checked at compile time; `demos/finance/holiday_calendars_demo.cpp`.
///
/// **Dependencies.** `<algorithm>`, `<chrono>`, `<cstdint>`, `<iterator>`, `<string_view>`,
/// `concepts/holiday_calendar.hpp`, `time/business_days.hpp`.
///
/// **Known issues.** Japan's equinoxes use QuantLib's approximation, valid 1900 to 2099. QuantLib 1.44 lists Friday
/// 2024-02-09 as a working day of the interbank market, so `china_ib` is open on it although the Shanghai exchange
/// is closed; kept, as QuantLib has it. QuantLib's `isEndOfMonth` is true on a closed day whose next business day is
/// in the next month; `is_end_of_month` (`finance/business_day.hpp`) is true only on a business day, and
/// `advance_months` uses QuantLib's test.
///
/// **Licence.** The rules and tables are derived from QuantLib 1.44 and redistributed under its modified BSD
/// licence; the notice is in `THIRD_PARTY_NOTICES.md`.
///
/// **Status.** New in 0.37.0, experimental.

#ifndef snicholls_core_finance_holiday_calendars_hpp
#define snicholls_core_finance_holiday_calendars_hpp

#include <snicholls/core/concepts/holiday_calendar.hpp>
#include <snicholls/core/time/business_days.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iterator>
#include <string_view>

namespace snicholls::finance {

    /// \brief Western (Gregorian) Easter Sunday of year `y` (the anonymous Gregorian computus, Meeus).
    /// \ingroup core
    /// \param y The year (the Gregorian calendar: 1583 on).
    /// \return Easter Sunday.
    [[nodiscard]] constexpr std::chrono::sys_days easter_sunday(int y) noexcept
    {
        const int a = y % 19, b = y / 100, c = y % 100, d = b / 4, e = b % 4, f = (b + 8) / 25, g = (b - f + 1) / 3;
        const int h = (19 * a + b - d - g + 15) % 30, i = c / 4, k = c % 4, l = (32 + 2 * e + 2 * i - h - k) % 7;
        const int m = (a + 11 * h + 22 * l) / 451, n = h + l - 7 * m + 114;
        return std::chrono::sys_days(std::chrono::year(y) / std::chrono::month(static_cast<unsigned>(n / 31)) /
                                     std::chrono::day(static_cast<unsigned>(n % 31 + 1)));
    }

    namespace detail::calendar_rules {

        using std::chrono::Friday, std::chrono::Monday, std::chrono::Thursday, std::chrono::Tuesday, std::chrono::Wednesday;

        // The fields every holiday rule reads, computed once per query.
        struct day_fields {
            int y;                   // year
            unsigned m, d, dd;       // month 1..12, day 1..31, day of year 1..366
            std::chrono::weekday w;  // weekday
            unsigned em;             // day of year of Western Easter Monday

            static constexpr unsigned day_of_year(std::chrono::sys_days x, std::chrono::year y) noexcept
            {
                return static_cast<unsigned>((x - std::chrono::sys_days(y / std::chrono::January / 1)).count()) + 1;
            }

            explicit constexpr day_fields(std::chrono::sys_days x) noexcept
                : y(static_cast<int>(std::chrono::year_month_day(x).year())),
                  m(static_cast<unsigned>(std::chrono::year_month_day(x).month())),
                  d(static_cast<unsigned>(std::chrono::year_month_day(x).day())),
                  dd(day_of_year(x, std::chrono::year_month_day(x).year())),
                  w(x),
                  em(day_of_year(easter_sunday(static_cast<int>(std::chrono::year_month_day(x).year())) + std::chrono::days(1),
                                 std::chrono::year_month_day(x).year()))
            {
            }
            constexpr bool weekend() const noexcept { return snicholls::is_weekend(w); }
            constexpr bool is(std::chrono::weekday x) const noexcept { return w == x; }
        };

        using holiday_rule = bool (*)(const day_fields&) noexcept;

        // Open: a weekday and not a holiday.
        template <holiday_rule Holiday>
        constexpr bool weekday_open(std::chrono::sys_days day) noexcept
        {
            const day_fields f(day);
            return !f.weekend() && !Holiday(f);
        }

        constexpr std::int32_t ymd(int y, int m, int d) noexcept { return y * 10000 + m * 100 + d; }

        template <std::size_t N>
        constexpr bool in_table(const std::int32_t (&table)[N], const day_fields& f) noexcept
        {
            return std::binary_search(std::begin(table), std::end(table), ymd(f.y, static_cast<int>(f.m), static_cast<int>(f.d)));
        }

        template <std::size_t N>
        constexpr bool strictly_increasing(const std::int32_t (&table)[N]) noexcept
        {
            return std::adjacent_find(std::begin(table), std::end(table), [](std::int32_t a, std::int32_t b) { return a >= b; }) ==
                   std::end(table);
        }

        // ---- United States (QuantLib unitedstates.cpp; holidays act on weekdays only) -------------------------------

        constexpr bool us_washington(const day_fields& f) noexcept
        {
            if (f.y >= 1971)
                return f.d >= 15 && f.d <= 21 && f.is(Monday) && f.m == 2;
            return (f.d == 22 || (f.d == 23 && f.is(Monday)) || (f.d == 21 && f.is(Friday))) && f.m == 2;
        }
        constexpr bool us_memorial(const day_fields& f) noexcept
        {
            if (f.y >= 1971)
                return f.d >= 25 && f.is(Monday) && f.m == 5;
            return (f.d == 30 || (f.d == 31 && f.is(Monday)) || (f.d == 29 && f.is(Friday))) && f.m == 5;
        }
        constexpr bool us_labor(const day_fields& f) noexcept { return f.d <= 7 && f.is(Monday) && f.m == 9; }
        constexpr bool us_columbus(const day_fields& f) noexcept
        {
            return f.d >= 8 && f.d <= 14 && f.is(Monday) && f.m == 10 && f.y >= 1971;
        }
        constexpr bool us_veterans(const day_fields& f, bool saturday_moves_to_friday) noexcept
        {
            if (f.y <= 1970 || f.y >= 1978)
                return (f.d == 11 || (f.d == 12 && f.is(Monday)) || (saturday_moves_to_friday && f.d == 10 && f.is(Friday))) &&
                       f.m == 11;
            return f.d >= 22 && f.d <= 28 && f.is(Monday) && f.m == 10;
        }
        constexpr bool us_juneteenth(const day_fields& f, bool to_friday = true) noexcept
        {
            return (f.d == 19 || (f.d == 20 && f.is(Monday)) || (to_friday && f.d == 18 && f.is(Friday))) && f.m == 6 && f.y >= 2022;
        }
        constexpr bool us_new_year(const day_fields& f) noexcept { return (f.d == 1 || (f.d == 2 && f.is(Monday))) && f.m == 1; }
        constexpr bool us_mlk(const day_fields& f, int since) noexcept
        {
            return f.d >= 15 && f.d <= 21 && f.is(Monday) && f.m == 1 && f.y >= since;
        }
        constexpr bool us_independence(const day_fields& f, bool to_friday = true) noexcept
        {
            return (f.d == 4 || (f.d == 5 && f.is(Monday)) || (to_friday && f.d == 3 && f.is(Friday))) && f.m == 7;
        }
        constexpr bool us_thanksgiving(const day_fields& f) noexcept { return f.d >= 22 && f.d <= 28 && f.is(Thursday) && f.m == 11; }
        constexpr bool us_christmas(const day_fields& f, bool to_friday = true) noexcept
        {
            return (f.d == 25 || (f.d == 26 && f.is(Monday)) || (to_friday && f.d == 24 && f.is(Friday))) && f.m == 12;
        }

        constexpr bool us_settlement_holiday(const day_fields& f) noexcept
        {
            return us_new_year(f) || (f.d == 31 && f.is(Friday) && f.m == 12) || us_mlk(f, 1983) || us_washington(f) ||
                   us_memorial(f) || us_juneteenth(f) || us_independence(f) || us_labor(f) || us_columbus(f) ||
                   us_veterans(f, true) || us_thanksgiving(f) || us_christmas(f);
        }

        constexpr bool us_nyse_holiday(const day_fields& f) noexcept
        {
            if (us_new_year(f) || us_washington(f) || f.dd + 3 == f.em || us_memorial(f) || us_juneteenth(f) ||
                us_independence(f) || us_labor(f) || us_thanksgiving(f) || us_christmas(f))
                return true;
            if (f.y >= 1998 && us_mlk(f, 1998))
                return true;
            if ((f.y <= 1968 || (f.y <= 1980 && f.y % 4 == 0)) && f.m == 11 && f.d <= 7 && f.is(Tuesday))
                return true;   // election day
            // Special closings (QuantLib's list).
            const int y = f.y;
            const unsigned m = f.m, d = f.d;
            return (y == 2025 && m == 1 && d == 9) || (y == 2018 && m == 12 && d == 5) || (y == 2012 && m == 10 && (d == 29 || d == 30)) ||
                   (y == 2007 && m == 1 && d == 2) || (y == 2004 && m == 6 && d == 11) ||
                   (y == 2001 && m == 9 && d >= 11 && d <= 14) || (y == 1994 && m == 4 && d == 27) ||
                   (y == 1985 && m == 9 && d == 27) || (y == 1977 && m == 7 && d == 14) || (y == 1973 && m == 1 && d == 25) ||
                   (y == 1972 && m == 12 && d == 28) || (y == 1969 && m == 7 && d == 21) || (y == 1969 && m == 3 && d == 31) ||
                   (y == 1969 && m == 2 && d == 10) || (y == 1968 && m == 7 && d == 5) || (y == 1968 && f.dd >= 163 && f.is(Wednesday)) ||
                   (y == 1968 && m == 4 && d == 9) || (y == 1963 && m == 11 && d == 25) || (y == 1961 && m == 5 && d == 29) ||
                   (y == 1958 && m == 12 && d == 26) || ((y == 1954 || y == 1956 || y == 1965) && m == 12 && d == 24);
        }

        constexpr bool us_government_bond_holiday(const day_fields& f) noexcept
        {
            // Good Friday; from 1996 an early close, not a holiday, when it is the first Friday of April (the payrolls
            // release, SIFMA's rule)
            if (us_new_year(f) || us_mlk(f, 1983) || us_washington(f) || (f.dd + 3 == f.em && (f.y < 1996 || f.d > 7)) ||
                us_memorial(f) || us_juneteenth(f) ||
                us_independence(f) || us_labor(f) || us_columbus(f) || us_veterans(f, false) || us_thanksgiving(f) ||
                us_christmas(f))
                return true;
            return (f.y == 2018 && f.m == 12 && f.d == 5) || (f.y == 2012 && f.m == 10 && f.d == 30) ||
                   (f.y == 2004 && f.m == 6 && f.d == 11);
        }

        constexpr bool us_sofr_holiday(const day_fields& f) noexcept
        {
            return f.dd + 3 == f.em || us_government_bond_holiday(f);   // every Good Friday
        }

        constexpr bool us_federal_reserve_holiday(const day_fields& f) noexcept
        {
            return us_new_year(f) || us_mlk(f, 1983) || us_washington(f) || us_memorial(f) || us_juneteenth(f, false) ||
                   us_independence(f, false) || us_labor(f) || us_columbus(f) || us_veterans(f, false) || us_thanksgiving(f) ||
                   us_christmas(f, false);
        }

        // ---- United Kingdom (QuantLib unitedkingdom.cpp; settlement, exchange and metals share the rules) -----------

        constexpr bool uk_bank_holiday(const day_fields& f) noexcept
        {
            const int y = f.y;
            const unsigned m = f.m, d = f.d;
            return (d <= 7 && f.is(Monday) && m == 5 && y != 1995 && y != 2020) || (d == 8 && m == 5 && (y == 1995 || y == 2020)) ||
                   (d >= 25 && f.is(Monday) && m == 5 && y != 2002 && y != 2012 && y != 2022) ||
                   ((d == 3 || d == 4) && m == 6 && y == 2002) || ((d == 4 || d == 5) && m == 6 && y == 2012) ||
                   ((d == 2 || d == 3) && m == 6 && y == 2022) || (d >= 25 && f.is(Monday) && m == 8) ||
                   (d == 29 && m == 4 && y == 2011) || (d == 19 && m == 9 && y == 2022) || (d == 8 && m == 5 && y == 2023);
        }

        constexpr bool uk_holiday(const day_fields& f) noexcept
        {
            const bool mon_tue = f.is(Monday) || f.is(Tuesday);
            return ((f.d == 1 || ((f.d == 2 || f.d == 3) && f.is(Monday))) && f.m == 1) || f.dd + 3 == f.em || f.dd == f.em ||
                   uk_bank_holiday(f) || ((f.d == 25 || (f.d == 27 && mon_tue)) && f.m == 12) ||
                   ((f.d == 26 || (f.d == 28 && mon_tue)) && f.m == 12) || (f.d == 31 && f.m == 12 && f.y == 1999);
        }

        // ---- TARGET (QuantLib target.cpp) -----------------------------------------------------------------------------

        constexpr bool target_holiday(const day_fields& f) noexcept
        {
            return (f.d == 1 && f.m == 1) || (f.dd + 3 == f.em && f.y >= 2000) || (f.dd == f.em && f.y >= 2000) ||
                   (f.d == 1 && f.m == 5 && f.y >= 2000) || (f.d == 25 && f.m == 12) || (f.d == 26 && f.m == 12 && f.y >= 2000) ||
                   (f.d == 31 && f.m == 12 && (f.y == 1998 || f.y == 1999 || f.y == 2001));
        }

        // ---- South Korea (QuantLib southkorea.cpp) ----------------------------------------------------------------------
        // Fixed-date holidays and their substitute Mondays are rules; the lunar holidays (Seollal, Chuseok, Buddha's
        // Birthday), elections and one-off substitutes are data: the dates QuantLib 1.44 records (2004..2050), read from
        // QuantLib's own holiday list (scripts/generate_finance_fixtures.py writes it; no date typed by hand).

        inline constexpr std::int32_t south_korea_dates[] = {
            ymd(2004, 1, 21), ymd(2004, 1, 22), ymd(2004, 1, 23), ymd(2004, 4, 15), ymd(2004, 5, 26), ymd(2004, 9, 27),
            ymd(2004, 9, 28), ymd(2004, 9, 29), ymd(2005, 2, 8), ymd(2005, 2, 9), ymd(2005, 2, 10), ymd(2005, 9, 19),
            ymd(2006, 1, 30), ymd(2006, 5, 31), ymd(2006, 10, 5), ymd(2006, 10, 6), ymd(2007, 2, 19), ymd(2007, 5, 24),
            ymd(2007, 9, 24), ymd(2007, 9, 25), ymd(2007, 9, 26), ymd(2007, 12, 19), ymd(2008, 2, 6), ymd(2008, 2, 7),
            ymd(2008, 2, 8), ymd(2008, 4, 9), ymd(2008, 5, 12), ymd(2008, 9, 15), ymd(2009, 1, 26), ymd(2009, 1, 27),
            ymd(2009, 10, 2), ymd(2010, 2, 15), ymd(2010, 5, 21), ymd(2010, 6, 2), ymd(2010, 9, 21), ymd(2010, 9, 22),
            ymd(2010, 9, 23), ymd(2011, 2, 2), ymd(2011, 2, 3), ymd(2011, 2, 4), ymd(2011, 5, 10), ymd(2011, 9, 12),
            ymd(2011, 9, 13), ymd(2012, 1, 23), ymd(2012, 1, 24), ymd(2012, 4, 11), ymd(2012, 5, 28), ymd(2012, 10, 1),
            ymd(2012, 12, 19), ymd(2013, 2, 11), ymd(2013, 5, 17), ymd(2013, 9, 18), ymd(2013, 9, 19), ymd(2013, 9, 20),
            ymd(2014, 1, 30), ymd(2014, 1, 31), ymd(2014, 5, 6), ymd(2014, 6, 4), ymd(2014, 9, 8), ymd(2014, 9, 9),
            ymd(2014, 9, 10), ymd(2015, 2, 18), ymd(2015, 2, 19), ymd(2015, 2, 20), ymd(2015, 5, 25), ymd(2015, 8, 14),
            ymd(2015, 9, 28), ymd(2015, 9, 29), ymd(2016, 2, 8), ymd(2016, 2, 9), ymd(2016, 2, 10), ymd(2016, 4, 13),
            ymd(2016, 9, 14), ymd(2016, 9, 15), ymd(2016, 9, 16), ymd(2017, 1, 27), ymd(2017, 1, 30), ymd(2017, 5, 3),
            ymd(2017, 5, 9), ymd(2017, 10, 4), ymd(2017, 10, 5), ymd(2017, 10, 6), ymd(2018, 2, 15), ymd(2018, 2, 16),
            ymd(2018, 5, 22), ymd(2018, 6, 13), ymd(2018, 9, 24), ymd(2018, 9, 25), ymd(2018, 9, 26), ymd(2019, 2, 4),
            ymd(2019, 2, 5), ymd(2019, 2, 6), ymd(2019, 9, 12), ymd(2019, 9, 13), ymd(2020, 1, 24), ymd(2020, 1, 27),
            ymd(2020, 4, 15), ymd(2020, 4, 30), ymd(2020, 8, 17), ymd(2020, 9, 30), ymd(2020, 10, 1), ymd(2020, 10, 2),
            ymd(2021, 2, 11), ymd(2021, 2, 12), ymd(2021, 5, 19), ymd(2021, 9, 20), ymd(2021, 9, 21), ymd(2021, 9, 22),
            ymd(2022, 1, 31), ymd(2022, 2, 1), ymd(2022, 2, 2), ymd(2022, 3, 9), ymd(2022, 6, 1), ymd(2022, 9, 9),
            ymd(2022, 9, 12), ymd(2023, 1, 23), ymd(2023, 1, 24), ymd(2023, 5, 29), ymd(2023, 9, 28), ymd(2023, 9, 29),
            ymd(2023, 10, 2), ymd(2024, 2, 9), ymd(2024, 2, 12), ymd(2024, 4, 10), ymd(2024, 5, 15), ymd(2024, 9, 16),
            ymd(2024, 9, 17), ymd(2024, 9, 18), ymd(2024, 10, 1), ymd(2025, 1, 27), ymd(2025, 1, 28), ymd(2025, 1, 29),
            ymd(2025, 1, 30), ymd(2025, 5, 6), ymd(2025, 10, 6), ymd(2025, 10, 7), ymd(2025, 10, 8), ymd(2026, 2, 16),
            ymd(2026, 2, 17), ymd(2026, 2, 18), ymd(2026, 5, 25), ymd(2026, 9, 24), ymd(2026, 9, 25), ymd(2027, 2, 8),
            ymd(2027, 2, 9), ymd(2027, 5, 13), ymd(2027, 9, 14), ymd(2027, 9, 15), ymd(2027, 9, 16), ymd(2028, 1, 26),
            ymd(2028, 1, 27), ymd(2028, 1, 28), ymd(2028, 5, 2), ymd(2028, 10, 2), ymd(2028, 10, 4), ymd(2028, 10, 5),
            ymd(2029, 2, 12), ymd(2029, 2, 13), ymd(2029, 2, 14), ymd(2029, 5, 21), ymd(2029, 9, 21), ymd(2029, 9, 24),
            ymd(2030, 2, 4), ymd(2030, 2, 5), ymd(2030, 5, 9), ymd(2030, 9, 11), ymd(2030, 9, 12), ymd(2030, 9, 13),
            ymd(2031, 1, 22), ymd(2031, 1, 23), ymd(2031, 1, 24), ymd(2031, 5, 28), ymd(2031, 9, 30), ymd(2031, 10, 1),
            ymd(2031, 10, 2), ymd(2032, 2, 10), ymd(2032, 2, 11), ymd(2032, 2, 12), ymd(2032, 5, 17), ymd(2032, 9, 20),
            ymd(2032, 9, 21), ymd(2033, 1, 31), ymd(2033, 2, 1), ymd(2033, 2, 2), ymd(2033, 5, 6), ymd(2033, 9, 7),
            ymd(2033, 9, 8), ymd(2033, 9, 9), ymd(2034, 2, 20), ymd(2034, 2, 21), ymd(2034, 5, 25), ymd(2034, 9, 26),
            ymd(2034, 9, 27), ymd(2034, 9, 28), ymd(2035, 2, 7), ymd(2035, 2, 8), ymd(2035, 2, 9), ymd(2035, 5, 15),
            ymd(2035, 9, 17), ymd(2035, 9, 18), ymd(2036, 1, 28), ymd(2036, 1, 29), ymd(2036, 1, 30), ymd(2036, 5, 6),
            ymd(2036, 10, 6), ymd(2036, 10, 7), ymd(2037, 2, 16), ymd(2037, 2, 17), ymd(2037, 5, 22), ymd(2037, 9, 23),
            ymd(2037, 9, 24), ymd(2037, 9, 25), ymd(2038, 2, 3), ymd(2038, 2, 4), ymd(2038, 2, 5), ymd(2038, 5, 11),
            ymd(2038, 9, 13), ymd(2038, 9, 14), ymd(2038, 9, 15), ymd(2039, 1, 24), ymd(2039, 1, 25), ymd(2039, 1, 26),
            ymd(2039, 5, 2), ymd(2039, 10, 4), ymd(2039, 10, 5), ymd(2040, 2, 13), ymd(2040, 2, 14), ymd(2040, 5, 18),
            ymd(2040, 9, 20), ymd(2040, 9, 21), ymd(2041, 1, 31), ymd(2041, 2, 1), ymd(2041, 5, 7), ymd(2041, 9, 9),
            ymd(2041, 9, 10), ymd(2041, 9, 11), ymd(2042, 1, 21), ymd(2042, 1, 22), ymd(2042, 1, 23), ymd(2042, 5, 26),
            ymd(2042, 9, 29), ymd(2042, 9, 30), ymd(2043, 2, 9), ymd(2043, 2, 10), ymd(2043, 2, 11), ymd(2043, 5, 18),
            ymd(2043, 9, 16), ymd(2043, 9, 17), ymd(2043, 9, 18), ymd(2044, 1, 29), ymd(2044, 2, 1), ymd(2044, 5, 6),
            ymd(2044, 10, 4), ymd(2044, 10, 5), ymd(2044, 10, 6), ymd(2045, 2, 16), ymd(2045, 2, 17), ymd(2045, 5, 24),
            ymd(2045, 9, 25), ymd(2045, 9, 26), ymd(2045, 9, 27), ymd(2046, 2, 5), ymd(2046, 2, 6), ymd(2046, 2, 7),
            ymd(2046, 5, 14), ymd(2046, 9, 14), ymd(2046, 9, 17), ymd(2047, 1, 25), ymd(2047, 1, 28), ymd(2047, 5, 2),
            ymd(2047, 10, 4), ymd(2047, 10, 7), ymd(2048, 2, 13), ymd(2048, 2, 14), ymd(2048, 5, 20), ymd(2048, 9, 21),
            ymd(2048, 9, 22), ymd(2048, 9, 23), ymd(2049, 2, 1), ymd(2049, 2, 2), ymd(2049, 2, 3), ymd(2049, 5, 10),
            ymd(2049, 9, 10), ymd(2049, 9, 13), ymd(2050, 1, 24), ymd(2050, 1, 25), ymd(2050, 5, 30), ymd(2050, 9, 29),
            ymd(2050, 9, 30),
        };

        constexpr bool south_korea_rule(const day_fields& f) noexcept
        {
            const bool mon = f.is(Monday);
            const unsigned d = f.d, m = f.m;
            const int y = f.y;
            return (d == 1 && m == 1) || (d == 1 && m == 3) || (mon && (d == 2 || d == 3) && m == 3 && y > 2021) ||
                   (d == 5 && m == 4 && y <= 2005) || (d == 1 && m == 5) || (d == 5 && m == 5) ||
                   (mon && (d == 6 || d == 7) && m == 5 && y > 2013) || (d == 6 && m == 6) || (d == 17 && m == 7 && y <= 2007) ||
                   (d == 15 && m == 8) || (mon && (d == 16 || d == 17) && m == 8 && y > 2020) || (d == 3 && m == 10) ||
                   (mon && (d == 4 || d == 5) && m == 10 && y > 2020) || (d == 25 && m == 12) ||
                   (mon && (d == 26 || d == 27) && m == 12 && y > 2022) || (d == 9 && m == 10 && y >= 2013) ||
                   (mon && (d == 10 || d == 11) && m == 10 && y > 2020);
        }

        constexpr bool south_korea_settlement_holiday(const day_fields& f) noexcept
        {
            return south_korea_rule(f) || in_table(south_korea_dates, f);
        }

        constexpr bool south_korea_krx_holiday(const day_fields& f) noexcept
        {
            if (south_korea_settlement_holiday(f))
                return true;
            if (f.m == 12 && (f.d == 31 || ((f.d == 29 || f.d == 30) && f.is(Friday))))
                return true;   // year-end closing
            return (f.y == 2016 && f.m == 5 && f.d == 6) || (f.y == 2017 && f.m == 10 && f.d == 2);   // KRX special closings
        }

        // ---- Germany, Switzerland, Canada, Australia, Brazil, Japan (QuantLib 1.44 rules) ---------------------------------

        constexpr bool de_exchange_holiday(const day_fields& f) noexcept   // Frankfurt Stock Exchange and Xetra
        {
            return (f.d == 1 && f.m == 1) || f.dd + 3 == f.em || f.dd == f.em || (f.d == 1 && f.m == 5) ||
                   (f.m == 12 && (f.d == 24 || f.d == 25 || f.d == 26));
        }
        constexpr bool de_settlement_holiday(const day_fields& f) noexcept
        {
            return de_exchange_holiday(f) || f.dd == f.em + 38 || f.dd == f.em + 49 || f.dd == f.em + 59 || (f.d == 3 && f.m == 10);
        }
        constexpr bool de_eurex_holiday(const day_fields& f) noexcept { return de_exchange_holiday(f) || (f.d == 31 && f.m == 12); }
        constexpr bool de_euwax_holiday(const day_fields& f) noexcept { return de_exchange_holiday(f) || f.dd == f.em + 49; }

        constexpr bool switzerland_holiday(const day_fields& f) noexcept
        {
            return (f.m == 1 && (f.d == 1 || f.d == 2)) || f.dd + 3 == f.em || f.dd == f.em || f.dd == f.em + 38 ||
                   f.dd == f.em + 49 || (f.d == 1 && f.m == 5) || (f.d == 1 && f.m == 8) || (f.m == 12 && (f.d == 25 || f.d == 26));
        }

        constexpr bool commonwealth_christmas(const day_fields& f) noexcept   // 25th/26th, observed Monday/Tuesday 27th/28th
        {
            const bool mon_tue = f.is(Monday) || f.is(Tuesday);
            return f.m == 12 && (f.d == 25 || (f.d == 27 && mon_tue) || f.d == 26 || (f.d == 28 && mon_tue));
        }
        constexpr bool new_year_observed(const day_fields& f) noexcept
        {
            return f.m == 1 && (f.d == 1 || ((f.d == 2 || f.d == 3) && f.is(Monday)));
        }

        constexpr bool canada_tsx_holiday(const day_fields& f) noexcept
        {
            return new_year_observed(f) || (f.d >= 15 && f.d <= 21 && f.is(Monday) && f.m == 2 && f.y >= 2008) ||
                   f.dd + 3 == f.em || (f.d > 17 && f.d <= 24 && f.is(Monday) && f.m == 5) ||
                   (f.m == 7 && (f.d == 1 || ((f.d == 2 || f.d == 3) && f.is(Monday)))) || (f.d <= 7 && f.is(Monday) && f.m == 8) ||
                   (f.d <= 7 && f.is(Monday) && f.m == 9) || (f.d > 7 && f.d <= 14 && f.is(Monday) && f.m == 10) ||
                   commonwealth_christmas(f);
        }
        constexpr bool canada_settlement_holiday(const day_fields& f) noexcept
        {
            return canada_tsx_holiday(f) || (((f.d == 30 && f.m == 9) || (f.d <= 2 && f.m == 10 && f.is(Monday))) && f.y >= 2021) ||
                   (f.m == 11 && (f.d == 11 || ((f.d == 12 || f.d == 13) && f.is(Monday))));
        }

        constexpr bool australia_asx_holiday(const day_fields& f) noexcept
        {
            return new_year_observed(f) || (f.m == 1 && (f.d == 26 || ((f.d == 27 || f.d == 28) && f.is(Monday)))) ||
                   f.dd + 3 == f.em || f.dd == f.em || (f.d == 25 && f.m == 4) || (f.d > 7 && f.d <= 14 && f.is(Monday) && f.m == 6) ||
                   commonwealth_christmas(f) || (f.d == 22 && f.m == 9 && f.y == 2022);
        }
        constexpr bool australia_settlement_holiday(const day_fields& f) noexcept
        {
            return australia_asx_holiday(f) || (f.d <= 7 && f.is(Monday) && f.m == 8) || (f.d <= 7 && f.is(Monday) && f.m == 10);
        }

        constexpr bool brazil_common(const day_fields& f) noexcept
        {
            return (f.d == 1 && f.m == 1) || (f.d == 21 && f.m == 4) || (f.d == 1 && f.m == 5) || (f.d == 7 && f.m == 9) ||
                   (f.d == 12 && f.m == 10) || (f.d == 2 && f.m == 11) || (f.d == 15 && f.m == 11) || (f.d == 25 && f.m == 12) ||
                   f.dd + 3 == f.em || f.dd + 49 == f.em || f.dd + 48 == f.em || f.dd == f.em + 59;   // Good Friday, Carnival, Corpus Christi
        }
        constexpr bool brazil_settlement_holiday(const day_fields& f) noexcept
        {
            return brazil_common(f) || (f.d == 20 && f.m == 11 && f.y >= 2024);
        }
        constexpr bool brazil_exchange_holiday(const day_fields& f) noexcept
        {
            // Sao Paulo City Day and the Constitutionalist Revolution until 2021; Black Consciousness Day from 2007, except
            // 2022 and 2023
            return brazil_common(f) || (f.d == 25 && f.m == 1 && f.y < 2022) || (f.d == 9 && f.m == 7 && f.y < 2022) ||
                   (f.d == 20 && f.m == 11 && f.y >= 2007 && f.y != 2022 && f.y != 2023) || (f.d == 24 && f.m == 12) ||
                   (f.m == 12 && (f.d == 31 || (f.d >= 29 && f.is(Friday))));
        }

        // Japan: equinox days from QuantLib's approximation (valid 1900..2099), C++ truncation as in QuantLib.
        constexpr bool japan_holiday(const day_fields& f) noexcept
        {
            const int y = f.y;
            const double moving = static_cast<double>(y - 2000) * 0.242194;
            const int leaps = (y - 2000) / 4 + (y - 2000) / 100 - (y - 2000) / 400;
            const auto ve = static_cast<unsigned>(static_cast<int>(20.69115 + moving - static_cast<double>(leaps)));
            const auto ae = static_cast<unsigned>(static_cast<int>(23.09 + moving - static_cast<double>(leaps)));
            const unsigned d = f.d, m = f.m;
            const bool mon = f.is(Monday);
            return (m == 1 && d <= 3) || (mon && d >= 8 && d <= 14 && m == 1 && y >= 2000) ||
                   ((d == 15 || (d == 16 && mon)) && m == 1 && y < 2000) || ((d == 11 || (d == 12 && mon)) && m == 2) ||
                   ((d == 23 || (d == 24 && mon)) && m == 2 && y >= 2020) ||
                   ((d == 23 || (d == 24 && mon)) && m == 12 && y >= 1989 && y < 2019) || ((d == ve || (d == ve + 1 && mon)) && m == 3) ||
                   ((d == 29 || (d == 30 && mon)) && m == 4) || (m == 5 && (d == 3 || d == 4 || d == 5)) ||
                   (d == 6 && m == 5 && (mon || f.is(Tuesday) || f.is(Wednesday))) ||
                   (mon && d >= 15 && d <= 21 && m == 7 && ((y >= 2003 && y < 2020) || y >= 2022)) ||
                   ((d == 20 || (d == 21 && mon)) && m == 7 && y >= 1996 && y < 2003) || (d == 23 && m == 7 && y == 2020) ||
                   (d == 22 && m == 7 && y == 2021) || ((d == 11 || (d == 12 && mon)) && m == 8 && ((y >= 2016 && y < 2020) || y >= 2022)) ||
                   (d == 10 && m == 8 && y == 2020) || (d == 9 && m == 8 && y == 2021) ||
                   (mon && d >= 15 && d <= 21 && m == 9 && y >= 2003) || ((d == 15 || (d == 16 && mon)) && m == 9 && y < 2003) ||
                   (f.is(Tuesday) && d + 1 == ae && d >= 16 && d <= 22 && m == 9 && y >= 2003) ||
                   ((d == ae || (d == ae + 1 && mon)) && m == 9) ||
                   (mon && d >= 8 && d <= 14 && m == 10 && ((y >= 2000 && y < 2020) || y >= 2022)) ||
                   ((d == 10 || (d == 11 && mon)) && m == 10 && y < 2000) || (d == 24 && m == 7 && y == 2020) ||
                   (d == 23 && m == 7 && y == 2021) || ((d == 3 || (d == 4 && mon)) && m == 11) ||
                   ((d == 23 || (d == 24 && mon)) && m == 11) || (d == 31 && m == 12) || (d == 10 && m == 4 && y == 1959) ||
                   (d == 24 && m == 2 && y == 1989) || (d == 12 && m == 11 && y == 1990) || (d == 9 && m == 6 && y == 1993) ||
                   (d == 30 && m == 4 && y == 2019) || (d == 1 && m == 5 && y == 2019) || (d == 2 && m == 5 && y == 2019) ||
                   (d == 22 && m == 10 && y == 2019);
        }

        // ---- Hong Kong (HKEX), Singapore (SGX), China (SSE, IB) -----------------------------------------------------------
        // Generic rules in code; lunar-calendar holidays, one-off closures and China's working weekends are data: the dates
        // QuantLib 1.44 records, read from QuantLib's own holiday list (scripts/generate_finance_fixtures.py writes it;
        // none typed by hand).
        // Dates are YYYYMMDD.

        inline constexpr std::int32_t hong_kong_dates[] = {
            20040122, 20040123, 20040405, 20040526, 20040622, 20040929, 20041022, 20050209,
            20050210, 20050211, 20050405, 20050516, 20050919, 20051011, 20060130, 20060131,
            20060405, 20060505, 20060531, 20061030, 20070219, 20070220, 20070405, 20070524,
            20070619, 20070926, 20071019, 20080207, 20080208, 20080404, 20080512, 20080609,
            20080915, 20081007, 20090126, 20090127, 20090128, 20090528, 20091026, 20100215,
            20100216, 20100406, 20100521, 20100616, 20100923, 20110203, 20110204, 20110405,
            20110510, 20110606, 20110913, 20111005, 20111227, 20120123, 20120124, 20120125,
            20120404, 20120510, 20121023, 20130211, 20130212, 20130213, 20130404, 20130517,
            20130612, 20130920, 20131014, 20140131, 20140203, 20140506, 20140602, 20140909,
            20141002, 20150219, 20150220, 20150407, 20150525, 20150903, 20150928, 20151021,
            20160208, 20160209, 20160210, 20160404, 20160609, 20160916, 20161010, 20161227,
            20170130, 20170131, 20170404, 20170503, 20170530, 20171005, 20180216, 20180219,
            20180405, 20180522, 20180618, 20180925, 20181017, 20190205, 20190206, 20190207,
            20190405, 20190607, 20191007, 20200127, 20200128, 20200430, 20200625, 20201002,
            20201026, 20210212, 20210215, 20210519, 20210614, 20210922, 20211014, 20220201,
            20220202, 20220203, 20220405, 20220509, 20220603, 20220912, 20221004, 20230123,
            20230124, 20230125, 20230405, 20230526, 20230622, 20231023, 20240212, 20240213,
            20240404, 20240515, 20240610, 20240918, 20241011, 20250129, 20250130, 20250131,
            20250404, 20250505, 20251007, 20251029, 20260217, 20260218, 20260219, 20260407,
            20260525, 20260619, 20261019,
        };
        inline constexpr std::int32_t singapore_dates[] = {
            20040122, 20040123, 20040202, 20040602, 20041111, 20041115, 20050121, 20050209,
            20050210, 20051101, 20051103, 20060110, 20060130, 20060131, 20060512, 20061024,
            20070102, 20070219, 20070220, 20070531, 20071108, 20071220, 20080207, 20080208,
            20081001, 20081028, 20081208, 20090126, 20090127, 20090921, 20091116, 20091127,
            20100115, 20100528, 20100910, 20101105, 20101117, 20120123, 20120124, 20120820,
            20121026, 20121113, 20130211, 20130212, 20130524, 20130808, 20131015, 20140131,
            20140513, 20140728, 20141006, 20141023, 20190205, 20190206, 20190520, 20190605,
            20190812, 20191028, 20200127, 20200507, 20200525, 20200731, 20210212, 20210513,
            20210526, 20210720, 20211104, 20220201, 20220202, 20220502, 20220503, 20220516,
            20220711, 20221024, 20221226, 20230123, 20230124, 20230602, 20230629, 20230901,
            20231113, 20240212, 20240410, 20240522, 20240617, 20241031, 20250129, 20250130,
            20250331, 20250512, 20251020, 20260217, 20260218, 20260320, 20260527, 20260601,
            20261109, 20270208, 20270310, 20270517, 20270520, 20271028,
        };
        inline constexpr std::int32_t china_sse_dates[] = {
            19900404, 19900501, 19900502, 19900503, 19900504, 19900507, 19901001, 19901002,
            19901003, 19901004, 19901005, 19910404, 19910501, 19910502, 19910503, 19910506,
            19910507, 19911001, 19911002, 19911003, 19911004, 19911007, 19920501, 19920504,
            19920505, 19920506, 19920507, 19920609, 19920915, 19921001, 19921002, 19921005,
            19921006, 19921007, 19930503, 19930504, 19930505, 19930506, 19930507, 19930609,
            19930915, 19931001, 19931004, 19931005, 19931006, 19931007, 19940404, 19940502,
            19940503, 19940504, 19940505, 19940506, 19940609, 19940915, 19941003, 19941004,
            19941005, 19941006, 19941007, 19950404, 19950501, 19950502, 19950503, 19950504,
            19950505, 19950609, 19950915, 19951002, 19951003, 19951004, 19951005, 19951006,
            19960404, 19960501, 19960502, 19960503, 19960506, 19960507, 19961001, 19961002,
            19961003, 19961004, 19961007, 19970404, 19970501, 19970502, 19970505, 19970506,
            19970507, 19970609, 19970915, 19971001, 19971002, 19971003, 19971006, 19971007,
            19980501, 19980504, 19980505, 19980506, 19980507, 19980609, 19980915, 19981001,
            19981002, 19981005, 19981006, 19981007, 19990503, 19990504, 19990505, 19990506,
            19990507, 19990609, 19990915, 19991001, 19991004, 19991005, 19991006, 19991007,
            20000404, 20000501, 20000502, 20000503, 20000504, 20000505, 20000609, 20000915,
            20001002, 20001003, 20001004, 20001005, 20001006, 20010404, 20010501, 20010502,
            20010503, 20010504, 20010507, 20011001, 20011002, 20011003, 20011004, 20011005,
            20020404, 20020501, 20020502, 20020503, 20020506, 20020507, 20021001, 20021002,
            20021003, 20021004, 20021007, 20030404, 20030501, 20030502, 20030505, 20030506,
            20030507, 20030609, 20030915, 20031001, 20031002, 20031003, 20031006, 20031007,
            20040119, 20040120, 20040121, 20040122, 20040123, 20040126, 20040127, 20040128,
            20040503, 20040504, 20040505, 20040506, 20040507, 20040609, 20040915, 20041001,
            20041004, 20041005, 20041006, 20041007, 20050103, 20050207, 20050208, 20050209,
            20050210, 20050211, 20050214, 20050215, 20050404, 20050502, 20050503, 20050504,
            20050505, 20050506, 20050609, 20050915, 20051003, 20051004, 20051005, 20051006,
            20051007, 20060102, 20060103, 20060126, 20060127, 20060130, 20060131, 20060201,
            20060202, 20060203, 20060404, 20060501, 20060502, 20060503, 20060504, 20060505,
            20060609, 20060915, 20061002, 20061003, 20061004, 20061005, 20061006, 20070102,
            20070103, 20070219, 20070220, 20070221, 20070222, 20070223, 20070404, 20070501,
            20070502, 20070503, 20070504, 20070507, 20071001, 20071002, 20071003, 20071004,
            20071005, 20071231, 20080206, 20080207, 20080208, 20080211, 20080212, 20080404,
            20080501, 20080502, 20080609, 20080915, 20080929, 20080930, 20081001, 20081002,
            20081003, 20090102, 20090126, 20090127, 20090128, 20090129, 20090130, 20090406,
            20090501, 20090528, 20090529, 20091001, 20091002, 20091005, 20091006, 20091007,
            20091008, 20100215, 20100216, 20100217, 20100218, 20100219, 20100405, 20100503,
            20100614, 20100615, 20100616, 20100922, 20100923, 20100924, 20101001, 20101004,
            20101005, 20101006, 20101007, 20110103, 20110202, 20110203, 20110204, 20110207,
            20110208, 20110404, 20110405, 20110502, 20110606, 20110912, 20111003, 20111004,
            20111005, 20111006, 20111007, 20120102, 20120103, 20120123, 20120124, 20120125,
            20120126, 20120127, 20120402, 20120403, 20120404, 20120430, 20120501, 20120622,
            20121001, 20121002, 20121003, 20121004, 20121005, 20130102, 20130103, 20130211,
            20130212, 20130213, 20130214, 20130215, 20130404, 20130405, 20130429, 20130430,
            20130501, 20130610, 20130611, 20130612, 20130919, 20130920, 20131001, 20131002,
            20131003, 20131004, 20131007, 20140131, 20140203, 20140204, 20140205, 20140206,
            20140407, 20140501, 20140502, 20140602, 20140908, 20141001, 20141002, 20141003,
            20141006, 20141007, 20150102, 20150218, 20150219, 20150220, 20150223, 20150224,
            20150406, 20150501, 20150622, 20150903, 20150904, 20151001, 20151002, 20151005,
            20151006, 20151007, 20160208, 20160209, 20160210, 20160211, 20160212, 20160404,
            20160502, 20160609, 20160610, 20160915, 20160916, 20161003, 20161004, 20161005,
            20161006, 20161007, 20170102, 20170127, 20170130, 20170131, 20170201, 20170202,
            20170403, 20170404, 20170501, 20170529, 20170530, 20171002, 20171003, 20171004,
            20171005, 20171006, 20180215, 20180216, 20180219, 20180220, 20180221, 20180405,
            20180406, 20180430, 20180501, 20180618, 20180924, 20181001, 20181002, 20181003,
            20181004, 20181005, 20181231, 20190204, 20190205, 20190206, 20190207, 20190208,
            20190405, 20190501, 20190502, 20190503, 20190607, 20190913, 20191001, 20191002,
            20191003, 20191004, 20191007, 20200124, 20200127, 20200128, 20200129, 20200130,
            20200131, 20200406, 20200501, 20200504, 20200505, 20200625, 20200626, 20201001,
            20201002, 20201005, 20201006, 20201007, 20201008, 20210211, 20210212, 20210215,
            20210216, 20210217, 20210405, 20210503, 20210504, 20210505, 20210614, 20210920,
            20210921, 20211001, 20211004, 20211005, 20211006, 20211007, 20220103, 20220131,
            20220201, 20220202, 20220203, 20220204, 20220404, 20220405, 20220502, 20220503,
            20220504, 20220603, 20220912, 20221003, 20221004, 20221005, 20221006, 20221007,
            20230102, 20230123, 20230124, 20230125, 20230126, 20230127, 20230405, 20230501,
            20230502, 20230503, 20230622, 20230623, 20230929, 20231002, 20231003, 20231004,
            20231005, 20231006, 20240209, 20240212, 20240213, 20240214, 20240215, 20240216,
            20240404, 20240405, 20240501, 20240502, 20240503, 20240610, 20240916, 20240917,
            20241001, 20241002, 20241003, 20241004, 20241007, 20250128, 20250129, 20250130,
            20250131, 20250203, 20250204, 20250404, 20250501, 20250502, 20250505, 20250602,
            20251001, 20251002, 20251003, 20251006, 20251007, 20251008, 20260102, 20260216,
            20260217, 20260218, 20260219, 20260220, 20260223, 20260406, 20260501, 20260504,
            20260505, 20260619, 20260925, 20261001, 20261002, 20261005, 20261006, 20261007,
        };
        inline constexpr std::int32_t china_ib_working_dates[] = {   // QuantLib's list (it includes Friday 2024-02-09)
            20050205, 20050206, 20050430, 20050508, 20051008, 20051009, 20051231, 20060128,
            20060429, 20060430, 20060930, 20061230, 20061231, 20070217, 20070225, 20070428,
            20070429, 20070929, 20070930, 20071229, 20080202, 20080203, 20080504, 20080927,
            20080928, 20090104, 20090124, 20090201, 20090531, 20090927, 20091010, 20100220,
            20100221, 20100612, 20100613, 20100919, 20100925, 20100926, 20101009, 20110130,
            20110212, 20110402, 20111008, 20111009, 20111231, 20120121, 20120129, 20120331,
            20120401, 20120428, 20120929, 20130105, 20130106, 20130216, 20130217, 20130407,
            20130427, 20130428, 20130608, 20130609, 20130922, 20130929, 20131012, 20140126,
            20140208, 20140504, 20140928, 20141011, 20150104, 20150215, 20150228, 20150906,
            20151010, 20160206, 20160214, 20160612, 20160918, 20161008, 20161009, 20170122,
            20170204, 20170401, 20170527, 20170930, 20180211, 20180224, 20180408, 20180428,
            20180929, 20180930, 20181229, 20190202, 20190203, 20190428, 20190505, 20190929,
            20191012, 20200119, 20200426, 20200509, 20200628, 20200927, 20201010, 20210207,
            20210220, 20210425, 20210508, 20210918, 20210926, 20211009, 20220129, 20220130,
            20220402, 20220424, 20220507, 20221008, 20221009, 20230128, 20230129, 20230423,
            20230506, 20230625, 20231007, 20231008, 20240204, 20240209, 20240218, 20240407,
            20240428, 20240511, 20240914, 20240929, 20241012, 20250126, 20250208, 20250427,
            20250928, 20251011, 20260104, 20260214, 20260228, 20260509, 20260920, 20261010,
        };

        static_assert(strictly_increasing(south_korea_dates) && strictly_increasing(hong_kong_dates) &&
                          strictly_increasing(singapore_dates) && strictly_increasing(china_sse_dates) &&
                          strictly_increasing(china_ib_working_dates),
                      "the date tables are searched by bisection, so each must be sorted with no repeats");

        constexpr bool observed(const day_fields& f, unsigned m, unsigned d) noexcept
        {
            return f.m == m && (f.d == d || (f.d == d + 1 && f.is(Monday)));
        }
        constexpr bool hong_kong_holiday(const day_fields& f) noexcept
        {
            return observed(f, 1, 1) || f.dd + 3 == f.em || f.dd == f.em || observed(f, 5, 1) || observed(f, 7, 1) ||
                   observed(f, 10, 1) || (f.m == 12 && (f.d == 25 || f.d == 26)) || in_table(hong_kong_dates, f);
        }
        constexpr bool singapore_holiday(const day_fields& f) noexcept
        {
            return observed(f, 1, 1) || f.dd + 3 == f.em || (f.m == 5 && f.d == 1) || observed(f, 8, 9) || (f.m == 12 && f.d == 25) ||
                   in_table(singapore_dates, f);
        }
        constexpr bool china_sse_holiday(const day_fields& f) noexcept
        {
            // Open-ended rules for the years before the dated table (QuantLib: y <= 2007 / 2008).
            const bool early = (f.y <= 2008 && f.m == 4 && f.d == 4) || (f.y <= 2007 && f.m == 5 && f.d <= 7) ||
                               (f.y <= 2008 && f.m == 6 && f.d == 9) || (f.y <= 2008 && f.m == 9 && f.d == 15) ||
                               (f.y <= 2007 && f.m == 10 && f.d <= 7);
            return (f.m == 1 && f.d == 1) || early || in_table(china_sse_dates, f);
        }

    } // namespace detail::calendar_rules

    /// \brief US settlement (QuantLib `UnitedStates(Settlement)`): New Year, Martin Luther King (1983 on), Washington's Birthday, Memorial Day, Juneteenth (2022 on), Independence Day, Labor Day, Columbus Day, Veterans Day, Thanksgiving, Christmas; Saturday holidays observed on the Friday, Sunday ones on the Monday.
    /// \ingroup core
    struct us_settlement {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"US settlement"`.
        static constexpr std::string_view name() noexcept { return "US settlement"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::us_settlement_holiday>(day);
        }
    };

    /// \brief The New York Stock Exchange (QuantLib `UnitedStates(NYSE)`): the settlement holidays less Columbus and Veterans Day, plus Good Friday, the old election days and the special closings QuantLib lists (2001-09-11 to 14, Hurricane Sandy, presidential funerals to 2025-01-09...).
    /// \ingroup core
    struct us_nyse {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"New York stock exchange"`.
        static constexpr std::string_view name() noexcept { return "New York stock exchange"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::us_nyse_holiday>(day);
        }
    };

    /// \brief The US government bond market (QuantLib `UnitedStates(GovernmentBond)`): SIFMA's holidays, Good Friday included except, from 1996, when it is the first Friday of April (the payrolls release: an early close, as in 2015, 2021, 2023 and 2026).
    /// \ingroup core
    struct us_government_bond {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"US government bond market"`.
        static constexpr std::string_view name() noexcept { return "US government bond market"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::us_government_bond_holiday>(day);
        }
    };

    /// \brief SOFR fixings (QuantLib `UnitedStates(SOFR)`): the government bond market, closed on every Good Friday.
    /// \ingroup core
    struct us_sofr {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"SOFR fixing calendar"`.
        static constexpr std::string_view name() noexcept { return "SOFR fixing calendar"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::us_sofr_holiday>(day);
        }
    };

    /// \brief The Federal Reserve's wire system (QuantLib `UnitedStates(FederalReserve)`): Saturday holidays are not moved to the Friday.
    /// \ingroup core
    struct us_federal_reserve {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"Federal Reserve Bankwire System"`.
        static constexpr std::string_view name() noexcept { return "Federal Reserve Bankwire System"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::us_federal_reserve_holiday>(day);
        }
    };

    /// \brief UK settlement (QuantLib `UnitedKingdom(Settlement)`): New Year, Good Friday, Easter Monday, the May and August bank holidays (with the jubilee and royal one-offs), Christmas and Boxing Day.
    /// \ingroup core
    struct uk_settlement {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"UK settlement"`.
        static constexpr std::string_view name() noexcept { return "UK settlement"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::uk_holiday>(day);
        }
    };

    /// \brief The London Stock Exchange (QuantLib `UnitedKingdom(Exchange)`): the settlement rule.
    /// \ingroup core
    struct uk_exchange {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"London stock exchange"`.
        static constexpr std::string_view name() noexcept { return "London stock exchange"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::uk_holiday>(day);
        }
    };

    /// \brief The London Metal Exchange (QuantLib `UnitedKingdom(Metals)`): the settlement rule.
    /// \ingroup core
    struct uk_metals {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"London metals exchange"`.
        static constexpr std::string_view name() noexcept { return "London metals exchange"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::uk_holiday>(day);
        }
    };

    /// \brief TARGET, the euro settlement system (QuantLib `TARGET`): New Year and Christmas; from 2000 also Good Friday, Easter Monday, 1 May and 26 December; 31 December in 1998, 1999 and 2001.
    /// \ingroup core
    struct target {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"TARGET"`.
        static constexpr std::string_view name() noexcept { return "TARGET"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::target_holiday>(day);
        }
    };

    /// \brief South Korean public holidays (QuantLib `SouthKorea(Settlement)`): the fixed days and their substitutes by rule, the lunar holidays and elections from QuantLib's table (2004 to 2050).
    /// \ingroup core
    struct south_korea_settlement {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"South-Korean settlement"`.
        static constexpr std::string_view name() noexcept { return "South-Korean settlement"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::south_korea_settlement_holiday>(day);
        }
    };

    /// \brief The Korea Exchange (QuantLib `SouthKorea(KRX)`): the settlement holidays, the year-end closing and KRX's special closings.
    /// \ingroup core
    struct south_korea_krx {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"South-Korea exchange"`.
        static constexpr std::string_view name() noexcept { return "South-Korea exchange"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::south_korea_krx_holiday>(day);
        }
    };

    /// \brief German settlement (QuantLib `Germany(Settlement)`): the exchange holidays plus Ascension, Whit Monday, Corpus Christi and German Unity Day.
    /// \ingroup core
    struct germany_settlement {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"German settlement"`.
        static constexpr std::string_view name() noexcept { return "German settlement"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::de_settlement_holiday>(day);
        }
    };

    /// \brief The Frankfurt Stock Exchange (QuantLib `Germany(FrankfurtStockExchange)`): New Year, Good Friday, Easter Monday, 1 May, 24 to 26 December.
    /// \ingroup core
    struct germany_frankfurt_stock_exchange {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"Frankfurt stock exchange"`.
        static constexpr std::string_view name() noexcept { return "Frankfurt stock exchange"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::de_exchange_holiday>(day);
        }
    };

    /// \brief Xetra (QuantLib `Germany(Xetra)`): the Frankfurt Stock Exchange's rule.
    /// \ingroup core
    struct germany_xetra {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"Xetra"`.
        static constexpr std::string_view name() noexcept { return "Xetra"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::de_exchange_holiday>(day);
        }
    };

    /// \brief Eurex (QuantLib `Germany(Eurex)`): the exchange holidays and 31 December.
    /// \ingroup core
    struct germany_eurex {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"Eurex"`.
        static constexpr std::string_view name() noexcept { return "Eurex"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::de_eurex_holiday>(day);
        }
    };

    /// \brief Euwax (QuantLib `Germany(Euwax)`): the exchange holidays and Whit Monday.
    /// \ingroup core
    struct germany_euwax {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"Euwax"`.
        static constexpr std::string_view name() noexcept { return "Euwax"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::de_euwax_holiday>(day);
        }
    };

    /// \brief Switzerland (QuantLib `Switzerland`): 1 and 2 January, Good Friday, Easter Monday, Ascension, Whit Monday, 1 May, 1 August, Christmas and St Stephen's Day.
    /// \ingroup core
    struct switzerland {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"Switzerland"`.
        static constexpr std::string_view name() noexcept { return "Switzerland"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::switzerland_holiday>(day);
        }
    };

    /// \brief Canadian settlement (QuantLib `Canada(Settlement)`): the TSX holidays plus Truth and Reconciliation Day (2021 on) and Remembrance Day.
    /// \ingroup core
    struct canada_settlement {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"Canada"`.
        static constexpr std::string_view name() noexcept { return "Canada"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::canada_settlement_holiday>(day);
        }
    };

    /// \brief The Toronto Stock Exchange (QuantLib `Canada(TSX)`).
    /// \ingroup core
    struct canada_tsx {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"TSX"`.
        static constexpr std::string_view name() noexcept { return "TSX"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::canada_tsx_holiday>(day);
        }
    };

    /// \brief Australian settlement (QuantLib `Australia(Settlement)`): the ASX holidays plus the August Bank Holiday and Labour Day.
    /// \ingroup core
    struct australia_settlement {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"Australia"`.
        static constexpr std::string_view name() noexcept { return "Australia"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::australia_settlement_holiday>(day);
        }
    };

    /// \brief The Australian Securities Exchange (QuantLib `Australia(ASX)`).
    /// \ingroup core
    struct australia_asx {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"Australia exchange"`.
        static constexpr std::string_view name() noexcept { return "Australia exchange"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::australia_asx_holiday>(day);
        }
    };

    /// \brief Brazilian settlement (QuantLib `Brazil(Settlement)`): national holidays, Carnival, Good Friday, Corpus Christi; Black Consciousness Day from 2024.
    /// \ingroup core
    struct brazil_settlement {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"Brazil"`.
        static constexpr std::string_view name() noexcept { return "Brazil"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::brazil_settlement_holiday>(day);
        }
    };

    /// \brief B3, formerly BOVESPA (QuantLib `Brazil(Exchange)`): the national holidays plus Christmas Eve and the last business day of the year; Black Consciousness Day from 2007 except 2022 and 2023; Sao Paulo's two until 2021.
    /// \ingroup core
    struct brazil_exchange {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"BOVESPA"`.
        static constexpr std::string_view name() noexcept { return "BOVESPA"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::brazil_exchange_holiday>(day);
        }
    };

    /// \brief Japan (QuantLib `Japan`): national holidays, substitutes and citizens' days, the equinoxes by QuantLib's approximation.
    /// \ingroup core
    struct japan {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"Japan"`.
        static constexpr std::string_view name() noexcept { return "Japan"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::japan_holiday>(day);
        }
    };

    /// \brief Hong Kong Exchanges (QuantLib `HongKong(HKEx)`): fixed holidays by rule, the lunar ones from QuantLib's table (2004 to 2026).
    /// \ingroup core
    struct hong_kong {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"Hong Kong stock exchange"`.
        static constexpr std::string_view name() noexcept { return "Hong Kong stock exchange"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::hong_kong_holiday>(day);
        }
    };

    /// \brief The Singapore Exchange (QuantLib `Singapore(SGX)`): fixed holidays by rule, the lunar and religious ones from QuantLib's table (2004 to 2027).
    /// \ingroup core
    struct singapore {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"Singapore exchange"`.
        static constexpr std::string_view name() noexcept { return "Singapore exchange"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::singapore_holiday>(day);
        }
    };

    /// \brief The Shanghai Stock Exchange (QuantLib `China(SSE)`): New Year by rule, everything else from QuantLib's table (1990 to 2026).
    /// \ingroup core
    struct china_sse {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"Shanghai stock exchange"`.
        static constexpr std::string_view name() noexcept { return "Shanghai stock exchange"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a weekday that is not a holiday.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            return detail::calendar_rules::weekday_open<detail::calendar_rules::china_sse_holiday>(day);
        }
    };

    /// \brief The China interbank market (QuantLib `China(IB)`): the Shanghai exchange's holidays, but open on the
    /// working weekends QuantLib lists (2005 to 2026).
    /// \ingroup core
    struct china_ib {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"China inter bank market"`.
        static constexpr std::string_view name() noexcept { return "China inter bank market"; }
        /// \brief Whether the market is open on `day`.
        /// \param day The day.
        /// \return `true` for a Shanghai business day or a listed working day.
        static constexpr bool is_business_day(std::chrono::sys_days day) noexcept
        {
            const detail::calendar_rules::day_fields f(day);
            if (!f.weekend() && !detail::calendar_rules::china_sse_holiday(f))
                return true;
            return detail::calendar_rules::in_table(detail::calendar_rules::china_ib_working_dates, f);
        }
    };

    /// \brief Every day a business day, weekends included (QuantLib `NullCalendar`).
    /// \ingroup core
    struct null_calendar {
        /// \brief The calendar's name (QuantLib's).
        /// \return `"Null"`.
        static constexpr std::string_view name() noexcept { return "Null"; }
        /// \brief Whether the market is open on `day`.
        /// \return `true`, always.
        static constexpr bool is_business_day(std::chrono::sys_days) noexcept { return true; }
    };

    static_assert(holiday_calendar<us_settlement>, "snicholls::finance::us_settlement must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<us_nyse>, "snicholls::finance::us_nyse must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<us_government_bond>, "snicholls::finance::us_government_bond must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<us_sofr>, "snicholls::finance::us_sofr must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<us_federal_reserve>, "snicholls::finance::us_federal_reserve must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<uk_settlement>, "snicholls::finance::uk_settlement must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<uk_exchange>, "snicholls::finance::uk_exchange must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<uk_metals>, "snicholls::finance::uk_metals must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<target>, "snicholls::finance::target must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<south_korea_settlement>, "snicholls::finance::south_korea_settlement must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<south_korea_krx>, "snicholls::finance::south_korea_krx must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<germany_settlement>, "snicholls::finance::germany_settlement must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<germany_frankfurt_stock_exchange>, "snicholls::finance::germany_frankfurt_stock_exchange must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<germany_xetra>, "snicholls::finance::germany_xetra must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<germany_eurex>, "snicholls::finance::germany_eurex must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<germany_euwax>, "snicholls::finance::germany_euwax must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<switzerland>, "snicholls::finance::switzerland must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<canada_settlement>, "snicholls::finance::canada_settlement must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<canada_tsx>, "snicholls::finance::canada_tsx must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<australia_settlement>, "snicholls::finance::australia_settlement must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<australia_asx>, "snicholls::finance::australia_asx must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<brazil_settlement>, "snicholls::finance::brazil_settlement must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<brazil_exchange>, "snicholls::finance::brazil_exchange must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<japan>, "snicholls::finance::japan must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<hong_kong>, "snicholls::finance::hong_kong must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<singapore>, "snicholls::finance::singapore must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<china_sse>, "snicholls::finance::china_sse must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<china_ib>, "snicholls::finance::china_ib must model snicholls::holiday_calendar");
    static_assert(holiday_calendar<null_calendar>, "snicholls::finance::null_calendar must model snicholls::holiday_calendar");

} // namespace snicholls::finance

#endif // snicholls_core_finance_holiday_calendars_hpp
