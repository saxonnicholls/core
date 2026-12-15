//
//  holiday_calendars_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/finance/holiday_calendars.hpp>: parity with QuantLib 1.44, row by row, on its own output
//  (tests/fixtures/finance/holiday_calendars_*.txt, written by scripts/generate_finance_fixtures.py, never computed
//  from this code): every weekday holiday 1990 to 2060 of every calendar, the weekends a calendar opens, business days
//  between two dates, adjustment, end of month and advance by months, Easter 1901 to 2199. Every disagreement fails
//  with the row. Then the types' layout and holidays at compile time, among them the changes QuantLib 1.44 made.
//

#include <snicholls/core/finance/holiday_calendars.hpp>
#include <snicholls/core/finance/business_day.hpp>
#include <snicholls/core/interfaces/holiday_calendar.hpp>

#include "../support/fixture_file.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <cstddef>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using namespace std::chrono;
using namespace snicholls::finance;

constexpr sys_days on(int y, unsigned m, unsigned d) { return sys_days{year{y} / month{m} / day{d}}; }

// ---- compile time ---------------------------------------------------------------------------------------------------

template <typename... Calendars>
constexpr bool all_are_plain_calendars()
{
    return ((snicholls::holiday_calendar<Calendars> && std::is_empty_v<Calendars> && std::is_trivially_copyable_v<Calendars> &&
             noexcept(Calendars::is_business_day(std::declval<sys_days>())) && noexcept(Calendars::name())) &&
            ...);
}
static_assert(all_are_plain_calendars<us_settlement, us_nyse, us_government_bond, us_sofr, us_federal_reserve, uk_settlement,
                                      uk_exchange, uk_metals, target, south_korea_settlement, south_korea_krx, germany_settlement,
                                      germany_frankfurt_stock_exchange, germany_xetra, germany_eurex, germany_euwax, switzerland,
                                      canada_settlement, canada_tsx, australia_settlement, australia_asx, brazil_settlement,
                                      brazil_exchange, japan, hong_kong, singapore, china_sse, china_ib, null_calendar>());

// Easter
static_assert(easter_sunday(2026) == on(2026, 4, 5));
static_assert(easter_sunday(2027) == on(2027, 3, 28));
static_assert(noexcept(easter_sunday(2027)));
// US Thanksgiving 2026 is Thursday 26 November; the Friday after is open
static_assert(!us_nyse::is_business_day(on(2026, 11, 26)) && !us_settlement::is_business_day(on(2026, 11, 26)));
static_assert(us_nyse::is_business_day(on(2026, 11, 27)));
// Juneteenth 2027 is a Saturday: settlement closes Friday the 18th, the Fed does not move it
static_assert(!us_settlement::is_business_day(on(2027, 6, 18)) && us_federal_reserve::is_business_day(on(2027, 6, 18)));
// Good Friday: the NYSE closes; the bond market too, except from 1996 when it is the first Friday of April (the payrolls
// release: an early close), as in 2023 and 2026; SOFR closes on every Good Friday
static_assert(!us_nyse::is_business_day(on(2027, 3, 26)) && !us_government_bond::is_business_day(on(2027, 3, 26)));
static_assert(us_government_bond::is_business_day(on(2023, 4, 7)) && !us_sofr::is_business_day(on(2023, 4, 7)));
static_assert(us_government_bond::is_business_day(on(2026, 4, 3)) && !us_sofr::is_business_day(on(2026, 4, 3)));
static_assert(!us_sofr::is_business_day(on(2015, 4, 3)) && !us_sofr::is_business_day(on(2021, 4, 2)));
static_assert(!us_government_bond::is_business_day(on(1994, 4, 1)));   // before 1996, every Good Friday
// the NYSE closed for President Carter's funeral
static_assert(!us_nyse::is_business_day(on(2025, 1, 9)) && us_settlement::is_business_day(on(2025, 1, 9)));
// TARGET: Good Friday and Easter Monday 2027, and Labour Day
static_assert(!target::is_business_day(on(2027, 3, 26)) && !target::is_business_day(on(2027, 3, 29)));
static_assert(!target::is_business_day(on(2026, 5, 1)) && target::is_business_day(on(2027, 3, 30)));
// UK: Christmas 2027 is a Saturday, so Monday the 27th and Tuesday the 28th close
static_assert(!uk_settlement::is_business_day(on(2027, 12, 27)) && !uk_exchange::is_business_day(on(2027, 12, 28)));
static_assert(uk_metals::name() == "London metals exchange");
// South Korea: Seollal 2027 from the table; KRX's year-end closing is not a public holiday
static_assert(!south_korea_settlement::is_business_day(on(2027, 2, 8)) && !south_korea_krx::is_business_day(on(2027, 2, 9)));
static_assert(south_korea_settlement::is_business_day(on(2027, 12, 31)) && !south_korea_krx::is_business_day(on(2027, 12, 31)));
// Germany: Whit Monday 2027 (17 May) closes settlement and Euwax, not Xetra; Eurex closes on 31 December
static_assert(!germany_settlement::is_business_day(on(2027, 5, 17)) && !germany_euwax::is_business_day(on(2027, 5, 17)));
static_assert(germany_xetra::is_business_day(on(2027, 5, 17)) && germany_frankfurt_stock_exchange::is_business_day(on(2027, 5, 17)));
static_assert(!germany_eurex::is_business_day(on(2027, 12, 31)) && germany_xetra::is_business_day(on(2027, 12, 31)));
// Switzerland: National Day 2025 (a Friday)
static_assert(!switzerland::is_business_day(on(2025, 8, 1)));
// Canada: Remembrance Day is a settlement holiday, not a TSX one
static_assert(!canada_settlement::is_business_day(on(2026, 11, 11)) && canada_tsx::is_business_day(on(2026, 11, 11)));
// Australia: Anzac Day 2025 (a Friday); Labour Day (first Monday in October) for settlement only
static_assert(!australia_asx::is_business_day(on(2025, 4, 25)));
static_assert(!australia_settlement::is_business_day(on(2026, 10, 5)) && australia_asx::is_business_day(on(2026, 10, 5)));
// Brazil: Carnival Monday and Tuesday 2027 (8 and 9 February); Black Consciousness Day from 2024
static_assert(!brazil_settlement::is_business_day(on(2027, 2, 8)) && !brazil_exchange::is_business_day(on(2027, 2, 9)));
static_assert(brazil_settlement::is_business_day(on(2023, 11, 20)) && !brazil_settlement::is_business_day(on(2024, 11, 20)));
// B3 has not closed for Sao Paulo's anniversary or the Constitutionalist Revolution since 2022, nor for Black
// Consciousness Day in 2022 and 2023
static_assert(!brazil_exchange::is_business_day(on(2021, 1, 25)) && brazil_exchange::is_business_day(on(2024, 1, 25)));
static_assert(!brazil_exchange::is_business_day(on(2021, 7, 9)) && brazil_exchange::is_business_day(on(2026, 7, 9)));
static_assert(brazil_exchange::is_business_day(on(2023, 11, 20)) && !brazil_exchange::is_business_day(on(2024, 11, 20)));
// Japan: the vernal equinox 2027 falls on Sunday 21 March, observed Monday the 22nd
static_assert(!japan::is_business_day(on(2027, 3, 22)) && japan::is_business_day(on(2027, 3, 23)));
// Hong Kong and Singapore: Lunar New Year 2024 from the tables, and the 2025 to 2027 dates QuantLib 1.44 added
static_assert(!hong_kong::is_business_day(on(2024, 2, 12)) && !singapore::is_business_day(on(2023, 1, 23)));
static_assert(!hong_kong::is_business_day(on(2026, 2, 17)) && !singapore::is_business_day(on(2026, 2, 17)));
static_assert(!singapore::is_business_day(on(2027, 2, 8)) && !singapore::is_business_day(on(2024, 2, 12)));
// South Korea: the temporary holidays of 2024-10-01 and 2025-01-27
static_assert(!south_korea_settlement::is_business_day(on(2024, 10, 1)) && !south_korea_krx::is_business_day(on(2025, 1, 27)));
// China: Spring Festival 2026, and Saturday 2026-02-28 a working day of the interbank market
static_assert(!china_sse::is_business_day(on(2026, 2, 17)) && !china_ib::is_business_day(on(2026, 2, 17)));
static_assert(china_ib::is_business_day(on(2026, 2, 28)) && !china_sse::is_business_day(on(2026, 2, 28)));
// China: Sunday 2024-02-04 is a working day of the interbank market, not of the exchange
static_assert(china_ib::is_business_day(on(2024, 2, 4)) && !china_sse::is_business_day(on(2024, 2, 4)));
static_assert(!china_ib::is_business_day(on(2024, 10, 1)) && !china_ib::is_business_day(on(2024, 10, 5)));
// Null: every day, Saturdays too
static_assert(null_calendar::is_business_day(on(2027, 1, 2)) && null_calendar::name() == "Null");
// Every operation of business_day.hpp, at compile time: Christmas 2026 is a Friday
static_assert(*adjust(on(2026, 12, 25), business_day_convention::following, us_nyse{}) == on(2026, 12, 28));
static_assert(*advance_business_days(on(2027, 3, 25), 1, target{}) == on(2027, 3, 30));
// 20 to 24 December, then 29 to 31: the 27th and 28th close for Christmas and Boxing Day falling on the weekend
static_assert(count_business_days(on(2027, 12, 20), on(2028, 1, 3), uk_settlement{}) == 8);

// ---- QuantLib 1.44 parity -------------------------------------------------------------------------------------------

using calendar_map = std::map<std::string, std::shared_ptr<const snicholls::holiday_calendar_interface>>;

template <typename C>
void add(calendar_map& m, const std::string& id, C c)
{
    m.emplace(id, std::make_shared<const snicholls::holiday_calendar_model<C>>(std::move(c)));
}

// The fixture's calendar names, QuantLib's calendars.
const calendar_map& calendars()
{
    static const calendar_map m = [] {
        calendar_map r;
        add(r, "us_settlement", us_settlement{});
        add(r, "us_nyse", us_nyse{});
        add(r, "us_government_bond", us_government_bond{});
        add(r, "us_sofr", us_sofr{});
        add(r, "us_federal_reserve", us_federal_reserve{});
        add(r, "uk_settlement", uk_settlement{});
        add(r, "uk_exchange", uk_exchange{});
        add(r, "uk_metals", uk_metals{});
        add(r, "target", target{});
        add(r, "south_korea_settlement", south_korea_settlement{});
        add(r, "south_korea_krx", south_korea_krx{});
        add(r, "germany_settlement", germany_settlement{});
        add(r, "germany_fse", germany_frankfurt_stock_exchange{});
        add(r, "germany_xetra", germany_xetra{});
        add(r, "germany_eurex", germany_eurex{});
        add(r, "germany_euwax", germany_euwax{});
        add(r, "switzerland", switzerland{});
        add(r, "canada_settlement", canada_settlement{});
        add(r, "canada_tsx", canada_tsx{});
        add(r, "australia_settlement", australia_settlement{});
        add(r, "australia_asx", australia_asx{});
        add(r, "brazil_settlement", brazil_settlement{});
        add(r, "brazil_exchange", brazil_exchange{});
        add(r, "japan", japan{});
        add(r, "hong_kong", hong_kong{});
        add(r, "singapore", singapore{});
        add(r, "china_sse", china_sse{});
        add(r, "china_ib", china_ib{});
        add(r, "weekends_only", weekend_calendar{});
        add(r, "null", null_calendar{});
        // QuantLib's JointCalendar(UnitedStates(NYSE), TARGET)
        add(r, "joint_holidays", joint_calendar{us_nyse{}, target{}, joint_rule::join_holidays});
        add(r, "joint_business_days", joint_calendar{us_nyse{}, target{}, joint_rule::join_business_days});
        return r;
    }();
    return m;
}

const snicholls::holiday_calendar_interface& calendar(const std::string& id)
{
    const auto it = calendars().find(id);
    if (it == calendars().end())
        throw std::runtime_error("no calendar named " + id);
    return *it->second;
}

constexpr sys_days first_day = on(1990, 1, 1);
constexpr sys_days last_day = on(2060, 12, 31);

TEST(HolidayCalendarsQuantLib, EveryWeekdayHoliday1990To2060)
{
    std::map<std::string, std::set<sys_days>> expected;
    std::size_t rows = 0;
    for (const auto& row : snicholls::test::read_fixture("finance/holiday_calendars_holidays.txt")) {
        ASSERT_EQ(row.fields.size(), 2U) << "line " << row.line;
        ASSERT_NO_THROW((void)calendar(row.fields[0])) << "line " << row.line;
        expected[row.fields[0]].insert(snicholls::test::fixture_date(row.fields[1]));
        ++rows;
    }
    EXPECT_EQ(rows, 19203U);
    for (const auto& [id, cal] : calendars()) {
        const auto ours = holidays_between(first_day, last_day, *cal);
        const std::set<sys_days> mine(ours.begin(), ours.end());
        const auto& theirs = expected[id];
        for (const sys_days d : theirs)
            EXPECT_TRUE(mine.contains(d)) << id << " misses QuantLib's holiday " << (d - sys_days{}).count();
        for (const sys_days d : mine)
            EXPECT_TRUE(theirs.contains(d)) << id << " has a holiday QuantLib lacks " << (d - sys_days{}).count();
    }
    EXPECT_GT(expected["us_nyse"].size(), 600U);
}

TEST(HolidayCalendarsQuantLib, WeekendBusinessDays1990To2060)
{
    std::map<std::string, std::set<sys_days>> expected;
    for (const auto& row : snicholls::test::read_fixture("finance/holiday_calendars_weekend_business_days.txt"))
        expected[row.fields[0]].insert(snicholls::test::fixture_date(row.fields[1]));
    EXPECT_GT(expected["china_ib"].size(), 50U);
    for (const auto& [id, cal] : calendars()) {
        if (id == "null")
            continue;   // every day is a business day, by definition
        for (auto d = first_day; d <= last_day; d += days(1))
            if (snicholls::is_weekend(weekday(d)) && cal->is_business_day(d) != expected[id].contains(d))
                ADD_FAILURE() << id << " weekend " << (d - sys_days{}).count();
    }
}

TEST(HolidayCalendarsQuantLib, BusinessDaysBetween)
{
    std::size_t checked = 0;
    for (const auto& row : snicholls::test::read_fixture("finance/holiday_calendars_business_days.txt")) {
        ASSERT_EQ(row.fields.size(), 6U) << "line " << row.line;
        const auto& f = row.fields;
        ASSERT_EQ(count_business_days(snicholls::test::fixture_date(f[1]), snicholls::test::fixture_date(f[2]), calendar(f[0]),
                                      f[3] == "1", f[4] == "1"),
                  std::stoll(f[5]))
            << "line " << row.line << ": " << f[0] << ' ' << f[1] << ' ' << f[2] << ' ' << f[3] << f[4];
        ++checked;
    }
    EXPECT_EQ(checked, 2048U);
}

TEST(HolidayCalendarsQuantLib, AdjustEndOfMonthAndAdvanceByMonths)
{
    const std::map<std::string, business_day_convention> conventions{
        {"following", business_day_convention::following},
        {"modified_following", business_day_convention::modified_following},
        {"preceding", business_day_convention::preceding},
        {"modified_preceding", business_day_convention::modified_preceding},
        {"unadjusted", business_day_convention::unadjusted},
        {"half_month_modified_following", business_day_convention::half_month_modified_following},
        {"nearest", business_day_convention::nearest},
    };
    std::size_t checked = 0;
    for (const auto& row : snicholls::test::read_fixture("finance/holiday_calendars_adjust.txt")) {
        ASSERT_EQ(row.fields.size(), 9U) << "line " << row.line;
        const auto& f = row.fields;
        const auto& cal = calendar(f[0]);
        const sys_days d = snicholls::test::fixture_date(f[1]);
        const std::string where = "line " + std::to_string(row.line) + ": " + f[0] + ' ' + f[1] + ' ' + f[2];
        const auto adjusted = adjust(d, conventions.at(f[2]), cal);
        ASSERT_TRUE(adjusted.is_ok()) << where;
        ASSERT_EQ(*adjusted, snicholls::test::fixture_date(f[3])) << where;
        // QuantLib's isEndOfMonth(d) is "the next business day after d is in another month", true for a closed day too;
        // core's is_end_of_month(d) is true only for a business day, so a closed day is checked by QuantLib's definition.
        if (cal.is_business_day(d)) {
            ASSERT_EQ(is_end_of_month(d, cal), f[4] == "1") << where;
        } else {
            const auto next = adjust(d + days(1), business_day_convention::following, cal);
            ASSERT_TRUE(next.is_ok()) << where;
            ASSERT_EQ(year_month_day(*next).month() != year_month_day(d).month(), f[4] == "1") << where;
            EXPECT_FALSE(is_end_of_month(d, cal)) << where;
        }
        const auto eom = end_of_month(d, cal);
        ASSERT_TRUE(eom.is_ok()) << where;
        ASSERT_EQ(*eom, snicholls::test::fixture_date(f[5])) << where;
        // Calendar::advance(d, months, Months, convention, end_of_month)
        const auto advanced = advance_months(d, std::stoi(f[6]), conventions.at(f[2]), f[7] == "1", cal);
        ASSERT_TRUE(advanced.is_ok()) << where;
        ASSERT_EQ(*advanced, snicholls::test::fixture_date(f[8])) << where << " advance " << f[6] << " months, eom " << f[7];
        ++checked;
    }
    EXPECT_EQ(checked, 2048U);
}

TEST(HolidayCalendarsEaster, WesternEasterMonday1901To2199)
{
    std::size_t checked = 0;
    for (const auto& row : snicholls::test::read_fixture("finance/holiday_calendars_easter.txt")) {
        const int y = std::stoi(row.fields[0]);
        const sys_days jan1{year{y} / January / 1};
        ASSERT_EQ(row.fields.size(), 2U) << "line " << row.line;
        ASSERT_EQ((easter_sunday(y) + days(1) - jan1).count() + 1, std::stoi(row.fields[1])) << y;
        ++checked;
    }
    EXPECT_EQ(checked, 299U);
}

// ---- names and use ----------------------------------------------------------------------------------------------------

TEST(HolidayCalendarsNames, AreQuantLibsNames)
{
    EXPECT_EQ(us_settlement::name(), "US settlement");
    EXPECT_EQ(us_nyse::name(), "New York stock exchange");
    EXPECT_EQ(us_government_bond::name(), "US government bond market");
    EXPECT_EQ(us_sofr::name(), "SOFR fixing calendar");
    EXPECT_EQ(us_federal_reserve::name(), "Federal Reserve Bankwire System");
    EXPECT_EQ(uk_settlement::name(), "UK settlement");
    EXPECT_EQ(uk_exchange::name(), "London stock exchange");
    EXPECT_EQ(target::name(), "TARGET");
    EXPECT_EQ(south_korea_settlement::name(), "South-Korean settlement");
    EXPECT_EQ(south_korea_krx::name(), "South-Korea exchange");
    EXPECT_EQ(germany_settlement::name(), "German settlement");
    EXPECT_EQ(germany_frankfurt_stock_exchange::name(), "Frankfurt stock exchange");
    EXPECT_EQ(germany_xetra::name(), "Xetra");
    EXPECT_EQ(germany_eurex::name(), "Eurex");
    EXPECT_EQ(germany_euwax::name(), "Euwax");
    EXPECT_EQ(switzerland::name(), "Switzerland");
    EXPECT_EQ(canada_settlement::name(), "Canada");
    EXPECT_EQ(canada_tsx::name(), "TSX");
    EXPECT_EQ(australia_settlement::name(), "Australia");
    EXPECT_EQ(australia_asx::name(), "Australia exchange");
    EXPECT_EQ(brazil_settlement::name(), "Brazil");
    EXPECT_EQ(brazil_exchange::name(), "BOVESPA");
    EXPECT_EQ(japan::name(), "Japan");
    EXPECT_EQ(hong_kong::name(), "Hong Kong stock exchange");
    EXPECT_EQ(singapore::name(), "Singapore exchange");
    EXPECT_EQ(china_sse::name(), "Shanghai stock exchange");
    EXPECT_EQ(china_ib::name(), "China inter bank market");
}

TEST(HolidayCalendarsUse, AClosureTheRulesMissIsAddedWithoutChangingTheCalendar)
{
    // KRX closed 2026-06-03 (local elections), which QuantLib 1.44 does not list
    const adjusted_calendar krx{south_korea_krx{}, {on(2026, 6, 3)}};
    EXPECT_TRUE(south_korea_krx::is_business_day(on(2026, 6, 3)));
    EXPECT_FALSE(krx.is_business_day(on(2026, 6, 3)));
    EXPECT_EQ(*adjust(on(2026, 6, 3), business_day_convention::following, krx), on(2026, 6, 4));
}

TEST(HolidayCalendarsUse, HolidaysOf2027ForTarget)
{
    // 1 May, 25 and 26 December 2027 fall on a weekend, so only three weekdays close
    EXPECT_EQ(holidays_between(on(2027, 1, 1), on(2027, 12, 31), target{}),
              (std::vector<sys_days>{on(2027, 1, 1), on(2027, 3, 26), on(2027, 3, 29)}));
    EXPECT_EQ(holidays_between(on(2027, 1, 1), on(2027, 12, 31), null_calendar{}).size(), 0U);
}

} // namespace
