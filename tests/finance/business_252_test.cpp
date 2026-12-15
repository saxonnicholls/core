//
//  business_252_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/finance/business_252.hpp>: against QuantLib 1.44's Business252(Brazil(Settlement)) on
//  tests/fixtures/finance/business_252.txt (scripts/generate_finance_fixtures.py, never core's own output), every day
//  count exactly and every fraction bit for bit; the layout and noexcept claims and the rules at compile time.
//

#include <snicholls/core/finance/business_252.hpp>
#include <snicholls/core/finance/day_count.hpp>
#include <snicholls/core/finance/holiday_calendars.hpp>
#include <snicholls/core/interfaces/day_count_conformance.hpp>

#include "../support/fixture_file.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <cstddef>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace {

using namespace std::chrono;
using namespace snicholls::finance;

constexpr sys_days day(int y, unsigned m, unsigned d) { return sys_days{year{y} / month{m} / ::std::chrono::day{d}}; }

// BUS/252 holds its calendar, and is noexcept exactly when the calendar is
struct throwing_calendar {
    bool is_business_day(sys_days) const { return true; }
};
static_assert(snicholls::day_count_convention<business_252<weekend_calendar>> && std::is_trivially_copyable_v<business_252<weekend_calendar>>);
static_assert(snicholls::day_count_convention<business_252<brazil_settlement>> && std::is_empty_v<brazil_settlement>);
static_assert(noexcept(business_252<weekend_calendar>{}.year_fraction(std::declval<sys_days>(), std::declval<sys_days>())));
static_assert(noexcept(business_252<brazil_settlement>{}.day_count(std::declval<sys_days>(), std::declval<sys_days>())));
static_assert(!noexcept(business_252<throwing_calendar>{}.year_fraction(std::declval<sys_days>(), std::declval<sys_days>())));
static_assert(std::is_same_v<decltype(business_252{us_nyse{}}), business_252<us_nyse>>);

// the rules at compile time: [start, end), negative when reversed, a year of 252
static_assert(business_252<weekend_calendar>{}.year_fraction(day(2024, 1, 1), day(2024, 1, 8)) == year_fraction{5, 252});
static_assert(business_252<weekend_calendar>{}.day_count(day(2024, 1, 8), day(2024, 1, 1)) == -5);
static_assert(business_252<weekend_calendar>{}.day_count(day(2024, 1, 6), day(2024, 1, 6)) == 0);
// Carnival 2026 (16 and 17 February) is not a Brazilian business day
static_assert(business_252<brazil_settlement>{}.day_count(day(2026, 2, 2), day(2026, 3, 2)) == 18);
static_assert(business_252<brazil_settlement>::name() == "BUS/252");

TEST(FinanceBusiness252QuantLib, AgreesWithBusiness252OverBrazilRowByRow)
{
    constexpr business_252<brazil_settlement> bus{};
    std::size_t rows = 0;
    for (const auto& row : snicholls::test::read_fixture("finance/business_252.txt")) {
        ASSERT_EQ(row.fields.size(), 4U) << "line " << row.line;
        const sys_days a = snicholls::test::fixture_date(row.fields[0]), b = snicholls::test::fixture_date(row.fields[1]);
        const std::string where = "business_252.txt:" + std::to_string(row.line) + " " + row.fields[0] + " -> " + row.fields[1];
        EXPECT_EQ(bus.day_count(a, b), std::stoll(row.fields[2])) << where;
        // one division in QuantLib, so the exact fraction rounded once is the same double
        EXPECT_EQ(bus.year_fraction(a, b).to_double(), std::stod(row.fields[3])) << where;
        ++rows;
    }
    EXPECT_EQ(rows, 200U);
}

TEST(FinanceBusiness252, CountsTheCalendarsBusinessDays)
{
    const business_252 nyse{us_nyse{}};
    // 2026-11-23 to 2026-11-30: Monday to Monday, Thanksgiving (Thursday the 26th) closed
    EXPECT_EQ(nyse.day_count(day(2026, 11, 23), day(2026, 11, 30)), 4);
    EXPECT_EQ(nyse.year_fraction(day(2026, 11, 23), day(2026, 11, 30)), year_fraction(4, 252));
    EXPECT_EQ(nyse.day_count(day(2026, 11, 30), day(2026, 11, 23)), -4);
}

TEST(FinanceBusiness252, TheKitRejectsWhatItsPropertiesExclude)
{
    // by design, not a defect: BUS/252 counts about 252 days a year, not 365
    EXPECT_EQ(snicholls::check_day_count(business_252<weekend_calendar>{}, day(2023, 12, 20), 40).value_or(""),
              std::string_view{"day_count: the fraction is not a year's worth of days per counted day"});
}

TEST(FinanceBusiness252, ABasisCannotNameItWithoutItsCalendar)
{
    EXPECT_EQ(accrual_fraction(day_count_basis::business_252, day(2024, 1, 1), day(2024, 2, 1)).unwrap_err(), day_count_errc::needs_calendar);
}

} // namespace
