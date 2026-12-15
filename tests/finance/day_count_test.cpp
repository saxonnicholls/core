//
//  day_count_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/finance/day_count.hpp>: every convention against QuantLib 1.44 (the first five on
//  tests/fixtures/finance/day_count.txt, the rest on day_count_quantlib.txt and day_count_icma_schedule.txt, all from
//  scripts/generate_finance_fixtures.py, never core's own output), QuantLib's throws as errors, the rules at compile
//  time, a basis's errors, and the properties the conventions share. BUS/252 is tested in business_252_test.cpp.
//

#include <snicholls/core/finance/day_count.hpp>
#include <snicholls/core/interfaces/day_count_conformance.hpp>
#include <snicholls/core/time/business_days.hpp>

#include "../support/fixture_file.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <type_traits>
#include <vector>

namespace {

using namespace std::chrono;
using namespace snicholls::finance;

constexpr sys_days day(int y, unsigned m, unsigned d) { return sys_days{year{y} / month{m} / ::std::chrono::day{d}}; }

// ISDA 2006 4.16 at compile time
static_assert(act_360::year_fraction(day(2024, 1, 1), day(2024, 4, 1)) == year_fraction{91, 360});
static_assert(act_365_fixed::year_fraction(day(2024, 1, 1), day(2025, 1, 1)) == year_fraction{366, 365});
static_assert(thirty_360::day_count(day(2024, 1, 31), day(2024, 2, 29)) == 29);    // D1 31 -> 30
static_assert(thirty_360::day_count(day(2024, 1, 30), day(2024, 3, 31)) == 60);    // D2 31 -> 30 after D1 30
static_assert(thirty_360::day_count(day(2024, 1, 15), day(2024, 3, 31)) == 76);    // D2 31 kept after D1 15
static_assert(thirty_e_360::day_count(day(2024, 1, 15), day(2024, 3, 31)) == 75);  // D2 31 -> 30 always
static_assert(thirty_e_360::day_count(day(2024, 2, 29), day(2024, 3, 31)) == 31);  // no end-of-February rule
static_assert(act_act_isda::year_fraction(day(2023, 12, 31), day(2024, 1, 2)) == year_fraction{366 + 365, 133590});
static_assert(act_act_isda::year_fraction(day(2024, 1, 1), day(2025, 1, 1)) == year_fraction{1, 1});
static_assert(act_act_isda::year_fraction(day(2020, 1, 1), day(2030, 1, 1)) == year_fraction{10, 1});
static_assert(act_act_isda::year_fraction(day(2025, 1, 2), day(2023, 12, 31)) == year_fraction{-(133590 + 366 + 366), 133590});
static_assert(act_360::day_count(day(2024, 3, 1), day(2024, 2, 1)) == -29);

// every convention is an empty, trivially copyable type whose operations do not throw
template <typename C>
constexpr bool plain = std::is_empty_v<C> && std::is_trivially_copyable_v<C> &&
                       noexcept(C::day_count(std::declval<sys_days>(), std::declval<sys_days>())) &&
                       noexcept(C::year_fraction(std::declval<sys_days>(), std::declval<sys_days>()));
static_assert(plain<act_360> && plain<act_365_fixed> && plain<thirty_360> && plain<thirty_e_360> && plain<act_act_isda>);
static_assert(plain<act_360_inclusive> && plain<act_365_no_leap> && plain<act_366> && plain<act_366_inclusive> &&
              plain<act_365_25> && plain<act_365_25_inclusive> && plain<act_364> && plain<act_act_afb> && plain<thirty_360_us> &&
              plain<thirty_360_italian> && plain<thirty_e_360_isda> && plain<thirty_360_nasd> && plain<thirty_365> &&
              plain<simple_day_count> && plain<one_day_count>);
static_assert(noexcept(thirty_e_360_isda::year_fraction(std::declval<sys_days>(), std::declval<sys_days>(), std::declval<sys_days>())));

// the two that need the coupon period: empty, noexcept, and not two-date conventions
template <typename C>
constexpr bool with_reference = std::is_empty_v<C> && std::is_trivially_copyable_v<C> && !snicholls::day_count_convention<C> &&
                                noexcept(C::year_fraction(std::declval<sys_days>(), std::declval<sys_days>(),
                                                          std::declval<sys_days>(), std::declval<sys_days>()));
static_assert(with_reference<act_365_canadian> && with_reference<act_act_icma>);
static_assert(noexcept(act_act_icma::year_fraction(std::declval<std::span<const sys_days>>(), std::declval<sys_days>(), std::declval<sys_days>())));

// the rules of the conventions after the first five, at compile time
static_assert(act_360_inclusive::day_count(day(2024, 1, 1), day(2024, 1, 1)) == 1);    // the last day counts
static_assert(act_360_inclusive::year_fraction(day(2024, 1, 1), day(2024, 4, 1)) == year_fraction{92, 360});
static_assert(act_366_inclusive::year_fraction(day(2024, 1, 1), day(2024, 12, 31)) == year_fraction{1, 1});
static_assert(act_365_25_inclusive::year_fraction(day(2024, 1, 1), day(2024, 1, 1)) == year_fraction{4, 1461});
static_assert(act_365_no_leap::day_count(day(2024, 2, 28), day(2024, 3, 1)) == 1);       // 29 February never counts
static_assert(act_365_no_leap::day_count(day(2024, 2, 29), day(2024, 3, 1)) == 1);       // it is the 28th
static_assert(act_365_no_leap::year_fraction(day(2024, 1, 1), day(2025, 1, 1)) == year_fraction{1, 1});
static_assert(act_366::year_fraction(day(2023, 1, 1), day(2024, 1, 1)) == year_fraction{365, 366});
static_assert(act_365_25::year_fraction(day(2024, 1, 1), day(2025, 1, 1)) == year_fraction{1464, 1461});
static_assert(act_365_25::year_fraction(day(2021, 1, 1), day(2025, 1, 1)) == year_fraction{4, 1});
static_assert(act_364::year_fraction(day(2024, 1, 1), day(2024, 12, 30)) == year_fraction{1, 1});
static_assert(thirty_360_us::day_count(day(2023, 2, 28), day(2024, 2, 29)) == 360);      // both February ends: 30th
static_assert(thirty_360_us::day_count(day(2024, 2, 29), day(2024, 3, 31)) == 30);       // Feb's end is the 30th, so the 31st is too
static_assert(thirty_360_us::day_count(day(2023, 2, 28), day(2023, 3, 31)) == 30);       // SIA and QuantLib 1.44: not 31
static_assert(thirty_360_us::day_count(day(2024, 1, 31), day(2024, 3, 31)) == 60);       // D1 31 -> 30, then D2 31 -> 30
static_assert(thirty_360_us::day_count(day(2024, 3, 30), day(2024, 5, 31)) == 60);       // 31st -> 30th after a 30th
static_assert(thirty_360_us::day_count(day(2024, 2, 28), day(2024, 3, 28)) == 30);       // 28 Feb 2024 is no month end
static_assert(thirty_e_360_isda::day_count(day(2023, 2, 28), day(2024, 2, 28)) == 358);  // start at Feb's end: 30th
static_assert(thirty_e_360_isda::day_count(day(2024, 1, 31), day(2024, 2, 29)) == 30);   // end at Feb's end: 30th
static_assert(thirty_e_360_isda::day_count(day(2024, 1, 31), day(2024, 2, 29), day(2024, 2, 29)) == 29);   // unless it terminates
static_assert(thirty_e_360_isda::day_count(day(2024, 1, 31), day(2024, 2, 29), day(2029, 2, 28)) == 30);
static_assert(thirty_e_360_isda::year_fraction(day(2024, 1, 31), day(2024, 2, 29), day(2024, 2, 29)) == year_fraction{29, 360});
static_assert(thirty_360_italian::day_count(day(2023, 2, 28), day(2023, 3, 31)) == 30);  // Feb after the 27th: 30th
static_assert(thirty_360_italian::day_count(day(2024, 2, 28), day(2024, 3, 1)) == 1);
static_assert(thirty_360_nasd::day_count(day(2024, 1, 15), day(2024, 1, 31)) == 16);     // 31st after the 15th: 1 Feb
static_assert(thirty_360_nasd::day_count(day(2024, 1, 30), day(2024, 1, 31)) == 0);      // 31st after the 30th: 30th
static_assert(thirty_360_nasd::day_count(day(2024, 12, 15), day(2024, 12, 31)) == 16);   // into January
static_assert(thirty_365::year_fraction(day(2024, 1, 31), day(2024, 3, 1)) == year_fraction{31, 365});   // D1 31 -> 30
static_assert(thirty_365::day_count(day(2024, 9, 30), day(2024, 10, 31)) == 30);                        // D2 31 -> 30: not 31
static_assert(thirty_365::day_count(day(2024, 10, 15), day(2024, 10, 31)) == 15);                       // always, as 30E/360
static_assert(act_act_afb::year_fraction(day(2023, 2, 28), day(2024, 2, 29)) == year_fraction{1, 1});   // a year back from 29 Feb
static_assert(act_act_afb::year_fraction(day(2024, 1, 1), day(2024, 12, 31)) == year_fraction{365, 366}); // spans 29 Feb
static_assert(act_act_afb::year_fraction(day(2024, 3, 1), day(2025, 2, 28)) == year_fraction{364, 365});  // does not
static_assert(act_act_afb::year_fraction(day(2019, 6, 1), day(2024, 3, 15)) == year_fraction{4 * 366 + 288, 366});
static_assert(act_act_afb::year_fraction(day(2024, 3, 15), day(2019, 6, 1)) == year_fraction{-(4 * 366 + 288), 366});
static_assert(simple_day_count::year_fraction(day(2024, 1, 31), day(2024, 2, 29)) == year_fraction{1, 12});   // month ends
static_assert(simple_day_count::year_fraction(day(2024, 2, 29), day(2025, 3, 31)) == year_fraction{13, 12});
static_assert(simple_day_count::year_fraction(day(2024, 1, 15), day(2024, 7, 15)) == year_fraction{1, 2});
static_assert(simple_day_count::year_fraction(day(2024, 1, 15), day(2024, 2, 20)) == year_fraction{35, 360}); // else 30/360
static_assert(one_day_count::year_fraction(day(2024, 1, 1), day(2024, 1, 1)) == year_fraction{1, 1});
static_assert(one_day_count::year_fraction(day(2024, 1, 2), day(2024, 1, 1)) == year_fraction{-1, 1});

// ACT/ACT ICMA with a reference period: a regular quarter of a semi-annual period, stubs before and after it
static_assert(*act_act_icma::year_fraction(day(2024, 1, 15), day(2024, 4, 15), day(2024, 1, 15), day(2024, 7, 15)) == year_fraction{91, 364});
static_assert(*act_act_icma::year_fraction(day(2024, 1, 15), day(2024, 7, 15), day(2024, 1, 15), day(2024, 7, 15)) == year_fraction{1, 2});
static_assert(*act_act_icma::year_fraction(day(2023, 11, 15), day(2024, 7, 15), day(2024, 1, 15), day(2024, 7, 15)) ==
              year_fraction{61 * 6 + 12 * 184 / 2, 12 * 184});   // long first coupon: 61 of 184 days of the period before, then 1/2
static_assert(*act_act_icma::year_fraction(day(2024, 1, 15), day(2025, 1, 15), day(2024, 1, 15), day(2024, 7, 15)) == year_fraction{1, 1});
static_assert(*act_act_icma::year_fraction(day(2024, 7, 15), day(2024, 1, 15), day(2024, 1, 15), day(2024, 7, 15)) == year_fraction{-1, 2});
static_assert(*act_act_icma::year_fraction(day(2024, 1, 1), day(2024, 1, 11), day(2024, 1, 1), day(2024, 1, 11)) == year_fraction{10, 366});
static_assert(act_act_icma::year_fraction(day(2024, 1, 1), day(2024, 2, 1), day(2024, 7, 1), day(2024, 1, 1)).unwrap_err_unchecked() ==
              day_count_errc::invalid_reference_period);
static_assert(act_act_icma::year_fraction(day(2024, 1, 1), day(2025, 2, 1), day(2024, 3, 1), day(2024, 9, 1)).unwrap_err_unchecked() ==
              day_count_errc::invalid_reference_period);   // ends after the period but starts before it
// ACT/365 Canadian: within the period's share of a year, ACT/365; beyond it, the share less the remaining days
static_assert(*act_365_canadian::year_fraction(day(2024, 1, 1), day(2024, 3, 1), day(2024, 1, 1), day(2024, 7, 1)) == year_fraction{60, 365});
static_assert(*act_365_canadian::year_fraction(day(2024, 1, 1), day(2024, 7, 1), day(2024, 1, 1), day(2024, 7, 1)) == year_fraction{1, 2});
static_assert(*act_365_canadian::year_fraction(day(2024, 1, 1), day(2024, 6, 30), day(2024, 1, 1), day(2024, 7, 1)) ==
              year_fraction{181, 365});   // 181 < 365 / 2 days: ACT/365
static_assert(*act_365_canadian::year_fraction(day(2024, 1, 1), day(2024, 7, 3), day(2024, 1, 1), day(2024, 7, 1)) ==
              year_fraction{365 + 2 * 2, 730});   // 2 days past the period: 1/2 + 2/365
static_assert(act_365_canadian::year_fraction(day(2024, 1, 1), day(2024, 1, 5), day(2024, 1, 1), day(2024, 1, 10)).unwrap_err_unchecked() ==
              day_count_errc::invalid_reference_period);   // under a fortnight: no month
static_assert(act_365_canadian::year_fraction(day(2024, 1, 1), day(2024, 1, 5), day(2024, 1, 1), day(2026, 1, 1)).unwrap_err_unchecked() ==
              day_count_errc::invalid_reference_period);   // over a year: QuantLib would divide by zero
static_assert(act_365_canadian::year_fraction(day(2024, 1, 1), day(2024, 1, 1), day(2024, 1, 1), day(2024, 1, 1)).is_ok());

TEST(FinanceDayCount, NamesAreTheMarketNames)
{
    EXPECT_EQ(act_360::name(), "ACT/360");
    EXPECT_EQ(act_365_fixed::name(), "ACT/365F");
    EXPECT_EQ(thirty_360::name(), "30/360");
    EXPECT_EQ(thirty_e_360::name(), "30E/360");
    EXPECT_EQ(act_act_isda::name(), "ACT/ACT ISDA");
    EXPECT_EQ(act_360_inclusive::name(), "ACT/360 incl");
    EXPECT_EQ(act_365_no_leap::name(), "ACT/365 NL");
    EXPECT_EQ(act_365_canadian::name(), "ACT/365 Canadian");
    EXPECT_EQ(act_366::name(), "ACT/366");
    EXPECT_EQ(act_366_inclusive::name(), "ACT/366 incl");
    EXPECT_EQ(act_365_25::name(), "ACT/365.25");
    EXPECT_EQ(act_365_25_inclusive::name(), "ACT/365.25 incl");
    EXPECT_EQ(act_364::name(), "ACT/364");
    EXPECT_EQ(act_act_icma::name(), "ACT/ACT ICMA");
    EXPECT_EQ(act_act_afb::name(), "ACT/ACT AFB");
    EXPECT_EQ(thirty_360_us::name(), "30/360 US");
    EXPECT_EQ(thirty_360_italian::name(), "30/360 Italian");
    EXPECT_EQ(thirty_e_360_isda::name(), "30E/360 ISDA");
    EXPECT_EQ(thirty_360_nasd::name(), "30/360 NASD");
    EXPECT_EQ(thirty_365::name(), "30/365");
    EXPECT_EQ(simple_day_count::name(), "Simple");
    EXPECT_EQ(one_day_count::name(), "1/1");
}

template <typename C>
void expect_row(const snicholls::test::fixture_line& row, std::size_t at, const char* name)
{
    const sys_days a = snicholls::test::fixture_date(row.fields[0]), b = snicholls::test::fixture_date(row.fields[1]);
    SCOPED_TRACE(std::string("tests/fixtures/finance/day_count.txt:") + std::to_string(row.line) + " " + name + " " +
                 row.fields[0] + " -> " + row.fields[1]);
    EXPECT_EQ(C::day_count(a, b), std::stoll(row.fields[at]));
    // QuantLib's double (ACT/ACT summed in doubles) against the exact fraction rounded once: a few ulps apart at most
    const double oracle = std::stod(row.fields[at + 1]);
    EXPECT_NEAR(C::year_fraction(a, b).to_double(), oracle, 1e-15 * std::max(1.0, std::abs(oracle)));
}

TEST(FinanceDayCount, AgreesWithQuantLib)
{
    const auto rows = snicholls::test::read_fixture("finance/day_count.txt");
    ASSERT_GT(rows.size(), 500U);
    for (const auto& row : rows) {
        ASSERT_EQ(row.fields.size(), 12U) << "line " << row.line;
        expect_row<act_360>(row, 2, "ACT/360");
        expect_row<act_365_fixed>(row, 4, "ACT/365F");
        expect_row<thirty_360>(row, 6, "30/360");
        expect_row<thirty_e_360>(row, 8, "30E/360");
        expect_row<act_act_isda>(row, 10, "ACT/ACT ISDA");
    }
}

TEST(FinanceDayCount, ActualConventionsAreAntisymmetric)
{
    for (int i = 0; i < 800; i += 7)
        for (int j = 0; j < 800; j += 11) {
            const sys_days a = day(2023, 11, 3) + days(i), b = day(2023, 11, 3) + days(j);
            EXPECT_EQ(act_act_isda::year_fraction(a, b), year_fraction(-act_act_isda::year_fraction(b, a).numerator(),
                                                                       act_act_isda::year_fraction(b, a).denominator()));
            EXPECT_EQ(act_360::day_count(a, b), -act_360::day_count(b, a));
        }
}

TEST(FinanceDayCount, ActActIsdaSumsWholeYearsExactly)
{
    for (int y = 1601; y < 2400; y += 13) {
        const sys_days a = day(y, 1, 1), b = day(y + 7, 1, 1);
        EXPECT_EQ(act_act_isda::year_fraction(a, b), year_fraction(7, 1)) << y;
    }
}

// a basis names a convention: the same fraction as the type, and stable values
static_assert(*accrual_fraction(day_count_basis::act_360, day(2024, 1, 1), day(2024, 4, 1)) == year_fraction{91, 360});
static_assert(noexcept(accrual_fraction(day_count_basis::act_360, std::declval<sys_days>(), std::declval<sys_days>())));
static_assert(static_cast<int>(day_count_basis::act_360) == 1 && static_cast<int>(day_count_basis::act_act_isda) == 5);
static_assert(static_cast<int>(day_count_basis::act_360_inclusive) == 6 && static_cast<int>(day_count_basis::one) == 20 &&
              static_cast<int>(day_count_basis::act_365_canadian) == 21 && static_cast<int>(day_count_basis::act_act_icma) == 22 &&
              static_cast<int>(day_count_basis::business_252) == 23);
static_assert(*accrual_fraction(day_count_basis::thirty_360_us, day(2023, 2, 28), day(2024, 2, 29)) == year_fraction{1, 1});
// a basis that needs more than two dates is an error, never zero
static_assert(accrual_fraction(day_count_basis::act_act_icma, day(2024, 1, 15), day(2024, 4, 15)).unwrap_err_unchecked() ==
              day_count_errc::needs_reference_period);
static_assert(accrual_fraction(day_count_basis::act_365_canadian, day(2024, 1, 15), day(2024, 4, 15)).unwrap_err_unchecked() ==
              day_count_errc::needs_reference_period);
static_assert(accrual_fraction(day_count_basis::business_252, day(2024, 1, 15), day(2024, 4, 15)).unwrap_err_unchecked() ==
              day_count_errc::needs_calendar);
static_assert(is_day_count_basis(day_count_basis::act_360) && is_day_count_basis(day_count_basis::business_252) &&
              !is_day_count_basis(static_cast<day_count_basis>(0)) && !is_day_count_basis(static_cast<day_count_basis>(24)));
static_assert(noexcept(is_day_count_basis(day_count_basis::act_360)));
static_assert(*accrual_fraction(day_count_basis::act_act_icma, day(2024, 1, 15), day(2024, 4, 15), day(2024, 1, 15), day(2024, 7, 15)) ==
              year_fraction{91, 364});
static_assert(noexcept(accrual_fraction(day_count_basis::act_360, std::declval<sys_days>(), std::declval<sys_days>(),
                                        std::declval<sys_days>(), std::declval<sys_days>())));

TEST(FinanceDayCount, ABasisGivesItsConventionsFraction)
{
    const sys_days a = day(2023, 12, 15), b = day(2024, 3, 31);
    EXPECT_EQ(*accrual_fraction(day_count_basis::act_360, a, b), act_360::year_fraction(a, b));
    EXPECT_EQ(*accrual_fraction(day_count_basis::act_365_fixed, a, b), act_365_fixed::year_fraction(a, b));
    EXPECT_EQ(*accrual_fraction(day_count_basis::thirty_360, a, b), thirty_360::year_fraction(a, b));
    EXPECT_EQ(*accrual_fraction(day_count_basis::thirty_e_360, a, b), thirty_e_360::year_fraction(a, b));
    EXPECT_EQ(*accrual_fraction(day_count_basis::act_act_isda, a, b), act_act_isda::year_fraction(a, b));
    EXPECT_EQ(*accrual_fraction(day_count_basis::act_360_inclusive, a, b), act_360_inclusive::year_fraction(a, b));
    EXPECT_EQ(*accrual_fraction(day_count_basis::act_365_no_leap, a, b), act_365_no_leap::year_fraction(a, b));
    EXPECT_EQ(*accrual_fraction(day_count_basis::act_366, a, b), act_366::year_fraction(a, b));
    EXPECT_EQ(*accrual_fraction(day_count_basis::act_366_inclusive, a, b), act_366_inclusive::year_fraction(a, b));
    EXPECT_EQ(*accrual_fraction(day_count_basis::act_365_25, a, b), act_365_25::year_fraction(a, b));
    EXPECT_EQ(*accrual_fraction(day_count_basis::act_365_25_inclusive, a, b), act_365_25_inclusive::year_fraction(a, b));
    EXPECT_EQ(*accrual_fraction(day_count_basis::act_364, a, b), act_364::year_fraction(a, b));
    EXPECT_EQ(*accrual_fraction(day_count_basis::act_act_afb, a, b), act_act_afb::year_fraction(a, b));
    EXPECT_EQ(*accrual_fraction(day_count_basis::thirty_360_us, a, b), thirty_360_us::year_fraction(a, b));
    EXPECT_EQ(*accrual_fraction(day_count_basis::thirty_360_italian, a, b), thirty_360_italian::year_fraction(a, b));
    EXPECT_EQ(*accrual_fraction(day_count_basis::thirty_e_360_isda, a, b), thirty_e_360_isda::year_fraction(a, b));
    EXPECT_EQ(*accrual_fraction(day_count_basis::thirty_360_nasd, a, b), thirty_360_nasd::year_fraction(a, b));
    EXPECT_EQ(*accrual_fraction(day_count_basis::thirty_365, a, b), thirty_365::year_fraction(a, b));
    EXPECT_EQ(*accrual_fraction(day_count_basis::simple, a, b), simple_day_count::year_fraction(a, b));
    EXPECT_EQ(*accrual_fraction(day_count_basis::one, a, b), one_day_count::year_fraction(a, b));
}

TEST(FinanceDayCount, ABasisThatNeedsMoreThanTwoDatesIsAnErrorNeverZero)
{
    const sys_days a = day(2023, 12, 15), b = day(2024, 3, 31);
    EXPECT_EQ(accrual_fraction(day_count_basis::act_act_icma, a, b).unwrap_err(), day_count_errc::needs_reference_period);
    EXPECT_EQ(accrual_fraction(day_count_basis::act_365_canadian, a, b).unwrap_err(), day_count_errc::needs_reference_period);
    EXPECT_EQ(accrual_fraction(day_count_basis::business_252, a, b).unwrap_err(), day_count_errc::needs_calendar);
    for (const int v : {0, 24, 200, 255}) {
        const auto basis = static_cast<day_count_basis>(v);
        EXPECT_FALSE(is_day_count_basis(basis)) << v;
        EXPECT_EQ(accrual_fraction(basis, a, b).unwrap_err(), day_count_errc::not_a_basis) << v;
    }
    for (int v = 1; v <= 23; ++v)
        EXPECT_TRUE(is_day_count_basis(static_cast<day_count_basis>(v))) << v;
}

TEST(FinanceDayCountBasis, TheReferencePeriodFormServesEveryConventionButBusiness252)
{
    const sys_days a = day(2024, 1, 15), b = day(2024, 4, 15), rs = day(2024, 1, 15), re = day(2024, 7, 15);
    for (int v = 1; v <= 20; ++v) {
        const auto basis = static_cast<day_count_basis>(v);
        const auto r = accrual_fraction(basis, a, b, rs, re);
        ASSERT_TRUE(r.is_ok()) << v;
        EXPECT_EQ(*r, *accrual_fraction(basis, a, b)) << v;
    }
    EXPECT_EQ(*accrual_fraction(day_count_basis::act_act_icma, a, b, rs, re), *act_act_icma::year_fraction(a, b, rs, re));
    EXPECT_EQ(*accrual_fraction(day_count_basis::act_365_canadian, a, b, rs, re), *act_365_canadian::year_fraction(a, b, rs, re));
    EXPECT_EQ(accrual_fraction(day_count_basis::act_act_icma, a, b, re, rs).unwrap_err(), day_count_errc::invalid_reference_period);
    EXPECT_EQ(accrual_fraction(day_count_basis::business_252, a, b, rs, re).unwrap_err(), day_count_errc::needs_calendar);
    EXPECT_EQ(accrual_fraction(static_cast<day_count_basis>(0), a, b, rs, re).unwrap_err(), day_count_errc::not_a_basis);
    EXPECT_EQ(accrual_fraction(static_cast<day_count_basis>(24), a, b, rs, re).unwrap_err(), day_count_errc::not_a_basis);
}

TEST(FinanceDayCount, EveryConventionPassesTheConformanceKit)
{
    // a window over a leap February and a year end
    const sys_days from = day(2023, 12, 20);
    EXPECT_FALSE(snicholls::check_day_count(act_360{}, from, 120));
    EXPECT_FALSE(snicholls::check_day_count(act_365_fixed{}, from, 120));
    EXPECT_FALSE(snicholls::check_day_count(thirty_360{}, from, 120));
    EXPECT_FALSE(snicholls::check_day_count(thirty_e_360{}, from, 120));
    EXPECT_FALSE(snicholls::check_day_count(act_act_isda{}, from, 120));
    EXPECT_FALSE(snicholls::check_day_count(act_365_no_leap{}, from, 120));
    EXPECT_FALSE(snicholls::check_day_count(act_366{}, from, 120));
    EXPECT_FALSE(snicholls::check_day_count(act_365_25{}, from, 120));
    EXPECT_FALSE(snicholls::check_day_count(act_364{}, from, 120));
    EXPECT_FALSE(snicholls::check_day_count(act_act_afb{}, from, 120));
    EXPECT_FALSE(snicholls::check_day_count(thirty_360_us{}, from, 120));
    EXPECT_FALSE(snicholls::check_day_count(thirty_360_italian{}, from, 120));
    EXPECT_FALSE(snicholls::check_day_count(thirty_e_360_isda{}, from, 120));
    EXPECT_FALSE(snicholls::check_day_count(thirty_360_nasd{}, from, 120));
    EXPECT_FALSE(snicholls::check_day_count(thirty_365{}, from, 120));
    EXPECT_FALSE(snicholls::check_day_count(simple_day_count{}, from, 120));
}

TEST(FinanceDayCount, TheKitRejectsWhatItsPropertiesExclude)
{
    // by design, not defects: an inclusive count and 1/1 are not zero for no days
    const sys_days from = day(2023, 12, 20);
    const std::string_view not_zero = "day_count: a period of no days is not zero";
    EXPECT_EQ(snicholls::check_day_count(act_360_inclusive{}, from, 40).value_or(""), not_zero);
    EXPECT_EQ(snicholls::check_day_count(act_366_inclusive{}, from, 40).value_or(""), not_zero);
    EXPECT_EQ(snicholls::check_day_count(act_365_25_inclusive{}, from, 40).value_or(""), not_zero);
    EXPECT_EQ(snicholls::check_day_count(one_day_count{}, from, 40).value_or(""), not_zero);
}

// ---- the conventions after the first five, against QuantLib 1.44 ----

// what a fixture row's convention gives: the days, and the fraction or the error
struct outcome {
    std::int64_t days = 0;
    snicholls::result<year_fraction, day_count_errc> fraction = snicholls::ok(year_fraction{});
};

template <typename C>
outcome two_dates(sys_days a, sys_days b)
{
    return {C::day_count(a, b), snicholls::ok(C::year_fraction(a, b))};
}

outcome evaluate(const std::string& convention, sys_days a, sys_days b, const std::string& rs, const std::string& re,
                 const std::string& termination)
{
    using snicholls::test::fixture_date;
    if (convention == "actual_360_inclusive") return two_dates<act_360_inclusive>(a, b);
    if (convention == "actual_365_fixed_no_leap") return two_dates<act_365_no_leap>(a, b);
    if (convention == "actual_366") return two_dates<act_366>(a, b);
    if (convention == "actual_366_inclusive") return two_dates<act_366_inclusive>(a, b);
    if (convention == "actual_365_25") return two_dates<act_365_25>(a, b);
    if (convention == "actual_365_25_inclusive") return two_dates<act_365_25_inclusive>(a, b);
    if (convention == "actual_364") return two_dates<act_364>(a, b);
    if (convention == "actual_actual_afb") return two_dates<act_act_afb>(a, b);
    if (convention == "thirty_360_usa") return two_dates<thirty_360_us>(a, b);
    if (convention == "thirty_360_italian") return two_dates<thirty_360_italian>(a, b);
    if (convention == "thirty_360_nasd") return two_dates<thirty_360_nasd>(a, b);
    if (convention == "thirty_365") return two_dates<thirty_365>(a, b);
    if (convention == "simple") return two_dates<simple_day_count>(a, b);
    if (convention == "one") return two_dates<one_day_count>(a, b);
    if (convention == "thirty_360_isda") {
        if (termination == "-") return two_dates<thirty_e_360_isda>(a, b);
        const sys_days t = fixture_date(termination);
        return {thirty_e_360_isda::day_count(a, b, t), snicholls::ok(thirty_e_360_isda::year_fraction(a, b, t))};
    }
    if (convention == "actual_365_fixed_canadian")
        return {act_365_canadian::day_count(a, b), act_365_canadian::year_fraction(a, b, fixture_date(rs), fixture_date(re))};
    if (convention == "actual_actual_isma") {
        // QuantLib without a reference period uses the two dates, earlier first
        const sys_days s = rs == "-" ? std::min(a, b) : fixture_date(rs), e = re == "-" ? std::max(a, b) : fixture_date(re);
        return {act_act_icma::day_count(a, b), act_act_icma::year_fraction(a, b, s, e)};
    }
    ADD_FAILURE() << "unknown convention " << convention;
    return {};
}

// QuantLib's fraction is one rounded division for the ACT and 30/360 ratios, so the exact fraction rounded once must
// equal it; Canadian, AFB, ICMA and Simple add two or more rounded terms, so they may differ by a few ulps
bool summed(const std::string& convention)
{
    return convention == "actual_365_fixed_canadian" || convention == "actual_actual_afb" || convention == "actual_actual_isma" ||
           convention == "simple";
}

TEST(FinanceDayCountQuantLib, EveryConventionAgreesRowByRow)
{
    const auto rows = snicholls::test::read_fixture("finance/day_count_quantlib.txt");
    std::map<std::string, int> seen, errors;
    double worst = 0;
    std::string worst_where;
    for (const auto& row : rows) {
        ASSERT_EQ(row.fields.size(), 8U) << "line " << row.line;
        const auto& f = row.fields;
        const sys_days a = snicholls::test::fixture_date(f[1]), b = snicholls::test::fixture_date(f[2]);
        const std::string where = "day_count_quantlib.txt:" + std::to_string(row.line) + " " + f[0] + " " + f[1] + " -> " + f[2] +
                                  " ref " + f[3] + " " + f[4] + " term " + f[5];
        const outcome got = evaluate(f[0], a, b, f[3], f[4], f[5]);
        EXPECT_EQ(got.days, std::stoll(f[6])) << where;
        ++seen[f[0]];
        if (f[7] == "E") {   // QuantLib throws: an invalid reference period, never a number
            ASSERT_FALSE(got.fraction.is_ok()) << where << ": " << got.fraction->to_double();
            EXPECT_EQ(got.fraction.unwrap_err_unchecked(), day_count_errc::invalid_reference_period) << where;
            ++errors[f[0]];
            continue;
        }
        ASSERT_TRUE(got.fraction.is_ok()) << where << ": " << static_cast<int>(got.fraction.unwrap_err_unchecked());
        const double oracle = std::stod(f[7]), ours = got.fraction->to_double();
        if (summed(f[0])) {
            EXPECT_NEAR(ours, oracle, 1e-15 * std::max(1.0, std::abs(oracle))) << where;
            if (std::abs(ours - oracle) > worst) {
                worst = std::abs(ours - oracle);
                worst_where = where;
            }
        } else {
            EXPECT_EQ(ours, oracle) << where;
        }
    }
    EXPECT_EQ(seen.size(), 17U);
    for (const auto& [name, n] : seen)
        EXPECT_EQ(n, 200) << name;
    // QuantLib throws on some reference periods of the two conventions that read one, and on nothing else
    EXPECT_GT(errors["actual_actual_isma"], 10);
    EXPECT_GT(errors["actual_365_fixed_canadian"], 10);
    EXPECT_EQ(errors.size(), 2U);
    std::printf("  worst |ours - QuantLib| over the summed conventions: %.3g (%s)\n", worst, worst_where.c_str());
}

std::vector<sys_days> coupon_dates(const std::string& list)
{
    std::vector<sys_days> out;
    for (std::size_t at = 0; at < list.size(); at += 11)
        out.push_back(snicholls::test::fixture_date(list.substr(at, 10)));
    return out;
}

TEST(FinanceDayCountQuantLib, ActActIcmaOverSchedulesWithStubs)
{
    const auto rows = snicholls::test::read_fixture("finance/day_count_icma_schedule.txt");
    std::size_t accepted = 0, rejected = 0, infinite = 0, exact = 0;
    double worst = 0, worst_ulps = 0;
    for (const auto& row : rows) {
        ASSERT_EQ(row.fields.size(), 4U) << "line " << row.line;
        const auto& f = row.fields;
        const sys_days a = snicholls::test::fixture_date(f[0]), b = snicholls::test::fixture_date(f[1]);
        const std::vector<sys_days> dates = coupon_dates(f[3]);
        const auto got = act_act_icma::year_fraction(dates, a, b);
        const std::string where = "day_count_icma_schedule.txt:" + std::to_string(row.line) + " " + f[0] + " -> " + f[1];
        if (f[2] == "E") {
            ASSERT_FALSE(got.is_ok()) << where;
            EXPECT_EQ(got.unwrap_err_unchecked(), day_count_errc::outside_schedule) << where;
            ++rejected;
            continue;
        }
        if (f[2] == "inf" || f[2] == "-inf") {   // a coupon period of 746 days or more: QuantLib divides by zero coupons a year
            ASSERT_FALSE(got.is_ok()) << where;
            EXPECT_EQ(got.unwrap_err_unchecked(), day_count_errc::invalid_reference_period) << where;
            ++infinite;
            continue;
        }
        ASSERT_TRUE(got.is_ok()) << where << ": " << static_cast<int>(got.unwrap_err_unchecked());
        // QuantLib adds one rounded double a coupon period; the exact sum rounded once is within that many ulps
        const double oracle = std::stod(f[2]), ours = got->to_double();
        const double ulps = std::abs(ours - oracle) / (std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(oracle)));
        EXPECT_LE(ulps, static_cast<double>(dates.size())) << where << ": " << ours << " against " << oracle;
        if (ulps > worst_ulps) {
            worst_ulps = ulps;
            worst = std::abs(ours - oracle);
        }
        exact += ours == oracle ? 1 : 0;
        ++accepted;
    }
    EXPECT_EQ(accepted + rejected + infinite, 300U);
    EXPECT_GT(accepted, 200U);
    EXPECT_GT(rejected, 5U);
    EXPECT_GT(infinite, 5U);
    std::printf("  %zu schedule rows, %zu bit for bit; worst |ours - QuantLib| %.3g (%.1f ulps); %zu rejected, %zu infinite\n", accepted,
                exact, worst, worst_ulps, rejected, infinite);
}

TEST(FinanceDayCountIcma, ScheduleFormMatchesTheReferencePeriodFormOnRegularCoupons)
{
    // semi-annual coupons on the 15th: each period's fraction is its days over twice the period's days
    const std::array<sys_days, 5> dates{day(2024, 1, 15), day(2024, 7, 15), day(2025, 1, 15), day(2025, 7, 15), day(2026, 1, 15)};
    for (int i = 0; i < 700; i += 9)
        for (int j = i; j < 700; j += 13) {
            const sys_days a = dates[0] + days(i), b = dates[0] + days(j);
            const std::size_t k = static_cast<std::size_t>(std::upper_bound(dates.begin(), dates.end(), a) - dates.begin()) - 1;
            EXPECT_EQ(*act_act_icma::year_fraction(dates, a, b), *act_act_icma::year_fraction(a, b, dates[k], dates[k + 1])) << i << ' ' << j;
            EXPECT_EQ(*act_act_icma::year_fraction(dates, b, a), -*act_act_icma::year_fraction(dates, a, b));
        }
    EXPECT_EQ(*act_act_icma::year_fraction(dates, dates[0], dates[4]), year_fraction(2, 1));
    EXPECT_EQ(act_act_icma::year_fraction(dates, day(2024, 1, 14), dates[1]).unwrap_err(), day_count_errc::outside_schedule);
    EXPECT_EQ(act_act_icma::year_fraction(dates, dates[1], day(2026, 1, 16)).unwrap_err(), day_count_errc::outside_schedule);
    EXPECT_EQ(act_act_icma::year_fraction(std::span<const sys_days>{}, dates[1], dates[2]).unwrap_err(), day_count_errc::outside_schedule);
    EXPECT_TRUE(act_act_icma::year_fraction(std::span<const sys_days>{}, dates[1], dates[1]).is_ok()) << "no days is zero";
    // a coupon period under 16 days counts against the year from its start
    const std::array<sys_days, 2> short_period{day(2024, 3, 1), day(2024, 3, 11)};
    EXPECT_EQ(*act_act_icma::year_fraction(short_period, short_period[0], short_period[1]), year_fraction(10, 365));
    // dates out of order where they overlap the period
    const std::array<sys_days, 4> disordered{day(2024, 1, 15), day(2025, 1, 15), day(2024, 7, 15), day(2026, 1, 15)};
    EXPECT_EQ(act_act_icma::year_fraction(disordered, day(2024, 2, 1), day(2025, 3, 1)).unwrap_err(), day_count_errc::outside_schedule);
}

TEST(FinanceDayCountIcma, CouponDatesOutOfOrderAreRefusedWhateverTheDates)
{
    // the dates' minimum and maximum would contain the period, and the sum of the overlapped pairs would be a number
    const std::array<sys_days, 3> unsorted{day(2024, 1, 1), day(2024, 7, 1), day(2024, 4, 1)};
    EXPECT_EQ(act_act_icma::year_fraction(unsorted, day(2024, 1, 1), day(2024, 6, 1)).unwrap_err(), day_count_errc::outside_schedule);
    EXPECT_EQ(act_act_icma::year_fraction(unsorted, day(2024, 6, 1), day(2024, 1, 1)).unwrap_err(), day_count_errc::outside_schedule);
    EXPECT_EQ(act_act_icma::year_fraction(unsorted, day(2024, 2, 1), day(2024, 2, 1)).unwrap_err(), day_count_errc::outside_schedule);
    EXPECT_EQ(act_act_icma::year_fraction(unsorted, day(2024, 4, 15), day(2024, 6, 1)).unwrap_err(), day_count_errc::outside_schedule);
    // sorted, the same dates are a schedule
    const std::array<sys_days, 3> sorted{day(2024, 1, 1), day(2024, 4, 1), day(2024, 7, 1)};
    EXPECT_TRUE(act_act_icma::year_fraction(sorted, day(2024, 1, 1), day(2024, 6, 1)).is_ok());
}

TEST(FinanceDayCountIcma, CouponPeriodsOf25MonthsOrMoreHaveNoCouponsAYear)
{
    // QuantLib: months = round(12 days / 365), coupons a year = round(12 / months); 745 days round to 24 months (one
    // coupon a year), 746 to 25 (none: QuantLib returns infinity)
    const sys_days start = day(2024, 1, 1);
    const std::array<sys_days, 2> two_years{start, start + days(745)};
    EXPECT_EQ(*act_act_icma::year_fraction(two_years, start, start + days(100)), year_fraction(100, 745));
    const std::array<sys_days, 2> too_long{start, start + days(746)};
    EXPECT_EQ(act_act_icma::year_fraction(too_long, start, start + days(100)).unwrap_err(), day_count_errc::invalid_reference_period);
}

TEST(FinanceDayCountIcma, WholeCouponPeriodsAddExactly)
{
    // 30 years of quarterly coupons on the 15th: periods of 89 to 92 days, every whole one a quarter, exactly
    const sys_days start = day(2000, 1, 15), ref_end = day(2000, 4, 15);
    for (int quarters = 1; quarters <= 120; ++quarters) {
        const sys_days end = sys_days{snicholls::add_months(year_month_day{start}, 3 * quarters)};
        EXPECT_EQ(*act_act_icma::year_fraction(start, end, start, ref_end), year_fraction(quarters, 4)) << quarters;
    }
}

TEST(FinanceDayCount, NewActualConventionsAreAntisymmetric)
{
    for (int i = 0; i < 1500; i += 17)
        for (int j = 0; j < 1500; j += 23) {
            const sys_days a = day(2023, 11, 3) + days(i), b = day(2023, 11, 3) + days(j);
            EXPECT_EQ(act_act_afb::year_fraction(a, b), -act_act_afb::year_fraction(b, a)) << i << ' ' << j;
            EXPECT_EQ(act_365_no_leap::year_fraction(a, b), -act_365_no_leap::year_fraction(b, a));
            EXPECT_EQ(act_365_25::year_fraction(a, b), -act_365_25::year_fraction(b, a));
        }
}

TEST(FinanceDayCount, ActActAfbCountsWholeYearsBackFromTheEnd)
{
    for (int y = 1901; y < 2300; y += 7) {
        EXPECT_EQ(act_act_afb::year_fraction(day(y, 3, 1), day(y + 5, 3, 1)), year_fraction(5, 1)) << y;
        if (!snicholls::is_leap_year(y)) {   // braces: EXPECT_* expands to an if/else (GCC -Wdangling-else)
            EXPECT_EQ(act_act_afb::year_fraction(day(y, 2, 28), day(y + 4, 2, 28)), year_fraction(4, 1)) << y;
        }
    }
    // QuantLib's rule: a year back that lands on 28 February of a leap year moves on to the 29th, so from a leap
    // year's 28 February four years count to its 29th, and the day before is a day of a 365-day year
    EXPECT_EQ(act_act_afb::year_fraction(day(2024, 2, 28), day(2028, 2, 28)), year_fraction(4 * 365 + 1, 365));
    // from 29 February 2024, a year later is 28 February 2025
    EXPECT_EQ(act_act_afb::year_fraction(day(2024, 2, 29), day(2025, 2, 28)), year_fraction(1, 1));
    EXPECT_EQ(act_act_afb::year_fraction(day(2024, 2, 29), day(2028, 2, 29)), year_fraction(4, 1));
}

} // namespace
