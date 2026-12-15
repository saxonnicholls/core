//
//  day_count_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/finance/day_count.hpp>: one period under each convention, with the days each counts and
//  its exact year fraction; a bond's coupons under ACT/ACT ICMA and 30/360 US; ACT/365 Canadian, the inclusive counts
//  and a basis with its reference period. Exits non-zero if a value is not the one the convention defines.
//

#include <snicholls/core/finance/day_count.hpp>

#include <chrono>
#include <cstdio>

namespace {
int failures = 0;
void check(bool ok, const char* what)
{
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

template <snicholls::day_count_convention C>
void show(C c, std::chrono::sys_days a, std::chrono::sys_days b)
{
    const auto f = c.year_fraction(a, b);
    std::printf("  %-16.*s %4lld days  %lld/%lld = %.12f\n", static_cast<int>(c.name().size()), c.name().data(),
                static_cast<long long>(c.day_count(a, b)), static_cast<long long>(f.numerator()),
                static_cast<long long>(f.denominator()), f.to_double());
}
} // namespace

int main()
{
    std::printf("snicholls-core day_count demo\n");
    using namespace std::chrono;
    using namespace snicholls::finance;

    //! [day_count]
    const sys_days start = sys_days{2023y / December / 31d}, end = sys_days{2024y / March / 31d};
    constexpr year_fraction money_market = act_360::year_fraction(sys_days{2024y / January / 2d}, sys_days{2024y / April / 2d});
    static_assert(money_market == year_fraction{91, 360});

    const auto bond = thirty_360::day_count(start, end);        // 31st -> 30th at both ends: 90 days
    const auto euro = thirty_e_360::day_count(start, end);      // 90 days
    const auto isda = act_act_isda::year_fraction(start, end);  // 1/365 + 90/366, exactly
    //! [day_count]

    show(act_360{}, start, end);
    show(act_365_fixed{}, start, end);
    show(thirty_360{}, start, end);
    show(thirty_e_360{}, start, end);
    show(act_act_isda{}, start, end);
    show(act_360_inclusive{}, start, end);
    show(act_365_no_leap{}, start, end);
    show(act_366{}, start, end);
    show(act_366_inclusive{}, start, end);
    show(act_365_25{}, start, end);
    show(act_365_25_inclusive{}, start, end);
    show(act_364{}, start, end);
    show(act_act_afb{}, start, end);
    show(thirty_360_us{}, start, end);
    show(thirty_360_italian{}, start, end);
    show(thirty_e_360_isda{}, start, end);
    show(thirty_360_nasd{}, start, end);
    show(thirty_365{}, start, end);
    show(simple_day_count{}, start, end);
    show(one_day_count{}, start, end);
    const sys_days mid = sys_days{2024y / January / 15d};
    show(thirty_360{}, mid, end);
    show(thirty_e_360{}, mid, end);

    check(bond == 90 && euro == 90, "30/360 and 30E/360 count 90 days from 31 December to 31 March");
    check(thirty_360::day_count(mid, end) == 76 && thirty_e_360::day_count(mid, end) == 75,
          "from the 15th, 30/360 keeps an end on the 31st and 30E/360 does not");
    check(isda == year_fraction{366 + 90 * 365, 133590}, "ACT/ACT ISDA splits the period at the year end");
    check(act_365_fixed::year_fraction(start, end) == year_fraction{91, 365}, "ACT/365F: 91 actual days over 365");
    check(act_360::day_count(end, start) == -91, "a reversed period counts negative");

    //! [basis]
    const day_count_basis named = day_count_basis::act_act_isda;   // as a repo's terms carry it
    const auto accrued = accrual_fraction(named, start, end);   // a result: some bases need more than two dates
    const auto needs_more = accrual_fraction(day_count_basis::act_act_icma, start, end);
    //! [basis]
    check(accrued.is_ok() && *accrued == isda, "a day_count_basis gives its convention's fraction");
    check(needs_more.unwrap_err_unchecked() == day_count_errc::needs_reference_period,
          "ACT/ACT ICMA by a basis with two dates is an error, not zero");
    check(accrual_fraction(day_count_basis::business_252, start, end).unwrap_err_unchecked() == day_count_errc::needs_calendar,
          "BUS/252 by a basis needs its calendar (finance/business_252.hpp)");
    check(!is_day_count_basis(static_cast<day_count_basis>(0)) && is_day_count_basis(day_count_basis::business_252) &&
              accrual_fraction(static_cast<day_count_basis>(0), start, end).unwrap_err_unchecked() == day_count_errc::not_a_basis,
          "a value that is no enumerator is refused");
    for (const auto b : {day_count_basis::act_360, day_count_basis::act_365_fixed, day_count_basis::thirty_360,
                         day_count_basis::thirty_e_360})
        std::printf("  basis %d: %.10f\n", static_cast<int>(b), accrual_fraction(b, start, end)->to_double());

    //! [icma]
    // a semi-annual bond paying on 15 May and 15 November, bought on 1 August 2024: accrued interest per unit coupon
    const sys_days last_coupon = sys_days{2024y / May / 15d}, next_coupon = sys_days{2024y / November / 15d};
    const sys_days settle = sys_days{2024y / August / 1d};
    const auto icma = act_act_icma::year_fraction(last_coupon, settle, last_coupon, next_coupon);   // 78 of 184 days, half a year
    // a long first coupon: issued 1 March 2024, first paying 15 November, quasi-coupon dates 15 November 2023 and 15 May 2024
    const sys_days coupons[] = {sys_days{2023y / November / 15d}, sys_days{2024y / May / 15d}, sys_days{2024y / November / 15d}};
    const auto long_first = act_act_icma::year_fraction(coupons, sys_days{2024y / March / 1d}, settle);
    // 30/360 US: from one February end to the next is a year, both ends counting as the 30th
    const auto us = thirty_360_us::year_fraction(sys_days{2023y / February / 28d}, sys_days{2024y / February / 29d});
    //! [icma]
    std::printf("  ACT/ACT ICMA  15 May -> 1 Aug 2024 in a half-year coupon: %lld/%lld\n", static_cast<long long>(icma->numerator()),
                static_cast<long long>(icma->denominator()));
    std::printf("  ACT/ACT ICMA  long first coupon 1 Mar -> 1 Aug 2024: %lld/%lld = %.12f\n", static_cast<long long>(long_first->numerator()),
                static_cast<long long>(long_first->denominator()), long_first->to_double());
    std::printf("  30/360 US     28 Feb 2023 -> 29 Feb 2024: %lld/%lld\n", static_cast<long long>(us.numerator()),
                static_cast<long long>(us.denominator()));
    check(icma.is_ok() && *icma == year_fraction{78, 2 * 184}, "ACT/ACT ICMA: 78 days of a 184-day half-year period");
    check(long_first.is_ok() && *long_first == year_fraction{75 * 184 + 78 * 182, 2 * 182 * 184},
          "ACT/ACT ICMA: a long first coupon counts each part against its own quasi-coupon period");
    check(us == year_fraction{1, 1}, "30/360 US: 28 February 2023 to 29 February 2024 is one year");
    check(thirty_360::year_fraction(sys_days{2023y / February / 28d}, sys_days{2024y / February / 29d}) == year_fraction{361, 360},
          "30/360 Bond Basis has no end-of-February rule: 361 days");
    check(!act_act_icma::year_fraction(settle, next_coupon, next_coupon, last_coupon).is_ok(), "a reversed reference period is an error");
    const sys_days unsorted[] = {sys_days{2024y / January / 1d}, sys_days{2024y / July / 1d}, sys_days{2024y / April / 1d}};
    check(act_act_icma::year_fraction(unsorted, sys_days{2024y / January / 1d}, sys_days{2024y / March / 1d}).unwrap_err_unchecked() ==
              day_count_errc::outside_schedule,
          "coupon dates out of order are refused");

    //! [more]
    // ACT/365 Canadian: a semi-annual coupon period; under 182 days it is ACT/365, a whole period is exactly 1/2
    const sys_days jan = sys_days{2024y / January / 1d}, jul = sys_days{2024y / July / 1d};
    const auto canadian_part = act_365_canadian::year_fraction(jan, sys_days{2024y / March / 1d}, jan, jul);   // 60/365
    const auto canadian_whole = act_365_canadian::year_fraction(jan, jul, jan, jul);                           // 1/2
    // the inclusive counts take the last day too: 2024 from 1 January to 31 December is 366 days
    constexpr year_fraction leap_year = act_366_inclusive::year_fraction(sys_days{2024y / January / 1d}, sys_days{2024y / December / 31d});
    constexpr year_fraction quarter = act_365_25_inclusive::year_fraction(sys_days{2024y / January / 1d}, sys_days{2024y / March / 31d});
    // any basis with its reference period: ICMA, Canadian and every two-date convention
    const auto by_basis = accrual_fraction(day_count_basis::act_act_icma, last_coupon, settle, last_coupon, next_coupon);
    const auto two_date = accrual_fraction(day_count_basis::act_360, last_coupon, settle, last_coupon, next_coupon);
    //! [more]
    static_assert(leap_year == year_fraction{1, 1} && quarter == year_fraction{4 * 91, 1461});
    std::printf("  ACT/365 Canadian  1 Jan -> 1 Mar 2024 in a half-year period: %lld/%lld; the whole period %lld/%lld\n",
                static_cast<long long>(canadian_part->numerator()), static_cast<long long>(canadian_part->denominator()),
                static_cast<long long>(canadian_whole->numerator()), static_cast<long long>(canadian_whole->denominator()));
    check(*canadian_part == year_fraction{60, 365} && *canadian_whole == year_fraction{1, 2}, "ACT/365 Canadian");
    check(act_365_canadian::year_fraction(jan, jul, jan, sys_days{2024y / January / 5d}).unwrap_err_unchecked() ==
              day_count_errc::invalid_reference_period,
          "ACT/365 Canadian refuses a reference period that rounds to no month");
    check(act_366_inclusive::day_count(jan, jan) == 1 && act_365_25_inclusive::day_count(jan, jan) == 1, "an inclusive count of no days is one");
    check(by_basis.is_ok() && *by_basis == *icma, "the five-argument accrual_fraction serves ACT/ACT ICMA");
    check(two_date.is_ok() && *two_date == act_360::year_fraction(last_coupon, settle), "and ignores the period for a two-date convention");
    check(accrual_fraction(day_count_basis::business_252, jan, jul, jan, jul).unwrap_err_unchecked() == day_count_errc::needs_calendar,
          "but not BUS/252");
    return failures == 0 ? 0 : 1;
}
