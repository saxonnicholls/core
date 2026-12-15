//
//  business_252_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/finance/business_252.hpp>: a Brazilian deposit's accrual over February 2026, whose
//  Carnival Monday and Tuesday are not business days, under BUS/252 with Brazil's settlement calendar; the same
//  period over the weekend calendar; the convention through the concept. Exits non-zero if a count is not the one
//  the calendar gives.
//

#include <snicholls/core/finance/business_252.hpp>
#include <snicholls/core/finance/holiday_calendars.hpp>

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
long long days_of(const C& c, std::chrono::sys_days a, std::chrono::sys_days b)
{
    return static_cast<long long>(c.day_count(a, b));
}
} // namespace

int main()
{
    std::printf("snicholls-core business_252 demo\n");
    using namespace std::chrono;
    using namespace snicholls::finance;

    //! [business_252]
    // a deposit from Monday 2 February to Monday 2 March 2026: 20 weekdays, less Carnival (16 and 17 February)
    constexpr business_252 cdi{brazil_settlement{}};
    const sys_days from = sys_days{2026y / February / 2d}, to = sys_days{2026y / March / 2d};
    const auto business_days = cdi.day_count(from, to);       // 18
    const year_fraction accrual = cdi.year_fraction(from, to);  // 18/252 = 1/14, exactly
    //! [business_252]

    std::printf("  %.*s over %.*s: %lld business days, %lld/%lld of a year\n", static_cast<int>(cdi.name().size()), cdi.name().data(),
                static_cast<int>(brazil_settlement::name().size()), brazil_settlement::name().data(), static_cast<long long>(business_days),
                static_cast<long long>(accrual.numerator()), static_cast<long long>(accrual.denominator()));
    check(business_days == 18 && accrual == year_fraction{1, 14}, "February 2026 has 18 Brazilian business days");
    const business_252<weekend_calendar> weekdays{};
    check(days_of(weekdays, from, to) == 20, "over the weekend calendar, 20");
    check(cdi.day_count(to, from) == -18 && cdi.year_fraction(to, from) == year_fraction{-1, 14}, "a reversed period counts negative");
    check(cdi.day_count(from, from) == 0, "a period of no days is zero");
    static_assert(business_252<weekend_calendar>{}.year_fraction(sys_days{2024y / January / 1d}, sys_days{2024y / January / 8d}) ==
                  year_fraction{5, 252});
    check(business_252<us_nyse>::name() == "BUS/252", "the name");
    return failures == 0 ? 0 : 1;
}
