//
//  holiday_calendars_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/finance/holiday_calendars.hpp>: the 2027 holidays of the New York Stock Exchange, TARGET,
//  London and Tokyo; every market's name and its number of weekday holidays in 2027; a payment date rolled over
//  New York and TARGET together; the interbank market's working weekend. Exits non-zero if a date is not the one
//  QuantLib's rules give.
//

#include <snicholls/core/finance/business_day.hpp>
#include <snicholls/core/finance/holiday_calendars.hpp>

#include <chrono>
#include <cstdio>
#include <string_view>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what)
{
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}
void print_day(std::chrono::sys_days d)
{
    const std::chrono::year_month_day ymd{d};
    std::printf(" %d-%02u-%02u", static_cast<int>(ymd.year()), static_cast<unsigned>(ymd.month()), static_cast<unsigned>(ymd.day()));
}

constexpr std::chrono::sys_days first_2027{std::chrono::year{2027} / std::chrono::January / 1};
constexpr std::chrono::sys_days last_2027{std::chrono::year{2027} / std::chrono::December / 31};

template <typename Calendar>
std::size_t count_2027()
{
    const auto list = snicholls::finance::holidays_between(first_2027, last_2027, Calendar{});
    std::printf("  %-32.*s %2zu\n", static_cast<int>(Calendar::name().size()), Calendar::name().data(), list.size());
    return list.size();
}

template <typename... Calendars>
std::size_t count_all()
{
    return (count_2027<Calendars>() + ...);
}
} // namespace

int main()
{
    std::printf("snicholls-core holiday_calendars demo\n");
    using namespace std::chrono;
    using namespace snicholls::finance;

    //! [holiday_calendars]
    // a market is a type: it works with every operation of business_day.hpp, at compile time too
    static_assert(!us_nyse::is_business_day(sys_days{2026y / November / 26d}));   // Thanksgiving
    static_assert(!target::is_business_day(sys_days{2027y / March / 26d}));       // Good Friday
    static_assert(easter_sunday(2027) == sys_days{2027y / March / 28d});

    const std::vector<sys_days> nyse = holidays_between(first_2027, last_2027, us_nyse{});
    // a payment that needs New York and the euro open: Good Friday and Easter Monday 2027 are skipped
    const joint_calendar new_york_and_target{us_nyse{}, target{}};
    const auto pay = adjust(sys_days{2027y / March / 26d}, business_day_convention::following, new_york_and_target);   // 30 March
    //! [holiday_calendars]

    std::printf("  2027 holidays (weekdays):\n");
    const auto show = [](const char* who, const std::vector<sys_days>& days) {
        std::printf("  %-10s", who);
        for (const sys_days d : days)
            print_day(d);
        std::printf("\n");
    };
    show("NYSE", nyse);
    show("TARGET", holidays_between(first_2027, last_2027, target{}));
    show("London", holidays_between(first_2027, last_2027, uk_exchange{}));
    show("Tokyo", holidays_between(first_2027, last_2027, japan{}));
    show("KRX", holidays_between(first_2027, last_2027, south_korea_krx{}));

    std::printf("  every market, weekday holidays in 2027:\n");
    const std::size_t total =
        count_all<us_settlement, us_nyse, us_government_bond, us_sofr, us_federal_reserve, uk_settlement, uk_exchange, uk_metals, target,
                  south_korea_settlement, south_korea_krx, germany_settlement, germany_frankfurt_stock_exchange, germany_xetra,
                  germany_eurex, germany_euwax, switzerland, canada_settlement, canada_tsx, australia_settlement, australia_asx,
                  brazil_settlement, brazil_exchange, japan, hong_kong, singapore, china_sse, china_ib, null_calendar>();

    check(nyse.size() == 10, "the NYSE closes on ten weekdays in 2027");
    check(nyse.front() == sys_days{2027y / January / 1d} && nyse.back() == sys_days{2027y / December / 24d},
          "New Year's Day, and Christmas (a Saturday) observed on Friday 24 December");
    check(pay && *pay == sys_days{2027y / March / 30d}, "New York and TARGET together roll Good Friday to 30 March");
    check(holidays_between(first_2027, last_2027, target{}).size() == 3, "TARGET: 1 January, Good Friday, Easter Monday");
    check(!japan::is_business_day(sys_days{2027y / March / 22d}), "Tokyo: the equinox on Sunday 21 March is observed on the 22nd");
    check(china_ib::is_business_day(sys_days{2024y / February / 4d}) && !china_sse::is_business_day(sys_days{2024y / February / 4d}),
          "Sunday 2024-02-04 is a working day of the interbank market only");
    check(null_calendar::is_business_day(sys_days{2027y / January / 2d}), "the null calendar opens on Saturdays");
    // Hong Kong and China show only their rule-based holidays in 2027: QuantLib 1.44's tables for them end in 2026
    check(total == 231, "231 weekday holidays across the 29 markets in 2027 (QuantLib 1.44 lists the same)");
    return failures == 0 ? 0 : 1;
}
