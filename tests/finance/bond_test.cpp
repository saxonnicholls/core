//
//  bond_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/finance/bond.hpp>: QuantLib 1.44's BondFunctions as the oracle
//  (tests/fixtures/finance/bond.txt, scripts/generate_pricing_fixtures.py): flow times from dated money flows, dirty
//  and clean price, accrued interest, Macaulay and modified duration, convexity, basis-point value, the yield back from
//  a price and the z-spread, in periodic and continuous compounding; duration and convexity three ways (closed form,
//  dual, central differences); the dual yield; the errors.
//

#include <snicholls/core/finance/bond.hpp>

#include <snicholls/core/finance/cash_flow.hpp>

#include "../support/fixture_file.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace {

namespace finance = snicholls::finance;
namespace m = snicholls::math;
using finance::compounding;
using finance::timed_flow;

// ---- At compile time: a two-year 5% semiannual bond -----------------------------------------------------------------
constexpr std::array<timed_flow<double>, 4> two_year{{{0.5, 2.5}, {1.0, 2.5}, {1.5, 2.5}, {2.0, 102.5}}};
static_assert(m::near(finance::price(two_year, 0.05), 100.0, 1e-14));   // at par at its coupon
static_assert(m::near(*finance::yield(two_year, 100.0), 0.05, 1e-13));
static_assert(m::near(finance::macaulay_duration(two_year, 0.05) / (1 + 0.05 / 2), finance::modified_duration(two_year, 0.05), 1e-14));
static_assert(m::near(finance::macaulay_duration(two_year, 0.04, compounding::continuous), finance::modified_duration(two_year, 0.04, compounding::continuous), 1e-14));
static_assert(finance::clean_price(101.0, 0.5) == 100.5 && finance::dirty_price(100.5, 0.5) == 101.0);
static_assert(finance::yield(std::array<timed_flow<double>, 0>{}, 100.0).unwrap_err_unchecked() == finance::bond_errc::no_flows);
static_assert(finance::yield(two_year, 200.0).is_ok() && !finance::yield(two_year, -1.0).is_ok());

constexpr snicholls::asset units = snicholls::checked_asset("XTS", 8);
snicholls::money amount(double x) { return snicholls::money::from_units(units, static_cast<std::uint64_t>(std::llround(std::fabs(x) * 1e8)), x < 0); }

struct bond_case {
    std::chrono::sys_days settle, last, next;
    double coupon = 0;
    int freq = 0;
    std::vector<finance::cash_flow> flows;
};

TEST(FinanceBondQuantLib, PricesDurationsYieldsAndSpreadsAgree)
{
    std::map<std::string, bond_case> bonds;
    int expects = 0, spreads = 0;
    for (const auto& row : snicholls::test::read_fixture("finance/bond.txt")) {
        const auto& f = row.fields;
        const auto d = [&](std::size_t i) { return std::stod(f.at(i)); };
        const std::string where = "line " + std::to_string(row.line);
        bond_case& b = bonds[f.at(1)];
        if (f[0] == "bond") {
            b.settle = snicholls::test::fixture_date(f.at(2));
            b.last = snicholls::test::fixture_date(f.at(3));
            b.next = snicholls::test::fixture_date(f.at(4));
            b.coupon = d(5);
            b.freq = std::stoi(f.at(6));
            continue;
        }
        if (f[0] == "flow") {
            b.flows.push_back({snicholls::test::fixture_date(f.at(2)), amount(d(3))});
            continue;
        }
        std::vector<timed_flow<double>> flows(b.flows.size());
        ASSERT_EQ(*finance::flow_times(b.flows, b.settle, finance::day_count_basis::thirty_360, std::span(flows)), flows.size());
        const double accrued = *finance::accrued_interest(b.coupon, b.last, b.next, b.settle, finance::day_count_basis::thirty_360);
        const auto rel = [&](double a, double e, double tol, const char* what) { EXPECT_NEAR(a, e, tol * std::max(1.0, std::fabs(e))) << where << " " << what; };
        if (f[0] == "expect") {
            const compounding c = f.at(2) == "periodic" ? compounding::periodic : compounding::continuous;
            const double y = d(3), dirty = finance::price(flows, y, c, b.freq);
            rel(dirty, d(4), 1e-12, "dirty");
            rel(finance::clean_price(dirty, accrued), d(5), 1e-12, "clean");
            rel(accrued, d(6), 1e-13, "accrued");
            if (!std::isnan(d(7)))
                rel(finance::macaulay_duration(flows, y, c, b.freq), d(7), 1e-12, "macaulay");
            const double modified = finance::modified_duration(flows, y, c, b.freq), conv = finance::convexity(flows, y, c, b.freq);
            rel(modified, d(8), 1e-12, "modified");
            rel(conv, d(9), 1e-11, "convexity");
            // QuantLib's basis-point value is the second-order Taylor step for +1bp: -D P dy + C P dy^2 / 2
            rel(-finance::dv01(flows, y, c, b.freq) + conv * dirty * 1e-8 / 2, d(10), 1e-11, "basis-point value");
            const auto back = finance::yield(flows, finance::dirty_price(d(5), accrued), c, b.freq);
            ASSERT_TRUE(back.is_ok()) << where;
            rel(*back, d(11), 1e-12, "yield");
            ++expects;
        } else if (f[0] == "zspread") {
            const double r = d(2);
            const auto curve = [r](double t) { return m::exp(-r * t); };
            const auto s = finance::z_spread(flows, finance::dirty_price(d(3), accrued), curve);
            ASSERT_TRUE(s.is_ok()) << where;
            rel(*s, d(4), 1e-11, "z-spread");
            rel(finance::price_on_curve(flows, curve, *s), d(3) + accrued, 1e-12, "price on curve");
            ++spreads;
        }
    }
    EXPECT_EQ(expects, 8);
    EXPECT_EQ(spreads, 4);
}

TEST(FinanceBondDuration, DurationAndConvexityAreTheDerivativesThreeWays)
{
    std::vector<timed_flow<double>> flows;
    for (int i = 1; i <= 20; ++i) flows.push_back({0.25 + 0.5 * (i - 1), i == 20 ? 102.0 : 2.0});
    for (const compounding c : {compounding::periodic, compounding::continuous, compounding::simple}) {
        const double y = 0.037;
        const auto p = [&](const auto& yy) { return finance::price(flows, yy, c, 2); };
        const double pv = p(y);
        // dual: first and second derivative in one pass
        const auto dp = p(m::dual<m::dual<double, 1>, 1>(m::dual<double, 1>(y, {1.0}), {m::dual<double, 1>(1.0)}));
        const double slope = dp.d[0].v, curve = dp.d[0].d[0];
        const double h = 1e-4, fd1 = (p(y + h) - p(y - h)) / (2 * h), fd2 = (p(y + h) - 2 * pv + p(y - h)) / (h * h);
        EXPECT_NEAR(finance::modified_duration(flows, y, c, 2), -slope / pv, 1e-13);
        EXPECT_NEAR(finance::convexity(flows, y, c, 2), curve / pv, 1e-12);
        EXPECT_NEAR(finance::modified_duration(flows, y, c, 2), -fd1 / pv, 1e-5);   // h^2 truncation
        EXPECT_NEAR(finance::convexity(flows, y, c, 2), fd2 / pv, 1e-4);
        EXPECT_NEAR(finance::dv01(flows, y, c, 2), -slope / 1e4, 1e-14);
    }
}

TEST(FinanceBondYield, ADualPriceGivesTheYieldsSensitivity)
{
    const double p = finance::price(two_year, 0.043);
    const auto y = finance::yield(two_year, m::variable<0, 1>(p));
    ASSERT_TRUE(y.is_ok());
    EXPECT_NEAR(y->v, 0.043, 1e-14);
    EXPECT_NEAR(y->d[0], -1 / (finance::modified_duration(two_year, 0.043) * p), 1e-15);
    EXPECT_EQ(finance::z_spread(std::vector<timed_flow<double>>{}, 1.0, [](double) { return 1.0; }).unwrap_err_unchecked(), finance::bond_errc::no_flows);
}

TEST(FinanceBondFlows, FlowTimesSkipsSettledFlowsAndStopsAtTheOutput)
{
    using namespace std::chrono;
    const sys_days settle = year{2026} / 3 / 1;
    const std::vector<finance::cash_flow> flows = {{year{2026} / 3 / 1, amount(2.5)}, {year{2026} / 9 / 1, amount(2.5)}, {year{2027} / 3 / 1, amount(102.5)}};
    std::array<timed_flow<double>, 3> out{};
    EXPECT_EQ(*finance::flow_times(flows, settle, finance::day_count_basis::thirty_360, std::span(out)), 2u);
    EXPECT_EQ(out[0], (timed_flow<double>{0.5, 2.5}));
    EXPECT_EQ(out[1], (timed_flow<double>{1.0, 102.5}));
    EXPECT_EQ(*finance::flow_times(flows, settle, finance::day_count_basis::thirty_360, std::span(out).first(1)), 1u);
    EXPECT_EQ(*finance::accrued_interest(2.5, year{2026} / 3 / 1, year{2026} / 9 / 1, sys_days{year{2026} / 6 / 1}, finance::day_count_basis::thirty_360), 1.25);
}

TEST(FinanceBondFlows, ABasisThatNeedsMoreThanTwoDatesIsAnErrorNotZeroTimes)
{
    using namespace std::chrono;
    const sys_days settle = year{2026} / 3 / 1;
    const std::vector<finance::cash_flow> flows = {{year{2026} / 9 / 1, amount(2.5)}, {year{2027} / 3 / 1, amount(102.5)}};
    std::array<timed_flow<double>, 2> out{{{-1.0, -1.0}, {-1.0, -1.0}}};
    EXPECT_EQ(finance::flow_times(flows, settle, finance::day_count_basis::act_act_icma, std::span(out)).unwrap_err(),
              finance::day_count_errc::needs_reference_period);
    EXPECT_EQ(finance::flow_times(flows, settle, finance::day_count_basis::act_365_canadian, std::span(out)).unwrap_err(),
              finance::day_count_errc::needs_reference_period);
    EXPECT_EQ(finance::flow_times(flows, settle, finance::day_count_basis::business_252, std::span(out)).unwrap_err(),
              finance::day_count_errc::needs_calendar);
    EXPECT_EQ(finance::flow_times(flows, settle, static_cast<finance::day_count_basis>(0), std::span(out)).unwrap_err(),
              finance::day_count_errc::not_a_basis);
    EXPECT_EQ(out[0], (timed_flow<double>{-1.0, -1.0})) << "nothing is written";
    EXPECT_EQ(finance::accrued_interest(2.5, year{2026} / 3 / 1, year{2026} / 9 / 1, sys_days{year{2026} / 6 / 1}, finance::day_count_basis::business_252)
                  .unwrap_err(),
              finance::day_count_errc::needs_calendar);
    EXPECT_EQ(finance::accrued_interest(2.5, year{2026} / 3 / 1, year{2026} / 3 / 1, sys_days{year{2026} / 3 / 1}, finance::day_count_basis::act_360)
                  .unwrap(),
              0.0) << "a period of no length accrues nothing";
}

TEST(FinanceBondAccrued, ActActIcmaAccruesAsQuantLibOnRegularCoupons)
{
    // QuantLib 1.44 FixedRateBond with ActualActual(ISMA, schedule): BondFunctions.accruedAmount per 100 at a settlement
    // inside the coupon period (tests/fixtures/finance/bond_accrued_icma.txt)
    std::size_t rows = 0;
    for (const auto& row : snicholls::test::read_fixture("finance/bond_accrued_icma.txt")) {
        ASSERT_EQ(row.fields.size(), 5U) << "line " << row.line;
        const auto& f = row.fields;
        const auto last = snicholls::test::fixture_date(f[0]), next = snicholls::test::fixture_date(f[1]);
        const auto settle = snicholls::test::fixture_date(f[2]);
        const double coupon = std::stod(f[3]), expected = std::stod(f[4]);
        const auto accrued = finance::accrued_interest(coupon, last, next, settle, finance::day_count_basis::act_act_icma);
        ASSERT_TRUE(accrued.is_ok()) << "line " << row.line;
        EXPECT_NEAR(*accrued, expected, 1e-13 * std::max(1.0, expected)) << "line " << row.line << ": " << f[0] << ' ' << f[1] << ' ' << f[2];
        EXPECT_GT(*accrued, 0.0) << "line " << row.line;
        // the same through the convention: the coupon times the days' share of its period
        const auto share = finance::act_act_icma::year_fraction(last, settle, last, next);
        const auto whole = finance::act_act_icma::year_fraction(last, next, last, next);
        EXPECT_NEAR(*accrued, coupon * share->to_double() / whole->to_double(), 1e-13 * std::max(1.0, expected));
        ++rows;
    }
    EXPECT_EQ(rows, 100U);
    // and ACT/365 Canadian through the same reference period: 60 days of a 181-day half year, both under 182 days, so
    // both ACT/365, and the accrued is 60/181 of the coupon
    using namespace std::chrono;
    EXPECT_DOUBLE_EQ(*finance::accrued_interest(2.5, year{2026} / 1 / 1, year{2026} / 7 / 1, sys_days{year{2026} / 3 / 2},
                                                finance::day_count_basis::act_365_canadian),
                     2.5 * (60.0 / 181.0));
}

} // namespace
