//
//  waterfall_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The sourcing waterfall's behaviour, generalised: single tier, cheapest first against the written order, ties by
//  preference, spill with an exact blended cost, guards with reasons, caps named when they bind, shortfalls, invalid
//  needs, partial fills re-planned, failures spilling, nesting, every exhausted policy and stop rule, the run-time
//  list, contract violations, and plans the compiler checks.
//

#include <snicholls/core/waterfall.hpp>
#include <snicholls/core/acout.hpp>
#include <snicholls/core/backoff.hpp>
#include <snicholls/core/money/iso4217.hpp>
#include <snicholls/core/money/money.hpp>
#include <snicholls/core/uint256.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace snicholls;
using namespace snicholls::wf;
using finance::ratio;

enum class venue_error { down, closed };

struct venue {
    std::int64_t available = 0;   // what it really has
    std::int64_t quote = 0;       // what it says it has
    std::int64_t cost_bps = 0;
    bool open = true;
    int failures = 0;             // calls that fail before it works
    bool undo_fails = false;
};

struct book {
    book(std::vector<venue> v) : venues(std::move(v)) {}   // NOLINT: built from a braced list of venues
    std::vector<venue> venues;
    std::vector<std::string> calls;   // every action and undo, in order
};

using fill_result = result<wf::fill<std::int64_t, int>, venue_error>;

// A tier over venue i: guard = open, cap = quote, cost = cost_bps, action = take what is available.
constexpr auto venue_tier(std::string_view name, std::size_t i)
{
    return tier(name)
        .when(named("closed", [i](const book& b) { return b.venues[i].open; }))
        .cap([i](const book& b) { return b.venues[i].quote; })
        .cost([i](const book& b) { return ratio{b.venues[i].cost_bps, 10'000}; })
        .take([i, name](const std::int64_t& q, book& b) -> fill_result {
            venue& v = b.venues[i];
            b.calls.push_back(std::string(name));
            if (v.failures > 0) {
                --v.failures;
                return err(venue_error::down);
            }
            const std::int64_t got = q < v.available ? q : v.available;
            v.available -= got;
            v.quote = v.available;
            return ok(wf::fill<std::int64_t, int>{got, static_cast<int>(i)});
        })
        .undo([i, name](const wf::fill<std::int64_t, int>& f, book& b) -> result<void, venue_error> {
            b.calls.push_back("undo " + std::string(name));
            if (b.venues[i].undo_fails)
                return err(venue_error::closed);
            b.venues[i].available += f.quantity;
            return ok();
        });
}

venue quoted(std::int64_t available, std::int64_t quote, std::int64_t cost_bps)
{
    venue v;
    v.available = available;
    v.quote = quote;
    v.cost_bps = cost_bps;
    return v;
}
venue at(std::int64_t available, std::int64_t cost_bps) { return quoted(available, available, cost_bps); }

const auto three = waterfall(venue_tier("a", 0), venue_tier("b", 1), venue_tier("c", 2));

// ---- a plan the compiler checks -------------------------------------------------------------------------------

struct quotes {
    std::int64_t treasury, deposit, morpho, okx;
    bool okx_wired;
};

constexpr auto ladder = waterfall(
    tier("treasury").cap([](const quotes& q) { return q.treasury; }).cost([](const quotes&) { return 3; }),
    tier("deposit").cap([](const quotes& q) { return q.deposit; }).cost([](const quotes&) { return 3; }),
    tier("morpho").cap([](const quotes& q) { return q.morpho; }).cost([](const quotes&) { return 1; }),
    tier("okx").when(named("OKX adapter not wired", [](const quotes& q) { return q.okx_wired; }))
        .cap([](const quotes& q) { return q.okx; }).cost([](const quotes&) { return 9; }))
    .order_by(cost, then_written_order);

constexpr quotes q{.treasury = 100'000, .deposit = 100'000, .morpho = 50'000, .okx = 500'000, .okx_wired = false};
constexpr auto planned = [] { return ladder.plan(std::int64_t{200'000}, q); };

static_assert(planned().complete() && planned().status == outcome_status::complete);
static_assert(planned().steps[0].name == "morpho" && planned().steps[1].name == "treasury" && planned().steps[2].name == "deposit");
static_assert(planned().from("morpho") == 50'000 && planned().from("treasury") == 100'000 && planned().from("deposit") == 50'000);
static_assert(*planned().blended(cost) == ratio{250, 100});   // (50k*1 + 100k*3 + 50k*3) / 200k
static_assert(planned().steps[3].status == step_status::not_reached);
static_assert(ladder.plan(std::int64_t{800'000}, q).filled == 250'000);   // okx refused: short
static_assert(ladder.plan(std::int64_t{800'000}, q).steps[3].status == step_status::refused);
static_assert(ladder.plan(std::int64_t{0}, q).status == outcome_status::invalid_need);
static_assert(ladder.plan(std::int64_t{-5}, q).status == outcome_status::invalid_need);
static_assert(ladder.otherwise(all_or_nothing).plan(std::int64_t{800'000}, q).status == outcome_status::undone);
static_assert(ladder.otherwise(fail_with(1)).plan(std::int64_t{800'000}, q).status == outcome_status::failed);
static_assert(ladder.otherwise(at_least(std::int64_t{250'000})).plan(std::int64_t{800'000}, q).ok());
static_assert(ladder.until(first_success).plan(std::int64_t{200'000}, q).filled == 50'000);

// The quantities: exact types only.
static_assert(quantity<int> && quantity<std::int64_t> && quantity<std::uint64_t> && quantity<uint256>);
static_assert(quantity<money> && quantity<money_of<currency::USD>>);
static_assert(!quantity<double> && !quantity<float> && !quantity<bool>);

// Uniform outcome layout: the tuple form's steps are an array of the leaf count.
static_assert(std::tuple_size_v<decltype(planned().steps)> == 4);

// ---- the sourcing behaviours ----------------------------------------------------------------------------------

TEST(WaterfallRun, SingleTierFillsInFull)
{
    book b{{at(250'000, 300)}};
    const auto out = waterfall(venue_tier("treasury", 0))(std::int64_t{250'000}, b);
    EXPECT_TRUE(out.complete());
    EXPECT_EQ(out.status, outcome_status::complete);
    EXPECT_EQ(out.filled, 250'000);
    EXPECT_EQ(out.remaining, 0);
    ASSERT_EQ(out.steps.size(), 1u);
    EXPECT_EQ(out.steps[0].status, step_status::taken);
    EXPECT_EQ(*out.steps[0].detail, 0);
    EXPECT_EQ(*out.blended(cost), (ratio{300, 10'000}));
    EXPECT_TRUE(out.shortfall_reason().empty());
}

TEST(WaterfallOrder, CheapestFirstAgainstWrittenOrder)
{
    book b{{at(100'000, 500), at(100'000, 380)}};
    book c = b;
    const auto written = waterfall(venue_tier("treasury", 0), venue_tier("morpho", 1))(std::int64_t{50'000}, b);
    EXPECT_EQ(written.from("treasury"), 50'000);
    EXPECT_EQ(written.find("morpho")->status, step_status::not_reached);
    const auto cheapest =
        waterfall(venue_tier("treasury", 0), venue_tier("morpho", 1)).order_by(cost, then_written_order)(std::int64_t{50'000}, c);
    EXPECT_EQ(cheapest.from("morpho"), 50'000);
    EXPECT_EQ(cheapest.steps[0].name, "morpho");
    EXPECT_EQ(*cheapest.blended(cost), (ratio{380, 10'000}));
}

TEST(WaterfallOrder, TieBrokenByPreference)
{
    book b{{at(100'000, 300), at(100'000, 300), at(100'000, 300)}};
    const auto out = waterfall(venue_tier("deposit", 0), venue_tier("treasury", 1), venue_tier("morpho", 2))
                         .order_by(cost, then_written_order)(std::int64_t{10'000}, b);
    EXPECT_EQ(out.steps[0].name, "deposit");
    EXPECT_EQ(out.from("deposit"), 10'000);
}

TEST(WaterfallRun, SpillsAcrossThreeTiersWithAnExactBlendedCost)
{
    book b{{at(100'000, 300), at(100'000, 350), at(500'000, 450)}};
    const auto out = three(std::int64_t{250'000}, b);
    EXPECT_TRUE(out.complete());
    EXPECT_EQ(out.from("a"), 100'000);
    EXPECT_EQ(out.from("b"), 100'000);
    EXPECT_EQ(out.from("c"), 50'000);
    // (100k*300 + 100k*350 + 50k*450) / 250k = 350 bps
    EXPECT_EQ(*out.blended(cost), (ratio{350, 10'000}));
    // A price from the detail instead: the venue index as the price
    EXPECT_EQ(*out.blended([](const auto& s) { return ratio{*s.detail, 1}; }), (ratio{100'000 * 0 + 100'000 * 1 + 50'000 * 2, 250'000}));
    EXPECT_EQ(b.calls, (std::vector<std::string>{"a", "b", "c"}));
}

TEST(WaterfallGuard, RefusesWithItsReason)
{
    book b{{at(10, 1), at(10, 1)}};
    b.venues[0].open = false;
    const auto out = waterfall(venue_tier("okx", 0), venue_tier("morpho", 1))(std::int64_t{5}, b);
    EXPECT_EQ(out.find("okx")->status, step_status::refused);
    EXPECT_EQ(out.find("okx")->reason, "closed");
    ASSERT_EQ(out.excluded().size(), 1u);
    EXPECT_EQ(out.excluded()[0]->name, "okx");
    EXPECT_EQ(out.from("morpho"), 5);
    EXPECT_EQ(b.calls, std::vector<std::string>{"morpho"});   // the refused tier's action is never called
}

TEST(WaterfallGuard, CombinesWithFsmAlgebraAndKeepsReasons)
{
    struct ctx {
        bool open, hours;
        int off_peg;
    };
    const auto within_peg = [](const ctx& c) -> result<void, std::string> {
        if (c.off_peg < 50)
            return ok();
        return err("pool " + std::to_string(c.off_peg) + " bps off peg");
    };
    const auto open = named("product closed", [](const ctx& c) { return c.open; });
    const auto hours = named("outside hours", [](const ctx& c) { return c.hours; });
    const auto weekend = named("weekend", [](const ctx& c) { return !c.hours; });
    const auto w = waterfall(tier("and").when(open && hours).cap([](const ctx&) { return 1; }),
                             tier("or").when(open || hours).cap([](const ctx&) { return 1; }),
                             tier("not").when(!weekend).cap([](const ctx&) { return 1; }),
                             tier("peg").when(within_peg).when(open).cap([](const ctx&) { return 1; }),
                             tier("plain").when([](const ctx& c) { return c.open; }).cap([](const ctx&) { return 1; }))
                       .until(every_tier);
    const auto closed = w.plan(5, ctx{false, false, 100});
    EXPECT_EQ(closed.find("and")->reason, "product closed");
    EXPECT_EQ(closed.find("or")->reason, "product closed; outside hours");
    EXPECT_EQ(closed.find("not")->reason, "weekend");
    EXPECT_EQ(closed.find("peg")->reason, "pool 100 bps off peg");
    EXPECT_EQ(closed.find("plain")->reason, "guard refused");
    EXPECT_EQ(closed.excluded().size(), 5u);
    const auto peg_ok = w.plan(5, ctx{false, true, 10});
    EXPECT_EQ(peg_ok.find("and")->reason, "product closed");
    EXPECT_EQ(peg_ok.find("or")->status, step_status::taken);
    EXPECT_EQ(peg_ok.find("not")->status, step_status::taken);
    EXPECT_EQ(peg_ok.find("peg")->reason, "product closed");   // the second when is && with the first
    EXPECT_EQ(peg_ok.filled, 2);
}

TEST(WaterfallCap, ZeroCapacityReportsWhichCapWasZero)
{
    struct ctx {
        std::int64_t depth, balance;
    };
    const auto w = waterfall(tier("lp").cap(named("depth fraction", [](const ctx& c) { return c.depth / 5; }),
                                            [](const ctx& c) { return c.balance; }),
                             tier("other").cap([](const ctx&) { return 7; }));
    const auto by_name = w.plan(std::int64_t{10}, ctx{0, 100});
    EXPECT_EQ(by_name.find("lp")->status, step_status::empty);
    EXPECT_EQ(by_name.find("lp")->binding_cap, "depth fraction");
    EXPECT_EQ(by_name.find("lp")->cap_index, 1u);
    EXPECT_EQ(by_name.find("lp")->reason, "depth fraction is zero");
    const auto by_place = w.plan(std::int64_t{10}, ctx{100, 0});
    EXPECT_EQ(by_place.find("lp")->cap_index, 2u);
    EXPECT_EQ(by_place.find("lp")->reason, "cap 2 is zero");
    EXPECT_EQ(by_place.excluded().size(), 1u);
    const auto negative = w.plan(std::int64_t{10}, ctx{100, -40});   // a negative cap is zero
    EXPECT_EQ(negative.find("lp")->status, step_status::empty);
}

TEST(WaterfallCap, TightestOfThreeBindsAndIsNamed)
{
    struct pool {
        std::int64_t band, depth, balance;
    };
    const auto w = waterfall(tier("uniswap").cap(named("peg band", [](const pool& p) { return p.band; }),
                                                 named("depth fraction", [](const pool& p) { return p.depth / 5; }),
                                                 named("LP balance", [](const pool& p) { return p.balance; })));
    const auto band = w.plan(std::int64_t{200'000}, pool{50'000, 1'000'000, 300'000});
    EXPECT_EQ(band.filled, 50'000);
    EXPECT_EQ(band.steps[0].binding_cap, "peg band");
    EXPECT_EQ(band.steps[0].cap_index, 1u);
    const auto depth = w.plan(std::int64_t{200'000}, pool{500'000, 100'000, 300'000});
    EXPECT_EQ(depth.steps[0].binding_cap, "depth fraction");
    EXPECT_EQ(depth.filled, 20'000);
    const auto balance = w.plan(std::int64_t{200'000}, pool{500'000, 10'000'000, 1'000});
    EXPECT_EQ(balance.steps[0].binding_cap, "LP balance");
    const auto need = w.plan(std::int64_t{10}, pool{500'000, 10'000'000, 1'000});
    EXPECT_EQ(need.steps[0].cap_index, 0u);   // the need itself bound
    EXPECT_TRUE(need.steps[0].binding_cap.empty());
}

TEST(WaterfallShortfall, ReportsWhatWasShortAndWhy)
{
    book b{{at(30'000, 1), at(40'000, 2), at(0, 3)}};
    b.venues[2].quote = 10;   // quotes 10, has nothing
    const auto out = three(std::int64_t{100'000}, b);
    EXPECT_FALSE(out.complete());
    EXPECT_EQ(out.status, outcome_status::partial);
    EXPECT_TRUE(out.ok());
    EXPECT_EQ(out.filled, 70'000);
    EXPECT_EQ(out.remaining, 30'000);
    EXPECT_EQ(out.from("a") + out.from("b"), 70'000);
    EXPECT_EQ(out.shortfall_reason(), "short by 30000 of 100000: c partial (0 of 10)");
}

TEST(WaterfallNeed, InvalidNeedIsRefusedBeforeAnyTier)
{
    book b{{at(10, 1)}};
    EXPECT_EQ(three(std::int64_t{0}, b).status, outcome_status::invalid_need);
    EXPECT_EQ(three(std::int64_t{-5}, b).status, outcome_status::invalid_need);
    EXPECT_EQ(three(std::int64_t{-5}, b).shortfall_reason(), "the need is not a positive quantity");
    EXPECT_FALSE(three(std::int64_t{0}, b).ok());
    EXPECT_TRUE(b.calls.empty());
    const asset aud = asset_v<currency::AUD>;
    const auto m = waterfall(tier("t").cap([](const money& c) { return c; })).plan(-money::from_units(aud, 100), money::zero(aud));
    EXPECT_EQ(m.status, outcome_status::invalid_need);
    EXPECT_EQ(waterfall(tier("t")).plan(std::uint64_t{0}, 0).status, outcome_status::invalid_need);
}

TEST(WaterfallRun, PartialFillReplansTheRest)
{
    // a quotes 100 but has 10; after it fills, c's cost drops below b's (the action moved a price)
    book b{{quoted(10, 100, 1), at(100, 5), at(100, 6)}};
    auto moves_c = venue_tier("a", 0).take([](const std::int64_t& q, book& bk) -> fill_result {
        bk.calls.push_back("a");
        bk.venues[2].cost_bps = 2;
        const std::int64_t got = q < bk.venues[0].available ? q : bk.venues[0].available;
        return ok(wf::fill<std::int64_t, int>{got, 0});
    });
    const auto w = waterfall(moves_c, venue_tier("b", 1), venue_tier("c", 2)).order_by(cost, then_written_order);
    const auto planned_first = w.plan(std::int64_t{100}, b);
    EXPECT_EQ(planned_first.from("a"), 100);   // the plan trusts the quote
    const auto out = w(std::int64_t{100}, b);
    ASSERT_TRUE(out.complete());
    EXPECT_EQ(out.find("a")->status, step_status::partial);
    EXPECT_EQ(out.find("a")->asked, 100);
    EXPECT_EQ(out.find("a")->got, 10);
    EXPECT_EQ(out.from("c"), 90);   // re-planned: c is now cheaper than b
    EXPECT_EQ(out.find("b")->status, step_status::not_reached);
    EXPECT_EQ(b.calls, (std::vector<std::string>{"a", "c"}));
    EXPECT_EQ(out.find("c")->cost, (ratio{2, 10'000}));   // its cost when reached
}

TEST(WaterfallRun, FailureSpillsTheWholeRemainder)
{
    book b{{at(100, 1), at(100, 2)}};
    b.venues[0].failures = 1;
    const auto out = waterfall(venue_tier("a", 0), venue_tier("b", 1))(std::int64_t{60}, b);
    EXPECT_EQ(out.find("a")->status, step_status::failed);
    EXPECT_EQ(out.find("a")->error, venue_error::down);
    EXPECT_EQ(out.find("a")->attempts, 1u);
    EXPECT_EQ(out.from("b"), 60);
    EXPECT_EQ(out.find("b")->asked, 60);
}

TEST(WaterfallRetry, RetriesWithTheCallersWait)
{
    book b{{at(100, 1), at(100, 2)}};
    b.venues[0].failures = 2;
    std::vector<std::uint32_t> waits;
    const auto w = waterfall(venue_tier("a", 0).retry(backoff_policy{}, 3, [&waits](const backoff_policy& p, std::uint32_t k) {
        EXPECT_EQ(p.min, backoff_policy{}.min);
        waits.push_back(k);
    }), venue_tier("b", 1));
    const auto out = w(std::int64_t{60}, b);
    EXPECT_EQ(out.from("a"), 60);
    EXPECT_EQ(out.find("a")->attempts, 3u);
    EXPECT_EQ(waits, (std::vector<std::uint32_t>{0, 1}));
    b.venues[0].failures = 5;
    const auto gave_up = w(std::int64_t{10}, b);
    EXPECT_EQ(gave_up.find("a")->status, step_status::failed);
    EXPECT_EQ(gave_up.find("a")->attempts, 3u);
    EXPECT_EQ(gave_up.from("b"), 10);
}

TEST(WaterfallMinFill, BelowTheMinimumIsEmpty)
{
    const auto w = waterfall(tier("small").cap([](int c) { return c; }).min_fill(50), tier("big").cap([](int) { return 1000; }));
    const auto out = w.plan(100, 20);
    EXPECT_EQ(out.find("small")->status, step_status::empty);
    EXPECT_EQ(out.find("small")->reason, "below the minimum fill");
    EXPECT_EQ(out.from("big"), 100);
    EXPECT_EQ(w.plan(100, 60).from("small"), 60);
}

TEST(WaterfallNested, ATierCanBeAWaterfall)
{
    book b{{at(10, 1), at(100, 6), at(100, 7), at(100, 8)}};
    b.venues[1].open = false;
    const auto cexs = waterfall(venue_tier("okx", 1), venue_tier("kraken", 2), venue_tier("binance", 3)).order_by(cost, then_written_order);
    const auto w = waterfall(venue_tier("treasury", 0), tier("cex").cap([](const book&) { return std::int64_t{50}; }).take(cexs));
    const auto out = w(std::int64_t{100}, b);
    ASSERT_EQ(out.steps.size(), 4u);
    EXPECT_EQ(out.from("treasury"), 10);
    EXPECT_EQ(out.from("cex"), 50);   // the group's cap
    EXPECT_EQ(out.from("kraken"), 50);
    EXPECT_EQ(out.find("okx")->status, step_status::refused);
    EXPECT_EQ(out.find("okx")->group, "cex");
    EXPECT_EQ(out.find("binance")->status, step_status::not_reached);
    EXPECT_EQ(out.filled, 60);
    EXPECT_EQ(w.leaves(), 4u);
    // a refused group refuses all its leaves
    const auto shut = waterfall(tier("cex").when(named("CEXs off", [](const book&) { return false; })).take(cexs));
    const auto refused = shut(std::int64_t{10}, b);
    for (const auto& s : refused.steps)
        EXPECT_EQ(s.reason, "CEXs off");
}

TEST(WaterfallPolicy, AllOrNothingUndoesInReverse)
{
    book b{{at(30, 1), at(40, 2), quoted(5, 10, 3)}};
    const auto w = three.otherwise(all_or_nothing);
    const auto out = w(std::int64_t{100}, b);
    EXPECT_EQ(out.status, outcome_status::undone);
    EXPECT_FALSE(out.ok());
    EXPECT_EQ(out.filled, 0);
    EXPECT_EQ(out.remaining, 100);
    EXPECT_EQ(b.calls, (std::vector<std::string>{"a", "b", "c", "undo c", "undo b", "undo a"}));
    EXPECT_EQ(out.find("a")->undo, undo_status::undone);
    EXPECT_EQ(b.venues[0].available, 30);   // given back
    EXPECT_EQ(out.blended(cost), std::nullopt);   // nothing kept
}

TEST(WaterfallPolicy, AllOrNothingReportsAFailedUndo)
{
    book b{{at(30, 1), at(40, 2), quoted(5, 10, 3)}};
    b.venues[1].undo_fails = true;
    const auto out = three.otherwise(all_or_nothing)(std::int64_t{100}, b);
    EXPECT_EQ(out.status, outcome_status::undo_failed);
    EXPECT_EQ(out.find("b")->undo, undo_status::failed);
    EXPECT_EQ(out.find("b")->undo_error, venue_error::closed);
    EXPECT_EQ(out.find("a")->undo, undo_status::undone);   // the rest are still undone
    EXPECT_EQ(out.filled, 40);
    EXPECT_EQ(out.from("b"), 40);
    const auto no_undo = waterfall(tier("x").take([](const int& q, int&) -> result<wf::fill<int>, int> { return ok(wf::fill<int>{q / 2, {}}); }))
                             .otherwise(all_or_nothing);
    int ctx = 0;
    const auto kept = no_undo(10, ctx);
    EXPECT_EQ(kept.status, outcome_status::undo_failed);
    EXPECT_EQ(kept.steps[0].undo, undo_status::unavailable);
    // complete: nothing undone
    book full{{at(100, 1), at(0, 1), at(0, 1)}};
    EXPECT_EQ(three.otherwise(all_or_nothing)(std::int64_t{100}, full).status, outcome_status::complete);
}

TEST(WaterfallPolicy, AtLeastAcceptsEnough)
{
    book b{{at(30, 1), at(40, 2), at(0, 3)}};
    book c = b;
    EXPECT_EQ(three.otherwise(at_least(std::int64_t{70}))(std::int64_t{100}, b).status, outcome_status::partial);
    EXPECT_EQ(three.otherwise(at_least(std::int64_t{71}))(std::int64_t{100}, c).status, outcome_status::failed);
}

TEST(WaterfallPolicy, FailWithGivesTheError)
{
    book b{{at(30, 1), at(40, 2), at(0, 3)}};
    const auto out = three.otherwise(fail_with(venue_error::closed))(std::int64_t{100}, b);
    EXPECT_EQ(out.status, outcome_status::failed);
    EXPECT_EQ(out.error, venue_error::closed);
    EXPECT_NE(out.shortfall_reason().find("closed"), std::string::npos);
    book full{{at(100, 1), at(0, 1), at(0, 1)}};
    EXPECT_EQ(three.otherwise(fail_with(venue_error::closed))(std::int64_t{100}, full).error, std::nullopt);
}

TEST(WaterfallPolicy, FallbackTakesTheRest)
{
    book b{{at(30, 1), at(40, 2), at(0, 3)}};
    const auto queue = [](const std::int64_t& rest, book& bk) -> fill_result {
        bk.calls.push_back("queue");
        return ok(wf::fill<std::int64_t, int>{rest, 99});
    };
    const auto out = three.otherwise(fallback(queue))(std::int64_t{100}, b);
    EXPECT_EQ(out.status, outcome_status::fallen_back);
    EXPECT_TRUE(out.ok() && out.complete());
    ASSERT_TRUE(out.last_resort);
    EXPECT_EQ(out.last_resort->got, 30);
    EXPECT_EQ(*out.last_resort->detail, 99);
    EXPECT_EQ(b.calls.back(), "queue");
    book c{{at(30, 1), at(40, 2), at(0, 3)}};
    const auto failing = three.otherwise(fallback([](const std::int64_t&, book&) -> fill_result { return err(venue_error::down); }))(
        std::int64_t{100}, c);
    EXPECT_EQ(failing.status, outcome_status::failed);
    EXPECT_EQ(failing.error, venue_error::down);
    book d{{at(30, 1), at(40, 2), at(0, 3)}};
    const auto greedy = three.otherwise(fallback([](const std::int64_t& r, book&) -> fill_result { return ok(wf::fill<std::int64_t, int>{r + 1, 0}); }))(
        std::int64_t{100}, d);
    EXPECT_EQ(greedy.status, outcome_status::violation);
    EXPECT_EQ(greedy.shortfall_reason(), "the last resort filled more than it was asked");
    EXPECT_EQ(three.otherwise(fallback(queue)).plan(std::int64_t{100}, book{{at(30, 1), at(40, 2), at(0, 3)}}).status,
              outcome_status::fallen_back);   // planned: the quotes fall short too, and nothing is called
}

TEST(WaterfallStop, FirstSuccessIsAYesNoWaterfall)
{
    book b{{at(0, 1), at(1, 2), at(1, 3)}};
    b.venues[0].open = false;
    const auto out = three.until(first_success)(std::int64_t{1}, b);
    EXPECT_TRUE(out.complete());
    EXPECT_EQ(out.from("b"), 1);
    EXPECT_EQ(out.find("c")->status, step_status::not_reached);
    book partial{{at(5, 1), at(100, 2), at(100, 3)}};
    const auto first = three.until(first_success)(std::int64_t{50}, partial);
    EXPECT_EQ(first.filled, 5);   // a partial is a success: it stops there
    EXPECT_EQ(first.find("b")->status, step_status::not_reached);
}

TEST(WaterfallStop, EveryTierRecordsEveryGuard)
{
    book b{{at(100, 1), at(100, 2), at(100, 3)}};
    b.venues[1].open = false;
    b.venues[2].quote = 0;
    const auto out = three.until(every_tier)(std::int64_t{50}, b);
    EXPECT_EQ(out.from("a"), 50);
    EXPECT_EQ(out.find("b")->status, step_status::refused);
    EXPECT_EQ(out.find("c")->status, step_status::empty);
    EXPECT_EQ(out.excluded().size(), 2u);
    EXPECT_EQ(b.calls, std::vector<std::string>{"a"});
    const auto stops = three(std::int64_t{50}, b);
    EXPECT_EQ(stops.find("b")->status, step_status::not_reached);
}

TEST(WaterfallContract, AFillAboveTheAskIsAViolation)
{
    const auto w = waterfall(tier("greedy").cap([](const int&) { return 10; }).take([](const int& q, int&) -> result<wf::fill<int>, int> {
        return ok(wf::fill<int>{q + 5, {}});
    }),
                             tier("never").take([](const int& q, int& calls) -> result<wf::fill<int>, int> {
                                 ++calls;
                                 return ok(wf::fill<int>{q, {}});
                             }));
    int calls = 0;
    const auto out = w(20, calls);
    EXPECT_EQ(out.status, outcome_status::violation);
    EXPECT_EQ(out.steps[0].status, step_status::violation);
    EXPECT_EQ(out.steps[0].got, 15);
    EXPECT_EQ(out.filled, 0);   // not counted
    EXPECT_EQ(calls, 0);        // the waterfall stopped
    EXPECT_EQ(out.shortfall_reason(), "greedy filled more than it was asked");
    EXPECT_FALSE(out.ok());
}

TEST(WaterfallContract, MoneyOfAnotherAssetIsAViolation)
{
    const asset aud = asset_v<currency::AUD>, usd = asset_v<currency::USD>;
    const auto w = waterfall(tier("fx").take([usd](const money& q, int&) -> result<wf::fill<money>, int> {
        return ok(wf::fill<money>{money::from_units(usd, q.magnitude()), {}});
    }));
    int ctx = 0;
    const auto out = w(money::from_units(aud, 100), ctx);
    EXPECT_EQ(out.status, outcome_status::violation);
    EXPECT_EQ(out.steps[0].reason, "filled another kind");
    EXPECT_EQ(out.filled, money::zero(aud));
}

TEST(WaterfallQuantity, MoneyUint256AndTypedMoney)
{
    using usd = money_of<currency::USD>;
    const auto typed = waterfall(tier("a").cap([](int) { return usd::from_units(2500); }).cost([](int) { return 2; }),
                                 tier("b").cost([](int) { return 4; }))
                           .plan(usd::from_units(10'000), 0);
    EXPECT_EQ(typed.from("b"), usd::from_units(7500));
    EXPECT_EQ(*typed.blended(cost), (ratio{35, 10}));
    const auto wide = waterfall(tier("a").cap([](int) { return uint256::pow10(30); }), tier("b"))
                          .plan(uint256::pow10(30) + uint256::pow10(30), 0);
    EXPECT_EQ(wide.from("b"), uint256::pow10(30));
    EXPECT_EQ(wide.blended(cost), std::nullopt);   // beyond 64 bits: no exact ratio
    const asset aud = asset_v<currency::AUD>;
    const auto run_time = waterfall(tier("a").cap([](const money& m) { return m; }), tier("b"))
                              .plan(money::from_units(aud, 900), money::from_units(aud, 400));
    EXPECT_EQ(run_time.from("b"), money::from_units(aud, 500));
}

// ---- the run-time list ----------------------------------------------------------------------------------------

TEST(WaterfallList, ConfiguredTiersRunAndPlan)
{
    using any = any_tier<std::int64_t, book, int, venue_error>;
    const std::vector<any> list{venue_tier("c", 2), venue_tier("a", 0),
                                any{tier("nested").cost([](const book&) { return ratio{50, 10'000}; }).take(three)}};
    book b{{at(30, 1), at(40, 2), at(10, 3)}};
    const auto w = waterfall(list);
    EXPECT_EQ(w.leaves(), 5u);
    EXPECT_EQ(list[2].name(), "nested");
    const auto out = w(std::int64_t{70}, b);
    EXPECT_TRUE(out.complete());
    ASSERT_EQ(out.steps.size(), 5u);
    EXPECT_EQ(out.steps[0].name, "c");
    EXPECT_EQ(out.from("c"), 10);
    EXPECT_EQ(out.from("a"), 30);
    EXPECT_EQ(out.from("nested"), 30);   // b, inside the nested one
    const auto cheapest = w.order_by(cost, then_written_order).plan(std::int64_t{10}, book{{at(30, 9), at(40, 2), at(10, 3)}});
    EXPECT_EQ(cheapest.steps[0].name, "c");   // 3 bps against a's 9 and the nested group's 50
    const auto undone = w.otherwise(all_or_nothing)(std::int64_t{1000}, b);
    EXPECT_EQ(undone.status, outcome_status::undone);
    EXPECT_EQ(undone.filled, 0);
    book fresh{{at(30, 1), at(40, 2), at(10, 3)}};
    const auto audited = w.until(every_tier)(std::int64_t{5}, fresh);
    EXPECT_EQ(audited.find("c")->status, step_status::taken);
    EXPECT_EQ(audited.find("a")->status, step_status::not_reached);
    EXPECT_EQ(fresh.calls, std::vector<std::string>{"c"});
}

// ---- printing -------------------------------------------------------------------------------------------------

TEST(WaterfallPrint, OneLineAStep)
{
    book b{{at(30, 100), at(40, 200), at(0, 300)}};
    b.venues[2].open = false;
    const auto out = three(std::int64_t{100}, b);
    std::ostringstream os;
    out.print(os);
    EXPECT_EQ(os.str(), "waterfall partial: 70 of 100 filled, 30 remaining, blended cost 11/700\n"
                        "  1. a: taken 30 of 30 at 1/100, capped by cap 1 [0]\n"
                        "  2. b: taken 40 of 40 at 1/50, capped by cap 1 [1]\n"
                        "  3. c: refused (closed)");
    std::ostringstream through_print_to, through_acout;
    print_to(through_print_to, out);   // acout's engine finds the print member
    EXPECT_EQ(through_print_to.str(), os.str());
    acout{through_acout} << out;
    EXPECT_EQ(through_acout.str(), os.str());
    std::ostringstream failed;
    book f{{at(1, 1)}};
    f.venues[0].failures = 1;
    waterfall(venue_tier("x", 0)).otherwise(all_or_nothing)(std::int64_t{1}, f).print(failed);
    EXPECT_EQ(failed.str(), "waterfall undone: 0 of 1 filled, 1 remaining\n  1. x: failed (down, 1 attempt)");
    std::ostringstream none;
    no_error{}.print(none);
    EXPECT_EQ(none.str(), "no error");
}

} // namespace
