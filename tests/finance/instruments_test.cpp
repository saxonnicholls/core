//
//  instruments_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/finance/instruments.hpp>: the shape (what hangs from what), the rows, each kind valued as
//  it should be, how far a sum travels, and a small book carried to its root by hand, all at compile time.
//

#include <snicholls/core/finance/instruments.hpp>

#include <gtest/gtest.h>

#include <tuple>
#include <type_traits>

namespace {

using namespace snicholls::finance::instruments;
namespace meta = snicholls::meta;

// ---- the shape ------------------------------------------------------------------------------------------------------
using shape = meta::tree_shape<portfolio_shape>;
static_assert(shape::kind_count == 36 && shape::height == 4 && shape::root_kind_count == 1);
static_assert(shape::is_root<portfolio> && std::is_same_v<shape::parent_t<currency>, portfolio>);
static_assert(std::is_same_v<shape::parent_t<equity>, currency> && std::is_same_v<shape::parent_t<option<equity>>, equity>);
static_assert(std::is_same_v<shape::parent_t<option<future<commodity>>>, future<commodity>>);
static_assert(std::is_same_v<shape::parent_t<option<swap_on<reference_rate>>>, swap_on<reference_rate>>);       // a swaption
static_assert(std::is_same_v<shape::parent_t<perpetual<crypto>>, crypto> && shape::depth<option<future<bond>>> == 4);
static_assert(shape::has_kind<cfd<equity>> && shape::has_kind<forward_on<fx_pair>> && !shape::has_kind<option<cash>>);
static_assert(shape::is_leaf_kind<cash> && shape::is_leaf_kind<fund> && !shape::is_leaf_kind<equity>);
static_assert(shape::child_kind_count<currency> == 10 && shape::child_kind_count<equity> == 4);
static_assert(shape::descends_from<option<future<market_index>>, currency> && !shape::descends_from<option<equity>, bond>);
static_assert(std::is_same_v<shape::path_t<option<equity>>, meta::type_list<portfolio, currency, equity, option<equity>>>);

// ---- the rows -------------------------------------------------------------------------------------------------------
static_assert(!std::is_same_v<equity, bond> && !std::is_same_v<option<equity>, option<market_index>>);
static_assert(std::is_trivially_copyable_v<equity> && std::is_trivially_copyable_v<option<future<bond>>>);
static_assert(std::is_trivially_copyable_v<portfolio> && std::is_trivially_copyable_v<currency>);
static_assert(sizeof(equity) == 96 && sizeof(option<equity>) == 120);
static_assert(std::is_same_v<option<equity>::underlying_type, equity>);
static_assert(position<equity> && position<perpetual<crypto>> && !position<currency> && !position<portfolio>);
static_assert(is_holding_v<bond> && !is_holding_v<option<bond>> && is_derivative_v<option<bond>> && !is_derivative_v<bond>);
static_assert(valued_at_profit_v<future<equity>> && valued_at_profit_v<forward_on<fx_pair>> && valued_at_profit_v<swap_on<credit>>);
static_assert(valued_at_profit_v<cfd<equity>> && valued_at_profit_v<perpetual<crypto>>);
static_assert(!valued_at_profit_v<option<equity>> && !valued_at_profit_v<warrant<equity>> && !valued_at_profit_v<equity>);

constexpr instrument_rules rules;

// derive of an empty row leaves it empty
static_assert([] { equity e; rules.derive(e); return e == equity{}; }());
static_assert([] { option<equity> o; rules.derive(o); return o == option<equity>{}; }());
static_assert([] { portfolio p; rules.derive(p); return p == portfolio{}; }());

template <typename P>
constexpr P valued(P p, double fx = 1)
{
    p.fx = fx;
    rules.derive(p);
    return p;
}

// ---- each kind valued as it should be ---------------------------------------------------------------------------------
// paid for: quantity x multiplier x (price + accrued); profit against cost; both at the rate
static_assert(valued(equity{.quantity = 500, .cost = 44, .price = 46}, 0.5).local_value == 23000);
static_assert(valued(equity{.quantity = 500, .cost = 44, .price = 46}, 0.5).local_pnl == 1000);
static_assert(valued(equity{.quantity = 500, .cost = 44, .price = 46}, 0.5).value == 11500);
static_assert(valued(equity{.quantity = 500, .cost = 44, .price = 46}, 0.5).pnl == 500);
static_assert(valued(cash{.quantity = 250000, .cost = 1, .price = 1}).local_value == 250000);
static_assert(valued(cash{.quantity = 250000, .cost = 1, .price = 1}).local_pnl == 0);
static_assert(valued(option<equity>{.quantity = 10, .cost = 1, .price = 1.5, .multiplier = 100}).local_value == 1500);
static_assert(valued(option<equity>{.quantity = 10, .cost = 1, .price = 1.5, .multiplier = 100}).local_pnl == 500);
// short
static_assert(valued(equity{.quantity = -100, .cost = 50, .price = 40}).local_value == -4000);
static_assert(valued(equity{.quantity = -100, .cost = 50, .price = 40}).local_pnl == 1000);
// on margin: worth its profit
static_assert(valued(future<commodity>{.quantity = 5, .cost = 78, .price = 80, .multiplier = 1000}).local_value == 10000);
static_assert(valued(future<commodity>{.quantity = 5, .cost = 78, .price = 80, .multiplier = 1000}).local_pnl == 10000);
static_assert(valued(perpetual<crypto>{.quantity = -1, .cost = 64100, .price = 64000, .accrued = -5}).local_value == 105);
static_assert(valued(forward_on<fx_pair>{.quantity = 1000, .cost = 2, .price = 2.5}).local_value == 500);
// what hangs from it is in it
static_assert(valued(equity{.quantity = 10, .cost = 1, .price = 2, .below_value = 7, .below_pnl = 3}).local_value == 27);
static_assert(valued(equity{.quantity = 10, .cost = 1, .price = 2, .below_value = 7, .below_pnl = 3}).local_pnl == 13);

// ---- down ---------------------------------------------------------------------------------------------------------------
static_assert([] {
    const currency aud{.fx = 0.5};
    equity bhp{.quantity = 500, .cost = 44, .price = 46};
    rules.down(aud, bhp);
    option<equity> call{.quantity = 10, .cost = 1, .price = 1.5, .multiplier = 100, .strike = 46};
    rules.derive(bhp);
    rules.down(bhp, call);
    return bhp.fx == 0.5 && call.fx == 0.5 && call.underlying_price == 46 && call.strike == 46;
}());
// down only copies: what it writes depends on the parent alone
static_assert([] {
    const equity e{.price = 9, .fx = 3};
    option<equity> a{}, b{.quantity = 5, .strike = 2};
    rules.down(e, a);
    rules.down(e, b);
    return a.fx == b.fx && a.underlying_price == b.underlying_price && b.quantity == 5;
}());

// ---- a book carried to its root by hand: local sums stop at the currency, the rest reach the portfolio ---------------------
struct carried {
    portfolio fund;
    currency aud;
    equity bhp;
    option<equity> call;
};
constexpr carried carry()
{
    carried b{.fund = {}, .aud = {.fx = 0.5}, .bhp = {.quantity = 500, .cost = 44, .price = 46},
              .call = {.quantity = 10, .cost = 1, .price = 1.5, .multiplier = 100}};
    // the share arrives
    rules.down(b.aud, b.bhp);
    const equity none{};
    rules.derive(b.bhp);
    const currency aud0 = b.aud;
    rules.up(b.aud, none, b.bhp);
    rules.up(b.fund, aud0, b.aud);
    // the option arrives under it
    rules.down(b.bhp, b.call);
    rules.derive(b.call);
    const equity bhp0 = b.bhp;
    rules.up(b.bhp, option<equity>{}, b.call);
    rules.derive(b.bhp);
    const currency aud1 = b.aud;
    rules.up(b.aud, bhp0, b.bhp);
    rules.up(b.fund, aud1, b.aud);
    rules.derive(b.fund);
    return b;
}
static_assert(carry().call.local_value == 1500 && carry().bhp.below_value == 1500 && carry().bhp.below_pnl == 500);
static_assert(carry().bhp.local_value == 24500 && carry().bhp.local_pnl == 1500 && carry().bhp.value == 12250);
static_assert(carry().aud.local_value == 24500 && carry().aud.local_pnl == 1500);     // in AUD: stops here
static_assert(carry().aud.value == 12250 && carry().aud.pnl == 750);                  // in the portfolio's currency
static_assert(carry().fund.value == 12250 && carry().fund.pnl == 750);                // and on to the root
static_assert(carry().fund.performance == 750.0 / (12250.0 - 750.0));

// ---- sums: the columns up adds to -----------------------------------------------------------------------------------------
static_assert(std::get<0>(rules.sums(equity{})) == &equity::below_value && std::get<1>(rules.sums(equity{})) == &equity::below_pnl);
static_assert(std::tuple_size_v<decltype(rules.sums(currency{}))> == 4 && std::tuple_size_v<decltype(rules.sums(portfolio{}))> == 2);
static_assert(std::get<2>(rules.sums(currency{})) == &currency::value && std::get<1>(rules.sums(portfolio{})) == &portfolio::pnl);

TEST(FinanceInstruments, APriceChangeMovesEveryLevelByItsDifference)
{
    carried b = carry();
    const equity was = b.bhp;
    b.bhp.price = 47;
    rules.derive(b.bhp);
    const currency aud_was = b.aud;
    rules.up(b.aud, was, b.bhp);
    rules.up(b.fund, aud_was, b.aud);
    rules.derive(b.fund);
    EXPECT_DOUBLE_EQ(b.aud.local_value, 24500 + 500);
    EXPECT_DOUBLE_EQ(b.aud.value, 12250 + 250);
    EXPECT_DOUBLE_EQ(b.fund.value, 12500);
    EXPECT_DOUBLE_EQ(b.fund.pnl, 1000);
}

TEST(FinanceInstruments, ARateChangeRevaluesWithoutMovingTheLocalSums)
{
    carried b = carry();
    const equity was = b.bhp;
    b.aud.fx = 0.6;
    rules.down(b.aud, b.bhp);
    rules.derive(b.bhp);
    const currency aud_was = b.aud;
    rules.up(b.aud, was, b.bhp);
    rules.up(b.fund, aud_was, b.aud);
    EXPECT_DOUBLE_EQ(b.aud.local_value, 24500);
    EXPECT_DOUBLE_EQ(b.aud.value, 24500 * 0.6);
    EXPECT_DOUBLE_EQ(b.fund.value, 14700);
}

TEST(FinanceInstruments, PerformanceAgainstABenchmark)
{
    portfolio p{.value = 110, .pnl = 10, .benchmark_return = 0.04};
    rules.derive(p);
    EXPECT_DOUBLE_EQ(p.performance, 0.1);
    EXPECT_DOUBLE_EQ(p.relative_performance, 0.06);
}

} // namespace
