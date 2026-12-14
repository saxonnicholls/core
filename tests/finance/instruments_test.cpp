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

// ---- a caller's rows: more columns, the same shape, the same rules --------------------------------------------------
namespace wide {

    template <typename Kind>
    struct holding : snicholls::finance::instruments::holding<Kind> {
        double realised = 0;
        double fees = 0;
        [[nodiscard]] constexpr bool operator==(const holding&) const noexcept = default;
    };
    template <typename Underlying, typename Kind>
    struct derivative : snicholls::finance::instruments::derivative<Underlying, Kind> {
        double delta = 0;
        double fees = 0;
        [[nodiscard]] constexpr bool operator==(const derivative&) const noexcept = default;
    };
    struct currency : snicholls::finance::instruments::currency {
        double fees = 0;
        [[nodiscard]] constexpr bool operator==(const currency&) const noexcept = default;
    };
    struct book {
        double value = 0;
        double pnl = 0;
        double fees = 0;
    };
    struct firm {
        double value = 0;
    };
    struct rows {
        using portfolio = book;
        using currency = wide::currency;
        template <typename Kind>
        using holding = wide::holding<Kind>;
        template <typename Underlying, typename Kind>
        using derivative = wide::derivative<Underlying, Kind>;
    };

    // The rules with what the extra columns need: fees are summed all the way up, in the portfolio's currency
    struct rules : instrument_rules {
        template <position P>
        constexpr void up(currency& c, const P& was, const P& is) const noexcept
        {
            instrument_rules::up(c, was, is);
            c.fees += (is.fees - was.fees) * is.fx;
        }
        template <position P, position D>
        constexpr void up(P& parent, const D& was, const D& is) const noexcept
        {
            instrument_rules::up(parent, was, is);
            parent.fees += is.fees - was.fees;
        }
        constexpr void up(book& b, const currency& was, const currency& is) const noexcept
        {
            b.value += is.value - was.value;
            b.pnl += is.pnl - was.pnl;
            b.fees += is.fees - was.fees;
        }
        template <position P>
        [[nodiscard]] constexpr auto sums(const P& p) const noexcept
        {
            return std::tuple_cat(instrument_rules::sums(p), std::tuple{&P::fees});
        }
        [[nodiscard]] constexpr auto sums(const currency& c) const noexcept
        {
            return std::tuple_cat(instrument_rules::sums(c), std::tuple{&currency::fees});
        }
    };

} // namespace wide

using core_kinds = instruments_of<core_rows>;
using wide_kinds = instruments_of<wide::rows>;

// over core's rows, nothing has changed
static_assert(std::is_same_v<core_kinds::equity, equity> && std::is_same_v<core_kinds::option<core_kinds::equity>, option<equity>>);
static_assert(std::is_same_v<core_kinds::swap_on<core_kinds::reference_rate>, swap_on<reference_rate>>);
static_assert(std::is_same_v<portfolio_shape_of<core_rows>, portfolio_shape>);
static_assert(std::is_same_v<kind_of_t<equity>, kinds::equity> && std::is_same_v<kind_of_t<option<equity>>, kinds::option>);
static_assert(std::is_void_v<kind_of_t<currency>> && std::is_void_v<kind_of_t<int>>);
static_assert(!position<int> && !position<kinds::equity> && !is_holding_v<wide::book>);

// a row that inherits and adds columns is a position, by its kind
static_assert(std::is_same_v<wide_kinds::equity, wide::holding<kinds::equity>> && !std::is_same_v<wide_kinds::equity, equity>);
static_assert(position<wide_kinds::equity> && is_holding_v<wide_kinds::equity> && !is_derivative_v<wide_kinds::equity>);
static_assert(position<wide_kinds::option<wide_kinds::equity>> && is_derivative_v<wide_kinds::option<wide_kinds::equity>>);
static_assert(!is_holding_v<wide_kinds::option<wide_kinds::equity>> && !position<wide::currency>);
static_assert(std::is_same_v<wide_kinds::option<wide_kinds::equity>::underlying_type, wide_kinds::equity>);
static_assert(std::is_same_v<kind_of_t<wide_kinds::future<wide_kinds::commodity>>, kinds::future>);
static_assert(valued_at_profit_v<wide_kinds::future<wide_kinds::commodity>> && valued_at_profit_v<wide_kinds::perpetual<wide_kinds::crypto>>);
static_assert(valued_at_profit_v<wide_kinds::swap_on<wide_kinds::credit>> && valued_at_profit_v<wide_kinds::cfd<wide_kinds::equity>>);
static_assert(valued_at_profit_v<wide_kinds::forward_on<wide_kinds::fx_pair>>);
static_assert(!valued_at_profit_v<wide_kinds::option<wide_kinds::equity>> && !valued_at_profit_v<wide_kinds::equity>);
static_assert(std::is_trivially_copyable_v<wide_kinds::equity> && sizeof(wide_kinds::equity) == sizeof(equity) + 2 * sizeof(double));

// the same shape: as many kinds, each hanging from the same kind
using wide_shape = meta::tree_shape<portfolio_shape_of<wide::rows>>;
static_assert(wide_shape::kind_count == shape::kind_count && wide_shape::height == shape::height);
static_assert(wide_shape::is_root<wide::book> && std::is_same_v<wide_shape::parent_t<wide::currency>, wide::book>);
static_assert(std::is_same_v<wide_shape::parent_t<wide_kinds::equity>, wide::currency>);
static_assert(std::is_same_v<wide_shape::parent_t<wide_kinds::option<wide_kinds::future<wide_kinds::commodity>>>, wide_kinds::future<wide_kinds::commodity>>);
static_assert(std::is_same_v<wide_shape::parent_t<wide_kinds::option<wide_kinds::swap_on<wide_kinds::reference_rate>>>,
                             wide_kinds::swap_on<wide_kinds::reference_rate>>);
static_assert(wide_shape::child_kind_count<wide::currency> == shape::child_kind_count<currency>);
static_assert(wide_shape::child_kind_count<wide_kinds::equity> == shape::child_kind_count<equity>);
static_assert(wide_shape::depth<wide_kinds::option<wide_kinds::future<wide_kinds::bond>>> == shape::depth<option<future<bond>>>);
static_assert(wide_shape::is_leaf_kind<wide_kinds::cash> && !wide_shape::has_kind<equity>);

// the kinds are in the same order, one for one
template <typename Core, typename Wide>
inline constexpr bool same_kind_v = false;
template <typename Kind>
inline constexpr bool same_kind_v<holding<Kind>, wide::holding<Kind>> = true;
template <typename U, typename W, typename Kind>
inline constexpr bool same_kind_v<derivative<U, Kind>, wide::derivative<W, Kind>> = same_kind_v<U, W>;
template <>
inline constexpr bool same_kind_v<currency, wide::currency> = true;
template <>
inline constexpr bool same_kind_v<portfolio, wide::book> = true;
template <typename CoreKinds, typename WideKinds>
inline constexpr bool same_kinds_v = false;
template <typename... Core, typename... Wide>
inline constexpr bool same_kinds_v<meta::type_list<Core...>, meta::type_list<Wide...>> = (same_kind_v<Core, Wide> && ...);
static_assert(same_kinds_v<shape::kinds, wide_shape::kinds>);

// the caller's own levels above the currency
using firm_shape = meta::tree_shape<meta::tree_of<wide::firm, meta::node<wide::book, currency_subtree_of<wide::rows>>>>;
static_assert(firm_shape::kind_count == shape::kind_count + 1 && firm_shape::height == shape::height + 1);
static_assert(firm_shape::is_root<wide::firm> && std::is_same_v<firm_shape::parent_t<wide::book>, wide::firm>);
static_assert(std::is_same_v<firm_shape::parent_t<wide::currency>, wide::book>);
static_assert(std::is_same_v<firm_shape::path_t<wide_kinds::option<wide_kinds::equity>>,
                             meta::type_list<wide::firm, wide::book, wide::currency, wide_kinds::equity, wide_kinds::option<wide_kinds::equity>>>);

// the same values from the same ticks: core's rules on core's rows, and on rows with more columns
struct ticked {
    double share_value, share_local, call_value, call_under, oil_value, aud_local, aud_value, root_value, root_pnl;
    [[nodiscard]] constexpr bool operator==(const ticked&) const noexcept = default;
};
template <typename Rows, typename Rules>
constexpr ticked tick(const Rules& r)
{
    using k = instruments_of<Rows>;
    typename k::portfolio root{};
    typename k::currency aud{};
    aud.fx = 0.5;
    typename k::equity share{};
    share.quantity = 500, share.cost = 44, share.price = 46;
    r.down(aud, share);
    r.derive(share);
    typename k::template option<typename k::equity> call{};
    call.quantity = 10, call.cost = 1, call.price = 1.5, call.multiplier = 100;
    r.down(share, call);
    r.derive(call);
    const auto share_was = share;
    r.up(share, typename k::template option<typename k::equity>{}, call);
    r.derive(share);
    typename k::commodity crude{};
    crude.price = 80;
    r.down(aud, crude);
    typename k::template future<typename k::commodity> oil{};
    oil.quantity = 5, oil.cost = 78, oil.price = 80, oil.multiplier = 1000;
    r.down(crude, oil);
    r.derive(oil);
    r.up(crude, typename k::template future<typename k::commodity>{}, oil);
    r.derive(crude);
    const auto aud_was = aud;
    r.up(aud, typename k::equity{}, share_was);
    r.up(aud, share_was, share);
    r.up(aud, typename k::commodity{}, crude);
    r.up(root, aud_was, aud);
    return {share.value, share.local_value, call.value, call.underlying_price, oil.local_value, aud.local_value, aud.value, root.value, root.pnl};
}
static_assert(tick<core_rows>(instrument_rules{}) == tick<wide::rows>(wide::rules{}));
static_assert(tick<core_rows>(instrument_rules{}).aud_local == 24500 + 10000 && tick<wide::rows>(wide::rules{}).root_value == 17250);

// rules that inherit add what their columns need: a fee on a call reaches the share, the currency and the book
static_assert([] {
    constexpr wide::rules r;
    wide::book b;
    wide::currency usd;
    usd.fx = 2;
    wide_kinds::equity share;
    r.down(usd, share);
    wide_kinds::option<wide_kinds::equity> call;
    r.down(share, call);
    const auto call_was = call;
    call.fees = 3;
    const auto share_was = share;
    r.up(share, call_was, call);
    share.fees += 1;                                       // and one of its own
    const auto usd_was = usd;
    r.up(usd, share_was, share);
    r.up(b, usd_was, usd);
    return share.fees == 4 && usd.fees == 8 && b.fees == 8;
}());
static_assert(std::tuple_size_v<decltype(wide::rules{}.sums(wide_kinds::equity{}))> == 3);
static_assert(std::tuple_size_v<decltype(wide::rules{}.sums(wide::currency{}))> == 5);
static_assert([] {
    wide_kinds::equity e;
    const auto columns = wide::rules{}.sums(e);
    e.*std::get<0>(columns) = 7;
    e.*std::get<2>(columns) = 9;
    return e.below_value == 7 && e.fees == 9;
}());

TEST(FinanceInstruments, RowsWithMoreColumnsTakeTheSameShapeAndTheSameValues)
{
    const ticked core = tick<core_rows>(instrument_rules{});
    const ticked more = tick<wide::rows>(wide::rules{});
    EXPECT_EQ(core, more);
    EXPECT_DOUBLE_EQ(more.share_local, 23000 + 1500);
    EXPECT_DOUBLE_EQ(more.call_under, 46);
    EXPECT_DOUBLE_EQ(more.oil_value, 10000);
    EXPECT_DOUBLE_EQ(more.aud_value, 17250);
    EXPECT_EQ(wide_shape::kind_count, shape::kind_count);
    EXPECT_EQ(firm_shape::kind_count, shape::kind_count + 1);
}

} // namespace
