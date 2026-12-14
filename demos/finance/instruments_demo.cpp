//
//  instruments_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/finance/instruments.hpp>: a share and a call on it, valued and carried to the portfolio by
//  the rules; what the shape says. Exits non-zero if any figure is not the one documented.
//

#include <snicholls/core/finance/instruments.hpp>

#include <cstdio>
#include <type_traits>

namespace {

using namespace snicholls::finance::instruments;
namespace meta = snicholls::meta;

//! [instruments]
// What hangs from what is in the types: a call on a share hangs from a share, a share from a currency
using shape = meta::tree_shape<portfolio_shape>;
static_assert(std::is_same_v<shape::parent_t<option<equity>>, equity> && std::is_same_v<shape::parent_t<equity>, currency>);
static_assert(std::is_same_v<shape::parent_t<option<future<commodity>>>, future<commodity>>);

// The rules, by hand: 500 shares in a currency worth half the portfolio's
constexpr instrument_rules rules;
constexpr equity bhp = [] {
    equity e{.quantity = 500, .cost = 44.0, .price = 46.0};
    rules.down(currency{.fx = 0.5}, e);   // takes the rate
    rules.derive(e);                      // is valued
    return e;
}();
static_assert(bhp.local_value == 23000 && bhp.local_pnl == 1000);   // in its own currency
static_assert(bhp.value == 11500 && bhp.pnl == 500);                // in the portfolio's

// A future is worth its profit, not its price
constexpr auto oil = [] {
    future<commodity> f{.quantity = 5, .cost = 78, .price = 80, .multiplier = 1000};
    rules.derive(f);
    return f;
}();
static_assert(oil.local_value == 10000 && valued_at_profit_v<future<commodity>> && !valued_at_profit_v<option<equity>>);
//! [instruments]

//! [instruments_rows]
// More columns: rows that inherit, and a policy that names them. They are positions, by their kind, and the shape and
// the rules are the ones above.
template <typename Kind>
struct my_holding : holding<Kind> {
    double fees = 0;
};
template <typename Underlying, typename Kind>
struct my_derivative : derivative<Underlying, Kind> {
    double delta = 0;
    double fees = 0;
};
struct book {
    double value = 0;
    double pnl = 0;
};
struct firm {};
struct my_rows {
    using portfolio = book;
    using currency = snicholls::finance::instruments::currency;
    template <typename Kind>
    using holding = my_holding<Kind>;
    template <typename Underlying, typename Kind>
    using derivative = my_derivative<Underlying, Kind>;
};
using mine = instruments_of<my_rows>;                          // mine::equity, mine::option<mine::equity>, ...
static_assert(position<mine::equity> && valued_at_profit_v<mine::future<mine::commodity>>);

// The same tree over those rows, and under levels of the caller's own
using my_shape = meta::tree_shape<portfolio_shape_of<my_rows>>;
static_assert(my_shape::kind_count == shape::kind_count && std::is_same_v<my_shape::parent_t<mine::option<mine::equity>>, mine::equity>);
using firm_shape = meta::tree_shape<meta::tree_of<firm, meta::node<book, currency_subtree_of<my_rows>>>>;
static_assert(std::is_same_v<firm_shape::parent_t<currency>, book> && firm_shape::height == shape::height + 1);

// The rules value them as they value core's own rows
constexpr auto my_oil = [] {
    mine::future<mine::commodity> f;
    f.quantity = 5, f.cost = 78, f.price = 80, f.multiplier = 1000, f.fees = 12.5;
    rules.derive(f);
    return f;
}();
static_assert(my_oil.local_value == oil.local_value && my_oil.fees == 12.5);
//! [instruments_rows]

} // namespace

int main()
{
    std::printf("snicholls-core instruments demo\n");

    // A call arrives under the share: it takes the share's price and rate, and the share, its currency and the
    // portfolio each move by the difference
    portfolio fund;
    currency aud{.fx = 0.5};
    equity share = bhp;
    rules.up(aud, equity{}, share);
    rules.up(fund, currency{.fx = 0.5}, aud);

    option<equity> call{.quantity = 10, .cost = 1.0, .price = 1.5, .multiplier = 100, .strike = 46, .expiry = 20270618};
    rules.down(share, call);
    rules.derive(call);
    const equity share_was = share;
    rules.up(share, option<equity>{}, call);
    rules.derive(share);
    const currency aud_was = aud;
    rules.up(aud, share_was, share);
    rules.up(fund, aud_was, aud);
    rules.derive(fund);

    std::printf("  the call: underlying at %.2f, worth %.2f, profit %.2f\n", call.underlying_price, call.local_value, call.local_pnl);
    std::printf("  the share with its call: %.2f in its currency, %.2f in the portfolio's\n", share.local_value, share.value);
    std::printf("  the currency: %.2f in itself (stops here), %.2f carried on\n", aud.local_value, aud.value);
    std::printf("  the portfolio: %.2f, profit %.2f, performance %.2f%%\n", fund.value, fund.pnl, 100 * fund.performance);
    std::printf("  the shape: %zu kinds, %zu levels; %zu kinds hang from a currency\n", shape::kind_count, shape::height + 1,
                shape::child_kind_count<currency>);
    std::printf("  over rows with more columns: %zu kinds; under a firm and a book: %zu levels; a future of theirs worth %.2f\n",
                my_shape::kind_count, firm_shape::height + 1, my_oil.local_value);

    const bool ok = call.underlying_price == 46 && share.local_value == 24500 && aud.local_value == 24500 && aud.value == 12250 &&
                    fund.value == 12250 && fund.pnl == 750 && shape::kind_count == 36 &&
                    my_shape::kind_count == 36 && firm_shape::height == 5 && my_oil.local_value == 10000;
    std::printf(ok ? "instruments demo: ok\n" : "instruments demo: FAILED\n");
    return ok ? 0 : 1;
}
