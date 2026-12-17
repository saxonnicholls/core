//
//  outer_product_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/outer_product.hpp>: order and index maps, the sparse view, marginals over any axes with
//  infallible and fallible folds, seeded cells, groups and their subtotals, exact money.
//

#include <snicholls/core/outer_product.hpp>

#include <snicholls/core/money/money.hpp>
#include <snicholls/core/result.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <deque>
#include <forward_list>
#include <list>
#include <map>
#include <set>
#include <span>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace {

using snicholls::grouped_axis;
using snicholls::marginal;
using snicholls::outer_product;

using vi = std::vector<int>;
using product3 = decltype(outer_product(std::declval<vi&>(), std::declval<vi&>(), std::declval<vi&>()));

static_assert(std::ranges::view<product3>);
static_assert(std::ranges::forward_range<product3>);
static_assert(std::ranges::sized_range<product3>);
static_assert(std::is_same_v<std::ranges::range_reference_t<product3>, std::tuple<int&, int&, int&>>);
static_assert(product3::rank == 3);

// Compile time: the order, size and a marginal
constexpr int constexpr_total()
{
    constexpr std::array a{1, 2, 3};
    constexpr std::array b{10, 20};
    const auto p = outer_product(a, b);
    const auto t = marginal<0>(p, [](int x, int y) { return x * y; }, 0, std::plus<>{});
    return t[{0}] * 10000 + t[{2}] * 100 + static_cast<int>(p.size());
}
static_assert(constexpr_total() == 30 * 10000 + 90 * 100 + 6);

constexpr bool constexpr_order()
{
    constexpr std::array a{'a', 'b'};
    constexpr std::array b{'x', 'y', 'z'};
    const auto p = outer_product(a, b);
    std::string s;
    for (auto [x, y] : p) {
        s += x;
        s += y;
    }
    return s == "axayazbxbybz" && p.flat_index({1, 2}) == 5 && p.multi_index(4) == std::array<std::size_t, 2>{1, 1};
}
static_assert(constexpr_order());

TEST(OuterProductView, FirstRangeVariesSlowest)
{
    const vi a{1, 2}, b{3, 4, 5};
    std::vector<std::pair<int, int>> got;
    for (auto [x, y] : outer_product(a, b))
        got.emplace_back(x, y);
    EXPECT_EQ(got, (std::vector<std::pair<int, int>>{{1, 3}, {1, 4}, {1, 5}, {2, 3}, {2, 4}, {2, 5}}));
}

TEST(OuterProductView, IteratorCarriesBothIndices)
{
    const vi a{0, 1}, b{0, 1, 2}, c{0, 1, 2, 3};
    const auto p = outer_product(a, b, c);
    EXPECT_EQ(p.size(), 24u);
    EXPECT_EQ(p.extents(), (std::array<std::size_t, 3>{2, 3, 4}));
    std::size_t n = 0;
    for (auto it = p.begin(); it != p.end(); ++it, ++n) {
        EXPECT_EQ(it.flat(), n);
        EXPECT_EQ(it.index(), p.multi_index(n));
        EXPECT_EQ(p.flat_index(it.index()), n);
        const auto [x, y, z] = *it;
        EXPECT_EQ((std::array<std::size_t, 3>{std::size_t(x), std::size_t(y), std::size_t(z)}), it.index());
        EXPECT_EQ(p[n], *it);
    }
    EXPECT_EQ(n, 24u);
}

TEST(OuterProductView, WritesThroughToTheRanges)
{
    vi a{1, 2}, b{10, 20};
    for (auto [x, y] : outer_product(a, b))
        y += x;
    EXPECT_EQ(b, (vi{13, 23}));
}

TEST(OuterProductView, AnEmptyAxisMakesAnEmptyProduct)
{
    const vi a{1, 2}, none;
    const auto p = outer_product(a, none);
    EXPECT_EQ(p.size(), 0u);
    EXPECT_TRUE(p.begin() == p.end());
    EXPECT_EQ(std::ranges::distance(p.where([](int, int) { return true; })), 0);
}

TEST(OuterProductView, OwnsAnRvalueRange)
{
    const auto p = outer_product(vi{1, 2, 3}, std::vector<std::string>{"x"});
    ASSERT_EQ(p.size(), 3u);
    EXPECT_EQ(std::get<0>(p[2]), 3);
    EXPECT_EQ(std::get<1>(p[2]), "x");
}

TEST(OuterProductView, OneAxis)
{
    const vi a{4, 5, 6};
    const auto p = outer_product(a);
    EXPECT_EQ(p.size(), 3u);
    EXPECT_EQ(std::get<0>(p[1]), 5);
}

TEST(OuterProductWhere, KeepsOnlyTheCellsThePredicateAccepts)
{
    const vi a{1, 2, 3, 4}, b{1, 2, 3, 4};
    const auto p = outer_product(a, b);
    const auto upper = p.where([](int x, int y) { return x < y; });
    std::vector<std::size_t> flats;
    for (auto it = upper.begin(); it != upper.end(); ++it) {
        const auto [x, y] = *it;
        EXPECT_LT(x, y);
        EXPECT_EQ(p.flat_index(it.index()), it.flat());
        flats.push_back(it.flat());
    }
    EXPECT_EQ(flats, (std::vector<std::size_t>{1, 2, 3, 6, 7, 11}));
    EXPECT_EQ(upper.extents(), p.extents());
}

TEST(OuterProductWhere, RejectingEverythingIsEmpty)
{
    const vi a{1, 2};
    const auto p = outer_product(a, a);
    const auto none = p.where([](int, int) { return false; });
    EXPECT_TRUE(none.begin() == none.end());
}

TEST(OuterProductMarginal, TotalsAlongAnyAxes)
{
    const vi a{1, 2}, b{10, 20, 30}, c{100, 200};
    const auto p = outer_product(a, b, c);
    const auto value = [](int x, int y, int z) { return x * y * z; };
    const auto add = std::plus<>{};

    const auto all = marginal<>(p, value, 0, add);
    EXPECT_EQ(all.size(), 1u);
    EXPECT_EQ(all[{}], 3 * 60 * 300);

    const auto by_a = marginal<0>(p, value, 0, add);
    EXPECT_EQ(by_a.extents(), (std::array<std::size_t, 1>{2}));
    EXPECT_EQ(by_a[{0}], 1 * 60 * 300);
    EXPECT_EQ(by_a[{1}], 2 * 60 * 300);

    const auto ac = marginal<0, 2>(p, value, 0, add);
    EXPECT_EQ(ac.extents(), (std::array<std::size_t, 2>{2, 2}));
    EXPECT_EQ((ac[{1, 0}]), 2 * 60 * 100);
    EXPECT_EQ((ac[{0, 1}]), 1 * 60 * 200);

    const auto full = marginal<0, 1, 2>(p, value, 0, add);
    for (std::size_t f = 0; f < p.size(); ++f)
        EXPECT_EQ(full.cells()[f], std::apply(value, p[f]));
}

TEST(OuterProductMarginal, OverTheSparseViewOnlyCountsAcceptedCells)
{
    const vi a{1, 2, 3}, b{1, 2, 3};
    const auto p = outer_product(a, b);
    const auto diagonal = p.where([](int x, int y) { return x == y; });
    const auto t = marginal<1>(diagonal, [](int x, int) { return x; }, 0, std::plus<>{});
    EXPECT_EQ(t.cells()[0], 1);
    EXPECT_EQ(t.cells()[1], 2);
    EXPECT_EQ(t.cells()[2], 3);
}

TEST(OuterProductMarginal, OneViewFoldedWithTwoValueTypes)
{
    const std::vector<std::string> names{"ab", "cde"};
    const vi counts{1, 2};
    const auto p = outer_product(names, counts);
    const auto lengths = marginal<0>(p, [](const std::string& s, int n) { return s.size() * std::size_t(n); }, std::size_t{0},
                                     std::plus<>{});
    const auto text = marginal<0>(p, [](const std::string& s, int) { return s; }, std::string{}, std::plus<>{});
    EXPECT_EQ(lengths.cells()[1], 9u);
    EXPECT_EQ(text.cells()[0], "abab");
}

TEST(OuterProductMarginal, SeededCellsAreEmptyWhereNoCellFalls)
{
    const vi a{1, 2}, b{1, 2, 3};
    const auto p = outer_product(a, b);
    const auto some = p.where([](int x, int y) { return x == 1 || y == 1; });
    const auto t = marginal<1>(some, [](int x, int y) { return x * 10 + y; }, std::plus<>{});
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(t.cells()[0])>, std::optional<int>>);
    EXPECT_EQ(t.cells()[0], std::optional<int>(11 + 21));
    EXPECT_EQ(t.cells()[1], std::optional<int>(12));
    EXPECT_EQ(t.cells()[2], std::optional<int>(13));

    const auto none = marginal<0>(p.where([](int, int) { return false; }), [](int x, int) { return x; }, std::plus<>{});
    EXPECT_FALSE(none.cells()[0].has_value());
    EXPECT_FALSE(none.cells()[1].has_value());
}

enum class sum_error : std::uint8_t { too_big = 1 };

snicholls::result<int, sum_error> capped_add(int a, int b)
{
    if (a + b > 100)
        return snicholls::err(sum_error::too_big);
    return snicholls::ok(a + b);
}

TEST(OuterProductMarginal, AFallibleFoldReturnsAResult)
{
    const vi a{1, 2}, b{10, 20};
    const auto p = outer_product(a, b);
    const auto ok = marginal<0>(p, [](int x, int y) { return x + y; }, 0, capped_add);
    ASSERT_TRUE(ok.is_ok());
    EXPECT_EQ((*ok)[{1}], 34);

    const auto big = marginal<>(p, [](int x, int y) { return x * y * 10; }, 0, capped_add);
    ASSERT_TRUE(big.is_err());
    EXPECT_EQ(big.unwrap_err_unchecked(), sum_error::too_big);

    const auto seeded = marginal<1>(p, [](int x, int y) { return x + y; }, capped_add);
    ASSERT_TRUE(seeded.is_ok());
    EXPECT_EQ((*seeded)[{0}], std::optional<int>(23));
}

TEST(OuterProductMarginal, ExactMoneyWithinAnAssetAndInDollarsAcross)
{
    using snicholls::money;
    const auto usdc = snicholls::make_asset("USDC", 6);
    const auto eth = snicholls::make_asset("ETH", 18);
    const auto usd = snicholls::make_asset("USD", 2);
    ASSERT_TRUE(usdc && eth && usd);

    const std::vector<snicholls::asset> assets{*usdc, *eth};
    const std::vector<std::string> holders{"safe", "kms"};
    const auto p = outer_product(assets, holders);
    // a balance per cell, in the asset's own minor units
    const auto balance = [&](const snicholls::asset& a, const std::string& h) {
        const std::int64_t units = a == *usdc ? (h == "safe" ? 1'500'000 : 250'000) : (h == "safe" ? 2'000'000'000'000'000'000 : 0);
        return money::from_units(a, units);
    };
    const auto add = [](const money& x, const money& y) { return snicholls::add(x, y); };

    // within an asset: seeded, since each asset's zero has its own scale
    const auto per_asset = marginal<0>(p, balance, add);
    ASSERT_TRUE(per_asset.is_ok());
    EXPECT_EQ((*per_asset)[{0}], money::from_units(*usdc, 1'750'000));
    EXPECT_EQ((*per_asset)[{1}], money::from_units(*eth, 2'000'000'000'000'000'000));

    // across assets: a dollar value per cell, with a zero to start from
    const auto dollars = [&](const snicholls::asset& a, const std::string& h) {
        const auto b = balance(a, h);
        const std::int64_t cents = a == *usdc ? std::int64_t(b.magnitude().limb(0) / 10'000)
                                              : std::int64_t(b.magnitude().limb(0) / 1'000'000'000'000'000'000) * 300'000;
        return money::from_units(*usd, cents);
    };
    const auto per_holder = marginal<1>(p, dollars, money::zero(*usd), add);
    ASSERT_TRUE(per_holder.is_ok());
    EXPECT_EQ((*per_holder)[{0}], money::from_units(*usd, 150 + 600'000));
    EXPECT_EQ((*per_holder)[{1}], money::from_units(*usd, 25));

    // never summing raw amounts across assets: add refuses
    const auto mixed = marginal<>(p, balance, money::zero(*usdc), add);
    EXPECT_TRUE(mixed.is_err());
}

// Any container, any mix of element types, any number of axes.
static_assert(snicholls::outer_product_range<std::list<int>&>);
static_assert(snicholls::outer_product_range<std::forward_list<int>&>);
static_assert(snicholls::outer_product_range<const std::set<std::string>&>);
static_assert(snicholls::outer_product_range<std::map<std::string, int>&>);
static_assert(snicholls::outer_product_range<int (&)[3]>);
static_assert(snicholls::outer_product_range<std::span<const double>>);
static_assert(snicholls::outer_product_range<decltype(std::views::iota(0, 4))>);
static_assert(!snicholls::outer_product_range<std::ranges::istream_view<int>>);
static_assert(decltype(outer_product(std::declval<std::list<int>&>(), std::declval<vi&>()))::random_access == false);
template <typename P>
concept indexable = requires(const P& p) { p[0]; };
static_assert(!indexable<decltype(outer_product(std::declval<std::list<int>&>()))>);
static_assert(indexable<decltype(outer_product(std::declval<vi&>(), std::declval<std::array<int, 2>&>()))>);

constexpr std::size_t four_by_four_by_four_by_four()
{
    constexpr std::array<std::string_view, 4> a{"a", "b", "c", "d"};
    constexpr std::array b{1, 2, 3, 4};
    constexpr std::array c{'w', 'x', 'y', 'z'};
    constexpr std::array d{0.5, 1.5, 2.5, 3.5};
    const auto p = outer_product(a, b, c, d);
    std::size_t n = 0, last = 0;
    for (auto it = p.begin(); it != p.end(); ++it, ++n)
        last = p.flat_index(it.index());
    return n * 1000 + last;
}
static_assert(four_by_four_by_four_by_four() == 256 * 1000 + 255);

TEST(OuterProductAnyContainer, VectorOfStringsByArrayOfStringViewsAndMore)
{
    const std::vector<std::string> names{"USDC", "USDT", "ETH", "TRX"};
    const std::array<std::string_view, 4> chains{"base", "arbitrum", "ethereum", "tron"};
    const std::list<int> years{2027, 2028, 2029, 2030};
    const std::set<char> metals{'a', 'g', 'p', 't'};
    const auto p = outer_product(names, chains, years, metals);
    static_assert(std::is_same_v<decltype(p)::elements_type,
                                 std::tuple<const std::string&, const std::string_view&, const int&, const char&>>);
    EXPECT_EQ(p.size(), 256u);
    EXPECT_EQ(p.extents(), (std::array<std::size_t, 4>{4, 4, 4, 4}));
    std::size_t n = 0;
    for (auto it = p.begin(); it != p.end(); ++it, ++n) {
        const auto& [name, chain, year, metal] = *it;
        const auto i = it.index();
        EXPECT_EQ(&name, &names[i[0]]);
        EXPECT_EQ(&chain, &chains[i[1]]);
        EXPECT_EQ(year, 2027 + int(i[2]));
        EXPECT_EQ(metal, *std::next(metals.begin(), std::ptrdiff_t(i[3])));
        EXPECT_EQ(it.flat(), n);
    }
    EXPECT_EQ(n, 256u);
    // totals along two of four axes, and over a sparse filter, work the same
    const auto t = marginal<1, 3>(p.where([](const std::string& s, auto, int y, char) { return s.size() == 4 && y < 2029; }),
                                  [](const auto&, const auto&, int y, char) { return y; }, 0, std::plus<>{});
    EXPECT_EQ((t[{0, 0}]), 2 * (2027 + 2028));   // USDC and USDT, base, 2027 and 2028
}

TEST(OuterProductAnyContainer, ForwardListMapDequeCArrayAndIota)
{
    const std::forward_list<int> f{1, 2, 3};
    const std::map<std::string, int> m{{"x", 10}, {"y", 20}};
    const std::deque<double> d{0.5};
    const int c[2]{7, 8};
    const auto p = outer_product(f, m, d, c, std::views::iota(0, 2));
    EXPECT_EQ(p.size(), 3u * 2 * 1 * 2 * 2);
    int sum = 0;
    for (auto [i, kv, x, ci, k] : p)
        sum += i + kv.second + ci + k + int(x * 2);
    EXPECT_EQ(sum, (6 * 8) + (30 * 12) + (15 * 12) + (1 * 12) + 24);
    const auto by_key = marginal<1>(p, [](int i, const auto& kv, double, int, int) { return i * kv.second; }, 0, std::plus<>{});
    EXPECT_EQ(by_key.cells()[0], 6 * 10 * 4);
}

TEST(OuterProductAnyContainer, RvalueContainersAreOwned)
{
    const auto p = outer_product(std::list<std::string>{"a", "b"}, std::set<int>{3, 1, 2});
    std::string s;
    for (const auto& [a, b] : p)
        s += a + std::to_string(b);
    EXPECT_EQ(s, "a1a2a3b1b2b3");
}

struct holding {
    std::string asset;
    std::string_view chain;
    int units;
};

template <typename... Ts>
struct my_cell {
    std::tuple<Ts...> parts;
    my_cell(Ts... ts) : parts(std::move(ts)...) {}
};

TEST(OuterProductCells, AStructOfTheCallers)
{
    const std::vector<std::string> assets{"USDC", "ETH"};
    const std::array<std::string_view, 2> chains{"base", "tron"};
    const std::array units{5, 6, 7};
    const auto p = snicholls::outer_product_as<holding>(assets, chains, units);
    static_assert(std::is_same_v<std::ranges::range_value_t<decltype(p)>, holding>);
    static_assert(std::ranges::forward_range<decltype(p)>);
    const holding h = p[5];
    EXPECT_EQ(h.asset, "USDC");
    EXPECT_EQ(h.chain, "tron");
    EXPECT_EQ(h.units, 7);
    // a test and a value may take the cell, or the elements
    const auto cells = p.where([](const holding& x) { return x.units != 6; });
    const auto by_chain = marginal<1>(cells, [](const holding& x) { return x.units; }, 0, std::plus<>{});
    EXPECT_EQ(by_chain.cells()[0], 24);
    const auto by_asset = marginal<0>(cells, [](const std::string&, std::string_view, int u) { return u; }, 0, std::plus<>{});
    EXPECT_EQ(by_asset.cells()[1], 24);
}

TEST(OuterProductCells, ATemplateGivenTheValueTypes)
{
    const std::vector<std::string> a{"x", "y"};
    const std::array<std::string_view, 2> b{"p", "q"};
    const auto pairs = snicholls::outer_product_as<std::pair>(a, b);
    static_assert(std::is_same_v<std::ranges::range_value_t<decltype(pairs)>, std::pair<std::string, std::string_view>>);
    EXPECT_EQ(pairs[3], (std::pair<std::string, std::string_view>{"y", "q"}));

    const std::list<int> c{1, 2};
    const auto tuples = snicholls::outer_product_as<std::tuple>(a, b, c);
    static_assert(std::is_same_v<std::ranges::range_value_t<decltype(tuples)>, std::tuple<std::string, std::string_view, int>>);
    EXPECT_EQ(*std::next(tuples.begin(), 7), (std::tuple<std::string, std::string_view, int>{"y", "q", 2}));

    const auto mine = snicholls::outer_product_as<my_cell>(a, b, c, std::vector<double>{0.25});
    static_assert(std::is_same_v<std::ranges::range_value_t<decltype(mine)>, my_cell<std::string, std::string_view, int, double>>);
    EXPECT_EQ(std::get<3>((*mine.begin()).parts), 0.25);
}

TEST(OuterProductCells, AnyTypeAFunctionReturns)
{
    const std::vector<std::string> a{"ab", "c"};
    const std::array b{1, 2, 3};
    const auto p = snicholls::outer_product_with([](const std::string& s, int n) { return std::string(std::size_t(n), s[0]); }, a, b);
    static_assert(std::is_same_v<std::ranges::range_value_t<decltype(p)>, std::string>);
    std::vector<std::string> got(p.begin(), p.end());
    EXPECT_EQ(got, (std::vector<std::string>{"a", "aa", "aaa", "c", "cc", "ccc"}));
    // a capturing function: the view stays a view (assignable)
    int scale = 10;
    auto q = snicholls::outer_product_with([scale](int x, int y) { return scale * x + y; }, b, b);
    static_assert(std::ranges::view<decltype(q)>);
    auto r = q;
    r = q;
    EXPECT_EQ(r[5], 22 + 1);
    const auto big = r.where([](int v) { return v > 30; });
    static_assert(std::ranges::view<std::remove_const_t<decltype(big)>>);
    EXPECT_EQ(std::ranges::distance(big), 3);
    EXPECT_EQ((*big.begin()), 31);
    EXPECT_EQ(std::get<0>(big.begin().elements()), 3);
}

TEST(GroupedAxis, FlattensGroupsInOrder)
{
    const grouped_axis<std::string> asset{{"stables", {"USDC", "USDT", "USDT0"}}, {"gold", {"XAUT"}}, {"none", {}}, {"native", {"ETH", "TRX"}}};
    EXPECT_EQ(asset.size(), 6u);
    EXPECT_EQ(asset.group_count(), 4u);
    EXPECT_EQ(asset.group_name(1), "gold");
    EXPECT_EQ(asset.group_of(3), 1u);
    EXPECT_EQ(asset.group_of(5), 3u);
    EXPECT_EQ(asset.group(2).size(), 0u);
    ASSERT_EQ(asset.group(3).size(), 2u);
    EXPECT_EQ(asset.group(3)[0], "ETH");
    EXPECT_EQ(asset.members()[2], "USDT0");
    static_assert(snicholls::member_grouping<grouped_axis<int>>);
    static_assert(snicholls::outer_product_range<grouped_axis<int>&>);
}

TEST(GroupedAxis, EmptyAxis)
{
    const grouped_axis<int> none;
    EXPECT_EQ(none.size(), 0u);
    EXPECT_EQ(none.group_count(), 0u);
    EXPECT_EQ(outer_product(none, vi{1}).size(), 0u);
}

TEST(GroupTotals, SubtotalsPerGroupAlongOneAxis)
{
    grouped_axis<int> holder;
    holder.add("ledger", {1});
    holder.add("kms", {2, 3, 4});
    holder.add("empty", {});
    const vi chain{10, 100};
    const auto p = outer_product(chain, holder);
    const auto t = marginal<0, 1>(p, [](int c, int h) { return c * h; }, 0, std::plus<>{});

    const auto g = snicholls::group_totals(t, 1, holder, 0, std::plus<>{});
    EXPECT_EQ(g.extents(), (std::array<std::size_t, 2>{2, 3}));
    EXPECT_EQ((g[{0, 0}]), 10);
    EXPECT_EQ((g[{0, 1}]), 90);
    EXPECT_EQ((g[{1, 1}]), 900);
    EXPECT_EQ((g[{1, 2}]), 0);

    const auto seeded = marginal<0, 1>(p.where([](int c, int h) { return c == 10 || h == 1; }),
                                       [](int c, int h) { return c * h; }, std::plus<>{});
    const auto gs = snicholls::group_totals(seeded, 1, holder, std::plus<>{});
    EXPECT_EQ((gs[{1, 0}]), std::optional<int>(100));
    EXPECT_FALSE((gs[{1, 1}]).has_value());
    EXPECT_FALSE((gs[{0, 2}]).has_value());
    EXPECT_EQ((gs[{0, 1}]), std::optional<int>(90));

    const auto failing = snicholls::group_totals(t, 1, holder, 0, capped_add);
    EXPECT_TRUE(failing.is_err());   // 900 > 100
}

} // namespace
