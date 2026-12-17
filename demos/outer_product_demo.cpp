//
//  outer_product_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/outer_product.hpp>: a balances page, asset × holder × chain, with the axes as data, the
//  sparse cells, totals along any axes and subtotals per group. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/outer_product.hpp>
#include <snicholls/core/result.hpp>

#include <array>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <list>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace {
    // A stand-in for a ledger: units held, by asset, holder and chain (cents, to keep it whole).
    std::int64_t held(const std::string& asset, const std::string& holder, const std::string& chain)
    {
        if (asset == "ETH")
            return chain == "base" ? 0 : (holder == "safe" ? 300 : 40);
        return (holder == "safe" ? 1000 : 25) * (chain == "base" ? 2 : 1);
    }

    enum class too_much : std::uint8_t { overflow = 1 };

    // A cell type of the caller's.
    struct vintage {
        std::string metal;
        int year;
    };
} // namespace

int main()
{
    std::printf("snicholls-core outer_product demo\n");
    bool ok = true;

    //! [outer_product]
    // The axes are data: groups of names read from a configuration file.
    const snicholls::grouped_axis<std::string> assets{{"stables", {"USDC", "USDT"}}, {"native", {"ETH"}}};
    const std::vector<std::string> holders{"safe", "kms"};
    const std::vector<std::string> chains{"base", "ethereum"};

    // Every combination, lazily; then only the cells that exist (no ETH balance is kept on base here).
    const auto all = snicholls::outer_product(assets, holders, chains);
    const auto cells = all.where([](const std::string& a, const std::string&, const std::string& c) {
        return !(a == "ETH" && c == "base");
    });

    // Totals along any axes: per asset (axis 0), per asset and chain (0, 2), overall (none kept).
    const auto per_asset = snicholls::marginal<0>(cells, held, std::int64_t{0}, std::plus<>{});
    const auto per_asset_chain = snicholls::marginal<0, 2>(cells, held, std::int64_t{0}, std::plus<>{});
    const auto total = snicholls::marginal<>(cells, held, std::int64_t{0}, std::plus<>{});

    // Seeded instead of started at zero: a cell with nothing in it stays empty.
    const auto seeded = snicholls::marginal<0, 2>(cells, held, std::plus<>{});

    // Subtotals per group of assets, from the per-asset table.
    const auto per_group = snicholls::group_totals(per_asset, 0, assets, std::int64_t{0}, std::plus<>{});

    // A fold that can fail returns a result: here, a cap on any one total.
    const auto capped = snicholls::marginal<1>(cells, held, std::int64_t{0},
                                               [](std::int64_t acc, std::int64_t x) -> snicholls::result<std::int64_t, too_much> {
                                                   if (acc + x > 3000)
                                                       return snicholls::err(too_much::overflow);
                                                   return snicholls::ok(acc + x);
                                               });
    //! [outer_product]

    std::size_t n = 0;
    for (auto it = cells.begin(); it != cells.end(); ++it, ++n) {
        const auto& [a, h, c] = *it;
        std::printf("  [%zu] %-4s %-4s %-8s %lld\n", it.flat(), a.c_str(), h.c_str(), c.c_str(),
                    static_cast<long long>(held(a, h, c)));
    }
    std::printf("  %zu of %zu cells exist\n", n, all.size());
    for (std::size_t i = 0; i < assets.size(); ++i)
        std::printf("  %-4s %lld\n", assets.members()[i].c_str(), static_cast<long long>(per_asset[{i}]));
    for (std::size_t g = 0; g < assets.group_count(); ++g)
        std::printf("  %-8s %lld\n", assets.group_name(g).c_str(), static_cast<long long>(per_group[{g}]));
    std::printf("  total %lld; ETH on base %s; per holder %s\n", static_cast<long long>(total[{}]),
                seeded[{2, 0}] ? "held" : "no cell", capped ? "within the cap" : "over the cap");

    ok &= all.size() == 12 && n == 10;
    ok &= per_asset[{0}] == 2050 + 1025 && per_asset[{2}] == 340;
    ok &= (per_asset_chain[{0, 0}]) == 2050 && (per_asset_chain[{2, 0}]) == 0;
    ok &= per_group[{0}] == 6150 && per_group[{1}] == 340;
    ok &= total[{}] == 6490;
    ok &= !(seeded[{2, 0}]).has_value() && (seeded[{2, 1}]) == std::optional<std::int64_t>(340);
    ok &= capped.is_err();

    //! [cells]
    // Any containers, any element types, any number of axes; the cell is the caller's choice.
    const std::list<std::string> metals{"AU", "AG", "PT", "PD"};
    const std::set<int> years{2027, 2028, 2029, 2030};
    const std::array<std::string_view, 4> vaults{"EEAU", "EEAG", "EEPT", "EEPD"};
    const std::vector<char> tiers{'a', 'b', 'c', 'd'};

    const auto tuples = snicholls::outer_product(metals, years, vaults, tiers);              // tuple of references
    const auto as_struct = snicholls::outer_product_as<vintage>(metals, years);             // vintage{metal, year}
    const auto as_pairs = snicholls::outer_product_as<std::pair>(metals, years);            // std::pair<std::string, int>
    const auto as_names = snicholls::outer_product_with(                                    // whatever f returns
        [](const std::string& m, int y) { return m + "-" + std::to_string(y); }, metals, years);

    // A test takes the cell or the elements; it.elements() is the tuple of references whatever the cell.
    const auto recent = as_struct.where([](const vintage& v) { return v.year >= 2029; });
    const auto first = *recent.begin();
    const auto [metal, year] = recent.begin().elements();
    //! [cells]

    std::printf("  %zu cells of 4 x 4 x 4 x 4; first recent %s %d; pair %s %d; name %s\n", tuples.size(),
                first.metal.c_str(), first.year, (*as_pairs.begin()).first.c_str(), (*as_pairs.begin()).second,
                (*std::next(as_names.begin(), 5)).c_str());
    ok &= tuples.size() == 256 && tuples.extents()[3] == 4;
    ok &= first.metal == "AU" && first.year == 2029 && metal == "AU" && year == 2029;
    ok &= *as_pairs.begin() == std::pair<std::string, int>{"AU", 2027};
    ok &= *std::next(as_names.begin(), 5) == "AG-2028";
    ok &= std::get<2>(all.at({2, 1, 1})) == "ethereum" && all.multi_index(all.flat_index({2, 1, 1})) == all.multi_index(11);

    std::printf(ok ? "outer_product demo: ok\n" : "outer_product demo: FAILED\n");
    return ok ? 0 : 1;
}
