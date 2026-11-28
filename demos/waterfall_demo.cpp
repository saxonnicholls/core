//
//  waterfall_demo.cpp
//  snicholls-core
//
//  Demo for <snicholls/core/waterfall.hpp>: the stablecoin ladder. Buy 100 USDC: the broker quotes 100 and fills 10,
//  and the rest walks the ladder (a deposit product behind its hours, a Uniswap pool behind a peg guard and three
//  caps, Morpho with a retry, and the CEXs as a nested waterfall, cheapest first). Then a plan the compiler checks,
//  the same ladder from configuration, and every exhausted policy. Exits non-zero if any result is not the one
//  documented.
//

#include <snicholls/core/waterfall.hpp>
#include <snicholls/core/acout.hpp>
#include <snicholls/core/backoff.hpp>
#include <snicholls/core/money/money.hpp>
#include <snicholls/core/token/tokens.hpp>
#include <snicholls/core/uint256.hpp>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <map>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char* what)
{
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok)
        ++failures;
}

using namespace snicholls;
using namespace snicholls::wf;

//! [desk]
using usdc = money_of<token::ethereum::USDC>;
constexpr usdc operator""_usdc(unsigned long long whole) { return usdc::from_units(whole * 1'000'000ULL); }
constexpr finance::ratio bps(std::int64_t n) { return {n, 10'000}; }

enum class venue_error { timeout, rejected };

struct ticket {   // what an action hands back: the venue's reference
    std::string_view venue;
    int id;
    void print(std::ostream& os) const { os << venue << " #" << id; }
};

struct desk {   // the context: the venues' state as the desk sees it, changed by the actions
    usdc broker_quote = 100_usdc, broker_stock = 10_usdc;   // the broker quotes 100 but has 10
    bool deposit_open = true;
    usdc deposit_limit = 40_usdc;
    int pool_off_peg_bps = 10;
    usdc pool_depth = 200_usdc, lp_balance = 30_usdc;
    int morpho_timeouts = 1;   // the first call times out
    bool okx_wired = false;
    std::vector<std::string> log;
};

using step_result = result<wf::fill<usdc, ticket>, venue_error>;

step_result buy(desk& d, std::string_view venue, const usdc& q)
{
    d.log.push_back(std::string(venue) + " " + to_string(q.to_money()));
    return ok(wf::fill<usdc, ticket>{q, {venue, static_cast<int>(d.log.size())}});
}

// A guard with its reason: result<void, std::string>.
constexpr auto within_peg(int band_bps)
{
    return [band_bps](const desk& d) -> result<void, std::string> {
        if (d.pool_off_peg_bps < band_bps)
            return ok();
        return err("pool " + std::to_string(d.pool_off_peg_bps) + " bps off peg");
    };
}

//! [desk]

struct quotes {   // the caller's data: capacity and cost per venue
    std::int64_t treasury, deposit, morpho, okx;
};

} // namespace

int main()
{
    std::printf("snicholls-core waterfall demo\n\n");

    std::puts("The stablecoin ladder");
    //! [ladder]
    const auto cexs = waterfall(
        tier("okx").when(named("OKX adapter not wired", [](const desk& d) { return d.okx_wired; }))
            .cost([](const desk&) { return bps(6); })
            .take([](const usdc& q, desk& d) { return buy(d, "okx", q); }),
        tier("kraken").cost([](const desk&) { return bps(7); })
            .take([](const usdc& q, desk& d) { return buy(d, "kraken", q); }))
        .order_by(cost, then_written_order);   // cheapest first, ties by the order written

    const auto source_usdc = waterfall(
        tier("broker").cap(named("quote", [](const desk& d) { return d.broker_quote; }))
            .cost([](const desk&) { return bps(2); })
            .take([](const usdc& q, desk& d) {   // fills what it has, not what it quoted: a partial
                const usdc got = q < d.broker_stock ? q : d.broker_stock;
                d.broker_stock = *subtract(d.broker_stock, got);
                d.broker_quote = d.broker_stock;
                return buy(d, "broker", got);
            }),
        tier("deposit").when(named("deposit product closed", [](const desk& d) { return d.deposit_open; }))
            .cap(named("deposit limit", [](const desk& d) { return d.deposit_limit; }))
            .cost([](const desk&) { return bps(3); })
            .take([](const usdc& q, desk& d) { return buy(d, "deposit", q); }),
        tier("uniswap").when(within_peg(50))
            .cap(named("peg band", [](const desk& d) {   // 50 bps of band, 40 left: 1 USDC per bps of depth/100
                     return usdc::from_units(uint256{static_cast<std::uint64_t>(50 - d.pool_off_peg_bps)} *
                                             uint256{625'000});
                 }),
                 named("depth fraction", [](const desk& d) { return usdc::from_units(d.pool_depth.magnitude() / uint256{5}); }),
                 named("LP balance", [](const desk& d) { return d.lp_balance; }))
            .cost([](const desk&) { return bps(5); })
            .take([](const usdc& q, desk& d) { return buy(d, "uniswap", q); }),
        tier("morpho").cap([](const desk&) { return 15_usdc; })
            .cost([](const desk&) { return bps(8); })
            .take([](const usdc& q, desk& d) -> step_result {
                if (d.morpho_timeouts-- > 0)
                    return err(venue_error::timeout);
                return buy(d, "morpho", q);
            })
            .retry(backoff_policy{}, 3, [](const backoff_policy& p, std::uint32_t retry) {
                (void)backoff_delay(p, retry, 0.5);   // the caller's own sleep goes here
            }),
        tier("cex").take(cexs));   // a tier can be a waterfall

    desk today;
    const auto out = source_usdc(100_usdc, today);   // run: the actions are called, the rest re-planned after each
    acout{} << out << '\n';
    //! [ladder]
    check(out.complete() && out.status == outcome_status::complete, "100 USDC bought");
    check(out.from("broker") == 10_usdc, "the broker filled 10 of the 100 it quoted");
    check(out.from("deposit") == 40_usdc && out.find("deposit")->status == step_status::taken, "the deposit product, to its limit");
    check(out.from("uniswap") == 25_usdc && out.find("uniswap")->binding_cap == "peg band", "the pool, held by its peg band");
    check(out.find("morpho")->attempts == 2 && out.from("morpho") == 15_usdc, "Morpho timed out once, then filled");
    check(out.find("okx")->status == step_status::refused && out.find("okx")->reason == "OKX adapter not wired",
          "OKX refused, with its reason");
    check(out.from("cex") == 10_usdc && out.find("kraken")->group == "cex", "the rest from the CEXs, a nested waterfall");
    check(*out.blended(cost) == finance::ratio{91, 200'000}, "blended cost 4.55 bps, exactly");
    check(out.excluded().size() == 1 && out.shortfall_reason().empty(), "one tier excluded, no shortfall");
    check(out.find("broker")->status == step_status::partial && out.steps.front().name == "broker", "the partial first");

    std::puts("\nThe plan over the same quotes calls no action, and trusts the broker's quote");
    desk quoted;
    const auto planned = source_usdc.plan(100_usdc, quoted);
    acout{} << planned << '\n';
    check(planned.from("broker") == 100_usdc && quoted.log.empty(), "planned: all from the broker, nothing bought");

    std::puts("\nA plan checked by the compiler");
    //! [plan]
    constexpr auto ladder = waterfall(
        tier("treasury").cap([](const quotes& q) { return q.treasury; }),
        tier("deposit").cap([](const quotes& q) { return q.deposit; }).cost([](const quotes&) { return bps(3); }),
        tier("morpho").cap([](const quotes& q) { return q.morpho; }).cost([](const quotes&) { return bps(2); }),
        tier("okx").cap([](const quotes& q) { return q.okx; }).cost([](const quotes&) { return bps(9); }))
        .order_by(cost, then_written_order);

    constexpr quotes q{.treasury = 30, .deposit = 50, .morpho = 40, .okx = 500};
    static_assert(ladder.plan(100, q).complete());
    static_assert(ladder.plan(100, q).from("morpho") == 40 && ladder.plan(100, q).from("deposit") == 30);
    static_assert(*ladder.plan(100, q).blended(cost) == finance::ratio{17, 100'000});   // (30*0 + 40*2 + 30*3) bps / 100
    //! [plan]
    constexpr bool fixed = ladder.plan(100, q).steps[0].name == "treasury" && ladder.plan(100, q).steps[1].name == "morpho";
    check(fixed, "cheapest first: treasury, morpho, deposit; okx not reached");

    std::puts("\nThe same ladder from configuration");
    //! [configured]
    using configured_tier = any_tier<usdc, desk, ticket, venue_error>;
    const std::map<std::string_view, configured_tier> venues{
        {"kraken", tier("kraken").take([](const usdc& q, desk& d) { return buy(d, "kraken", q); })},
        {"deposit", tier("deposit").cap([](const desk& d) { return d.deposit_limit; })
                        .take([](const usdc& q, desk& d) { return buy(d, "deposit", q); })},
        {"cexs", tier("cexs").take(cexs)}};
    std::vector<configured_tier> chosen;
    for (std::string_view name : {"deposit", "cexs"})   // the order from a config file
        chosen.push_back(venues.at(name));
    desk config_desk;
    const auto configured = waterfall(chosen).otherwise(fail_with(venue_error::rejected))(70_usdc, config_desk);
    //! [configured]
    acout{} << configured << '\n';
    check(configured.complete() && configured.from("deposit") == 40_usdc && configured.from("kraken") == 30_usdc,
          "deposit, then the CEXs");
    check(configured.steps.size() == 3 && chosen.front().name() == "deposit", "three leaves, the nested ones included");
    check(waterfall(chosen).plan(70_usdc, config_desk).from("deposit") == 40_usdc, "plans too");

    std::puts("\nWhen the tiers run out");
    const auto thin = waterfall(
        tier("deposit").cap([](const desk& d) { return d.deposit_limit; })
            .take([](const usdc& q, desk& d) { return buy(d, "deposit", q); })
            .undo([](const wf::fill<usdc, ticket>& f, desk& d) -> result<void, venue_error> {
                d.log.push_back("undo " + std::string(f.detail.venue));
                return ok();
            }),
        tier("broker").take([](const usdc& q, desk& d) { return buy(d, "broker", q < 5_usdc ? q : 5_usdc); }));
    desk d1, d2, d3, d4, d5;
    const auto partial = thin(100_usdc, d1);
    check(partial.status == outcome_status::partial && partial.filled == 45_usdc && partial.ok(), "accept_partial");
    std::printf("  %s\n", partial.shortfall_reason().c_str());
    const auto failed = thin.otherwise(fail_with(venue_error::rejected))(100_usdc, d2);
    check(failed.status == outcome_status::failed && failed.error == venue_error::rejected, "fail_with");
    check(thin.otherwise(at_least(40_usdc))(100_usdc, d3).status == outcome_status::partial, "at_least, met");
    const auto undone = thin.otherwise(all_or_nothing)(100_usdc, d4);
    acout{} << undone << '\n';
    check(undone.status == outcome_status::undo_failed && undone.filled == 5_usdc &&
              undone.find("deposit")->undo == undo_status::undone &&
              undone.find("broker")->undo == undo_status::unavailable,
          "all_or_nothing: the deposit undone, the broker has no undo");
    const auto queued = thin.otherwise(fallback([](const usdc& rest, desk& d) { return buy(d, "queue", rest); }))(100_usdc, d5);
    check(queued.status == outcome_status::fallen_back && queued.last_resort->got == 55_usdc && queued.complete(),
          "fallback: the rest queued");

    std::puts("\nStop rules");
    desk d6, d7;
    const auto yes_no = thin.until(first_success)(100_usdc, d6);
    check(yes_no.from("deposit") == 40_usdc && yes_no.find("broker")->status == step_status::not_reached, "first_success");
    d7.deposit_open = false;
    const auto audit = source_usdc.until(every_tier)(5_usdc, d7);   // the broker alone covers 5
    check(audit.find("deposit")->status == step_status::refused && audit.find("okx")->status == step_status::refused &&
              audit.find("uniswap")->status == step_status::not_reached && d7.log.size() == 1,
          "every_tier: each tier's guard recorded after the need is met, nothing more bought");
    check(source_usdc(5_usdc, d7).find("okx")->status == step_status::not_reached, "until(filled) stops at the broker");
    check(source_usdc(0_usdc, d7).status == outcome_status::invalid_need, "a zero need is refused before any tier");

    std::printf(failures == 0 ? "\nwaterfall demo: ok\n" : "\nwaterfall demo: FAILED\n");
    return failures == 0 ? 0 : 1;
}
