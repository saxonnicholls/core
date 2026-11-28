//
//  waterfall_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  A five-tier ladder, cheapest first, over 4,096 scenarios of capacities and costs: wf::waterfall's plan and run
//  (the tuple form, and the run-time list for the run) against the same greedy fill written by hand, the
//  asoMonoRepo1-style loop in exact integers: order the tiers by (cost, preference), take the least of capacity and
//  need from each, call the action, keep the blended numerator. main() runs a fairness check first and refuses to
//  benchmark if any side disagrees on any scenario, tier by tier (CLAUDE.md "Zero overhead").
//

#include <snicholls/core/waterfall.hpp>

#include <benchmark/benchmark.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using namespace snicholls;
using namespace snicholls::wf;

constexpr std::size_t tiers = 5;
constexpr std::int64_t need = 1'000;

struct scenario {
    std::array<std::int64_t, tiers> capacity;
    std::array<std::int64_t, tiers> cost_bps;
    std::array<std::int64_t, tiers> taken;   // filled in by the actions
};

std::vector<scenario> make_scenarios()
{
    std::vector<scenario> out(4096);
    std::uint64_t x = 0x243f6a8885a308d3ULL;
    auto next = [&] { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; };
    for (auto& s : out)
        for (std::size_t i = 0; i < tiers; ++i) {
            s.capacity[i] = static_cast<std::int64_t>(next() % 400);
            s.cost_bps[i] = static_cast<std::int64_t>(next() % 8);   // ties are common
            s.taken[i] = 0;
        }
    return out;
}

std::vector<scenario>& scenarios()
{
    static auto s = make_scenarios();
    return s;
}

// The action both sides call: take what was asked from tier i, all of it.
result<wf::fill<std::int64_t>, int> take_from(scenario& s, std::size_t i, std::int64_t asked)
{
    s.taken[i] += asked;
    return ok(wf::fill<std::int64_t>{asked, {}});
}

template <std::size_t I>
constexpr auto ladder_tier(std::string_view name)
{
    return tier(name)
        .cap([](const scenario& s) { return s.capacity[I]; })
        .cost([](const scenario& s) { return s.cost_bps[I]; })
        .take([](const std::int64_t& q, scenario& s) { return take_from(s, I, q); });
}

const auto ladder = waterfall(ladder_tier<0>("t0"), ladder_tier<1>("t1"), ladder_tier<2>("t2"), ladder_tier<3>("t3"),
                              ladder_tier<4>("t4"))
                        .order_by(cost, then_written_order);

const auto& list_ladder()
{
    using any = any_tier<std::int64_t, scenario, no_detail, int>;
    static const auto w = waterfall(std::vector<any>{ladder_tier<0>("t0"), ladder_tier<1>("t1"), ladder_tier<2>("t2"),
                                                     ladder_tier<3>("t3"), ladder_tier<4>("t4")})
                              .order_by(cost, then_written_order);
    return w;
}

struct hand_result {
    std::array<std::int64_t, tiers> filled{};
    std::int64_t total = 0;
    std::int64_t cost_numerator = 0;
};

// The loop by hand: order by (cost, preference), greedy fill, optionally calling the action.
template <bool Act>
hand_result by_hand(scenario& s)
{
    std::array<std::size_t, tiers> order{0, 1, 2, 3, 4};
    for (std::size_t i = 1; i < tiers; ++i)   // insertion sort: stable, so ties keep the written order
        for (std::size_t j = i; j > 0 && s.cost_bps[order[j]] < s.cost_bps[order[j - 1]]; --j)
            std::swap(order[j], order[j - 1]);
    hand_result r;
    std::int64_t remaining = need;
    for (std::size_t k = 0; k < tiers && remaining > 0; ++k) {
        const std::size_t i = order[k];
        const std::int64_t ask = s.capacity[i] < remaining ? s.capacity[i] : remaining;
        if (ask == 0)
            continue;
        std::int64_t got = ask;
        if constexpr (Act)   // the benchmark's own switch, not a dispatch over types
            got = take_from(s, i, ask).unwrap_unchecked().quantity;
        r.filled[i] = got;
        r.cost_numerator += got * s.cost_bps[i];
        remaining -= got;
    }
    r.total = need - remaining;
    return r;
}

template <class O>
bool agrees(const O& out, const hand_result& h)
{
    if (out.filled != h.total)
        return false;
    for (std::size_t i = 0; i < tiers; ++i) {
        const char name[] = {'t', static_cast<char>('0' + i), '\0'};
        if (out.from(name) != h.filled[i])
            return false;
    }
    const auto b = out.blended(cost);
    return h.total == 0 ? !b : (b && *b == finance::ratio{h.cost_numerator, h.total});
}

void plan_library(benchmark::State& state)
{
    for (auto _ : state)
        for (const auto& s : scenarios()) {
            auto out = ladder.plan(need, s);
            benchmark::DoNotOptimize(out.filled);
        }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(scenarios().size()));
}

void plan_hand(benchmark::State& state)
{
    for (auto _ : state)
        for (auto& s : scenarios()) {
            auto r = by_hand<false>(s);
            benchmark::DoNotOptimize(r);
        }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(scenarios().size()));
}

void run_library(benchmark::State& state)
{
    for (auto _ : state)
        for (auto& s : scenarios()) {
            auto out = ladder(need, s);
            benchmark::DoNotOptimize(out.filled);
        }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(scenarios().size()));
}

void run_list(benchmark::State& state)
{
    for (auto _ : state)
        for (auto& s : scenarios()) {
            auto out = list_ladder()(need, s);
            benchmark::DoNotOptimize(out.filled);
        }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(scenarios().size()));
}

void run_hand(benchmark::State& state)
{
    for (auto _ : state)
        for (auto& s : scenarios()) {
            auto r = by_hand<true>(s);
            benchmark::DoNotOptimize(r);
        }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(scenarios().size()));
}

BENCHMARK(plan_library);
BENCHMARK(plan_hand);
BENCHMARK(run_library);
BENCHMARK(run_list);
BENCHMARK(run_hand);

} // namespace

int main(int argc, char** argv)
{
    for (auto& s : scenarios()) {
        const hand_result h = by_hand<false>(s);
        scenario a = s, b = s, c = s;
        const hand_result acted = by_hand<true>(c);
        const auto run = ladder(need, a);
        const auto listed = list_ladder()(need, b);
        if (!agrees(ladder.plan(need, s), h) || !agrees(run, h) || !agrees(listed, h) || !agrees(run, acted) ||
            a.taken != c.taken || b.taken != c.taken) {
            std::fprintf(stderr, "waterfall_benchmark: the fairness check failed: the sides disagree\n");
            return 1;
        }
    }
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
