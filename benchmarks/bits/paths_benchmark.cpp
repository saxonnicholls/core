//
//  paths_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  snicholls::bits::running_extremes and first_hit on 4,096 random paths of 64 steps (and of 20) against the loop
//  that takes one step at a time. main() first checks that the byte-table forms and the loops give the same extremes
//  and the same first hits for every path, and refuses to benchmark if one differs.
//

#include <snicholls/core/bits/paths.hpp>

#include <snicholls/core/stats/random.hpp>

#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using namespace snicholls::bits;

const std::vector<std::uint64_t>& words()
{
    static const std::vector<std::uint64_t> data = [] {
        std::vector<std::uint64_t> v(4096);
        snicholls::stats::wyrand g(2);
        for (auto& w : v)
            w = g();
        return v;
    }();
    return data;
}

extremes extremes_by_hand(path p)
{
    extremes e{};
    int at = 0;
    for (unsigned t = 0; t < p.length; ++t) {
        at += ((p.steps >> t) & 1u) != 0 ? 1 : -1;
        e.max = at > e.max ? at : e.max;
        e.min = at < e.min ? at : e.min;
    }
    return e;
}

unsigned first_hit_by_hand(path p, int level)
{
    int at = 0;
    for (unsigned t = 0; t < p.length; ++t) {
        at += ((p.steps >> t) & 1u) != 0 ? 1 : -1;
        if (at == level)
            return t + 1;
    }
    return never;
}

struct core_way {
    static extremes run(path p) { return running_extremes(p); }
    static unsigned hit(path p, int level) { return first_hit(p, level); }
};
struct by_hand {
    static extremes run(path p) { return extremes_by_hand(p); }
    static unsigned hit(path p, int level) { return first_hit_by_hand(p, level); }
};

template <typename Way>
void BM_Extremes(benchmark::State& state)
{
    const auto& data = words();
    const auto length = static_cast<unsigned>(state.range(0));
    for (auto _ : state) {
        int sum = 0;
        for (const std::uint64_t w : data) {
            const extremes e = Way::run(path{w, length});
            sum += e.max - e.min;
        }
        benchmark::DoNotOptimize(sum);
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(data.size()));
}
BENCHMARK(BM_Extremes<core_way>)->Name("BM_RunningExtremes_Core")->Arg(64)->Arg(20);
BENCHMARK(BM_Extremes<by_hand>)->Name("BM_RunningExtremes_HandWritten")->Arg(64)->Arg(20);

template <typename Way>
void BM_FirstHit(benchmark::State& state)
{
    const auto& data = words();
    for (auto _ : state) {
        unsigned sum = 0;
        for (const std::uint64_t w : data)
            sum += Way::hit(path{w, 64}, 6);
        benchmark::DoNotOptimize(sum);
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(data.size()));
}
BENCHMARK(BM_FirstHit<core_way>)->Name("BM_FirstHit_Core");
BENCHMARK(BM_FirstHit<by_hand>)->Name("BM_FirstHit_HandWritten");

bool fair()
{
    for (const std::uint64_t w : words())
        for (const unsigned length : {64u, 20u}) {
            const path p{w, length};
            if (!(core_way::run(p) == by_hand::run(p)) || core_way::hit(p, 6) != by_hand::hit(p, 6) || core_way::hit(p, -3) != by_hand::hit(p, -3))
                return false;
        }
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    if (!fair()) {
        std::fprintf(stderr, "paths benchmark: fairness check FAILED - the results differ; not benchmarking\n");
        return 1;
    }
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv))
        return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
