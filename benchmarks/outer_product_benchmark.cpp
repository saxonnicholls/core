//
//  outer_product_benchmark.cpp
//  snicholls-core
//
//  snicholls::marginal over a filtered outer_product against the hand-written triple loop: 40 assets × 40 holders ×
//  4 chains (EigenGold's dense size), every third cell dropped by the test, the per-asset-and-chain totals of
//  the same integer values in the same order. main() runs a fairness check first and refuses to benchmark if the
//  tables differ (CLAUDE.md "Zero overhead").
//

#include <snicholls/core/outer_product.hpp>

#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <vector>

namespace {

std::vector<std::int64_t> axis(std::size_t n, std::int64_t step)
{
    std::vector<std::int64_t> out(n);
    for (std::size_t i = 0; i < n; ++i)
        out[i] = static_cast<std::int64_t>(i) * step + 1;
    return out;
}

const std::vector<std::int64_t> assets = axis(40, 7);
const std::vector<std::int64_t> holders = axis(40, 11);
const std::vector<std::int64_t> chains = axis(4, 13);

bool exists(std::int64_t a, std::int64_t h, std::int64_t c) { return (a + h + c) % 3 != 0; }
std::int64_t value(std::int64_t a, std::int64_t h, std::int64_t c) { return a * 1000 + h * 10 + c; }

std::vector<std::int64_t> by_core()
{
    const auto p = snicholls::outer_product(assets, holders, chains);
    const auto t = snicholls::marginal<0, 2>(p.where(exists), value, std::int64_t{0}, std::plus<>{});
    return {t.cells().begin(), t.cells().end()};
}

std::vector<std::int64_t> by_hand()
{
    std::vector<std::int64_t> t(assets.size() * chains.size(), 0);
    for (std::size_t i = 0; i < assets.size(); ++i)
        for (std::size_t j = 0; j < holders.size(); ++j)
            for (std::size_t k = 0; k < chains.size(); ++k)
                if (exists(assets[i], holders[j], chains[k]))
                    t[i * chains.size() + k] += value(assets[i], holders[j], chains[k]);
    return t;
}

void BM_OuterProduct_Core(benchmark::State& state)
{
    for (auto _ : state)
        benchmark::DoNotOptimize(by_core());
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(assets.size() * holders.size() * chains.size()));
}
BENCHMARK(BM_OuterProduct_Core);

void BM_OuterProduct_HandWritten(benchmark::State& state)
{
    for (auto _ : state)
        benchmark::DoNotOptimize(by_hand());
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(assets.size() * holders.size() * chains.size()));
}
BENCHMARK(BM_OuterProduct_HandWritten);

} // namespace

int main(int argc, char** argv)
{
    if (by_core() != by_hand()) {
        std::fprintf(stderr, "outer_product benchmark: fairness check FAILED - the tables differ; not benchmarking\n");
        return 1;
    }
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv))
        return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
