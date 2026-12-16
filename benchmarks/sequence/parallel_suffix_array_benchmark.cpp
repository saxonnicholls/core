//
//  parallel_suffix_array_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The cost of running SA-IS in rounds of blocks on one thread: sa_is_parallel with the sequential runner against
//  sa_is, on 1 MiB of random DNA. Core has no threads, so this is the overhead the rounds add for a thread pool to
//  recover; the threaded comparison with libsais runs in ts-moveables. main() refuses to benchmark if the two
//  suffix arrays differ (CLAUDE.md "Zero overhead").
//

#include <snicholls/core/sequence/parallel_suffix_array.hpp>

#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

namespace {

namespace sq = snicholls::sequence;
constexpr std::size_t n = std::size_t{1} << 20;
constexpr sq::parallel_layout layout{8, std::size_t{1} << 14};

const std::vector<std::uint8_t>& dna()
{
    static const std::vector<std::uint8_t> t = [] {
        std::vector<std::uint8_t> v(n);
        std::uint64_t x = 0x243f6a8885a308d3ULL;
        for (auto& c : v) {
            x ^= x << 13, x ^= x >> 7, x ^= x << 17;
            c = static_cast<std::uint8_t>("ACGT"[x & 3]);
        }
        return v;
    }();
    return t;
}

std::vector<std::uint32_t> by_sa_is(const std::vector<std::uint8_t>& t)
{
    std::vector<std::uint32_t> sa(t.size()), work(sq::sa_is_work_size(t.size(), 256));
    if (!sq::sa_is(t, std::span(sa), std::span(work)).is_ok())
        sa.clear();
    return sa;
}

std::vector<std::uint32_t> by_rounds(const std::vector<std::uint8_t>& t)
{
    std::vector<std::uint32_t> sa(t.size()), work(sq::sa_is_work_size(t.size(), 256));
    std::vector<std::uint32_t> scratch(sq::parallel_scratch_size(256, layout));
    if (!sq::sa_is_parallel(t, 256, std::span(sa), std::span(work), std::span(scratch), layout,
                            sq::sequential_runner{})
             .is_ok())
        sa.clear();
    return sa;
}

template <std::vector<std::uint32_t> (*Build)(const std::vector<std::uint8_t>&)>
void run(benchmark::State& s)
{
    const auto& t = dna();
    for (auto _ : s) {
        auto sa = Build(t);
        benchmark::DoNotOptimize(sa.data());
    }
    s.SetBytesProcessed(s.iterations() * static_cast<std::int64_t>(t.size()));
}

void parallel_suffix_array_dna_sa_is(benchmark::State& s) { run<by_sa_is>(s); }
void parallel_suffix_array_dna_rounds_one_thread(benchmark::State& s) { run<by_rounds>(s); }

BENCHMARK(parallel_suffix_array_dna_sa_is)->Unit(benchmark::kMillisecond);
BENCHMARK(parallel_suffix_array_dna_rounds_one_thread)->Unit(benchmark::kMillisecond);

} // namespace

int main(int argc, char** argv)
{
    const auto a = by_sa_is(dna());
    if (a.empty() || a != by_rounds(dna())) {
        std::fprintf(stderr, "parallel_suffix_array_benchmark: the fairness check failed: the suffix arrays differ\n");
        return 1;
    }
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
