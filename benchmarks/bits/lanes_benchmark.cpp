//
//  lanes_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Counting one base in 1 Mi bases packed two bits each (16,384 words): count_lanes_equal<2> a word at a time
//  against the loop that reads each base's two bits. The same data, the same answer; main() refuses to benchmark if
//  the two counts differ for any base (CLAUDE.md "Zero overhead").
//

#include <snicholls/core/bits/lanes.hpp>

#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

namespace bits = snicholls::bits;

const std::vector<std::uint64_t>& packed()
{
    static const std::vector<std::uint64_t> words = [] {
        std::vector<std::uint64_t> w(16384);
        std::uint64_t x = 0x9e3779b97f4a7c15ULL;
        for (auto& v : w) {
            x ^= x << 13, x ^= x >> 7, x ^= x << 17;
            v = x;
        }
        return w;
    }();
    return words;
}

std::size_t count_by_words(std::uint64_t base)
{
    std::size_t n = 0;
    for (const std::uint64_t w : packed())
        n += bits::count_lanes_equal<2>(w, base);
    return n;
}

std::size_t count_by_bases(std::uint64_t base)
{
    std::size_t n = 0;
    for (const std::uint64_t w : packed())
        for (unsigned i = 0; i < 32; ++i)
            n += ((w >> (2 * i)) & 3) == base ? 1 : 0;
    return n;
}

void lanes_count_base_by_words(benchmark::State& s)
{
    for (auto _ : s)
        benchmark::DoNotOptimize(count_by_words(2));
    s.SetItemsProcessed(s.iterations() * 32 * static_cast<std::int64_t>(packed().size()));
}

void lanes_count_base_by_bases(benchmark::State& s)
{
    for (auto _ : s)
        benchmark::DoNotOptimize(count_by_bases(2));
    s.SetItemsProcessed(s.iterations() * 32 * static_cast<std::int64_t>(packed().size()));
}

BENCHMARK(lanes_count_base_by_words);
BENCHMARK(lanes_count_base_by_bases);

} // namespace

int main(int argc, char** argv)
{
    for (std::uint64_t b = 0; b < 4; ++b)
        if (count_by_words(b) != count_by_bases(b)) {
            std::fprintf(stderr, "lanes_benchmark: the fairness check failed: the counts differ\n");
            return 1;
        }
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
