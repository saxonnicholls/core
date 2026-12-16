//
//  suffix_array_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The suffix array of a 256 KiB text by sa_is against the naive sort (naive_suffix_array: std::sort with a
//  comparison of suffixes), on random DNA and on English-like words. Core benchmarks against the naive sort only;
//  ts-moveables benchmarks sa_is against libsais and divsufsort. main() refuses to benchmark if the two arrays differ
//  (CLAUDE.md "Zero overhead").
//

#include <snicholls/core/sequence/suffix_array.hpp>

#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string_view>
#include <vector>

namespace {

namespace sq = snicholls::sequence;
constexpr std::size_t n = std::size_t{1} << 18;

std::uint64_t next(std::uint64_t& x)
{
    x ^= x << 13, x ^= x >> 7, x ^= x << 17;
    return x;
}

const std::vector<std::uint8_t>& dna()
{
    static const std::vector<std::uint8_t> t = [] {
        std::vector<std::uint8_t> v(n);
        std::uint64_t x = 0x243f6a8885a308d3ULL;
        for (auto& c : v)
            c = static_cast<std::uint8_t>("ACGT"[next(x) & 3]);
        return v;
    }();
    return t;
}

const std::vector<std::uint8_t>& words()
{
    static const std::vector<std::uint8_t> t = [] {
        constexpr std::string_view vocabulary[] = {"the ", "of ", "and ", "suffix ", "array ", "induced ",
                                                   "sorting ", "is ", "linear ", "time ", "genome ", "repeat "};
        std::vector<std::uint8_t> v;
        std::uint64_t x = 0x13198a2e03707344ULL;
        while (v.size() < n)
            for (char c : vocabulary[next(x) % 12])
                if (v.size() < n)
                    v.push_back(static_cast<std::uint8_t>(c));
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

std::vector<std::uint32_t> by_naive(const std::vector<std::uint8_t>& t)
{
    std::vector<std::uint32_t> sa(t.size());
    sq::naive_suffix_array(t, std::span(sa));
    return sa;
}

template <const std::vector<std::uint8_t>& (*Text)(), std::vector<std::uint32_t> (*Build)(const std::vector<std::uint8_t>&)>
void run(benchmark::State& s)
{
    const auto& t = Text();
    for (auto _ : s) {
        auto sa = Build(t);
        benchmark::DoNotOptimize(sa.data());
    }
    s.SetBytesProcessed(s.iterations() * static_cast<std::int64_t>(t.size()));
}

void suffix_array_dna_sa_is(benchmark::State& s) { run<dna, by_sa_is>(s); }
void suffix_array_dna_naive(benchmark::State& s) { run<dna, by_naive>(s); }
void suffix_array_words_sa_is(benchmark::State& s) { run<words, by_sa_is>(s); }
void suffix_array_words_naive(benchmark::State& s) { run<words, by_naive>(s); }

BENCHMARK(suffix_array_dna_sa_is)->Unit(benchmark::kMillisecond);
BENCHMARK(suffix_array_dna_naive)->Unit(benchmark::kMillisecond);
BENCHMARK(suffix_array_words_sa_is)->Unit(benchmark::kMillisecond);
BENCHMARK(suffix_array_words_naive)->Unit(benchmark::kMillisecond);

} // namespace

int main(int argc, char** argv)
{
    for (const auto* t : {&dna(), &words()}) {
        const auto a = by_sa_is(*t);
        if (a.empty() || a != by_naive(*t)) {
            std::fprintf(stderr, "suffix_array_benchmark: the fairness check failed: the suffix arrays differ\n");
            return 1;
        }
    }
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
