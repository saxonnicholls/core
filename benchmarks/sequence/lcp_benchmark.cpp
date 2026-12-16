//
//  lcp_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The LCP array of a 1 MiB text over four letters with repeats, from its suffix array: Kasai and Phi (with the
//  permuted LCP written out in suffix-array order) against the naive comparison of each pair of neighbours with
//  lcp_of. All three write the same array; main() refuses to benchmark if any two differ (CLAUDE.md "Zero overhead").
//

#include <snicholls/core/sequence/lcp.hpp>

#include <snicholls/core/sequence/suffix_array.hpp>

#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

namespace {

namespace sq = snicholls::sequence;
constexpr std::size_t n = std::size_t{1} << 20;

struct indexed {
    std::vector<std::uint8_t> text;
    std::vector<std::uint32_t> sa;
};

const indexed& data()
{
    static const indexed d = [] {
        indexed r;
        r.text.resize(n);
        std::uint64_t x = 0x243f6a8885a308d3ULL;
        std::vector<std::uint8_t> element(300);
        auto next = [&] { return x ^= x << 13, x ^= x >> 7, x ^= x << 17; };
        for (auto& c : element)
            c = static_cast<std::uint8_t>("ACGT"[next() & 3]);
        // a third random, two thirds copies of one element with a mutation in fifty
        for (std::size_t i = 0; i < n; ++i)
            r.text[i] = (i / 300) % 3 == 0 || next() % 50 == 0 ? static_cast<std::uint8_t>("ACGT"[next() & 3])
                                                               : element[i % 300];
        r.sa.resize(n);
        std::vector<std::uint32_t> work(sq::sa_is_work_size(n, 256));
        if (!sq::sa_is(r.text, std::span(r.sa), std::span(work)).is_ok())
            r.sa.clear();
        return r;
    }();
    return d;
}

std::vector<std::uint32_t> by_kasai()
{
    const auto& d = data();
    std::vector<std::uint32_t> lcp(n), rank(n);
    sq::kasai(d.text, std::span<const std::uint32_t>(d.sa), std::span(lcp), std::span(rank));
    return lcp;
}

std::vector<std::uint32_t> by_phi()
{
    const auto& d = data();
    std::vector<std::uint32_t> plcp(n), lcp(n);
    sq::plcp_phi(d.text, std::span<const std::uint32_t>(d.sa), std::span(plcp));
    sq::lcp_from_plcp(std::span<const std::uint32_t>(d.sa), std::span<const std::uint32_t>(plcp), std::span(lcp));
    return lcp;
}

std::vector<std::uint32_t> by_naive()
{
    const auto& d = data();
    std::vector<std::uint32_t> lcp(n);
    for (std::size_t i = 1; i < n; ++i)
        lcp[i] = static_cast<std::uint32_t>(sq::lcp_of(d.text, d.sa[i - 1], d.sa[i]));
    return lcp;
}

template <std::vector<std::uint32_t> (*Build)()>
void run(benchmark::State& s)
{
    for (auto _ : s) {
        auto lcp = Build();
        benchmark::DoNotOptimize(lcp.data());
    }
    s.SetBytesProcessed(s.iterations() * static_cast<std::int64_t>(n));
}

void lcp_kasai(benchmark::State& s) { run<by_kasai>(s); }
void lcp_phi(benchmark::State& s) { run<by_phi>(s); }
void lcp_naive(benchmark::State& s) { run<by_naive>(s); }

BENCHMARK(lcp_kasai)->Unit(benchmark::kMillisecond);
BENCHMARK(lcp_phi)->Unit(benchmark::kMillisecond);
BENCHMARK(lcp_naive)->Unit(benchmark::kMillisecond);

} // namespace

int main(int argc, char** argv)
{
    if (data().sa.empty()) {
        std::fprintf(stderr, "lcp_benchmark: the suffix array could not be built\n");
        return 1;
    }
    const auto expected = by_naive();
    if (by_kasai() != expected || by_phi() != expected) {
        std::fprintf(stderr, "lcp_benchmark: the fairness check failed: the LCP arrays differ\n");
        return 1;
    }
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
