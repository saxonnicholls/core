//
//  reverse_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  snicholls::bits::reverse on 4,096 random 64-bit words against the loop that moves one bit at a time, and
//  reverse_low(x, 24) against the same loop over 24 bits. main() first checks that each pair gives the same words,
//  and refuses to benchmark if one differs.
//

#include <snicholls/core/bits/reverse.hpp>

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
        snicholls::stats::wyrand g(1);
        for (auto& w : v)
            w = g();
        return v;
    }();
    return data;
}

std::uint64_t reverse_by_hand(std::uint64_t x, unsigned n)
{
    std::uint64_t r = 0;
    for (unsigned i = 0; i < n; ++i) {
        r = (r << 1) | (x & 1u);
        x >>= 1;
    }
    return r;
}

struct whole_core {
    static std::uint64_t run(std::uint64_t x) { return reverse(x); }
};
struct whole_by_hand {
    static std::uint64_t run(std::uint64_t x) { return reverse_by_hand(x, 64); }
};
struct low_core {
    static std::uint64_t run(std::uint64_t x) { return reverse_low(x, 24); }
};
struct low_by_hand {
    static std::uint64_t run(std::uint64_t x) { return reverse_by_hand(x, 24); }
};

template <typename Way>
void BM_Reverse(benchmark::State& state)
{
    const auto& data = words();
    for (auto _ : state) {
        std::uint64_t sum = 0;
        for (const std::uint64_t w : data)
            sum += Way::run(w);
        benchmark::DoNotOptimize(sum);
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(data.size()));
}
BENCHMARK(BM_Reverse<whole_core>)->Name("BM_Reverse64_Core");
BENCHMARK(BM_Reverse<whole_by_hand>)->Name("BM_Reverse64_HandWritten");
BENCHMARK(BM_Reverse<low_core>)->Name("BM_ReverseLow24_Core");
BENCHMARK(BM_Reverse<low_by_hand>)->Name("BM_ReverseLow24_HandWritten");

bool fair()
{
    for (const std::uint64_t w : words())
        if (whole_core::run(w) != whole_by_hand::run(w) || low_core::run(w) != low_by_hand::run(w))
            return false;
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    if (!fair()) {
        std::fprintf(stderr, "reverse benchmark: fairness check FAILED - the results differ; not benchmarking\n");
        return 1;
    }
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv))
        return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
