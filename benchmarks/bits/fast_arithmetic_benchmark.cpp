//
//  fast_arithmetic_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The divisions snicholls::bits replaces, on 4,096 random words and a divisor the compiler cannot see:
//  fixed_divisor::mod against %, mod by a mersenne<> against %, and fast_range against % as a way to an index below
//  n. main() first checks that fixed_divisor and mersenne give the remainders % gives; fast_range is a different
//  function from %, so for it the check is that both stay below n and fill every bucket about equally. It refuses to
//  benchmark if a check fails.
//

#include <snicholls/core/bits/fast_arithmetic.hpp>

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
        snicholls::stats::wyrand g(4);
        for (auto& w : v)
            w = g();
        return v;
    }();
    return data;
}

// The divisors arrive at run time
std::uint32_t divisor()
{
    static volatile std::uint32_t d = 1000003;
    return d;
}
unsigned exponent()
{
    static volatile unsigned s = 13;
    return s;
}

void BM_Mod32_Core(benchmark::State& state)
{
    const auto& data = words();
    const fixed_divisor by(divisor());
    for (auto _ : state) {
        std::uint32_t sum = 0;
        for (const std::uint64_t w : data)
            sum += by.mod(static_cast<std::uint32_t>(w));
        benchmark::DoNotOptimize(sum);
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(data.size()));
}
BENCHMARK(BM_Mod32_Core);

void BM_Mod32_HandWritten(benchmark::State& state)
{
    const auto& data = words();
    const std::uint32_t d = divisor();
    for (auto _ : state) {
        std::uint32_t sum = 0;
        for (const std::uint64_t w : data)
            sum += static_cast<std::uint32_t>(w) % d;
        benchmark::DoNotOptimize(sum);
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(data.size()));
}
BENCHMARK(BM_Mod32_HandWritten);

void BM_ModMersenne64_Core(benchmark::State& state)
{
    const auto& data = words();
    const mersenne<std::uint64_t> by{exponent()};
    for (auto _ : state) {
        std::uint64_t sum = 0;
        for (const std::uint64_t w : data)
            sum += mod(w, by);
        benchmark::DoNotOptimize(sum);
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(data.size()));
}
BENCHMARK(BM_ModMersenne64_Core);

void BM_ModMersenne64_HandWritten(benchmark::State& state)
{
    const auto& data = words();
    const std::uint64_t d = (std::uint64_t{1} << exponent()) - 1;
    for (auto _ : state) {
        std::uint64_t sum = 0;
        for (const std::uint64_t w : data)
            sum += w % d;
        benchmark::DoNotOptimize(sum);
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(data.size()));
}
BENCHMARK(BM_ModMersenne64_HandWritten);

void BM_Range64_Core(benchmark::State& state)
{
    const auto& data = words();
    const std::uint64_t n = divisor();
    for (auto _ : state) {
        std::uint64_t sum = 0;
        for (const std::uint64_t w : data)
            sum += fast_range(w, n);
        benchmark::DoNotOptimize(sum);
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(data.size()));
}
BENCHMARK(BM_Range64_Core);

void BM_Range64_HandWritten(benchmark::State& state)
{
    const auto& data = words();
    const std::uint64_t n = divisor();
    for (auto _ : state) {
        std::uint64_t sum = 0;
        for (const std::uint64_t w : data)
            sum += w % n;
        benchmark::DoNotOptimize(sum);
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(data.size()));
}
BENCHMARK(BM_Range64_HandWritten);

bool fair()
{
    const fixed_divisor by(divisor());
    const mersenne<std::uint64_t> m{exponent()};
    std::vector<unsigned> by_range(16, 0), by_remainder(16, 0);
    for (const std::uint64_t w : words()) {
        if (by.mod(static_cast<std::uint32_t>(w)) != static_cast<std::uint32_t>(w) % divisor() || mod(w, m) != w % m.value())
            return false;
        if (fast_range(w, std::uint64_t{divisor()}) >= divisor())
            return false;
        ++by_range[fast_range(w, 16)];
        ++by_remainder[w % 16];
    }
    // 4,096 words in 16 buckets: 256 each, give or take
    for (std::size_t b = 0; b < 16; ++b)
        if (by_range[b] < 180 || by_range[b] > 340 || by_remainder[b] < 180 || by_remainder[b] > 340)
            return false;
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    if (!fair()) {
        std::fprintf(stderr, "fast arithmetic benchmark: fairness check FAILED - the results differ; not benchmarking\n");
        return 1;
    }
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv))
        return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
