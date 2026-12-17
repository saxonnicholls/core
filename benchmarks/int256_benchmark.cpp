//
//  int256_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  snicholls::int256 against the same operations written by hand on uint256 (the sign is bit 255, a negation is
//  0 - x, a signed division divides the magnitudes and negates when the signs differ, a signed comparison flips the
//  sign bit), on 4,096 pairs of every width and sign. main() runs a fairness check first and refuses to benchmark if
//  the two sides disagree on any pair (CLAUDE.md "Zero overhead").
//

#include <snicholls/core/int256.hpp>
#include <snicholls/core/uint256.hpp>

#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using snicholls::int256;
using snicholls::uint256;

struct pair_of {
    int256 a;
    int256 b;
};

std::vector<pair_of> make_pairs()
{
    std::vector<pair_of> out(4096);
    std::uint64_t x = 0x13198a2e03707344ULL;   // a fixed xorshift stream: identical data for both
    auto next = [&] { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; };
    std::size_t i = 0;
    for (auto& p : out) {
        const uint256 a = uint256::from_limbs(next(), i % 2 ? next() : 0, i % 3 ? next() : 0, i % 4 ? next() >> 1 : 0);
        const uint256 b = uint256::from_limbs(next() | 1, i % 5 ? next() : 0, i % 7 ? next() : 0, 0);
        p.a = i % 2 ? -int256::from_bits(a) : int256::from_bits(a);
        p.b = i % 3 ? -int256::from_bits(b) : int256::from_bits(b);
        ++i;
    }
    return out;
}

const std::vector<pair_of> pairs = make_pairs();

// By hand on the bits
bool negative(const uint256& x) noexcept { return x.bit(255); }
uint256 magnitude(const uint256& x) noexcept { return negative(x) ? uint256{} - x : x; }
uint256 sdiv_by_hand(const uint256& a, const uint256& b)
{
    const uint256 q = magnitude(a) / magnitude(b);
    return negative(a) != negative(b) ? uint256{} - q : q;
}
bool less_by_hand(const uint256& a, const uint256& b) noexcept
{
    const uint256 flip = uint256{1} << 255;
    return (a ^ flip) < (b ^ flip);
}

void BM_Int256_Add_Core(benchmark::State& state)
{
    for (auto _ : state)
        for (const auto& p : pairs)
            benchmark::DoNotOptimize(p.a + p.b);
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(pairs.size()));
}
BENCHMARK(BM_Int256_Add_Core);

void BM_Int256_Add_HandWritten(benchmark::State& state)
{
    for (auto _ : state)
        for (const auto& p : pairs)
            benchmark::DoNotOptimize(p.a.bits() + p.b.bits());
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(pairs.size()));
}
BENCHMARK(BM_Int256_Add_HandWritten);

void BM_Int256_Div_Core(benchmark::State& state)
{
    for (auto _ : state)
        for (const auto& p : pairs)
            benchmark::DoNotOptimize(p.a / p.b);
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(pairs.size()));
}
BENCHMARK(BM_Int256_Div_Core);

void BM_Int256_Div_HandWritten(benchmark::State& state)
{
    for (auto _ : state)
        for (const auto& p : pairs)
            benchmark::DoNotOptimize(sdiv_by_hand(p.a.bits(), p.b.bits()));
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(pairs.size()));
}
BENCHMARK(BM_Int256_Div_HandWritten);

void BM_Int256_Less_Core(benchmark::State& state)
{
    for (auto _ : state)
        for (const auto& p : pairs)
            benchmark::DoNotOptimize(p.a < p.b);
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(pairs.size()));
}
BENCHMARK(BM_Int256_Less_Core);

void BM_Int256_Less_HandWritten(benchmark::State& state)
{
    for (auto _ : state)
        for (const auto& p : pairs)
            benchmark::DoNotOptimize(less_by_hand(p.a.bits(), p.b.bits()));
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(pairs.size()));
}
BENCHMARK(BM_Int256_Less_HandWritten);

bool fair()
{
    for (const auto& p : pairs) {
        if ((p.a + p.b).bits() != p.a.bits() + p.b.bits())
            return false;
        if ((p.a / p.b).bits() != sdiv_by_hand(p.a.bits(), p.b.bits()))
            return false;
        if ((p.a < p.b) != less_by_hand(p.a.bits(), p.b.bits()))
            return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    if (!fair()) {
        std::fprintf(stderr, "int256 benchmark: fairness check FAILED - the two sides disagree; not benchmarking\n");
        return 1;
    }
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv))
        return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
