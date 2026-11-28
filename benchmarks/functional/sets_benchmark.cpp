//
//  sets_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Benchmark for <snicholls/core/functional/sets.hpp>: difference and union_of of two lists of 64 order ids, each
//  against the hand-written loop.
//
//  Like for like: the same ids, the same comparisons in the same order (each element of the first list against the
//  second, front to back; for the union, against the elements already kept), the same inplace_vector out.
//

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include <benchmark/benchmark.h>

#include <snicholls/core/containers/inplace_vector.hpp>
#include <snicholls/core/functional/sets.hpp>

namespace {

namespace fn = snicholls::fn;
constexpr std::size_t n = 64;
using ids = std::array<std::uint32_t, n>;
using out_t = snicholls::containers::inplace_vector<std::uint32_t, n>;
using union_t = snicholls::containers::inplace_vector<std::uint32_t, 2 * n>;

ids make(std::uint32_t seed, std::uint32_t modulus)
{
    ids out{};
    std::uint32_t x = seed;
    for (auto& v : out) {
        x = x * 1664525u + 1013904223u;
        v = (x >> 8) % modulus;
    }
    return out;
}

out_t difference_hand_written(const ids& a, const ids& b)
{
    out_t out;
    for (const std::uint32_t x : a) {
        bool found = false;
        for (const std::uint32_t y : b)
            if (x == y) {
                found = true;
                break;
            }
        if (!found) out.push_back(x);
    }
    return out;
}

union_t union_hand_written(const ids& a, const ids& b)
{
    union_t out;
    const auto add = [&](std::uint32_t x) {
        for (const std::uint32_t y : out)
            if (y == x) return;
        out.push_back(x);
    };
    for (const std::uint32_t x : a) add(x);
    for (const std::uint32_t y : b) add(y);
    return out;
}

const ids first = make(1, 128);
const ids second = make(2, 128);

void difference_composed(benchmark::State& state)
{
    for (auto _ : state) {
        auto r = fn::difference(first, second);
        benchmark::DoNotOptimize(r);
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) * static_cast<std::int64_t>(n));
}

void difference_hand(benchmark::State& state)
{
    for (auto _ : state) {
        auto r = difference_hand_written(first, second);
        benchmark::DoNotOptimize(r);
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) * static_cast<std::int64_t>(n));
}

void union_composed(benchmark::State& state)
{
    for (auto _ : state) {
        auto r = fn::union_of(first, second);
        benchmark::DoNotOptimize(r);
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) * static_cast<std::int64_t>(2 * n));
}

void union_hand(benchmark::State& state)
{
    for (auto _ : state) {
        auto r = union_hand_written(first, second);
        benchmark::DoNotOptimize(r);
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) * static_cast<std::int64_t>(2 * n));
}

BENCHMARK(difference_composed)->Name("functional/sets_difference_64");
BENCHMARK(difference_hand)->Name("functional/sets_difference_hand_written");
BENCHMARK(union_composed)->Name("functional/sets_union_of_64");
BENCHMARK(union_hand)->Name("functional/sets_union_hand_written");

// Each pair must compute the same thing: the same elements in the same order.
bool fairness_check()
{
    for (std::uint32_t seed : {1u, 7u, 42u}) {
        const ids a = make(seed, 128), b = make(seed + 1, 128);
        if (!(fn::difference(a, b) == difference_hand_written(a, b)) || !(fn::union_of(a, b) == union_hand_written(a, b))) {
            std::fprintf(stderr, "fairness check failed: seed %u\n", seed);
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    if (!fairness_check()) return 1;
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
