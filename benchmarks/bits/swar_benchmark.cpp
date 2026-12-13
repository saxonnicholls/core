//
//  swar_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  snicholls::bits::bytes_equal over a 64 KiB buffer of random text, a word at a time, against the loop that looks
//  at one byte at a time: counting the commas, and finding the first of a byte that occurs once near the end. The
//  compiler may vectorise the counting loop, which the search with its early exit does not allow. main() first
//  checks that each pair gives the same answer, and refuses to benchmark if one differs.
//

#include <snicholls/core/bits/swar.hpp>

#include <snicholls/core/endian.hpp>
#include <snicholls/core/stats/random.hpp>

#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using namespace snicholls::bits;

const std::vector<unsigned char>& text()
{
    static const std::vector<unsigned char> data = [] {
        std::vector<unsigned char> v(65536);
        snicholls::stats::wyrand g(3);
        for (auto& c : v)
            c = static_cast<unsigned char>(' ' + g() % 90);   // printable, a comma about once in 90
        for (auto& c : v)
            c = c == '~' ? static_cast<unsigned char>('a') : c;
        v[v.size() - 100] = '~';   // one of these, near the end
        return v;
    }();
    return data;
}

struct core_way {
    static std::size_t count(const std::vector<unsigned char>& v, unsigned char wanted)
    {
        const std::uint64_t pattern = broadcast<std::uint64_t>(wanted);
        std::size_t n = 0, at = 0;
        for (; at + 8 <= v.size(); at += 8)
            n += bytes_equal(snicholls::load_le<std::uint64_t>(v.data() + at), pattern).count();
        for (; at < v.size(); ++at)
            n += v[at] == wanted ? 1u : 0u;
        return n;
    }
    static std::size_t find(const std::vector<unsigned char>& v, unsigned char wanted)
    {
        const std::uint64_t pattern = broadcast<std::uint64_t>(wanted);
        std::size_t at = 0;
        for (; at + 8 <= v.size(); at += 8)
            if (const auto found = bytes_equal(snicholls::load_le<std::uint64_t>(v.data() + at), pattern); found.any())
                return at + found.first();
        for (; at < v.size(); ++at)
            if (v[at] == wanted)
                return at;
        return v.size();
    }
};

struct by_hand {
    static std::size_t count(const std::vector<unsigned char>& v, unsigned char wanted)
    {
        std::size_t n = 0;
        for (const unsigned char c : v)
            n += c == wanted ? 1u : 0u;
        return n;
    }
    static std::size_t find(const std::vector<unsigned char>& v, unsigned char wanted)
    {
        for (std::size_t at = 0; at < v.size(); ++at)
            if (v[at] == wanted)
                return at;
        return v.size();
    }
};

template <typename Way>
void BM_Count(benchmark::State& state)
{
    const auto& data = text();
    for (auto _ : state) {
        std::size_t n = Way::count(data, ',');
        benchmark::DoNotOptimize(n);
    }
    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(data.size()));
}
BENCHMARK(BM_Count<core_way>)->Name("BM_CountByte_Core");
BENCHMARK(BM_Count<by_hand>)->Name("BM_CountByte_HandWritten");

template <typename Way>
void BM_Find(benchmark::State& state)
{
    const auto& data = text();
    for (auto _ : state) {
        std::size_t at = Way::find(data, '~');
        benchmark::DoNotOptimize(at);
    }
    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(data.size()));
}
BENCHMARK(BM_Find<core_way>)->Name("BM_FindByte_Core");
BENCHMARK(BM_Find<by_hand>)->Name("BM_FindByte_HandWritten");

bool fair()
{
    const auto& data = text();
    for (const unsigned char wanted : {static_cast<unsigned char>(','), static_cast<unsigned char>('~'), static_cast<unsigned char>('a'), static_cast<unsigned char>(0)})
        if (core_way::count(data, wanted) != by_hand::count(data, wanted) || core_way::find(data, wanted) != by_hand::find(data, wanted))
            return false;
    return core_way::find(data, '~') == data.size() - 100;
}

} // namespace

int main(int argc, char** argv)
{
    if (!fair()) {
        std::fprintf(stderr, "swar benchmark: fairness check FAILED - the results differ; not benchmarking\n");
        return 1;
    }
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv))
        return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
