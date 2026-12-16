//
//  runs_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The suffix types (S = 1) of a 1 MiB text over four letters with long runs, from the end: inherit_through_runs on
//  64 positions a word, the comparisons eight bytes at a time (swar.hpp, lane_flags_to_mask), against the textbook
//  loop over positions. Both write one bit per position into the same packed array, the same layout; main() refuses
//  to benchmark if the two arrays differ in a single bit (CLAUDE.md "Zero overhead").
//

#include <snicholls/core/bits/runs.hpp>

#include <snicholls/core/bits/lanes.hpp>
#include <snicholls/core/bits/reverse.hpp>
#include <snicholls/core/bits/swar.hpp>

#include <benchmark/benchmark.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

namespace bits = snicholls::bits;
constexpr std::size_t n = std::size_t{1} << 20;   // a multiple of 64, plus one byte of slack read past the end

const std::vector<std::uint8_t>& text()
{
    static const std::vector<std::uint8_t> t = [] {
        std::vector<std::uint8_t> v(n + 8, 0);
        std::uint64_t x = 0x243f6a8885a308d3ULL;
        for (std::size_t i = 0; i < n;) {
            x ^= x << 13, x ^= x >> 7, x ^= x << 17;
            const std::size_t run = 1 + (x >> 60);   // runs of 1 to 16
            for (std::size_t k = 0; k < run && i < n; ++k)
                v[i++] = static_cast<std::uint8_t>('a' + (x & 3));
        }
        return v;
    }();
    return t;
}

// types[w] bit j: position n - 1 - (64 w + j), so each position's next is the bit below
std::vector<std::uint64_t> by_loop()
{
    const auto& t = text();
    std::vector<std::uint64_t> types(n / 64, 0);
    bool next = false;   // the last suffix is L
    for (std::size_t k = 1; k < n; ++k) {
        const std::size_t p = n - 1 - k;
        const bool s = t[p] < t[p + 1] || (t[p] == t[p + 1] && next);
        types[k / 64] |= std::uint64_t{s} << (k % 64);
        next = s;
    }
    return types;
}

std::uint64_t load_reversed(const std::uint8_t* p)   // byte k: p[7 - k]
{
    std::uint64_t w = 0;
    std::memcpy(&w, p, 8);
    return bits::reverse_bytes(w);   // little-endian machines; see main()
}

std::vector<std::uint64_t> by_words()
{
    const auto& t = text();
    std::vector<std::uint64_t> types(n / 64, 0);
    bool carry = false;
    for (std::size_t w = 0; w < n / 64; ++w) {
        std::uint64_t less = 0, equal = 0;
        for (unsigned b = 0; b < 8; ++b) {
            // bit 8b + k is position n - 1 - (64 w + 8 b + k); byte k of x is that position, of y its next
            const std::size_t k0 = 64 * w + 8 * b;
            const std::size_t p_low = n - 1 - (k0 + 7);   // the lowest position of the eight
            const std::uint64_t x = load_reversed(&t[p_low]);
            const std::uint64_t y = load_reversed(&t[p_low + 1]);
            less |= bits::lane_flags_to_mask<8>(bits::bytes_less(x, y).bits) << (8 * b);
            equal |= bits::lane_flags_to_mask<8>(bits::bytes_equal(x, y).bits) << (8 * b);
        }
        if (w == 0)
            less &= ~std::uint64_t{1}, equal &= ~std::uint64_t{1};   // position n - 1 has no next: L
        const std::uint64_t t64 = bits::inherit_through_runs(less, equal, carry);
        types[w] = t64;
        carry = (t64 >> 63) != 0;
    }
    return types;
}

void runs_suffix_types_by_words(benchmark::State& s)
{
    for (auto _ : s) {
        auto v = by_words();
        benchmark::DoNotOptimize(v.data());
    }
    s.SetBytesProcessed(s.iterations() * static_cast<std::int64_t>(n));
}

void runs_suffix_types_by_loop(benchmark::State& s)
{
    for (auto _ : s) {
        auto v = by_loop();
        benchmark::DoNotOptimize(v.data());
    }
    s.SetBytesProcessed(s.iterations() * static_cast<std::int64_t>(n));
}

BENCHMARK(runs_suffix_types_by_words);
BENCHMARK(runs_suffix_types_by_loop);

} // namespace

int main(int argc, char** argv)
{
    if constexpr (std::endian::native != std::endian::little) {
        std::fprintf(stderr, "runs_benchmark: written for little-endian machines\n");
        return 0;
    }
    if (by_words() != by_loop()) {
        std::fprintf(stderr, "runs_benchmark: the fairness check failed: the type arrays differ\n");
        return 1;
    }
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
