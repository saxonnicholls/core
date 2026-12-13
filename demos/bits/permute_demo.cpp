//
//  permute_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/bits/permute.hpp>: walking set bits, subsets and combinations, and naming a word by its
//  weight and rank. Exits non-zero if any figure is not the one documented.
//

#include <snicholls/core/bits/permute.hpp>

#include <cstdint>
#include <cstdio>

namespace {

using namespace snicholls::bits;

//! [walk]
// The positions of the set bits
constexpr unsigned positions = [] {
    unsigned digits = 0;
    for (const bit_index i : set_bits(std::uint8_t{0b1010'0100}))
        digits = digits * 10 + i.value;
    return digits;
}();
static_assert(positions == 257);

// Every subset of a mask, ascending: {}, {1}, {3}, {1, 3}
constexpr unsigned subsets_seen = [] {
    unsigned digits = 0;
    for (const std::uint8_t s : subsets(mask<std::uint8_t>{0b1010}))
        digits = digits * 100 + s;
    return digits;
}();
static_assert(subsets_seen == 2'08'10 && next_subset(std::uint8_t{0b0010}, mask<std::uint8_t>{0b1010}) == 0b1000);

// The same subsets with one element changing at each step: {}, {1}, {1, 3}, {3}
constexpr unsigned gray_seen = [] {
    unsigned digits = 0;
    for (const auto [subset, changed] : gray_subsets(mask<std::uint8_t>{0b1010}))
        digits = digits * 100 + subset;
    return digits;
}();
static_assert(gray_seen == 2'10'08);

// Every way to choose three of five, as words in ascending order
constexpr unsigned teams = [] {
    unsigned count = 0;
    for (const std::uint8_t w : combinations<std::uint8_t>(5, 3))
        count += popcount(w) == 3 && w < 32 ? 1u : 0u;
    return count;
}();
static_assert(teams == 10 && next_combination(std::uint8_t{0b0011}) == 0b0101 && previous_combination(std::uint8_t{0b0101}) == 0b0011);
//! [walk]

//! [rank]
// A word of eight bits with three set is one of 56: its rank says which, in six bits instead of eight
static_assert(type_class_size(8, 3) == 56u);
static_assert(combination_rank(std::uint8_t{0b0000'0111}) == 0 && combination_rank(std::uint8_t{0b1110'0000}) == 55);
static_assert(combination_rank(std::uint8_t{0b0100'1010}) == 24 && combination_unrank<std::uint8_t>(24, 3) == 0b0100'1010);

// A sum over the whole class: the 56 words have 168 set bits between them
static_assert(sum_over_type_class<std::uint8_t>(8, 3, [](std::uint8_t w) { return popcount(w); }) == 168);
//! [rank]

} // namespace

int main()
{
    std::printf("snicholls-core permute demo\n");
    bool ok = true;

    std::printf("  three of five, with ranks:");
    std::uint64_t expected_rank = 0;
    for (const std::uint8_t w : combinations<std::uint8_t>(5, 3)) {
        std::printf(" %c%c%c%c%c=%llu", '0' + ((w >> 4) & 1), '0' + ((w >> 3) & 1), '0' + ((w >> 2) & 1), '0' + ((w >> 1) & 1), '0' + (w & 1),
                    static_cast<unsigned long long>(combination_rank(w)));
        ok = ok && combination_rank(w) == expected_rank && combination_unrank<std::uint8_t>(expected_rank, 3) == w;
        ++expected_rank;
    }
    std::printf("\n");
    ok = ok && expected_rank == 10;

    // A 64-bit word as its weight and its rank, and back
    volatile std::uint64_t input = 0x8000'0000'0001'0101ull;
    const std::uint64_t word = input;
    const unsigned weight = popcount(word);
    const std::uint64_t rank = combination_rank(word);
    std::printf("  %016llx is word %llu of the %llu with %u bits set\n", static_cast<unsigned long long>(word), static_cast<unsigned long long>(rank),
                static_cast<unsigned long long>(*type_class_size(64, weight)), weight);
    ok = ok && weight == 4 && rank == 595665 + 560 + 28 && combination_unrank<std::uint64_t>(rank, weight) == word;

    unsigned called = 0;
    for_each_in_type_class<std::uint16_t>(16, 2, [&](std::uint16_t) { ++called; });
    std::printf("  16 choose 2: %u words\n", called);
    ok = ok && called == 120 && positions == 257 && teams == 10;

    std::printf(ok ? "permute demo: ok\n" : "permute demo: FAILED\n");
    return ok ? 0 : 1;
}
