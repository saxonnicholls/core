//
//  lanes_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/bits/lanes.hpp>: 32 DNA bases packed two bits each in one word, counted and ranked a
//  word at a time (an FM-index's occurrence count); an empty slot found among two 32-bit indices; lane flags
//  gathered into a mask. Every function is used. Exits non-zero if a result is not what it documents.
//

#include <snicholls/core/bits/lanes.hpp>

#include <cstdint>
#include <cstdio>
#include <string_view>

namespace {

namespace bits = snicholls::bits;

int failures = 0;
void expect(bool ok, const char* what)
{
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAILED");
    if (!ok)
        ++failures;
}

constexpr std::uint64_t base_code(char c) { return c == 'A' ? 0 : c == 'C' ? 1 : c == 'G' ? 2 : 3; }

} // namespace

int main()
{
    std::printf("lanes: a word as lanes of any width, tested at once\n");

    //! [lanes]
    // 32 bases, base i in bits 2i and 2i + 1
    constexpr std::string_view dna = "GATTACAGATTACACCGGTTAAACCCGGGTTT";
    std::uint64_t w = 0;
    for (unsigned i = 0; i < 32; ++i)
        w |= base_code(dna[i]) << (2 * i);
    const unsigned t_total = bits::count_lanes_equal<2>(w, base_code('T'));   // every T
    const unsigned a_before_10 = bits::rank_lanes_equal<2>(w, base_code('A'), 10);   // A among the first 10
    //! [lanes]
    expect(t_total == 9 && a_before_10 == 4, "9 Ts in the word, 4 As among the first 10 bases");
    expect(bits::lanes_equal<2>(w, bits::broadcast_lanes<2, std::uint64_t>(base_code('G'))) != 0, "lanes_equal flags the Gs");

    // Two 32-bit indices in a word: is either slot empty, and which?
    const std::uint64_t slots = std::uint64_t{77} << 32;   // slot 0 empty, slot 1 holds 77
    expect(bits::has_zero_lane<32>(slots) && bits::lane_flags_to_mask<32>(bits::zero_lanes<32>(slots)) == 0b01, "slot 0 is the empty one");
    expect(!bits::has_zero_lane<32>(slots | 1), "no empty slot once both are filled");

    std::printf(failures == 0 ? "lanes demo: ok\n" : "lanes demo: %d FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
