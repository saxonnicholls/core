//
//  bits_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/bits/bits.hpp>: a set of flags, packed fields, counting, signs and powers of two. Exits
//  non-zero if any figure is not the one documented.
//

#include <snicholls/core/bits/bits.hpp>

#include <cstdint>
#include <cstdio>

namespace {

using namespace snicholls::bits;

//! [flags]
// Flags in a byte: a position is a bit_index, a group of positions a mask, and neither is a plain number
constexpr bit_index readable{0}, writable{1}, hidden{7};
constexpr mask<std::uint8_t> access = bit_mask<std::uint8_t>(readable) | bit_mask<std::uint8_t>(writable);

constexpr std::uint8_t file = set(set(std::uint8_t{0}, readable), hidden);
static_assert(file == 0b1000'0001 && test(file, hidden) && !test(file, writable));
static_assert(set(file, access) == 0b1000'0011 && clear(file, access) == 0b1000'0000 && flip(file, hidden) == 0b0000'0001);
static_assert(assign(file, access, true) == set(file, access) && assign(file, writable, true) == 0b1000'0011);
static_assert(test_any(file, access) && !test_all(file, access));

// The result is a byte, even where the language would have made an int of it
static_assert(flip(file, low_mask<std::uint8_t>(8)) == 0b0111'1110);
//! [flags]

//! [fields]
// A 16-bit colour: five bits of red, six of green, five of blue
constexpr std::uint16_t colour = with_field(with_field(with_field(std::uint16_t{0}, bit_index{11}, 5, 31), bit_index{5}, 6, 12), bit_index{0}, 5, 7);
static_assert(colour == 0xf987 && field(colour, bit_index{11}, 5) == 31 && field(colour, bit_index{5}, 6) == 12 && field(colour, bit_index{0}, 5) == 7);

// Bits that are not adjacent: gather the ones a mask picks, and put them back
static_assert(compress(std::uint8_t{0b1011'0100}, mask<std::uint8_t>{0b1010'1010}) == 0b1100);
static_assert(expand(std::uint8_t{0b1100}, mask<std::uint8_t>{0b1010'1010}) == 0b1010'0000);

// Each bit from one word or the other; the value most of three have; two fields exchanged
static_assert(mux(mask<std::uint8_t>{0xf0}, std::uint8_t{0xab}, std::uint8_t{0xcd}) == 0xad);
static_assert(majority(std::uint8_t{0b1100}, std::uint8_t{0b1010}, std::uint8_t{0b0110}) == 0b1110);
static_assert(swap_fields(std::uint16_t{0xabcd}, bit_index{0}, bit_index{12}, 4) == 0xdbca);
static_assert(swap_bits(std::uint8_t{0b0001}, bit_index{0}, bit_index{3}) == 0b1000);
static_assert(delta_swap(std::uint16_t{0xabcd}, mask<std::uint16_t>{0x0f0f}, 4) == 0xbadc);
//! [fields]

//! [count]
// A word as a set of small integers: how many, the smallest, the largest, the r-th
constexpr std::uint32_t primes = 0b1010'0000'1000'1010'0010'1000'1010'1100;   // bit p is set for each prime p below 32
static_assert(popcount(primes) == 11 && parity(primes));
static_assert(lowest_set_index(primes) == bit_index{2} && highest_set_index(primes) == bit_index{31});
static_assert(rank(primes, bit_index{20}) == 8);                                // eight primes below 20
static_assert(select(primes, 4) == bit_index{11} && select(primes, 11) == bit_index{32});   // the fifth prime; no twelfth
static_assert(lowest_set(primes) == 0b100 && clear_lowest_set(primes) == primes - 0b100 && highest_set(primes) == 0x80000000u);
static_assert(trailing_zeros(primes) == 2 && leading_zeros(primes) == 0 && trailing_ones(std::uint8_t{0b0111}) == 3 && leading_ones(std::uint8_t{0xf0}) == 4);
//! [count]

//! [signs]
static_assert(sign_of(-7) == -1 && opposite_signs(-7, 7) && unsigned_abs(std::int8_t{-128}) == 128);
static_assert(negate_if(5, true) == -5 && branchless_min(3, -4) == -4 && branchless_max(3, -4) == 3);
static_assert(sign_extend(std::uint16_t{0xfff}, 12) == -1 && sign_extend(std::uint16_t{0x7ff}, 12) == 2047);   // a 12-bit sample
//! [signs]

//! [powers]
static_assert(is_power_of_two(64u) && !is_power_of_two(0u) && ceil_power_of_two(65u) == 128 && floor_power_of_two(65u) == 64);
static_assert(floor_log2(65u) == 6 && ceil_log2(65u) == 7 && floor_log10(999u) == 2 && floor_log10(1000u) == 3);
static_assert(shift_left(std::uint32_t{1}, 32) == 0 && shift_right(std::uint32_t{1}, 32) == 0 && range_mask<std::uint8_t>(bit_index{2}, 3).bits == 0b1'1100);
//! [powers]

} // namespace

int main()
{
    std::printf("snicholls-core bits demo\n");
    bool ok = true;
    const auto expect = [&](const char* what, std::uint64_t got, std::uint64_t want) {
        std::printf("  %-44s %llu\n", what, static_cast<unsigned long long>(got));
        ok = ok && got == want;
    };
    // The same at run time, where compress and expand may be one instruction each
    volatile std::uint64_t word = 0x0123'4567'89ab'cdefull, picks = 0xff00'00ff'0000'ff00ull;
    const std::uint64_t x = word;
    const mask<std::uint64_t> m{picks};
    expect("popcount(0x0123456789abcdef)", popcount(x), 32);
    expect("rank below bit 32", rank(x, bit_index{32}), 20);
    expect("select: position of the 21st set bit", select(x, 20).value, 32);
    expect("compress by 0xff0000ff0000ff00", compress(x, m), 0x0167cd);
    expect("expand it back", expand(compress(x, m), m), x & picks);
    expect("floor_log10", floor_log10(x), 16);
    expect("ceil_power_of_two", ceil_power_of_two(x), std::uint64_t{1} << 57);
    expect("sign_extend of the low 12 bits (as unsigned)", static_cast<std::uint64_t>(sign_extend(x, 12)), 0xfffffffffffffdefull);
    std::printf("  compress and expand use PEXT and PDEP here: %s\n", hardware_compress ? "yes" : "no");
    ok = ok && file == 0x81 && colour == 0xf987 && popcount(primes) == 11;
    std::printf(ok ? "bits demo: ok\n" : "bits demo: FAILED\n");
    return ok ? 0 : 1;
}
