//
//  interleave_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/bits/interleave.hpp>: a 4 x 4 grid walked in Morton order, a voxel code, and the Gray code
//  of three bits. Exits non-zero if any figure is not the one documented.
//

#include <snicholls/core/bits/interleave.hpp>

#include <array>
#include <cstdint>
#include <cstdio>

namespace {

using namespace snicholls::bits;

//! [morton]
// A cell of a grid: x in the even bits, y in the odd bits
using cell = morton<2, std::uint32_t>;
constexpr cell here = cell::encode({5, 3});
static_assert(here.code == 0b01'10'11 && here.decode() == std::array<std::uint32_t, 2>{5, 3} && here.component(1) == 3);
static_assert(cell::component_bits == 16 && cell::component_max == 0xffff && cell::dimensions == 2);

// Codes compare along the Z-shaped curve: the four cells of a block come before the next block
static_assert(cell::encode({0, 0}) < cell::encode({1, 0}) && cell::encode({1, 0}) < cell::encode({0, 1}) && cell::encode({1, 1}) < cell::encode({2, 0}));

// Three dimensions, 21 bits each, in 64
constexpr morton<3> voxel = morton<3>::encode({1, 2, 4});
static_assert(voxel.code == 0b100'010'001 && voxel.decode() == std::array<std::uint64_t, 3>{1, 2, 4} && morton<3>::component_bits == 21);

// The pieces: two words woven into one, the halves of one word shuffled together, a word spread out
static_assert(interleave(std::uint8_t{0xff}, std::uint8_t{0x00}) == 0x5555 && deinterleave(std::uint16_t{0x5555}).even == 0xff);
static_assert(zip(std::uint8_t{0b0000'1111}) == 0b0101'0101 && unzip(std::uint8_t{0b0101'0101}) == 0b0000'1111);
static_assert(spread(std::uint8_t{0b1011}) == 0b0100'0101 && squeeze(std::uint8_t{0b0100'0101}) == 0b1011);
//! [morton]

//! [gray]
// Consecutive numbers differ in one bit of their codes, and the code is its own type
constexpr gray<std::uint8_t> five = to_gray(std::uint8_t{5}), six = to_gray(std::uint8_t{6});
static_assert(five.code == 0b111 && six.code == 0b101 && from_gray(six) == 6);
// Which bit changed going from 5 to 6: the ruler function of 6
static_assert(gray_change(std::uint8_t{6}) == bit_index{1} && (five.code ^ six.code) == 0b010);
//! [gray]

} // namespace

int main()
{
    std::printf("snicholls-core interleave demo\n");
    bool ok = true;

    std::printf("  a 4 x 4 grid in Morton order (x,y):");
    unsigned x_sum = 0, steps_within_block = 0;
    std::array<std::uint32_t, 2> before{};
    for (std::uint32_t code = 0; code < 16; ++code) {
        const std::array<std::uint32_t, 2> at = cell{code}.decode();
        std::printf(" %u,%u", at[0], at[1]);
        x_sum += at[0];
        ok = ok && cell::encode(at).code == code;
        // Within a block of four the walk moves one cell at a time or back along the diagonal
        if (code % 4 != 0 && (at[0] > before[0] ? at[0] - before[0] : before[0] - at[0]) <= 1)
            ++steps_within_block;
        before = at;
    }
    std::printf("\n");
    ok = ok && x_sum == 24 && steps_within_block == 12;

    std::printf("  the Gray code of three bits:");
    std::uint8_t previous = to_gray(std::uint8_t{7}).code;   // the code is cyclic: 7 is next to 0
    for (std::uint8_t n = 0; n < 8; ++n) {
        const std::uint8_t code = to_gray(n).code;
        std::printf(" %c%c%c", '0' + ((code >> 2) & 1), '0' + ((code >> 1) & 1), '0' + (code & 1));
        ok = ok && is_power_of_two(static_cast<std::uint8_t>(code ^ previous)) && from_gray(gray<std::uint8_t>{code}) == n;
        previous = code;
    }
    std::printf("\n");

    volatile std::uint32_t vx = 123456, vy = 654321;
    const morton<2> wide = morton<2>::encode({vx, vy});
    std::printf("  morton<2>(123456, 654321) = %llu\n", static_cast<unsigned long long>(wide.code));
    ok = ok && wide.component(0) == 123456 && wide.component(1) == 654321 && wide.code == interleave(std::uint32_t{123456}, std::uint32_t{654321});
    ok = ok && here.code == 27 && voxel.code == 0x111;

    std::printf(ok ? "interleave demo: ok\n" : "interleave demo: FAILED\n");
    return ok ? 0 : 1;
}
