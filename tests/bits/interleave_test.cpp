//
//  interleave_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/bits/interleave.hpp>: spread, squeeze, interleave, zip and Morton codes against a
//  bit-at-a-time reference (exhaustively for 8-bit pairs and 16-bit words, random wider ones); the Gray code is a
//  bijection, changes one bit a step, is cyclic and reflected.
//

#include <snicholls/core/bits/interleave.hpp>

#include <snicholls/core/stats/random.hpp>

#include <gtest/gtest.h>

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace {

using namespace snicholls::bits;
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

// Bit i of component c goes to bit dims * i + c
constexpr u64 slow_weave(const u64* parts, unsigned dims, unsigned bits_each)
{
    u64 z = 0;
    for (unsigned i = 0; i < bits_each; ++i)
        for (unsigned c = 0; c < dims; ++c)
            z |= ((parts[c] >> i) & 1u) << (dims * i + c);
    return z;
}

constexpr u64 slow_weave2(u64 even, u64 odd, unsigned bits_each)
{
    const u64 parts[2] = {even, odd};
    return slow_weave(parts, 2, bits_each);
}

static_assert(std::same_as<double_width_t<u8>, u16> && std::same_as<double_width_t<u16>, u32> && std::same_as<double_width_t<u32>, u64>);
static_assert(std::same_as<half_width_t<u64>, u32> && std::same_as<half_width_t<u16>, u8>);
static_assert(std::same_as<decltype(interleave(u8{1}, u8{1})), u16> && std::same_as<decltype(deinterleave(u64{1})), deinterleaved<u32>>);
template <typename T>
concept can_interleave = requires(T x) { interleave(x, x); };
static_assert(can_interleave<u32> && !can_interleave<u64> && !can_interleave<int>);

static_assert(spread(u8{0b1111}) == 0b01010101 && spread(u8{0xff}) == 0x55 && spread(u16{0x00ff}) == 0x5555 && spread(u64{0xffffffffu}) == 0x5555555555555555ull);
static_assert(squeeze(u8{0b01010101}) == 0b1111 && squeeze(u8{0xff}) == 0x0f && squeeze(u64{0x5555555555555555ull}) == 0xffffffffu);
static_assert(interleave(u8{0xff}, u8{0}) == 0x5555 && interleave(u8{0}, u8{0xff}) == 0xaaaa && interleave(u8{0b101}, u8{0b011}) == 0b011011);
static_assert(interleave(u32{0xffffffffu}, u32{0}) == 0x5555555555555555ull && deinterleave(u16{0b011011}) == deinterleaved<u8>{0b101, 0b011});
static_assert(zip(u8{0b00001111}) == 0b01010101 && zip(u8{0b11110000}) == 0b10101010 && unzip(u8{0b01010101}) == 0b00001111 && zip(u8{0xff}) == 0xff);
static_assert(noexcept(interleave(u8{1}, u8{1})) && noexcept(morton<3>::encode({1, 2, 3})) && noexcept(from_gray(gray<u64>{1})));

// ---- Morton codes ---------------------------------------------------------------------------------------------------
static_assert(morton<2>::component_bits == 32 && morton<3>::component_bits == 21 && morton<2, u16>::component_bits == 8);
static_assert(morton<3, u32>::component_bits == 10 && morton<3, u16>::component_bits == 5 && morton<3, u8>::component_bits == 2);
static_assert(morton<3>::component_max == 0x1fffff && morton<2>::dimensions == 2 && morton<3>::dimensions == 3);
static_assert(sizeof(morton<3>) == 8 && sizeof(morton<2, u16>) == 2 && std::is_trivially_copyable_v<morton<3>>);
static_assert(!std::is_convertible_v<morton<2>, morton<3>> && !std::is_convertible_v<u64, morton<2>> && !std::is_convertible_v<morton<2, u32>, morton<2, u64>>);
static_assert(morton<2>::encode({3, 5}).code == 0b100111 && morton<2>::encode({3, 5}).decode() == std::array<u64, 2>{3, 5});
static_assert(morton<3>::encode({1, 0, 0}).code == 1 && morton<3>::encode({0, 1, 0}).code == 2 && morton<3>::encode({0, 0, 1}).code == 4);
static_assert(morton<3>::encode({0x1fffff, 0x1fffff, 0x1fffff}).code == 0x7fffffffffffffffull);
static_assert(morton<3>::encode({5, 9, 1}).decode() == std::array<u64, 3>{5, 9, 1} && morton<3>::encode({5, 9, 1}).component(1) == 9);
// A component too wide loses its upper bits
static_assert(morton<3, u16>::encode({0xff, 0, 0}).decode() == std::array<u16, 3>{0x1f, 0, 0});
// Z-order: the four points of a cell before the next cell
static_assert(morton<2>::encode({1, 1}) < morton<2>::encode({2, 0}) && morton<2>::encode({0, 1}) > morton<2>::encode({1, 0}));

// ---- Gray code ------------------------------------------------------------------------------------------------------
static_assert(to_gray(u8{0}).code == 0 && to_gray(u8{1}).code == 1 && to_gray(u8{2}).code == 3 && to_gray(u8{3}).code == 2 && to_gray(u8{0xff}).code == 0x80);
static_assert(from_gray(gray<u8>{0x80}) == 0xff && from_gray(to_gray(~u64{0})) == ~u64{0} && gray_change(u8{4}) == bit_index{2});
static_assert(!std::is_convertible_v<gray<u8>, u8> && !std::is_convertible_v<u8, gray<u8>>);

TEST(BitsInterleave, EveryPairOfBytesAndEverySixteenBitWord)
{
    for (unsigned x = 0; x < 256; ++x)
        for (unsigned y = 0; y < 256; ++y) {
            const u16 z = interleave(static_cast<u8>(x), static_cast<u8>(y));
            ASSERT_EQ(z, slow_weave2(x, y, 8)) << x << ' ' << y;
            ASSERT_EQ(deinterleave(z), (deinterleaved<u8>{static_cast<u8>(x), static_cast<u8>(y)}));
            const morton<2, u16> m = morton<2, u16>::encode({static_cast<u16>(x), static_cast<u16>(y)});
            ASSERT_EQ(m.code, z);
            ASSERT_EQ(m.decode(), (std::array<u16, 2>{static_cast<u16>(x), static_cast<u16>(y)}));
        }
    for (unsigned x = 0; x < 65536; ++x) {
        const auto w = static_cast<u16>(x);
        ASSERT_EQ(spread(w), slow_weave2(x & 0xffu, 0, 8)) << x;
        ASSERT_EQ(squeeze(spread(w)), x & 0xffu) << x;
        ASSERT_EQ(spread(squeeze(w)), x & 0x5555u) << x;
        ASSERT_EQ(zip(w), slow_weave2(x & 0xffu, x >> 8, 8)) << x;
        ASSERT_EQ(unzip(zip(w)), w) << x;
        ASSERT_EQ(zip(unzip(w)), w) << x;
        ASSERT_EQ(zip(static_cast<u8>(x)), slow_weave2(x & 0xfu, (x >> 4) & 0xfu, 4)) << x;
        ASSERT_EQ(unzip(zip(static_cast<u8>(x))), static_cast<u8>(x)) << x;
    }
}

TEST(BitsInterleave, RandomWiderWords)
{
    snicholls::stats::wyrand g(21);
    for (int i = 0; i < 20000; ++i) {
        const u64 a = g(), b = g();
        const auto a32 = static_cast<u32>(a), b32 = static_cast<u32>(b);
        const auto a16 = static_cast<u16>(a), b16 = static_cast<u16>(b);
        ASSERT_EQ(interleave(a32, b32), slow_weave2(a32, b32, 32));
        ASSERT_EQ(deinterleave(interleave(a32, b32)), (deinterleaved<u32>{a32, b32}));
        ASSERT_EQ(interleave(a16, b16), slow_weave2(a16, b16, 16));
        ASSERT_EQ(deinterleave(interleave(a16, b16)), (deinterleaved<u16>{a16, b16}));
        ASSERT_EQ(zip(a), slow_weave2(a32, a >> 32, 32));
        ASSERT_EQ(unzip(zip(a)), a);
        ASSERT_EQ(zip(unzip(a)), a);
        ASSERT_EQ(zip(a32), slow_weave2(a32 & 0xffffu, a32 >> 16, 16));
        ASSERT_EQ(spread(a), slow_weave2(a32, 0, 32));
        ASSERT_EQ(squeeze(a), deinterleave(a).even);
        ASSERT_EQ((morton<2>::encode({a32, b32}).code), slow_weave2(a32, b32, 32));
        ASSERT_EQ((morton<2>::encode({a32, b32}).decode()), (std::array<u64, 2>{a32, b32}));
    }
}

TEST(BitsMorton, ThreeDimensionsOfEveryCodeWidth)
{
    // Every point of the 32 x 32 x 32 grid in a 16-bit code
    for (unsigned x = 0; x < 32; ++x)
        for (unsigned y = 0; y < 32; ++y)
            for (unsigned z = 0; z < 32; ++z) {
                const u64 parts[3] = {x, y, z};
                const auto m = morton<3, u16>::encode({static_cast<u16>(x), static_cast<u16>(y), static_cast<u16>(z)});
                ASSERT_EQ(m.code, slow_weave(parts, 3, 5));
                ASSERT_EQ(m.decode(), (std::array<u16, 3>{static_cast<u16>(x), static_cast<u16>(y), static_cast<u16>(z)}));
            }
    for (unsigned code = 0; code < 256; ++code) {
        const morton<3, u8> m{static_cast<u8>(code)};
        ASSERT_EQ(static_cast<unsigned>(morton<3, u8>::encode(m.decode()).code), code & 0x3fu);
    }
    snicholls::stats::wyrand g(22);
    for (int i = 0; i < 20000; ++i) {
        const u64 parts[3] = {g() & 0x1fffffu, g() & 0x1fffffu, g() & 0x1fffffu};
        const auto m = morton<3>::encode({parts[0], parts[1], parts[2]});
        ASSERT_EQ(m.code, slow_weave(parts, 3, 21));
        ASSERT_EQ(m.decode(), (std::array<u64, 3>{parts[0], parts[1], parts[2]}));
        const u64 narrow[3] = {parts[0] & 0x3ffu, parts[1] & 0x3ffu, parts[2] & 0x3ffu};
        const auto m32 = morton<3, u32>::encode({static_cast<u32>(narrow[0]), static_cast<u32>(narrow[1]), static_cast<u32>(narrow[2])});
        ASSERT_EQ(m32.code, slow_weave(narrow, 3, 10));
        ASSERT_EQ(m32.component(0), narrow[0]);
        ASSERT_EQ(m32.component(1), narrow[1]);
        ASSERT_EQ(m32.component(2), narrow[2]);
        // The top bit of a 64-bit code belongs to no component
        ASSERT_EQ((morton<3>{m.code | (u64{1} << 63)}.decode()), m.decode());
    }
}

TEST(BitsGray, OneBitChangesAtEachStepAndTheCodeIsCyclicAndReflected)
{
    for (unsigned x = 0; x < 65536; ++x) {
        const auto w = static_cast<u16>(x);
        ASSERT_EQ(from_gray(to_gray(w)), w) << x;
        ASSERT_EQ(to_gray(from_gray(gray<u16>{w})).code, w) << x;
        const auto next = static_cast<u16>(x + 1);
        const auto change = static_cast<u16>(to_gray(w).code ^ to_gray(next).code);
        ASSERT_TRUE(is_power_of_two(change)) << x;
        if (next != 0) {
            ASSERT_EQ(lowest_set_index(change), gray_change(next)) << x;
        }
    }
    for (unsigned n = 1; n <= 15; ++n) {
        const unsigned size = 1u << n;
        // Cyclic: the last code of n bits is one bit from the first
        ASSERT_EQ(static_cast<unsigned>(to_gray(static_cast<u16>(size - 1)).code ^ to_gray(u16{0}).code), size >> 1) << n;
        // Reflected: the second half is the first half backwards with the top bit set
        for (unsigned k = 0; k < size; ++k)
            ASSERT_EQ(to_gray(static_cast<u16>(size + k)).code, size | to_gray(static_cast<u16>(size - 1 - k)).code) << n << ' ' << k;
    }
    snicholls::stats::wyrand g(23);
    for (int i = 0; i < 20000; ++i) {
        const u64 x = g();
        ASSERT_EQ(from_gray(to_gray(x)), x);
        ASSERT_EQ(popcount(to_gray(x).code ^ to_gray(x + 1).code), 1u);
        ASSERT_EQ(from_gray(to_gray(static_cast<u32>(x))), static_cast<u32>(x));
        ASSERT_EQ(from_gray(to_gray(static_cast<u8>(x))), static_cast<u8>(x));
    }
}

} // namespace
