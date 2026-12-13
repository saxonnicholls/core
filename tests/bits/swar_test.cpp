//
//  swar_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/bits/swar.hpp>: every pair of byte values in every byte position of 8-, 16-, 32- and
//  64-bit words, with the other bytes random, against a byte-at-a-time reference; ranges; count, first and last.
//

#include <snicholls/core/bits/swar.hpp>

#include <snicholls/core/stats/random.hpp>

#include <gtest/gtest.h>

#include <concepts>
#include <cstdint>
#include <type_traits>

namespace {

using namespace snicholls::bits;
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

static_assert(broadcast<u8>(0xab) == 0xab && broadcast<u16>(0xab) == 0xabab && broadcast<u32>(0x01) == 0x01010101u && broadcast<u64>(0x80) == 0x8080808080808080ull);
static_assert(broadcast<u64>(0) == 0 && broadcast<u64>(0xff) == ~u64{0});
static_assert(std::same_as<decltype(zero_bytes(u16{1})), byte_flags<u16>> && sizeof(byte_flags<u64>) == 8 && std::is_trivially_copyable_v<byte_flags<u32>>);
static_assert(noexcept(bytes_less(u64{1}, 2)) && noexcept(has_zero_byte(u8{1})) && noexcept(byte_flags<u64>{}.first()));

static_assert(has_zero_byte(u32{0x12003456}) && !has_zero_byte(u32{0x12343456}) && has_zero_byte(u8{0}) && !has_zero_byte(u8{1}) && !has_zero_byte(~u64{0}));
static_assert(zero_bytes(u32{0x12003400}).bits == 0x00800080u && zero_bytes(u32{0x12003400}).count() == 2);
static_assert(zero_bytes(u32{0x12003400}).first() == 0 && zero_bytes(u32{0x12003400}).last() == 2 && zero_bytes(u32{0x12003400}).any());
// The byte above a zero byte is 0x01: the short test would flag it, the exact one does not
static_assert(zero_bytes(u32{0x00000100}).bits == 0x80800080u && zero_bytes(u16{0x0100}).bits == 0x0080);
static_assert(!zero_bytes(~u64{0}).any() && zero_bytes(~u64{0}).first() == 8 && zero_bytes(~u64{0}).last() == 8 && zero_bytes(~u64{0}).count() == 0);
static_assert(zero_bytes(u64{0}).count() == 8 && zero_bytes(u64{0}).first() == 0 && zero_bytes(u64{0}).last() == 7);
static_assert(bytes_equal(u32{0x2c612c62}, broadcast<u32>(',')).bits == 0x80008000u && bytes_equal(u64{0x8000000000000000ull}, broadcast<u64>(0x80)).first() == 7);
static_assert(bytes_less(u32{0x10203040}, broadcast<u32>(0x30)).bits == 0x80800000u && bytes_greater(u32{0x10203040}, broadcast<u32>(0x30)).bits == 0x00000080u);
static_assert(bytes_less(u32{0x7f80ff00}, broadcast<u32>(0x80)).bits == 0x80000080u && bytes_greater(u32{0x7f80ff00}, broadcast<u32>(0x80)).bits == 0x00008000u);
static_assert(bytes_less(u8{0}, u8{0}).bits == 0 && bytes_less(u8{0}, u8{1}).bits == 0x80 && bytes_less(u8{0xff}, u8{0xff}).bits == 0 && bytes_less(u8{0xfe}, u8{0xff}).bits == 0x80);
// The digits of a word of text
static_assert(bytes_between(u64{0x3a39302f41317a35ull}, broadcast<u64>('0'), broadcast<u64>('9')).bits == 0x0080800000800080ull);
static_assert(bytes_between(u32{0x00ff8001}, broadcast<u32>(0), broadcast<u32>(0xff)).count() == 4 && bytes_between(u32{0x00ff8001}, broadcast<u32>(2), broadcast<u32>(1)).count() == 0);

template <word T>
constexpr u8 byte_of(T x, unsigned i)
{
    return static_cast<u8>(x >> (8 * i));
}

template <word T, typename P>
constexpr T flags_where(T x, T y, P passes)
{
    T flags = 0;
    for (unsigned i = 0; i < sizeof(T); ++i)
        if (passes(byte_of(x, i), byte_of(y, i)))
            flags = static_cast<T>(flags | static_cast<T>(T{0x80} << (8 * i)));
    return flags;
}

template <word T>
void check_pair(T x, T y)
{
    ASSERT_EQ(bytes_less(x, y).bits, flags_where(x, y, [](u8 a, u8 b) { return a < b; })) << +x << ' ' << +y;
    ASSERT_EQ(bytes_greater(x, y).bits, flags_where(x, y, [](u8 a, u8 b) { return a > b; })) << +x << ' ' << +y;
    ASSERT_EQ(bytes_equal(x, y).bits, flags_where(x, y, [](u8 a, u8 b) { return a == b; })) << +x << ' ' << +y;
    const T zeros = flags_where(x, x, [](u8 a, u8) { return a == 0; });
    ASSERT_EQ(zero_bytes(x).bits, zeros) << +x;
    ASSERT_EQ(has_zero_byte(x), zeros != 0) << +x;
    const byte_flags<T> f = bytes_less(x, y);
    unsigned count = 0, first = sizeof(T), last = sizeof(T);
    for (unsigned i = 0; i < sizeof(T); ++i)
        if (byte_of(x, i) < byte_of(y, i)) {
            ++count;
            first = first == sizeof(T) ? i : first;
            last = i;
        }
    ASSERT_EQ(f.count(), count);
    ASSERT_EQ(f.first(), first);
    ASSERT_EQ(f.last(), last);
    ASSERT_EQ(f.any(), count != 0);
}

template <word T>
void check_every_pair_in_every_position(std::uint64_t seed)
{
    snicholls::stats::wyrand g(seed);
    for (unsigned at = 0; at < sizeof(T); ++at)
        for (unsigned a = 0; a < 256; ++a)
            for (unsigned b = 0; b < 256; ++b) {
                // The other bytes random, sometimes equal in both words so that borrows and carries would show
                const std::uint64_t r = g();
                T x = static_cast<T>(r), y = static_cast<T>((r & 1u) != 0 ? r : g());
                const unsigned shift = 8 * at;
                const T keep = static_cast<T>(~static_cast<T>(T{0xff} << shift));
                x = static_cast<T>((x & keep) | static_cast<T>(static_cast<T>(a) << shift));
                y = static_cast<T>((y & keep) | static_cast<T>(static_cast<T>(b) << shift));
                check_pair(x, y);
                if (::testing::Test::HasFatalFailure())
                    return;
            }
}

TEST(BitsSwar, EveryPairOfBytesInEveryPositionOfEveryWidth)
{
    check_every_pair_in_every_position<u8>(51);
    check_every_pair_in_every_position<u16>(52);
    check_every_pair_in_every_position<u32>(53);
    check_every_pair_in_every_position<u64>(54);
}

TEST(BitsSwar, BoundaryWordsAndExtremeBytes)
{
    for (const u64 x : {u64{0}, ~u64{0}, u64{0x8080808080808080ull}, u64{0x7f7f7f7f7f7f7f7full}, u64{0x0101010101010101ull}, u64{0x00ff00ff00ff00ffull},
                        u64{0x807f807f807f807full}, u64{0x0100010001000100ull}, u64{1}, u64{1} << 63})
        for (const u64 y : {u64{0}, ~u64{0}, u64{0x8080808080808080ull}, u64{0x7f7f7f7f7f7f7f7full}, u64{0x0101010101010101ull}, u64{0xff00ff00ff00ff00ull},
                            u64{0x7f807f807f807f80ull}, u64{1}, u64{1} << 63}) {
            check_pair(x, y);
            check_pair(static_cast<u32>(x), static_cast<u32>(y));
            check_pair(static_cast<u16>(x), static_cast<u16>(y));
            check_pair(static_cast<unsigned long>(x), static_cast<unsigned long>(y));
        }
}

TEST(BitsSwar, BetweenIsInclusiveForEveryByteAndBounds)
{
    for (unsigned x = 0; x < 256; ++x)
        for (unsigned lo = 0; lo < 256; ++lo)
            for (unsigned hi = lo % 3; hi < 256; hi += 3)
                ASSERT_EQ(bytes_between(static_cast<u8>(x), static_cast<u8>(lo), static_cast<u8>(hi)).any(), lo <= x && x <= hi) << x << ' ' << lo << ' ' << hi;
    snicholls::stats::wyrand g(55);
    for (int i = 0; i < 50000; ++i) {
        const u64 x = g(), lo = g(), hi = g() | (i % 2 == 0 ? lo : 0);
        u64 expected = 0;
        for (unsigned b = 0; b < 8; ++b)
            if (byte_of(lo, b) <= byte_of(x, b) && byte_of(x, b) <= byte_of(hi, b))
                expected |= u64{0x80} << (8 * b);
        ASSERT_EQ(bytes_between(x, lo, hi).bits, expected);
        const auto n = static_cast<u8>(g());
        const byte_flags<u64> digits = bytes_between(x, broadcast<u64>('0'), broadcast<u64>('9'));
        unsigned count = 0;
        for (unsigned b = 0; b < 8; ++b)
            count += byte_of(x, b) >= '0' && byte_of(x, b) <= '9' ? 1u : 0u;
        ASSERT_EQ(digits.count(), count);
        ASSERT_EQ(bytes_equal(x, broadcast<u64>(n)).any(), has_zero_byte(x ^ broadcast<u64>(n)));
    }
}

} // namespace
