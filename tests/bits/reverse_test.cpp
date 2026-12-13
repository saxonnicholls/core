//
//  reverse_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/bits/reverse.hpp>: reverse, reverse_low and reverse_bytes against a bit-at-a-time
//  reference (all 8-bit words at compile time, all 16-bit words and random wider ones at run time); palindromes of
//  every length up to 12 bits against a search.
//

#include <snicholls/core/bits/reverse.hpp>

#include <snicholls/core/stats/random.hpp>

#include <gtest/gtest.h>

#include <concepts>
#include <cstdint>
#include <optional>

namespace {

using namespace snicholls::bits;
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

template <word T>
constexpr T slow_reverse(T x, unsigned n)
{
    T r = 0;
    for (unsigned i = 0; i < n; ++i)
        if (((x >> i) & 1u) != 0)
            r = static_cast<T>(r | static_cast<T>(T{1} << (n - 1 - i)));
    return r;
}

static_assert(std::same_as<decltype(reverse(u8{1})), u8> && std::same_as<decltype(reverse_low(u16{1}, 3)), u16>);
static_assert(noexcept(reverse(u64{1})) && noexcept(next_palindrome(u8{1}, 3)));
static_assert(reverse(u8{0x01}) == 0x80 && reverse(u8{0x80}) == 0x01 && reverse(u8{0}) == 0 && reverse(u8{0xff}) == 0xff && reverse(u8{0b00010110}) == 0b01101000);
static_assert(reverse(u16{1}) == 0x8000 && reverse(u32{1}) == 0x80000000u && reverse(u64{1}) == u64{1} << 63 && reverse(u64{0x0123456789abcdefull}) == 0xf7b3d591e6a2c480ull);
static_assert(reverse_low(u8{0b011}, 3) == 0b110 && reverse_low(u8{0xff}, 0) == 0 && reverse_low(u8{0b1011}, 8) == 0b11010000 && reverse_low(u8{0xf1}, 4) == 0b1000);
static_assert(reverse_low(u64{1}, 64) == u64{1} << 63 && reverse_low(u64{1}, 1) == 1 && reverse_low(~u64{0}, 37) == (u64{1} << 37) - 1);
static_assert(reverse_bytes(u32{0x12345678}) == 0x78563412u && reverse_bytes(u16{0x1234}) == 0x3412 && reverse_bytes(u8{0x12}) == 0x12);
static_assert(reverse_bytes(u64{0x0102030405060708ull}) == 0x0807060504030201ull);

constexpr bool every_byte_reverses = [] {
    for (unsigned x = 0; x < 256; ++x) {
        if (reverse(static_cast<u8>(x)) != slow_reverse(static_cast<u8>(x), 8))
            return false;
        for (unsigned n = 0; n <= 8; ++n)
            if (reverse_low(static_cast<u8>(x), n) != slow_reverse(static_cast<u8>(x), n))
                return false;
    }
    return true;
}();
static_assert(every_byte_reverses);

// ---- palindromes ----------------------------------------------------------------------------------------------------
static_assert(is_palindrome(u8{0b10011001}) && !is_palindrome(u8{0b10011000}) && is_palindrome(u8{0}) && is_palindrome(~u64{0}));
static_assert(is_palindrome(u8{0b101}, 3) && is_palindrome(u8{0b0110}, 4) && !is_palindrome(u8{0b0110}, 3) && is_palindrome(u8{0b11110110}, 4));
static_assert(is_palindrome(u8{0xa5}, 0) && is_palindrome(u8{0xa5}, 1) && is_palindrome(u64{1} << 63 | 1, 64));
static_assert(mirror(u8{0b101}, 3) == 0b101101 && mirror(u8{0b1}, 1) == 0b11 && mirror(u8{0}, 4) == 0 && mirror(u64{0x80000001}, 32) == 0x8000000180000001ull);
static_assert(mirror_odd(u8{0b110}, 3) == 0b11011 && mirror_odd(u8{0b1}, 1) == 0b1 && mirror_odd(u8{0b10}, 2) == 0b101 && mirror_odd(u8{0b1111}, 4) == 0x7f);
static_assert(next_palindrome(u8{0}, 4) == u8{0b0110} && next_palindrome(u8{0b0110}, 4) == u8{0b1001} && next_palindrome(u8{0b1001}, 4) == u8{0b1111});
static_assert(next_palindrome(u8{0b1111}, 4) == std::nullopt && next_palindrome(u8{0}, 1) == u8{1} && next_palindrome(u8{1}, 1) == std::nullopt);
static_assert(next_palindrome(u8{0b100}, 3) == u8{0b101} && next_palindrome(u8{0xfe}, 8) == u8{0xff} && next_palindrome(~u64{0}, 64) == std::nullopt);

TEST(BitsReverse, EverySixteenBitWordAndRandomWiderOnesAgreeWithTheLoop)
{
    for (unsigned x = 0; x < 65536; ++x) {
        ASSERT_EQ(reverse(static_cast<u16>(x)), slow_reverse(static_cast<u16>(x), 16)) << x;
        ASSERT_EQ(reverse_low(static_cast<u16>(x), x % 17), slow_reverse(static_cast<u16>(x), x % 17)) << x;
    }
    snicholls::stats::wyrand g(11);
    for (int i = 0; i < 20000; ++i) {
        const u64 x = g();
        ASSERT_EQ(reverse(x), slow_reverse(x, 64));
        ASSERT_EQ(reverse(reverse(x)), x);
        ASSERT_EQ(reverse(static_cast<u32>(x)), slow_reverse(static_cast<u32>(x), 32));
        ASSERT_EQ(reverse(static_cast<unsigned long>(x)), slow_reverse(static_cast<unsigned long>(x), width_v<unsigned long>));
        const unsigned n = static_cast<unsigned>(g() % 65);
        ASSERT_EQ(reverse_low(x, n), slow_reverse(x, n)) << n;
        ASSERT_EQ(reverse_low(static_cast<u32>(x), n % 33), slow_reverse(static_cast<u32>(x), n % 33));
        // Reversing the bytes is reversing the bits and then the bits of each byte
        u64 bytes = 0;
        for (unsigned b = 0; b < 8; ++b)
            bytes |= ((x >> (8 * b)) & 0xffu) << (8 * (7 - b));
        ASSERT_EQ(reverse_bytes(x), bytes);
    }
}

TEST(BitsPalindrome, EveryLengthUpToTwelveAgreesWithASearch)
{
    for (unsigned n = 1; n <= 12; ++n) {
        const unsigned limit = 1u << n;
        unsigned palindromes = 0;
        for (unsigned x = 0; x < limit; ++x) {
            const auto w = static_cast<u16>(x);
            const bool is = slow_reverse(w, n) == w;
            palindromes += is ? 1u : 0u;
            ASSERT_EQ(is_palindrome(w, n), is) << n << ' ' << x;
            // Bits above the length do not matter
            ASSERT_EQ(is_palindrome(static_cast<u16>(w | 0xf000u), n), is) << n << ' ' << x;
            std::optional<u16> next;
            for (unsigned y = x + 1; y < limit; ++y)
                if (slow_reverse(static_cast<u16>(y), n) == y) {
                    next = static_cast<u16>(y);
                    break;
                }
            ASSERT_EQ(next_palindrome(w, n), next) << n << ' ' << x;
        }
        EXPECT_EQ(palindromes, 1u << ((n + 1) / 2)) << n;
    }
}

TEST(BitsPalindrome, MirrorsArePalindromesAndFullWidthStepsAscend)
{
    snicholls::stats::wyrand g(12);
    for (int i = 0; i < 5000; ++i) {
        const u64 half = g();
        const unsigned n = 1 + static_cast<unsigned>(g() % 32);
        const u64 even = mirror(half, n), odd = mirror_odd(half, n);
        ASSERT_TRUE(is_palindrome(even, 2 * n));
        ASSERT_TRUE(is_palindrome(odd, 2 * n - 1));
        ASSERT_EQ(even >> n, half & low_mask<u64>(n).bits);
        ASSERT_EQ(odd >> (n - 1), half & low_mask<u64>(n).bits);
        const u64 x = g();
        if (const auto next = next_palindrome(x, 64)) {
            ASSERT_GT(*next, x);
            ASSERT_TRUE(is_palindrome(*next));
            // Nothing between: the palindrome made from the same upper half is not in (x, next)
            const u64 same = mirror(x >> 32, 32);
            ASSERT_TRUE(same <= x || same == *next);
        }
        const auto next32 = next_palindrome(static_cast<u32>(x), 31);
        ASSERT_TRUE(next32.has_value() || (x & 0x7fffffffu) == 0x7fffffffu);
        if (next32) {
            ASSERT_TRUE(is_palindrome(*next32, 31) && *next32 > (x & 0x7fffffffu));
        }
    }
}

} // namespace
