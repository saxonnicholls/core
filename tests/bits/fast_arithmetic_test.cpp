//
//  fast_arithmetic_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/bits/fast_arithmetic.hpp>: every function against the division it replaces, for all
//  8-bit and 16-bit values and random wider ones; fast_range's distribution; averages at the ends of the range.
//

#include <snicholls/core/bits/fast_arithmetic.hpp>

#include <snicholls/core/stats/random.hpp>

#include <gtest/gtest.h>

#include <concepts>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <vector>

namespace {

using namespace snicholls::bits;
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

// ---- compile time ---------------------------------------------------------------------------------------------------
static_assert(power_of_two<u32>{3}.value() == 8 && power_of_two<u32>{3}.low_bits() == 7 && power_of_two<u8>{7}.value() == 128 && power_of_two<u64>{63}.value() == u64{1} << 63);
static_assert(exact_log2(u32{8}) == power_of_two<u32>{3} && exact_log2(u32{1}) == power_of_two<u32>{0} && !exact_log2(u32{0}) && !exact_log2(u32{12}));
static_assert(exact_log2(u8{128}) == power_of_two<u8>{7} && exact_log2(u64{1} << 63) == power_of_two<u64>{63});
static_assert(div(u32{100}, power_of_two<u32>{3}) == 12 && mod(u32{100}, power_of_two<u32>{3}) == 4 && mod(u8{0xff}, power_of_two<u8>{0}) == 0);
static_assert(align_up(u32{13}, power_of_two<u32>{3}) == 16 && align_up(u32{16}, power_of_two<u32>{3}) == 16 && align_up(u32{0}, power_of_two<u32>{3}) == 0);
static_assert(align_down(u32{13}, power_of_two<u32>{3}) == 8 && is_aligned(u32{16}, power_of_two<u32>{3}) && !is_aligned(u32{17}, power_of_two<u32>{3}));
static_assert(align_up(u8{250}, power_of_two<u8>{4}) == 0 && align_up(u8{240}, power_of_two<u8>{4}) == 240 && align_down(u8{0xff}, power_of_two<u8>{7}) == 0x80);
static_assert(mersenne<u32>{3}.value() == 7 && mersenne<u8>{8}.value() == 255 && mersenne<u64>{64}.value() == ~u64{0} && mersenne<u32>{}.value() == 1);
static_assert(mod(u32{100}, mersenne<u32>{3}) == 2 && div(u32{100}, mersenne<u32>{3}) == 14 && mod(u32{7}, mersenne<u32>{3}) == 0 && div(u32{7}, mersenne<u32>{3}) == 1);
static_assert(mod(~u64{0}, mersenne<u64>{64}) == 0 && div(~u64{0}, mersenne<u64>{64}) == 1 && mod(~u64{0}, mersenne<u64>{1}) == 0 && div(~u64{0}, mersenne<u64>{1}) == ~u64{0});
static_assert(multiply_high(u8{255}, u8{255}) == 254 && multiply_high(u32{0x80000000u}, u32{4}) == 2 && multiply_high(~u64{0}, ~u64{0}) == ~u64{0} - 1);
static_assert(multiply_high(u64{1} << 63, u64{2}) == 1 && multiply_high(u16{0xffff}, u16{1}) == 0);
static_assert(fast_range(u32{0}, 10) == 0 && fast_range(~u32{0}, 10) == 9 && fast_range(u32{0x80000000u}, 10) == 5 && fast_range(~u64{0}, 1000) == 999 && fast_range(~u64{0}, 0) == 0);
static_assert(average_floor(u8{255}, u8{255}) == 255 && average_floor(u8{254}, u8{255}) == 254 && average_ceil(u8{254}, u8{255}) == 255 && average_ceil(u8{0}, u8{0}) == 0);
static_assert(average_floor(-3, -4) == -4 && average_ceil(-3, -4) == -3 && average_floor(-3, 4) == 0 && average_ceil(-3, 4) == 1 && average_floor(3, -4) == -1);
static_assert(average_floor(std::numeric_limits<std::int64_t>::max(), std::numeric_limits<std::int64_t>::max()) == std::numeric_limits<std::int64_t>::max());
static_assert(average_floor(std::numeric_limits<std::int64_t>::min(), std::numeric_limits<std::int64_t>::max()) == -1);
static_assert(average_ceil(std::numeric_limits<std::int64_t>::min(), std::numeric_limits<std::int64_t>::max()) == 0);
static_assert(average_floor(~u64{0}, ~u64{0} - 1) == ~u64{0} - 1 && average_ceil(~u64{0}, ~u64{0} - 1) == ~u64{0});
static_assert(fixed_divisor(7).mod(100) == 2 && fixed_divisor(7).div(100) == 14 && fixed_divisor(7).divides(98) && !fixed_divisor(7).divides(99) && fixed_divisor(7).value() == 7);
static_assert(fixed_divisor(1).mod(12345) == 0 && fixed_divisor(1).div(12345) == 12345 && fixed_divisor(1).divides(5));
static_assert(fixed_divisor(0xffffffffu).mod(0xffffffffu) == 0 && fixed_divisor(0xffffffffu).div(0xffffffffu) == 1 && fixed_divisor(0xffffffffu).div(0xfffffffeu) == 0);
static_assert(std::same_as<decltype(mod(u8{1}, power_of_two<u8>{1})), u8> && std::same_as<decltype(multiply_high(u16{1}, u16{1})), u16>);
static_assert(noexcept(mod(u8{1}, mersenne<u8>{1})) && noexcept(fast_range(u64{1}, 1)) && noexcept(fixed_divisor(3).mod(1)));
// A divisor of one kind is not the other, and neither is a number
template <typename D>
concept divides_u32 = requires(u32 x, D d) { mod(x, d); };
static_assert(divides_u32<power_of_two<u32>> && divides_u32<mersenne<u32>> && !divides_u32<u32> && !divides_u32<power_of_two<u64>> && !divides_u32<int>);

template <word T>
void check_special_divisors(T x)
{
    for (unsigned s = 0; s < width_v<T>; ++s) {
        const power_of_two<T> d{s};
        const T v = d.value();
        ASSERT_EQ(div(x, d), static_cast<T>(x / v)) << +x << ' ' << s;
        ASSERT_EQ(mod(x, d), static_cast<T>(x % v)) << +x << ' ' << s;
        ASSERT_EQ(is_aligned(x, d), x % v == 0);
        ASSERT_EQ(align_down(x, d), static_cast<T>(x - x % v));
        ASSERT_EQ(align_up(x, d), static_cast<T>(x % v == 0 ? x : x - x % v + v)) << +x << ' ' << s;
        ASSERT_EQ(exact_log2(v), std::optional<power_of_two<T>>(d));
    }
    for (unsigned s = 1; s <= width_v<T>; ++s) {
        const mersenne<T> d{s};
        const T v = d.value();
        ASSERT_EQ(div(x, d), static_cast<T>(x / v)) << +x << ' ' << s;
        ASSERT_EQ(mod(x, d), static_cast<T>(x % v)) << +x << ' ' << s;
    }
    ASSERT_EQ(exact_log2(x).has_value(), is_power_of_two(x));
}

TEST(BitsFastArithmetic, PowerOfTwoAndMersenneDivisorsAgreeWithDivision)
{
    for (unsigned x = 0; x < 65536; ++x) {
        check_special_divisors(static_cast<u16>(x));
        if (x < 256)
            check_special_divisors(static_cast<u8>(x));
    }
    snicholls::stats::wyrand g(41);
    for (int i = 0; i < 5000; ++i) {
        const u64 x = g() >> (g() % 64);
        check_special_divisors(x);
        check_special_divisors(static_cast<u32>(x));
    }
    for (const u64 x : {u64{0}, u64{1}, ~u64{0}, u64{1} << 63, ~u64{0} - 1})
        check_special_divisors(x);
    for (const u32 x : {u32{0}, u32{1}, ~u32{0}, u32{1} << 31})
        check_special_divisors(x);
}

TEST(BitsFastArithmetic, MultiplyHighIsTheUpperHalfOfTheProduct)
{
    for (unsigned a = 0; a < 256; ++a)
        for (unsigned b = 0; b < 256; ++b)
            ASSERT_EQ(multiply_high(static_cast<u8>(a), static_cast<u8>(b)), (a * b) >> 8);
    snicholls::stats::wyrand g(42);
    for (int i = 0; i < 20000; ++i) {
        const u64 a = g(), b = g();
        ASSERT_EQ(multiply_high(static_cast<u16>(a), static_cast<u16>(b)), (u32{static_cast<u16>(a)} * u32{static_cast<u16>(b)}) >> 16);
        ASSERT_EQ(multiply_high(static_cast<u32>(a), static_cast<u32>(b)), (u64{static_cast<u32>(a)} * u64{static_cast<u32>(b)}) >> 32);
        // 64 bits by long multiplication in 32-bit digits
        const u64 al = a & 0xffffffffu, ah = a >> 32, bl = b & 0xffffffffu, bh = b >> 32;
        const u64 mid = ((al * bl) >> 32) + ((ah * bl) & 0xffffffffu) + ((al * bh) & 0xffffffffu);
        const u64 high = ah * bh + ((ah * bl) >> 32) + ((al * bh) >> 32) + (mid >> 32);
        ASSERT_EQ(multiply_high(a, b), high);
        // unsigned long is 64 bits on Linux and macOS and 32 on Windows: it agrees with the type of its own width
        if (sizeof(unsigned long) == 8) {
            ASSERT_EQ(multiply_high(static_cast<unsigned long>(a), static_cast<unsigned long>(b)), high);
        } else {
            ASSERT_EQ(multiply_high(static_cast<unsigned long>(a), static_cast<unsigned long>(b)),
                      multiply_high(static_cast<u32>(a), static_cast<u32>(b)));
        }
    }
}

TEST(BitsFastArithmetic, FastRangeIsBelowTheBoundAndAsEvenAsItCanBe)
{
    // Every 8-bit x for every n: each result has floor(256 / n) or one more values of x behind it
    for (unsigned n = 1; n < 256; ++n) {
        std::vector<unsigned> hits(n, 0);
        for (unsigned x = 0; x < 256; ++x) {
            const u8 r = fast_range(static_cast<u8>(x), static_cast<u8>(n));
            ASSERT_LT(r, n);
            ++hits[r];
        }
        for (const unsigned h : hits)
            ASSERT_TRUE(h == 256 / n || h == 256 / n + 1) << n;
    }
    for (unsigned n = 1; n < 65536; n += 251) {
        std::vector<unsigned> hits(n, 0);
        for (unsigned x = 0; x < 65536; ++x)
            ++hits[fast_range(static_cast<u16>(x), static_cast<u16>(n))];
        for (const unsigned h : hits)
            ASSERT_TRUE(h == 65536 / n || h == 65536 / n + 1) << n;
    }
    snicholls::stats::wyrand g(43);
    for (int i = 0; i < 20000; ++i) {
        const u64 x = g(), n = (g() >> (g() % 64)) | 1u;
        ASSERT_LT(fast_range(x, n), n);
        const auto n32 = static_cast<u32>(n) | 1u;
        ASSERT_LT(fast_range(static_cast<u32>(x), n32), n32);
        // Exact for a power of two: the top bits of x
        const unsigned s = static_cast<unsigned>(g() % 64);
        ASSERT_EQ(fast_range(x, u64{1} << s), s == 0 ? 0 : x >> (64 - s));
        // Monotone in x
        ASSERT_LE(fast_range(x >> 1, n), fast_range(x, n));
    }
}

TEST(BitsFastArithmetic, AveragesNeverOverflow)
{
    for (int a = -128; a <= 127; ++a)
        for (int b = -128; b <= 127; ++b) {
            const int sum = a + b;
            const int floor = sum >= 0 ? sum / 2 : -((-sum + 1) / 2), ceil = sum >= 0 ? (sum + 1) / 2 : -((-sum) / 2);
            ASSERT_EQ(average_floor(static_cast<std::int8_t>(a), static_cast<std::int8_t>(b)), floor) << a << ' ' << b;
            ASSERT_EQ(average_ceil(static_cast<std::int8_t>(a), static_cast<std::int8_t>(b)), ceil) << a << ' ' << b;
            const unsigned ua = static_cast<u8>(a), ub = static_cast<u8>(b);
            ASSERT_EQ(average_floor(static_cast<u8>(ua), static_cast<u8>(ub)), (ua + ub) / 2);
            ASSERT_EQ(average_ceil(static_cast<u8>(ua), static_cast<u8>(ub)), (ua + ub + 1) / 2);
        }
    snicholls::stats::wyrand g(44);
    for (int i = 0; i < 20000; ++i) {
        const u64 a = g(), b = g();
        const u64 lo = a < b ? a : b, hi = a < b ? b : a;
        ASSERT_EQ(average_floor(a, b), lo + (hi - lo) / 2);
        ASSERT_EQ(average_ceil(a, b), lo + (hi - lo) / 2 + (hi - lo) % 2);
        const auto sa = static_cast<std::int64_t>(a), sb = static_cast<std::int64_t>(b);
        const std::int64_t slo = sa < sb ? sa : sb;
        const u64 gap = static_cast<u64>(sa < sb ? sb : sa) - static_cast<u64>(slo);
        ASSERT_EQ(average_floor(sa, sb), static_cast<std::int64_t>(static_cast<u64>(slo) + gap / 2));
        ASSERT_EQ(average_ceil(sa, sb), static_cast<std::int64_t>(static_cast<u64>(slo) + gap / 2 + gap % 2));
        const auto a32 = static_cast<std::int32_t>(a), b32 = static_cast<std::int32_t>(b);
        const std::int64_t sum = std::int64_t{a32} + b32;
        ASSERT_EQ(average_floor(a32, b32), sum >= 0 ? sum / 2 : -((-sum + 1) / 2));
        ASSERT_EQ(average_ceil(a32, b32), sum >= 0 ? (sum + 1) / 2 : -((-sum) / 2));
    }
}

TEST(BitsFastArithmetic, FixedDivisorAgreesWithDivisionForEveryKindOfDivisor)
{
    snicholls::stats::wyrand g(45);
    std::vector<u32> divisors;
    for (u32 d = 1; d <= 300; ++d)
        divisors.push_back(d);
    for (unsigned s = 0; s < 32; ++s)
        for (const u32 near : {(u32{1} << s) - 1, u32{1} << s, (u32{1} << s) + 1})
            if (near != 0)
                divisors.push_back(near);
    for (const u32 d : {u32{641}, u32{65521}, u32{65537}, u32{1000000007}, u32{0x7fffffff}, u32{0x80000000u}, u32{0xfffffffeu}, u32{0xffffffffu}, u32{3000000000u}})
        divisors.push_back(d);
    for (int i = 0; i < 300; ++i)
        divisors.push_back(static_cast<u32>(g() >> (g() % 32 + 32)) | 1u);
    for (const u32 d : divisors) {
        const fixed_divisor by(d);
        ASSERT_EQ(by.value(), d);
        const auto check = [&](u32 x) {
            ASSERT_EQ(by.mod(x), x % d) << x << " % " << d;
            ASSERT_EQ(by.div(x), x / d) << x << " / " << d;
            ASSERT_EQ(by.divides(x), x % d == 0) << x << " | " << d;
        };
        for (const u32 x : {u32{0}, u32{1}, d - 1, d, d + 1, u32{2} * d - 1, u32{2} * d, u32{0x7fffffff}, u32{0x80000000u}, u32{0xfffffffeu}, u32{0xffffffffu},
                            u32{0xffffffffu} / d * d, u32{0xffffffffu} / d * d - 1})
            check(x);
        for (int i = 0; i < 300; ++i)
            check(static_cast<u32>(g() >> (g() % 32 + 32)));
    }
    // Every 16-bit dividend for every 8-bit divisor
    for (u32 d = 1; d < 256; ++d) {
        const fixed_divisor by(d);
        for (u32 x = 0; x < 65536; ++x)
            ASSERT_TRUE(by.mod(x) == x % d && by.div(x) == x / d && by.divides(x) == (x % d == 0)) << x << ' ' << d;
    }
}

} // namespace
