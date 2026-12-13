//
//  bits_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/bits/bits.hpp>: every function against a bit-at-a-time reference, for all 8-bit and
//  16-bit words and a fixed pseudo-random sequence of 32-bit and 64-bit ones; the boundaries (0, 1, all ones, the top
//  bit); that results keep the type of the word (no integer promotion leaks); what must not compile.
//

#include <snicholls/core/bits/bits.hpp>

#include <snicholls/core/stats/random.hpp>

#include <gtest/gtest.h>

#include <bit>
#include <concepts>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace {

using namespace snicholls::bits;
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

// ---- the types ------------------------------------------------------------------------------------------------------
static_assert(word<u8> && word<u16> && word<u32> && word<u64> && word<unsigned long>);
static_assert(!word<bool> && !word<char> && !word<char8_t> && !word<char16_t> && !word<wchar_t> && !word<int> && !word<double>);
static_assert(signed_word<int> && signed_word<std::int8_t> && !signed_word<unsigned> && !signed_word<bool> && !signed_word<char16_t>);
static_assert(width_v<u8> == 8 && width_v<u16> == 16 && width_v<u32> == 32 && width_v<u64> == 64);
static_assert(sizeof(mask<u8>) == 1 && sizeof(mask<u64>) == 8 && std::is_trivially_copyable_v<mask<u32>>);
static_assert(sizeof(bit_index) == sizeof(unsigned) && std::is_trivially_copyable_v<bit_index>);
static_assert(bit_index{3} < bit_index{4} && bit_index{3} == bit_index{3});

// A position is not a number and a mask is for one width
template <typename X, typename A>
concept can_set = requires(X x, A a) { set(x, a); };
static_assert(can_set<u8, bit_index> && can_set<u8, mask<u8>>);
static_assert(!can_set<u8, int> && !can_set<u8, unsigned> && !can_set<u8, mask<u16>> && !can_set<u16, mask<u8>>);
static_assert(!can_set<bool, bit_index> && !can_set<char, bit_index> && !can_set<int, bit_index>);
template <typename X>
concept can_count = requires(X x) { popcount(x); };
static_assert(can_count<u8> && !can_count<int> && !can_count<bool> && !can_count<char16_t>);

// Results stay in the word's type: nothing is promoted to int
static_assert(std::same_as<decltype(flip(u8{1}, bit_index{0})), u8>);
static_assert(std::same_as<decltype(clear(u16{1}, low_mask<u16>(3))), u16>);
static_assert(std::same_as<decltype(lowest_set(u8{1})), u8> && std::same_as<decltype(shift_left(u16{1}, 3)), u16>);
static_assert(std::same_as<decltype(sign_extend(u8{1}, 3)), std::int8_t> && std::same_as<decltype(unsigned_abs(std::int16_t{1})), u16>);
static_assert(std::same_as<decltype(popcount(u8{1})), unsigned> && std::same_as<decltype(lowest_set_index(u8{1})), bit_index>);
static_assert(noexcept(set(u8{1}, bit_index{0})) && noexcept(compress(u64{1}, mask<u64>{1})) && noexcept(select(u32{1}, 0u)));

// ---- integer promotion: ~x and x << n on small words ---------------------------------------------------------------
static_assert(flip(u8{0}, low_mask<u8>(8)) == 0xff && flip(u8{0x0f}, ~mask<u8>{}) == 0xf0);
static_assert(clear(u8{0xff}, mask<u8>{0x0f}) == 0xf0 && clear(u16{0xffff}, bit_index{15}) == 0x7fff);
static_assert((~mask<u8>{0x0f}).bits == 0xf0 && (~mask<u16>{0x00ff}).bits == 0xff00);
static_assert(shift_left(u8{0x81}, 1) == 0x02 && shift_left(u8{0xff}, 7) == 0x80 && shift_left(u16{0xffff}, 15) == 0x8000);
static_assert(lowest_set(u8{0x80}) == 0x80 && lowest_set(u16{0x8000}) == 0x8000 && clear_lowest_set(u8{0x80}) == 0);
static_assert(leading_zeros(u8{1}) == 7 && leading_zeros(u16{1}) == 15 && leading_ones(u8{0xf0}) == 4 && trailing_ones(u8{0xff}) == 8);
static_assert(ceil_power_of_two(u8{129}) == 0 && ceil_power_of_two(u8{128}) == 128 && ceil_power_of_two(u16{0x8001}) == 0);

// ---- shifts and masks at the width ----------------------------------------------------------------------------------
static_assert(shift_left(u32{1}, 32) == 0 && shift_right(u32{0x80000000u}, 32) == 0 && shift_left(u64{1}, 64) == 0 && shift_right(u64{1}, 200) == 0);
static_assert(low_mask<u8>(0).bits == 0 && low_mask<u8>(8).bits == 0xff && low_mask<u8>(9).bits == 0xff && low_mask<u64>(64).bits == ~u64{0});
static_assert(low_mask<u32>(32).bits == 0xffffffffu && low_mask<u32>(31).bits == 0x7fffffffu && low_mask<u16>(16).bits == 0xffff);
static_assert(bit_mask<u8>(bit_index{7}).bits == 0x80 && bit_mask<u8>(bit_index{8}).empty() && bit_mask<u64>(bit_index{63}).bits == u64{1} << 63);
static_assert(range_mask<u8>(bit_index{2}, 3).bits == 0x1c && range_mask<u8>(bit_index{6}, 5).bits == 0xc0 && range_mask<u64>(bit_index{0}, 64).bits == ~u64{0});
static_assert((mask<u8>{0x0c} | mask<u8>{0x03}) == mask<u8>{0x0f} && (mask<u8>{0x0c} & mask<u8>{0x06}) == mask<u8>{0x04});
static_assert((mask<u8>{0x0c} ^ mask<u8>{0x06}) == mask<u8>{0x0a} && mask<u8>{}.empty() && !mask<u8>{1}.empty());

// ---- boundaries -----------------------------------------------------------------------------------------------------
static_assert(popcount(u64{0}) == 0 && popcount(~u64{0}) == 64 && !parity(u8{0}) && parity(u8{1}) && !parity(u8{0xff}));
static_assert(trailing_zeros(u32{0}) == 32 && leading_zeros(u32{0}) == 32 && trailing_zeros(u64{1} << 63) == 63);
static_assert(lowest_set_index(u8{0}) == bit_index{8} && highest_set_index(u8{0}) == bit_index{8});
static_assert(lowest_set_index(u64{1} << 63) == bit_index{63} && highest_set_index(~u64{0}) == bit_index{63} && highest_set_index(u8{1}) == bit_index{0});
static_assert(highest_set(u8{0}) == 0 && highest_set(u8{0xff}) == 0x80 && lowest_set(u8{0}) == 0);
static_assert(rank(u8{0xff}, bit_index{0}) == 0 && rank(u8{0xff}, bit_index{8}) == 8 && rank(u8{0xff}, bit_index{99}) == 8 && rank(u8{0b10110}, bit_index{3}) == 2);
static_assert(select(u8{0b10110}, 0) == bit_index{1} && select(u8{0b10110}, 2) == bit_index{4} && select(u8{0b10110}, 3) == bit_index{8});
static_assert(select(u64{0}, 0) == bit_index{64} && select(~u64{0}, 63) == bit_index{63} && select(~u64{0}, 64) == bit_index{64} && select(u64{1} << 63, 0) == bit_index{63});
static_assert(!is_power_of_two(u8{0}) && is_power_of_two(u8{1}) && is_power_of_two(u8{128}) && !is_power_of_two(u8{0xff}));
static_assert(ceil_power_of_two(u32{0}) == 1 && ceil_power_of_two(u32{1}) == 1 && ceil_power_of_two(u32{3}) == 4 && ceil_power_of_two(u64{1} << 63) == u64{1} << 63);
static_assert(ceil_power_of_two((u64{1} << 63) + 1) == 0 && floor_power_of_two(u32{0}) == 0 && floor_power_of_two(~u32{0}) == 0x80000000u);
static_assert(floor_log2(u8{1}) == 0 && floor_log2(u8{0xff}) == 7 && floor_log2(~u64{0}) == 63 && ceil_log2(u8{1}) == 0 && ceil_log2(u8{3}) == 2);
static_assert(ceil_log2(u8{4}) == 2 && ceil_log2(u8{0xff}) == 8 && ceil_log2(~u64{0}) == 64 && ceil_log2(u64{1} << 63) == 63);
static_assert(floor_log10(u8{1}) == 0 && floor_log10(u8{9}) == 0 && floor_log10(u8{10}) == 1 && floor_log10(u8{255}) == 2);
static_assert(floor_log10(u32{999999999}) == 8 && floor_log10(u32{1000000000}) == 9 && floor_log10(~u32{0}) == 9 && floor_log10(~u64{0}) == 19);
static_assert(floor_log10(u64{9999999999999999999ull}) == 18 && floor_log10(u64{10000000000000000000ull}) == 19);

// ---- signs ----------------------------------------------------------------------------------------------------------
static_assert(sign_of(-5) == -1 && sign_of(0) == 0 && sign_of(7) == 1 && sign_of(std::numeric_limits<std::int64_t>::min()) == -1);
static_assert(opposite_signs(-1, 1) && !opposite_signs(-1, -2) && !opposite_signs(0, 5) && opposite_signs(0, -5));
static_assert(unsigned_abs(std::int8_t{-128}) == 128 && unsigned_abs(std::int8_t{127}) == 127 && unsigned_abs(std::numeric_limits<int>::min()) == 0x80000000u);
static_assert(negate_if(5, true) == -5 && negate_if(5, false) == 5 && negate_if(std::int8_t{-128}, true) == -128);
static_assert(branchless_min(3, -4) == -4 && branchless_max(3, -4) == 3 && branchless_min(u8{200}, u8{100}) == 100 && branchless_max(u8{200}, u8{100}) == 200);
static_assert(sign_extend(u8{0b101}, 3) == -3 && sign_extend(u8{0b011}, 3) == 3 && sign_extend(u8{0xff}, 8) == -1 && sign_extend(u8{1}, 1) == -1);
static_assert(sign_extend(u32{0x800000}, 24) == -8388608 && sign_extend(~u64{0}, 64) == -1 && sign_extend(u64{0xf5}, 4) == 5);

// ---- fields, mux, swaps ---------------------------------------------------------------------------------------------
static_assert(field(u16{0xabcd}, bit_index{4}, 8) == 0xbc && field(u16{0xabcd}, bit_index{0}, 16) == 0xabcd && field(u16{0xabcd}, bit_index{12}, 8) == 0xa);
static_assert(field(u8{0xff}, bit_index{8}, 3) == 0 && with_field(u16{0xabcd}, bit_index{4}, 8, 0x12) == 0xa12d);
static_assert(with_field(u8{0}, bit_index{6}, 4, 0xff) == 0xc0 && with_field(u64{0}, bit_index{0}, 64, ~u64{0}) == ~u64{0});
static_assert(mux(mask<u8>{0xf0}, u8{0xab}, u8{0xcd}) == 0xad && majority(u8{0b1100}, u8{0b1010}, u8{0b0110}) == 0b1110);
static_assert(assign(u8{0b1010}, mask<u8>{0b0110}, true) == 0b1110 && assign(u8{0b1010}, mask<u8>{0b0110}, false) == 0b1000);
static_assert(assign(u8{0}, bit_index{7}, true) == 0x80 && assign(u8{0xff}, bit_index{7}, false) == 0x7f);
static_assert(compress(u8{0b10110100}, mask<u8>{0b11110000}) == 0b1011 && expand(u8{0b1011}, mask<u8>{0b11110000}) == 0b10110000);
static_assert(compress(~u64{0}, mask<u64>{~u64{0}}) == ~u64{0} && compress(~u64{0}, mask<u64>{}) == 0 && expand(u64{1}, mask<u64>{u64{1} << 63}) == u64{1} << 63);
static_assert(swap_bits(u8{0b0001}, bit_index{0}, bit_index{7}) == 0x80 && swap_bits(u8{0x81}, bit_index{0}, bit_index{7}) == 0x81);
static_assert(swap_fields(u16{0xabcd}, bit_index{0}, bit_index{12}, 4) == 0xdbca && swap_fields(u64{0x00000000ffffffffull}, bit_index{0}, bit_index{32}, 32) == 0xffffffff00000000ull);
// One delta swap exchanges the nibbles of each byte; two masks reverse a nibble
static_assert(delta_swap(u16{0xabcd}, mask<u16>{0x0f0f}, 4) == 0xbadc && delta_swap(u8{0b0001}, mask<u8>{0b0001}, 3) == 0b1000);
static_assert(test_any(u8{0b0100}, mask<u8>{0b0110}) && !test_all(u8{0b0100}, mask<u8>{0b0110}) && test_all(u8{0b0111}, mask<u8>{0b0110}) && test_all(u8{0}, mask<u8>{}));

// ---- references, a bit at a time ------------------------------------------------------------------------------------
template <word T>
constexpr bool bit_of(T x, unsigned i)
{
    return i < width_v<T> && ((x >> i) & 1u) != 0;
}

template <word T>
constexpr T with_bit(T x, unsigned i, bool v)
{
    if (i >= width_v<T>)
        return x;
    const T one = static_cast<T>(T{1} << i);
    return v ? static_cast<T>(x | one) : static_cast<T>(x & static_cast<T>(~one));
}

template <word T>
constexpr bool unary_agrees(T x)
{
    const unsigned w = width_v<T>;
    unsigned count = 0, lowest = w, highest = w;
    for (unsigned i = 0; i < w; ++i)
        if (bit_of(x, i)) {
            ++count;
            lowest = lowest == w ? i : lowest;
            highest = i;
        }
    unsigned tz = 0, to = 0, lz = 0, lo = 0;
    while (tz < w && !bit_of(x, tz))
        ++tz;
    while (to < w && bit_of(x, to))
        ++to;
    while (lz < w && !bit_of(x, w - 1 - lz))
        ++lz;
    while (lo < w && bit_of(x, w - 1 - lo))
        ++lo;
    bool ok = popcount(x) == count && parity(x) == ((count & 1u) != 0);
    ok = ok && trailing_zeros(x) == tz && trailing_ones(x) == to && leading_zeros(x) == lz && leading_ones(x) == lo;
    ok = ok && lowest_set_index(x).value == lowest && highest_set_index(x).value == highest;
    ok = ok && lowest_set(x) == (count == 0 ? T{0} : with_bit(T{0}, lowest, true));
    ok = ok && highest_set(x) == (count == 0 ? T{0} : with_bit(T{0}, highest, true));
    ok = ok && clear_lowest_set(x) == with_bit(x, lowest, false);
    ok = ok && is_power_of_two(x) == (count == 1) && floor_power_of_two(x) == highest_set(x);
    if (x != 0) {
        ok = ok && floor_log2(x) == highest && ceil_log2(x) == highest + (count > 1 ? 1u : 0u);
        unsigned digits = 0;
        for (T v = x; v != 0; v = static_cast<T>(v / 10))
            ++digits;
        ok = ok && floor_log10(x) == digits - 1;
        const unsigned up = highest + (count > 1 ? 1u : 0u);
        ok = ok && ceil_power_of_two(x) == (up >= w ? T{0} : with_bit(T{0}, up, true));
    }
    // rank counts the set bits below a position; select undoes it
    unsigned below = 0;
    for (unsigned i = 0; i <= w; ++i) {
        ok = ok && rank(x, bit_index{i}) == below;
        if (bit_of(x, i)) {
            ok = ok && select(x, below) == bit_index{i};
            ++below;
        }
    }
    return ok && select(x, count) == bit_index{w};
}

template <word T>
constexpr bool indexed_agrees(T x)
{
    const unsigned w = width_v<T>;
    bool ok = true;
    for (unsigned i = 0; i <= w; ++i) {
        const bit_index at{i};
        ok = ok && test(x, at) == bit_of(x, i) && set(x, at) == with_bit(x, i, true) && clear(x, at) == with_bit(x, i, false);
        ok = ok && flip(x, at) == with_bit(x, i, !bit_of(x, i)) && assign(x, at, true) == with_bit(x, i, true) && assign(x, at, false) == with_bit(x, i, false);
    }
    for (unsigned i = 0; i < w; ++i)
        for (unsigned j = 0; j < w; ++j)
            ok = ok && swap_bits(x, bit_index{i}, bit_index{j}) == with_bit(with_bit(x, i, bit_of(x, j)), j, bit_of(x, i));
    return ok;
}

template <word T>
constexpr bool fields_agree(T x, T value)
{
    const unsigned w = width_v<T>;
    bool ok = true;
    for (unsigned first = 0; first <= w; ++first)
        for (unsigned n = 0; n <= w; ++n) {
            T got = 0, put = x, range = 0;
            for (unsigned k = 0; k < n; ++k) {
                got = with_bit(got, k, bit_of(x, first + k));
                put = with_bit(put, first + k, bit_of(value, k));
                range = with_bit(range, first + k, true);
            }
            ok = ok && field(x, bit_index{first}, n) == got && with_field(x, bit_index{first}, n, value) == put;
            ok = ok && range_mask<T>(bit_index{first}, n).bits == range;
            if (first == 0)
                ok = ok && low_mask<T>(n).bits == range;
        }
    return ok;
}

template <word T>
constexpr bool masked_agrees(T x, T m, T y)
{
    const unsigned w = width_v<T>;
    T set_all = x, clear_all = x, flip_all = x, muxed = 0, major = 0, packed = 0, spread = 0;
    unsigned k = 0;
    bool any = false, all = true;
    for (unsigned i = 0; i < w; ++i) {
        const bool in = bit_of(m, i);
        if (in) {
            set_all = with_bit(set_all, i, true);
            clear_all = with_bit(clear_all, i, false);
            flip_all = with_bit(flip_all, i, !bit_of(x, i));
            packed = with_bit(packed, k, bit_of(x, i));
            spread = with_bit(spread, i, bit_of(x, k));
            ++k;
            any = any || bit_of(x, i);
            all = all && bit_of(x, i);
        }
        muxed = with_bit(muxed, i, in ? bit_of(x, i) : bit_of(y, i));
        major = with_bit(major, i, (bit_of(x, i) ? 1 : 0) + (bit_of(m, i) ? 1 : 0) + (bit_of(y, i) ? 1 : 0) >= 2);
    }
    const mask<T> mm{m};
    bool ok = set(x, mm) == set_all && clear(x, mm) == clear_all && flip(x, mm) == flip_all;
    ok = ok && assign(x, mm, true) == set_all && assign(x, mm, false) == clear_all;
    ok = ok && mux(mm, x, y) == muxed && majority(x, m, y) == major;
    ok = ok && test_any(x, mm) == any && test_all(x, mm) == all;
    ok = ok && compress(x, mm) == packed && expand(x, mm) == spread;
    // expand then compress gives the low bits back; compress then expand gives the masked word
    ok = ok && compress(expand(x, mm), mm) == static_cast<T>(x & low_mask<T>(k).bits) && expand(compress(x, mm), mm) == static_cast<T>(x & m);
    return ok;
}

// All 8-bit words at compile time
constexpr bool all_bytes_agree = [] {
    for (unsigned x = 0; x < 256; ++x)
        if (!unary_agrees(static_cast<u8>(x)))
            return false;
    return true;
}();
static_assert(all_bytes_agree);
static_assert(indexed_agrees(u8{0xa5}) && indexed_agrees(u64{0x8000000000000001ull}) && fields_agree(u8{0xa5}, u8{0x3c}));
static_assert(masked_agrees(u8{0xa5}, u8{0x3c}, u8{0x0f}) && masked_agrees(u64{0x0123456789abcdefull}, u64{0xff00ff0000ff00ffull}, ~u64{0}));
static_assert(unary_agrees(u64{0}) && unary_agrees(~u64{0}) && unary_agrees(u64{1} << 63) && unary_agrees(u32{1}) && unary_agrees(u16{0x8000}));

template <word T>
T random_word(snicholls::stats::wyrand& g)
{
    // A third of the draws are sparse and a third dense, so runs of zeros and ones are met
    const std::uint64_t a = g(), b = g(), c = g();
    return static_cast<T>(c % 3 == 0 ? a : c % 3 == 1 ? (a & b) : (a | b));
}

template <word T>
void check_random(std::uint64_t seed, int rounds)
{
    snicholls::stats::wyrand g(seed);
    for (int i = 0; i < rounds; ++i) {
        const T x = random_word<T>(g), m = random_word<T>(g), y = random_word<T>(g);
        ASSERT_TRUE(unary_agrees(x)) << +x;
        ASSERT_TRUE(indexed_agrees(x)) << +x;
        ASSERT_TRUE(masked_agrees(x, m, y)) << +x << ' ' << +m << ' ' << +y;
        if (i % 16 == 0) {
            ASSERT_TRUE(fields_agree(x, y)) << +x << ' ' << +y;
        }
    }
    for (const T x : {T{0}, T{1}, static_cast<T>(~T{0}), static_cast<T>(T{1} << (width_v<T> - 1))})
        for (const T m : {T{0}, T{1}, static_cast<T>(~T{0}), static_cast<T>(T{1} << (width_v<T> - 1))}) {
            ASSERT_TRUE(unary_agrees(x) && indexed_agrees(x) && fields_agree(x, m) && masked_agrees(x, m, static_cast<T>(~x))) << +x << ' ' << +m;
        }
}

TEST(BitsWord, EveryByteAgreesWithTheBitAtATimeReference)
{
    for (unsigned x = 0; x < 256; ++x) {
        ASSERT_TRUE(indexed_agrees(static_cast<u8>(x))) << x;
        ASSERT_TRUE(fields_agree(static_cast<u8>(x), static_cast<u8>(x * 37u + 11u))) << x;
        for (unsigned m = 0; m < 256; ++m)
            ASSERT_TRUE(masked_agrees(static_cast<u8>(x), static_cast<u8>(m), static_cast<u8>(x ^ (m * 7u)))) << x << ' ' << m;
    }
}

TEST(BitsWord, EverySixteenBitWordAgreesWithTheReference)
{
    for (unsigned x = 0; x < 65536; ++x) {
        ASSERT_TRUE(unary_agrees(static_cast<u16>(x))) << x;
        if (x % 97 == 0) {
            ASSERT_TRUE(indexed_agrees(static_cast<u16>(x))) << x;
            ASSERT_TRUE(fields_agree(static_cast<u16>(x), static_cast<u16>(x * 40503u))) << x;
        }
        ASSERT_TRUE(masked_agrees(static_cast<u16>(x), static_cast<u16>(x * 40503u + 1u), static_cast<u16>(~x >> 3))) << x;
    }
}

TEST(BitsWord, RandomWordsOfEveryWidthAgreeWithTheReference)
{
    check_random<u8>(1, 2000);
    check_random<u16>(2, 2000);
    check_random<u32>(3, 2000);
    check_random<u64>(4, 2000);
    check_random<unsigned long>(5, 200);
}

TEST(BitsWord, CompressAndExpandAtRunTimeAgreeWithTheConstantExpression)
{
    // At run time these are PEXT and PDEP when the build has BMI2; the constant expression is always the loop
    static constexpr u64 x = 0x0123456789abcdefull, m = 0xf0f0ff00aa5533ccull;
    static constexpr u64 packed = compress(x, mask<u64>{m}), spread = expand(x, mask<u64>{m});
    static constexpr u32 packed32 = compress(u32{0x89abcdef}, mask<u32>{0xaa5533cc}), spread32 = expand(u32{0x89abcdef}, mask<u32>{0xaa5533cc});
    volatile u64 vx = x, vm = m;
    volatile u32 vx32 = 0x89abcdef, vm32 = 0xaa5533cc;
    EXPECT_EQ(compress(u64{vx}, mask<u64>{vm}), packed);
    EXPECT_EQ(expand(u64{vx}, mask<u64>{vm}), spread);
    EXPECT_EQ(compress(u32{vx32}, mask<u32>{vm32}), packed32);
    EXPECT_EQ(expand(u32{vx32}, mask<u32>{vm32}), spread32);
    volatile u8 vx8 = 0xb4, vm8 = 0xf0;
    EXPECT_EQ(compress(u8{vx8}, mask<u8>{vm8}), 0x0b);
    EXPECT_EQ(expand(u8{vx8}, mask<u8>{vm8}), 0x40);
    SUCCEED() << "hardware_compress = " << hardware_compress;
}

TEST(BitsWord, DeltaSwapExchangesEveryPairTheMaskPicks)
{
    snicholls::stats::wyrand g(6);
    for (int i = 0; i < 2000; ++i) {
        const u64 x = g();
        for (const unsigned delta : {1u, 2u, 4u, 8u, 16u, 32u}) {
            // The lower bit of each pair: positions whose delta-bit is clear
            u64 m = 0;
            for (unsigned b = 0; b < 64; ++b)
                if ((b & delta) == 0)
                    m |= u64{1} << b;
            m &= g();
            u64 expected = x;
            for (unsigned b = 0; b < 64; ++b)
                if (((m >> b) & 1u) != 0)
                    expected = swap_bits(expected, bit_index{b}, bit_index{b + delta});
            ASSERT_EQ(delta_swap(x, mask<u64>{m}, delta), expected);
        }
    }
}

TEST(BitsSigns, EveryEightBitValueAndPair)
{
    for (int a = -128; a <= 127; ++a) {
        const auto sa = static_cast<std::int8_t>(a);
        ASSERT_EQ(sign_of(sa), a < 0 ? -1 : a > 0 ? 1 : 0);
        ASSERT_EQ(unsigned_abs(sa), static_cast<u8>(a < 0 ? -a : a));
        ASSERT_EQ(negate_if(sa, false), sa);
        ASSERT_EQ(negate_if(sa, true), static_cast<std::int8_t>(static_cast<u8>(-a)));
        for (int b = -128; b <= 127; ++b) {
            const auto sb = static_cast<std::int8_t>(b);
            ASSERT_EQ(opposite_signs(sa, sb), (a < 0) != (b < 0));
            ASSERT_EQ(branchless_min(sa, sb), a < b ? sa : sb);
            ASSERT_EQ(branchless_max(sa, sb), a < b ? sb : sa);
            const auto ua = static_cast<u8>(a), ub = static_cast<u8>(b);
            ASSERT_EQ(branchless_min(ua, ub), ua < ub ? ua : ub);
            ASSERT_EQ(branchless_max(ua, ub), ua < ub ? ub : ua);
        }
    }
}

TEST(BitsSigns, WiderValuesAndSignExtension)
{
    for (int a = -32768; a <= 32767; ++a) {
        const auto sa = static_cast<std::int16_t>(a);
        ASSERT_EQ(unsigned_abs(sa), static_cast<u16>(a < 0 ? -a : a));
        ASSERT_EQ(sign_of(sa), a < 0 ? -1 : a > 0 ? 1 : 0);
    }
    // The low n bits as a two's-complement number: the value whose low n bits match and that fits n bits
    for (unsigned x = 0; x < 65536; ++x)
        for (unsigned n = 1; n <= 16; ++n) {
            const int low = static_cast<int>(x & ((1u << n) - 1u));
            const int expected = low >= (1 << (n - 1)) ? low - (1 << n) : low;
            ASSERT_EQ(sign_extend(static_cast<u16>(x), n), expected) << x << ' ' << n;
            if (n <= 8) {
                ASSERT_EQ(sign_extend(static_cast<u8>(x), n), expected) << x << ' ' << n;
            }
        }
    snicholls::stats::wyrand g(7);
    for (int i = 0; i < 20000; ++i) {
        const auto a = static_cast<std::int64_t>(g()), b = static_cast<std::int64_t>(g());
        ASSERT_EQ(branchless_min(a, b), a < b ? a : b);
        ASSERT_EQ(branchless_max(a, b), a < b ? b : a);
        ASSERT_EQ(opposite_signs(a, b), (a < 0) != (b < 0));
        ASSERT_EQ(unsigned_abs(a), a < 0 ? u64{0} - static_cast<u64>(a) : static_cast<u64>(a));
        const unsigned n = 1 + static_cast<unsigned>(g() % 64);
        const std::int64_t extended = sign_extend(static_cast<u64>(a), n);
        ASSERT_EQ(static_cast<u64>(extended) & low_mask<u64>(n).bits, static_cast<u64>(a) & low_mask<u64>(n).bits);
        ASSERT_EQ(extended < 0, test(static_cast<u64>(a), bit_index{n - 1}));
        ASSERT_EQ(sign_extend(static_cast<u64>(extended), 64), extended);
    }
    EXPECT_EQ(unsigned_abs(std::numeric_limits<std::int64_t>::min()), u64{1} << 63);
    EXPECT_EQ(negate_if(std::numeric_limits<std::int64_t>::min(), true), std::numeric_limits<std::int64_t>::min());
}

} // namespace
