//
//  permute_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/bits/permute.hpp>: the set bits of a word; the subsets of every 8-bit mask, ascending and
//  in Gray-code order; next and previous combination of every 16-bit word against a search; combinations of every
//  length up to 16 and at 64; rank and unrank inverse for every 16-bit word, without gaps, in the order of
//  next_combination; sums over a type class.
//

#include <snicholls/core/bits/permute.hpp>

#include <snicholls/core/stats/random.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <iterator>
#include <optional>
#include <ranges>
#include <vector>

namespace {

using namespace snicholls::bits;
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

static_assert(std::forward_iterator<set_bits<u64>::iterator> && std::forward_iterator<subsets<u8>::iterator>);
static_assert(std::forward_iterator<gray_subsets<u16>::iterator> && std::forward_iterator<combinations<u32>::iterator>);
static_assert(std::ranges::forward_range<set_bits<u8>> && std::ranges::forward_range<subsets<u64>> && std::ranges::forward_range<combinations<u64>>);
static_assert(std::sentinel_for<std::default_sentinel_t, gray_subsets<u8>::iterator>);
static_assert(noexcept(next_combination(u8{1})) && noexcept(combination_rank(u64{1})) && noexcept(combination_unrank<u64>(0, 1)));

// ---- compile time ---------------------------------------------------------------------------------------------------
constexpr unsigned sum_of_positions(u64 x)
{
    unsigned s = 0;
    for (const bit_index i : set_bits(x))
        s += i.value;
    return s;
}
static_assert(sum_of_positions(0) == 0 && sum_of_positions(0b10110) == 7 && sum_of_positions(u64{1} << 63 | 1) == 63 && sum_of_positions(~u64{0}) == 2016);

constexpr unsigned count_of(auto range)
{
    unsigned n = 0;
    for ([[maybe_unused]] const auto& item : range)
        ++n;
    return n;
}
static_assert(count_of(subsets(mask<u8>{0b10110})) == 8 && count_of(subsets(mask<u8>{})) == 1 && count_of(subsets(mask<u8>{0xff})) == 256);
static_assert(count_of(gray_subsets(mask<u8>{0b10110})) == 8 && count_of(gray_subsets(mask<u8>{})) == 1);
static_assert(count_of(combinations<u8>(5, 2)) == 10 && count_of(combinations<u8>(8, 8)) == 1 && count_of(combinations<u8>(8, 0)) == 1);
static_assert(count_of(combinations<u8>(0, 0)) == 1 && count_of(combinations<u8>(3, 4)) == 0 && count_of(combinations<u64>(64, 1)) == 64);
static_assert(count_of(combinations<u64>(64, 63)) == 64 && count_of(combinations<u64>(64, 64)) == 1 && count_of(combinations<u16>(16, 8)) == 12870);

static_assert(next_subset(u8{0}, mask<u8>{0b1010}) == 0b0010 && next_subset(u8{0b0010}, mask<u8>{0b1010}) == 0b1000 && next_subset(u8{0b1010}, mask<u8>{0b1010}) == 0);
static_assert(next_combination(u8{0b0011}) == 0b0101 && next_combination(u8{0b0110}) == 0b1001 && next_combination(u8{0b01110000}) == 0b10000011);
static_assert(next_combination(u8{0}) == 0 && next_combination(u8{0xff}) == 0 && next_combination(u8{0xe0}) == 0 && next_combination(u8{0x80}) == 0);
static_assert(next_combination(u8{0x40}) == 0x80 && next_combination(u64{1} << 62) == u64{1} << 63 && next_combination(u64{1} << 63) == 0);
static_assert(next_combination(u64{0x7fffffffffffffffull}) == 0xbfffffffffffffffull && next_combination(~u64{0} << 1) == 0);
static_assert(previous_combination(u8{0b0101}) == 0b0011 && previous_combination(u8{0b0011}) == 0 && previous_combination(u8{0x80}) == 0x40);
static_assert(previous_combination(u8{0}) == 0 && previous_combination(u8{0xff}) == 0 && previous_combination(u8{0b10000011}) == 0b01110000);

static_assert(type_class_size(5, 2) == 10u && type_class_size(64, 32) == 1832624140942590534ull && type_class_size(3, 4) == 0u && type_class_size(0, 0) == 1u);
static_assert(type_class_size(67, 33).has_value() && !type_class_size(68, 34).has_value());
static_assert(combination_rank(u8{0b0011}) == 0 && combination_rank(u8{0b0101}) == 1 && combination_rank(u8{0b0110}) == 2 && combination_rank(u8{0b1001}) == 3);
static_assert(combination_rank(u8{0}) == 0 && combination_rank(u8{0xff}) == 0 && combination_rank(u8{0x80}) == 7 && combination_rank(u8{0xc0}) == 27);
static_assert(combination_unrank<u8>(0, 2) == 0b0011 && combination_unrank<u8>(3, 2) == 0b1001 && combination_unrank<u8>(27, 2) == 0xc0 && combination_unrank<u8>(0, 0) == 0);
static_assert(combination_unrank<u8>(0, 8) == 0xff && combination_unrank<u64>(63, 1) == u64{1} << 63);
static_assert(combination_rank(~u64{0} << 32) == 1832624140942590533ull && combination_unrank<u64>(1832624140942590533ull, 32) == ~u64{0} << 32);

// Sums over a type class: each position is set in C(n - 1, k - 1) of the words
static_assert(sum_over_type_class<u16>(10, 3, [](u16 w) { return popcount(w); }) == 3u * 120u);
static_assert(sum_over_type_class<u16>(10, 3, [](u16 w) { return std::uint64_t{w}; }) == 36u * 1023u);
static_assert(sum_over_type_class<u8>(3, 4, [](u8) { return 1; }) == 0 && sum_over_type_class<u8>(4, 0, [](u8) { return 1; }) == 1);

TEST(BitsPermute, SetBitsVisitsEachSetPositionAscending)
{
    snicholls::stats::wyrand g(31);
    for (int i = 0; i < 5000; ++i) {
        const u64 x = g() & g();
        u64 rebuilt = 0;
        unsigned last = 0, count = 0;
        for (const bit_index at : set_bits(x)) {
            ASSERT_TRUE(count == 0 || at.value > last);
            last = at.value;
            rebuilt |= u64{1} << at.value;
            ++count;
        }
        ASSERT_EQ(rebuilt, x);
        ASSERT_EQ(count, popcount(x));
    }
    unsigned bytes = 0;
    for ([[maybe_unused]] const bit_index at : set_bits(u8{0xff}))
        ++bytes;
    EXPECT_EQ(bytes, 8u);
}

TEST(BitsPermute, SubsetsOfEveryEightBitMaskAscendingAndInGrayOrder)
{
    for (unsigned m = 0; m < 256; ++m) {
        const mask<u8> mm{static_cast<u8>(m)};
        std::vector<u8> expected;
        for (unsigned s = 0; s < 256; ++s)
            if ((s & ~m) == 0)
                expected.push_back(static_cast<u8>(s));
        std::vector<u8> ascending;
        for (const u8 s : subsets(mm))
            ascending.push_back(s);
        ASSERT_EQ(ascending, expected) << m;

        std::vector<bool> seen(256, false);
        unsigned steps = 0;
        u8 before = 0;
        for (const auto [subset, changed] : gray_subsets(mm)) {
            ASSERT_EQ(subset & ~m, 0u) << m;
            ASSERT_FALSE(seen[subset]) << m;
            seen[subset] = true;
            if (steps == 0) {
                ASSERT_EQ(subset, 0);
                ASSERT_EQ(changed, 0);
            } else {
                ASSERT_TRUE(is_power_of_two(changed)) << m;
                ASSERT_EQ(subset ^ before, changed) << m;
            }
            before = subset;
            ++steps;
        }
        ASSERT_EQ(steps, expected.size()) << m;
    }
    // A wide mask: the walk of 2^16 subsets of scattered bits of a 64-bit word
    const mask<u64> wide{0x8000400020001000ull | 0x0101010100000fffull};
    u64 count = 0, previous = 0;
    for (const u64 s : subsets(wide)) {
        ASSERT_TRUE(count == 0 || s > previous);
        ASSERT_EQ(s & ~wide.bits, 0u);
        previous = s;
        ++count;
    }
    EXPECT_EQ(count, u64{1} << popcount(wide.bits));
    EXPECT_EQ(previous, wide.bits);
}

TEST(BitsPermute, NextAndPreviousCombinationOfEverySixteenBitWord)
{
    // The words of each weight in ascending order: each one's successor is the next in its list
    std::vector<std::vector<u16>> by_weight(17);
    for (unsigned x = 0; x < 65536; ++x)
        by_weight[popcount(static_cast<u16>(x))].push_back(static_cast<u16>(x));
    for (const auto& words : by_weight)
        for (std::size_t i = 0; i < words.size(); ++i) {
            const u16 next = i + 1 < words.size() && words[i] != 0 ? words[i + 1] : u16{0};
            const u16 previous = i > 0 ? words[i - 1] : u16{0};
            ASSERT_EQ(next_combination(words[i]), next) << words[i];
            ASSERT_EQ(previous_combination(words[i]), previous) << words[i];
            // Rank is the place in the list, and unrank finds the word again
            ASSERT_EQ(combination_rank(words[i]), i) << words[i];
            ASSERT_EQ(combination_unrank<u16>(i, popcount(words[i])), words[i]) << words[i];
        }
}

TEST(BitsPermute, CombinationsOfEveryLengthAreAllTheWordsInOrderWithoutGaps)
{
    for (unsigned n = 0; n <= 16; ++n)
        for (unsigned k = 0; k <= n + 1; ++k) {
            std::uint64_t count = 0;
            u16 previous = 0;
            for (const u16 w : combinations<u16>(n, k)) {
                ASSERT_EQ(popcount(w), k);
                ASSERT_TRUE(n == 16 || w < (1u << n));
                ASSERT_TRUE(count == 0 || w > previous);
                // The ranks are 0, 1, 2, ... with no gap, whatever the length
                ASSERT_EQ(combination_rank(w), count);
                previous = w;
                ++count;
            }
            ASSERT_EQ(count, type_class_size(n, k)) << n << ' ' << k;
            std::uint64_t called = 0;
            for_each_in_type_class<u16>(n, k, [&](u16) { ++called; });
            ASSERT_EQ(called, count);
        }
    // The full width of each type
    std::uint64_t count = 0;
    for (const u64 w : combinations<u64>(64, 2)) {
        ASSERT_EQ(popcount(w), 2u);
        ASSERT_EQ(combination_rank(w), count);
        ++count;
    }
    EXPECT_EQ(count, 2016u);
    count = 0;
    for (const u8 w : combinations<u8>(8, 4)) {
        ASSERT_EQ(combination_unrank<u8>(count, 4), w);
        ++count;
    }
    EXPECT_EQ(count, 70u);
}

TEST(BitsPermute, RankAndUnrankAreInverseOnSixtyFourBitWords)
{
    snicholls::stats::wyrand g(32);
    for (int i = 0; i < 20000; ++i) {
        const u64 a = g(), b = g();
        const u64 x = i % 3 == 0 ? a : i % 3 == 1 ? (a & b) : (a | b);
        const std::uint64_t r = combination_rank(x);
        ASSERT_LT(r, *type_class_size(64, popcount(x)));
        ASSERT_EQ(combination_unrank<u64>(r, popcount(x)), x);
        if (const u64 next = next_combination(x); next != 0) {
            ASSERT_EQ(combination_rank(next), r + 1);
            ASSERT_EQ(previous_combination(next), x);
            ASSERT_EQ(popcount(next), popcount(x));
            ASSERT_GT(next, x);
        }
        const auto x32 = static_cast<u32>(x);
        ASSERT_EQ(combination_unrank<u32>(combination_rank(x32), popcount(x32)), x32);
    }
    for (unsigned k = 0; k <= 64; ++k) {
        const u64 last = k == 0 ? 0 : ~u64{0} << (64 - k);
        EXPECT_EQ(combination_rank(last), *type_class_size(64, k) - 1) << k;
        EXPECT_EQ(combination_unrank<u64>(*type_class_size(64, k) - 1, k), last) << k;
        EXPECT_EQ(combination_unrank<u64>(0, k), low_mask<u64>(k).bits) << k;
    }
}

} // namespace
