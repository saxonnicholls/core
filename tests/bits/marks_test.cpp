//
//  marks_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/bits/marks.hpp>: the mark of every width of every word type, set, cleared, tested,
//  toggled and set on a condition, the bits below and above it untouched, at compile time and over random indices.
//

#include <snicholls/core/bits/marks.hpp>

#include <snicholls/core/stats/random.hpp>

#include <gtest/gtest.h>

#include <cstdint>

namespace {

namespace bits = snicholls::bits;
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

static_assert(bits::mark_v<0, u32> == 0x80000000u && bits::mark_v<0, u64> == 0x8000000000000000ull && bits::mark_v<0, u8> == 0x80);
static_assert(bits::mark_v<40, u64> == (u64{1} << 39) && bits::mark_v<1, u32> == 1u && bits::mark_v<32, u32> == bits::mark_v<0, u32>);
static_assert(bits::with_mark(u32{5}) == 0x80000005u && bits::without_mark(u32{0x80000005u}) == 5u);
static_assert(bits::is_marked(u32{0x80000000u}) && !bits::is_marked(u32{0x7fffffffu}));
static_assert(bits::toggle_mark(bits::toggle_mark(u64{77})) == 77 && bits::is_marked(bits::toggle_mark(u64{77})));
static_assert(bits::mark_if(u32{9}, true) == bits::with_mark(u32{9}) && bits::mark_if(u32{9}, false) == 9u);
// a 40-bit index in a 64-bit word: bit 39, and the bits above it are the caller's
static_assert(bits::with_mark<40>(u64{3}) == ((u64{1} << 39) | 3) && bits::is_marked<40>(u64{1} << 39) && !bits::is_marked<40>(u64{1} << 40));
static_assert(bits::without_mark<40>(~u64{0}) == ~(u64{1} << 39));
static_assert(noexcept(bits::with_mark(u32{})) && noexcept(bits::mark_if(u64{}, true)));
// the width is checked
template <unsigned W, typename T>
concept markable = requires(T x) { bits::with_mark<W>(x); };
static_assert(markable<32, u32> && !markable<33, u32> && markable<64, u64> && !markable<65, u64>);

template <unsigned W, typename T>
void round_trips(snicholls::stats::wyrand& g)
{
    for (int i = 0; i < 1000; ++i) {
        const T x = static_cast<T>(g());
        const T index = bits::without_mark<W>(x);
        EXPECT_FALSE(bits::is_marked<W>(index));
        EXPECT_TRUE(bits::is_marked<W>(bits::with_mark<W>(index)));
        EXPECT_EQ(bits::without_mark<W>(bits::with_mark<W>(index)), index);
        EXPECT_EQ(bits::toggle_mark<W>(x) ^ x, (bits::mark_v<W, T>));
        EXPECT_EQ(bits::mark_if<W>(index, (x & 1) != 0), (x & 1) != 0 ? bits::with_mark<W>(index) : index);
    }
}

TEST(BitsMarks, RoundTripEveryWidthThatMatters)
{
    snicholls::stats::wyrand g{17};
    round_trips<0, u8>(g);
    round_trips<0, u32>(g);
    round_trips<0, u64>(g);
    round_trips<31, u32>(g);
    round_trips<40, u64>(g);
    round_trips<1, u64>(g);
}

TEST(BitsMarks, ATypeFlagRidesInTheSuffixArrayItself)
{
    // induced sorting's use: store p with "T[p-1] < T[p]" in the top bit, and read both back
    const u32 p = 123456;
    const u32 slot = bits::mark_if(p, true);
    EXPECT_TRUE(bits::is_marked(slot));
    EXPECT_EQ(bits::without_mark(slot), p);
    EXPECT_EQ(bits::toggle_mark(slot), p);   // consumed: flipped back to the bare index
}

} // namespace
