//
//  runs_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/bits/runs.hpp>: inherit_through_runs for every pair of 8-bit masks and both carries
//  against the bit-at-a-time loop, at every width on random masks, and chained across words; the suffix types and
//  LMS positions of random, periodic and single-symbol texts, eight symbols a word through swar.hpp and lanes.hpp,
//  against the textbook right-to-left loop; write_positions.
//

#include <snicholls/core/bits/runs.hpp>

#include <snicholls/core/bits/lanes.hpp>
#include <snicholls/core/bits/reverse.hpp>
#include <snicholls/core/bits/swar.hpp>
#include <snicholls/core/stats/random.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

namespace bits = snicholls::bits;
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

template <typename T>
constexpr T by_loop(T decided, T equal, bool carry)
{
    T out{};
    for (unsigned j = 0; j < bits::width_v<T>; ++j) {
        const bool b = ((equal >> j) & 1) != 0 ? carry : ((decided >> j) & 1) != 0;
        out = static_cast<T>(out | static_cast<T>(T{b} << j));
        carry = b;
    }
    return out;
}

// a run of equal bits above a set flag takes it; one above a clear flag stays clear; carry_in feeds bit 0's run
static_assert(bits::inherit_through_runs(u8{0b0000'0001}, u8{0b0000'1110}, false) == 0b0000'1111);
static_assert(bits::inherit_through_runs(u8{0b1111'0000}, u8{0b0000'1110}, false) == 0b1111'0000);
static_assert(bits::inherit_through_runs(u8{0}, u8{0b0000'0111}, true) == 0b0000'0111);
static_assert(bits::inherit_through_runs(u8{0}, u8{0xff}, true) == 0xff && bits::inherit_through_runs(u8{0xff}, u8{0xff}, false) == 0);
static_assert(noexcept(bits::inherit_through_runs(u64{}, u64{}, true)));

constexpr bool positions_written()
{
    std::array<u32, 8> out{};
    const auto end = bits::write_positions(u8{0b1010'0101}, u32{100}, out.begin());
    return end - out.begin() == 4 && out[0] == 100 && out[1] == 102 && out[2] == 105 && out[3] == 107;
}
static_assert(positions_written());

TEST(BitsRuns, EveryEightBitCaseMatchesTheLoop)
{
    for (unsigned d = 0; d < 256; ++d)
        for (unsigned e = 0; e < 256; ++e)
            for (const bool c : {false, true})
                ASSERT_EQ(bits::inherit_through_runs(u8(d), u8(e), c), by_loop(u8(d), u8(e), c)) << d << " " << e << " " << c;
}

template <typename T>
void random_words(snicholls::stats::wyrand& g)
{
    for (int i = 0; i < 20000; ++i) {
        const T d = static_cast<T>(g());
        T e = static_cast<T>(g());
        if (i % 3 == 0)
            e = static_cast<T>(e | static_cast<T>(g()));   // longer runs
        const bool c = (g() & 1) != 0;
        ASSERT_EQ(bits::inherit_through_runs(d, e, c), by_loop(d, e, c));
    }
}

TEST(BitsRuns, EveryWidthMatchesTheLoop)
{
    snicholls::stats::wyrand g{9};
    random_words<u16>(g);
    random_words<u32>(g);
    random_words<u64>(g);
}

TEST(BitsRuns, TheTopBitCarriesIntoTheNextWord)
{
    // a run 200 bits long, across four words, takes the flag below it
    std::array<u64, 4> equal{~u64{0} << 1, ~u64{0}, ~u64{0}, 0xff};
    std::array<u64, 4> decided{1, 0, 0, 0};
    bool carry = false;
    for (std::size_t w = 0; w < 4; ++w) {
        const u64 t = bits::inherit_through_runs(decided[w], equal[w], carry);
        EXPECT_EQ(t, w < 3 ? ~u64{0} : u64{0xff});
        carry = (t >> 63) != 0;
    }
}

// Suffix types, S = 1: S if T[i] < T[i+1], L if greater, the next one's if equal; the last suffix is L
std::vector<bool> types_by_loop(const std::vector<u8>& t)
{
    std::vector<bool> s(t.size(), false);
    for (std::size_t i = t.size() - 1; i-- > 0;)
        s[i] = t[i] < t[i + 1] || (t[i] == t[i + 1] && s[i + 1]);
    return s;
}

// The same, eight positions a word from the end: bit j of a word is position q + 7 - j, so each position's
// neighbour (the next position) is the bit below. Bytes compared with swar.hpp, flags gathered with lanes.hpp.
std::vector<bool> types_by_words(const std::vector<u8>& t)
{
    const std::size_t n = t.size();
    std::vector<bool> s(n, false);
    bool carry = false;   // the last suffix's type, L
    std::size_t q = n - 1;   // positions [q - 8, q) are next; position n - 1 is done
    while (q >= 8) {
        q -= 8;
        u64 x = 0, y = 0;
        for (unsigned k = 0; k < 8; ++k) {   // byte k: position q + 7 - k, and its next
            x |= u64{t[q + 7 - k]} << (8 * k);
            y |= u64{t[q + 8 - k]} << (8 * k);
        }
        const u64 less = bits::lane_flags_to_mask<8>(bits::bytes_less(x, y).bits);
        const u64 equal = bits::lane_flags_to_mask<8>(bits::bytes_equal(x, y).bits);
        const u64 types = bits::inherit_through_runs(less, equal, carry);
        for (unsigned k = 0; k < 8; ++k)
            s[q + 7 - k] = ((types >> k) & 1) != 0;
        carry = ((types >> 7) & 1) != 0;
    }
    for (std::size_t i = q; i-- > 0;)
        s[i] = t[i] < t[i + 1] || (t[i] == t[i + 1] && s[i + 1]);
    return s;
}

TEST(BitsRuns, SuffixTypesAWordAtATimeMatchTheTextbookLoop)
{
    snicholls::stats::wyrand g{4};
    for (const unsigned sigma : {1u, 2u, 4u, 256u})
        for (const std::size_t n : {1u, 2u, 9u, 64u, 65u, 1000u}) {
            std::vector<u8> t(n);
            for (std::size_t i = 0; i < n; ++i)
                t[i] = static_cast<u8>(g() % sigma);
            ASSERT_EQ(types_by_words(t), types_by_loop(t)) << sigma << " " << n;
            for (std::size_t i = 0; i < n; ++i)
                t[i] = static_cast<u8>((i / 7) % 3);   // periodic runs
            ASSERT_EQ(types_by_words(t), types_by_loop(t)) << "periodic " << n;
        }
}

TEST(BitsRuns, WritesTheLmsPositions)
{
    // LMS: S with an L before it. In types laid out bit j = position j (types of "mississippi"), LMS = S & ~(L at j - 1)
    const std::vector<u8> t{'m', 'i', 's', 's', 'i', 's', 's', 'i', 'p', 'p', 'i'};
    const auto s = types_by_loop(t);
    u16 types = 0;
    for (std::size_t i = 0; i < t.size(); ++i)
        types = static_cast<u16>(types | (u16{s[i]} << i));
    const u16 lms = static_cast<u16>(types & ~(types << 1) & ~u16{1});
    std::vector<u32> out(16);
    out.resize(static_cast<std::size_t>(bits::write_positions(lms, u32{0}, out.begin()) - out.begin()));
    EXPECT_EQ(out, (std::vector<u32>{1, 4, 7}));
}

} // namespace
