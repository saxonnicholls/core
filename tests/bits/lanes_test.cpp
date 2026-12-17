//
//  lanes_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/bits/lanes.hpp>: every lane width that divides 8-, 16-, 32- and 64-bit words, every
//  value in every lane for lanes up to 8 bits (the other lanes random), against a lane-at-a-time reference; rank by
//  lane; lane_flags_to_mask against the loop; the width checks; the 2-bit DNA occurrence count.
//

#include <snicholls/core/bits/lanes.hpp>

#include <snicholls/core/bits/swar.hpp>
#include <snicholls/core/stats/random.hpp>

#include <gtest/gtest.h>

#include <cstdint>

namespace {

namespace bits = snicholls::bits;
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

static_assert(bits::broadcast_lanes<2, u8>(1) == 0x55 && bits::broadcast_lanes<4, u16>(0xa) == 0xaaaa && bits::broadcast_lanes<32, u64>(7) == 0x0000000700000007ull);
static_assert(bits::broadcast_lanes<64, u64>(9) == 9 && bits::broadcast_lanes<1, u32>(1) == ~u32{0});
static_assert(bits::zero_lanes<32>(u64{0x0000000500000000ull}) == 0x80000000ull && bits::has_zero_lane<32>(u64{5}) && !bits::has_zero_lane<32>(u64{0x0000000100000001ull}));
static_assert(bits::zero_lanes<8, u64>(0x00ff00ff00ff00ffull) == bits::zero_bytes(u64{0x00ff00ff00ff00ffull}).bits);
// ACGT as 0123: "ACGTACGT AAAA..." occurrence counts
static_assert(bits::count_lanes_equal<2>(u16{0b11'10'01'00'11'10'01'00}, 2) == 2 && bits::rank_lanes_equal<2>(u16{0b11'10'01'00'11'10'01'00}, 2, 3) == 1);
static_assert(bits::rank_lanes_equal<2>(u16{0}, 0, 8) == 8 && bits::rank_lanes_equal<2>(u16{0}, 0, 0) == 0);
static_assert(bits::lane_flags_to_mask<8>(u64{0x8000000000000080ull}) == 0x81 && bits::lane_flags_to_mask<2>(u8{0b10'00'00'10}) == 0b1001);
static_assert(noexcept(bits::zero_lanes<4>(u32{})) && noexcept(bits::lane_flags_to_mask<16>(u64{})));
template <unsigned L, typename T>
concept lanes_of = requires(T x) { bits::zero_lanes<L>(x); };
static_assert(lanes_of<2, u8> && lanes_of<64, u64> && !lanes_of<0, u32> && !lanes_of<3, u32> && !lanes_of<128, u64>);

template <unsigned L, typename T>
constexpr T lane(T x, unsigned i)
{
    if constexpr (L == bits::width_v<T>)
        return x;
    else
        return static_cast<T>((x >> (i * L)) & ((T{1} << L) - 1));
}

template <unsigned L, typename T>
constexpr T low_lane_mask()
{
    if constexpr (L == bits::width_v<T>)
        return static_cast<T>(~T{0});
    else
        return static_cast<T>((T{1} << L) - 1);
}

template <unsigned L, typename T>
void against_reference(snicholls::stats::wyrand& g)
{
    constexpr unsigned lanes = bits::width_v<T> / L;
    constexpr u64 values = L >= 8 ? 256 : (u64{1} << (L >= 8 ? 0 : L));   // MSVC C4293 sees the untaken shift
    for (unsigned at = 0; at < lanes; ++at)
        for (u64 v = 0; v < values; ++v)
            for (int rep = 0; rep < 4; ++rep) {
                T x = static_cast<T>(g());
                if (rep == 0)
                    x = 0;   // every other lane zero
                const T m = static_cast<T>(low_lane_mask<L, T>() << (at * L));
                const T value = L >= 8 && v != 0 ? static_cast<T>(g()) : static_cast<T>(v);   // wide lanes: random values too
                x = static_cast<T>((x & static_cast<T>(~m)) | (static_cast<T>(value << (at * L)) & m));
                const T probe = lane<L>(x, at);
                T zero{}, equal{};
                unsigned count = 0, below = 0;
                for (unsigned i = 0; i < lanes; ++i) {
                    const T top = static_cast<T>(T{1} << (i * L + L - 1));
                    if (lane<L>(x, i) == 0)
                        zero = static_cast<T>(zero | top);
                    if (lane<L>(x, i) == probe) {
                        equal = static_cast<T>(equal | top);
                        ++count;
                        if (i < at)
                            ++below;
                    }
                }
                ASSERT_EQ(bits::zero_lanes<L>(x), zero) << L << " " << at << " " << v;
                ASSERT_EQ(bits::has_zero_lane<L>(x), zero != 0);
                ASSERT_EQ(bits::lanes_equal<L>(x, bits::broadcast_lanes<L, T>(probe)), equal);
                ASSERT_EQ(bits::count_lanes_equal<L>(x, probe), count);
                ASSERT_EQ(bits::rank_lanes_equal<L>(x, probe, at), below);
                ASSERT_EQ(bits::rank_lanes_equal<L>(x, probe, lanes), count);
                T mask{};
                for (unsigned i = 0; i < lanes; ++i)
                    mask = static_cast<T>(mask | static_cast<T>(((equal >> (i * L + L - 1)) & 1) << i));
                ASSERT_EQ(bits::lane_flags_to_mask<L>(equal), mask);
            }
}

TEST(BitsLanes, EveryLaneWidthAgainstALaneAtATimeReference)
{
    snicholls::stats::wyrand g{2026};
    against_reference<1, u8>(g);
    against_reference<2, u8>(g);
    against_reference<4, u8>(g);
    against_reference<8, u8>(g);
    against_reference<2, u16>(g);
    against_reference<16, u16>(g);
    against_reference<2, u32>(g);
    against_reference<8, u32>(g);
    against_reference<16, u32>(g);
    against_reference<1, u64>(g);
    against_reference<2, u64>(g);
    against_reference<4, u64>(g);
    against_reference<8, u64>(g);
    against_reference<16, u64>(g);
    against_reference<32, u64>(g);
    against_reference<64, u64>(g);
}

TEST(BitsLanes, CountsABaseInAPackedDnaWord)
{
    // 32 bases, 2 bits each, base i in lane i: the FM-index's occ(c, i) within one word
    const char* dna = "ACGTTGCAAACCGGTTACGTACGTNNNNACGT";
    auto code = [](char c) -> u64 { return c == 'A' ? 0 : c == 'C' ? 1 : c == 'G' ? 2 : 3; };   // N as T for the test
    u64 w = 0;
    for (unsigned i = 0; i < 32; ++i)
        w |= code(dna[i]) << (2 * i);
    for (u64 c = 0; c < 4; ++c)
        for (unsigned i = 0; i <= 32; ++i) {
            unsigned want = 0;
            for (unsigned j = 0; j < i; ++j)
                want += code(dna[j]) == c ? 1u : 0u;
            ASSERT_EQ(bits::rank_lanes_equal<2>(w, c, i), want) << c << " " << i;
        }
}

TEST(BitsLanes, FindsAnEmptySlotAmongTwoIndices)
{
    EXPECT_TRUE(bits::has_zero_lane<32>(u64{0x0000123400000000ull}));
    EXPECT_FALSE(bits::has_zero_lane<32>(u64{0x8000000000000001ull}));
    EXPECT_EQ(bits::lane_flags_to_mask<32>(bits::zero_lanes<32>(u64{0x0000000000000009ull})), 0b10u);
}

} // namespace
