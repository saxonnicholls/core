//
//  fast_arithmetic_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/bits/fast_arithmetic.hpp>: divisors that need no division, hashes placed in buckets by a
//  multiplication, and averages that cannot overflow. Exits non-zero if any figure is not the one documented.
//

#include <snicholls/core/bits/fast_arithmetic.hpp>

#include <snicholls/core/stats/random.hpp>

#include <array>
#include <cstdint>
#include <cstdio>

namespace {

using namespace snicholls::bits;

//! [divisors]
// A page size: the type holds the exponent, so dividing is a shift and the remainder a mask
constexpr power_of_two<std::uint32_t> page = *exact_log2(std::uint32_t{4096});
static_assert(page.exponent == 12 && page.value() == 4096 && !exact_log2(std::uint32_t{4095}));
static_assert(div(std::uint32_t{10000}, page) == 2 && mod(std::uint32_t{10000}, page) == 1808);
static_assert(align_up(std::uint32_t{10000}, page) == 12288 && align_down(std::uint32_t{10000}, page) == 8192 && !is_aligned(std::uint32_t{10000}, page));

// One less than a power of two: add the digits, as casting out nines does in base ten
constexpr mersenne<std::uint32_t> by_255{8};
static_assert(by_255.value() == 255 && mod(std::uint32_t{1000}, by_255) == 235 && div(std::uint32_t{1000}, by_255) == 3);

// Any divisor found at run time and used many times: one division to prepare it, none after
constexpr fixed_divisor by_seven(7);
static_assert(by_seven.mod(100) == 2 && by_seven.div(100) == 14 && by_seven.divides(98) && !by_seven.divides(99));
//! [divisors]

//! [range]
// A full-width hash into ten buckets by the top of a product, not by a remainder
static_assert(fast_range(std::uint32_t{0x00000000}, 10) == 0 && fast_range(std::uint32_t{0x80000000}, 10) == 5 && fast_range(std::uint32_t{0xffffffff}, 10) == 9);
static_assert(multiply_high(std::uint32_t{0x80000000}, std::uint32_t{6}) == 3);

// The middle of two indices, where a + b would overflow
static_assert(average_floor(std::uint8_t{250}, std::uint8_t{255}) == 252 && average_ceil(std::uint8_t{250}, std::uint8_t{255}) == 253);
static_assert(average_floor(-3, -4) == -4 && average_ceil(-3, -4) == -3);
//! [range]

} // namespace

int main()
{
    std::printf("snicholls-core fast arithmetic demo\n");
    bool ok = true;

    // 100,000 random words into ten buckets: each gets about a tenth
    snicholls::stats::wyrand g(2026);
    std::array<unsigned, 10> buckets{};
    for (int i = 0; i < 100000; ++i)
        ++buckets[fast_range(g(), 10)];
    std::printf("  100000 hashes in 10 buckets by fast_range:");
    for (const unsigned b : buckets) {
        std::printf(" %u", b);
        ok = ok && b > 9500 && b < 10500;
    }
    std::printf("\n");

    // A divisor that arrives at run time
    volatile std::uint32_t arrives = 1000003;
    const fixed_divisor by(arrives);
    unsigned multiples = 0;
    for (std::uint32_t x = 4000000000u; x < 4000100000u; ++x) {
        ok = ok && by.mod(x) == x % by.value() && by.div(x) == x / by.value();
        multiples += by.divides(x) ? 1u : 0u;
    }
    std::printf("  100000 remainders and quotients by %u agree with %% and /; multiples among them: %u\n", by.value(), multiples);
    ok = ok && multiples == 1;   // 4000 * 1000003

    volatile std::uint64_t big = 0xffff'ffff'ffff'fff0ull;
    const std::uint64_t a = big;
    std::printf("  average_floor(%llu, %llu) = %llu\n", static_cast<unsigned long long>(a), static_cast<unsigned long long>(a + 9),
                static_cast<unsigned long long>(average_floor(a, a + 9)));
    ok = ok && average_floor(a, a + 9) == a + 4 && average_ceil(a, a + 9) == a + 5;
    ok = ok && mod(a, mersenne<std::uint64_t>{4}) == a % 15 && div(a, mersenne<std::uint64_t>{4}) == a / 15;
    ok = ok && multiply_high(a, std::uint64_t{16}) == 15 && page.low_bits() == 4095;

    std::printf(ok ? "fast arithmetic demo: ok\n" : "fast arithmetic demo: FAILED\n");
    return ok ? 0 : 1;
}
