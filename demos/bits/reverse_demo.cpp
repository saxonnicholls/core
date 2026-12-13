//
//  reverse_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/bits/reverse.hpp>: reversing bits and bytes, and the palindromes of five bits. Exits
//  non-zero if any figure is not the one documented.
//

#include <snicholls/core/bits/reverse.hpp>

#include <cstdint>
#include <cstdio>
#include <optional>

namespace {

using namespace snicholls::bits;

//! [reverse]
static_assert(reverse(std::uint8_t{0b0001'0110}) == 0b0110'1000);
static_assert(reverse(std::uint64_t{1}) == std::uint64_t{1} << 63);
// The lowest n bits alone: element 3 of an 8-point transform goes to place 6
static_assert(reverse_low(std::uint8_t{0b011}, 3) == 0b110);
static_assert(reverse_bytes(std::uint32_t{0x12345678}) == 0x78563412);
//! [reverse]

//! [palindromes]
static_assert(is_palindrome(std::uint8_t{0b1001'1001}));
// As a string of four bits 0110 is a palindrome; its lowest three bits, 110, are not
static_assert(is_palindrome(std::uint8_t{0b0110}, 4) && !is_palindrome(std::uint8_t{0b0110}, 3));
// Made from a half: 101 mirrored is 101101; with the middle bit shared, 110 gives 11011
static_assert(mirror(std::uint8_t{0b101}, 3) == 0b101'101 && mirror_odd(std::uint8_t{0b110}, 3) == 0b11011);
// In ascending order, until there are no more
static_assert(next_palindrome(std::uint8_t{0b0110}, 4) == std::uint8_t{0b1001} && !next_palindrome(std::uint8_t{0b1111}, 4));
//! [palindromes]

} // namespace

int main()
{
    std::printf("snicholls-core reverse demo\n");
    bool ok = true;

    volatile std::uint64_t input = 0x0123'4567'89ab'cdefull;
    const std::uint64_t x = input, r = reverse(x);
    std::printf("  reverse(%016llx) = %016llx\n", static_cast<unsigned long long>(x), static_cast<unsigned long long>(r));
    ok = ok && r == 0xf7b3'd591'e6a2'c480ull && reverse(r) == x && reverse_bytes(x) == 0xefcd'ab89'6745'2301ull;
    ok = ok && reverse_low(x, 16) == 0xf7b3 && !is_palindrome(x) && is_palindrome(x ^ r);

    std::printf("  the palindromes of five bits:");
    unsigned count = 0;
    for (std::optional<std::uint8_t> p = std::uint8_t{0}; p; p = next_palindrome(*p, 5)) {
        std::printf(" %c%c%c%c%c", '0' + ((*p >> 4) & 1), '0' + ((*p >> 3) & 1), '0' + ((*p >> 2) & 1), '0' + ((*p >> 1) & 1), '0' + (*p & 1));
        ok = ok && is_palindrome(*p, 5);
        ++count;
    }
    std::printf("\n  %u of them\n", count);
    ok = ok && count == 8;

    std::printf(ok ? "reverse demo: ok\n" : "reverse demo: FAILED\n");
    return ok ? 0 : 1;
}
