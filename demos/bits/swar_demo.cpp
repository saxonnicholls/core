//
//  swar_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/bits/swar.hpp>: eight characters examined at once, and a line of text scanned a word at a
//  time. Exits non-zero if any figure is not the one documented.
//

#include <snicholls/core/bits/swar.hpp>

#include <snicholls/core/endian.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string_view>

namespace {

using namespace snicholls::bits;
using word64 = std::uint64_t;

// Eight characters as one word, the first in the lowest byte
constexpr word64 word_of(std::string_view s, std::size_t from = 0)
{
    word64 w = 0;
    for (std::size_t i = 0; i < 8 && from + i < s.size(); ++i)
        w |= word64{static_cast<unsigned char>(s[from + i])} << (8 * i);
    return w;
}

//! [scan]
constexpr word64 text = word_of("key=42;\n");

// Where is the '='? One comparison of all eight bytes; byte 0 is the first character
static_assert(bytes_equal(text, broadcast<word64>('=')).first() == 3);

// Which are digits? A flag for each byte from '0' to '9'
constexpr byte_flags<word64> digits = bytes_between(text, broadcast<word64>('0'), broadcast<word64>('9'));
static_assert(digits.count() == 2 && digits.first() == 4 && digits.last() == 5 && digits.any());

// Control characters (below a space), letters after 'k', and no terminator among the eight
static_assert(bytes_less(text, broadcast<word64>(' ')).first() == 7 && bytes_greater(text, broadcast<word64>('k')).count() == 1);
static_assert(!zero_bytes(text).any() && !has_zero_byte(text) && zero_bytes(word_of("key")).first() == 3);
//! [scan]

// The separators of a line, counted eight bytes at a time
constexpr unsigned count_byte(std::string_view s, char wanted)
{
    unsigned count = 0;
    std::size_t at = 0;
    for (; at + 8 <= s.size(); at += 8)
        count += bytes_equal(word_of(s, at), broadcast<word64>(static_cast<std::uint8_t>(wanted))).count();
    for (; at < s.size(); ++at)
        count += s[at] == wanted ? 1u : 0u;
    return count;
}
static_assert(count_byte("a,b,,c,d,e,f,g,h,i,j,k", ',') == 11);

} // namespace

int main()
{
    std::printf("snicholls-core swar demo\n");
    bool ok = true;

    const std::string_view line = "2026-12-13,AUD,1024.50,,settled,\"a,b\",end";
    const unsigned commas = count_byte(line, ',');
    std::printf("  \"%.*s\"\n  has %u commas\n", static_cast<int>(line.size()), line.data(), commas);
    ok = ok && commas == 7;

    // The first quote, a word at a time; load_le makes byte 0 the first in memory on every machine
    std::size_t quote = line.size();
    for (std::size_t at = 0; at + 8 <= line.size(); at += 8) {
        const word64 w = snicholls::load_le<word64>(reinterpret_cast<const unsigned char*>(line.data() + at));
        const byte_flags<word64> found = bytes_equal(w, broadcast<word64>('"'));
        if (found.any()) {
            quote = at + found.first();
            break;
        }
    }
    std::printf("  the first quote is at %zu\n", quote);
    ok = ok && quote == line.find('"') && quote == 32;

    volatile word64 runtime = text;
    const word64 t = runtime;
    ok = ok && bytes_between(t, broadcast<word64>('a'), broadcast<word64>('z')).count() == 3 && bytes_equal(t, broadcast<word64>(';')).last() == 6;
    std::printf("  \"key=42;\\n\": %u letters, %u digits\n", bytes_between(t, broadcast<word64>('a'), broadcast<word64>('z')).count(), digits.count());

    std::printf(ok ? "swar demo: ok\n" : "swar demo: FAILED\n");
    return ok ? 0 : 1;
}
