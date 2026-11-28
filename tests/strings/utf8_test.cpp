//
//  utf8_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/strings/utf8.hpp>: Unicode Table 3-7's edges, every error kind with its offset, every
//  scalar value encoded and decoded back, the byte-at-a-time checker against the whole-text validator.
//

#include <snicholls/core/strings/utf8.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace strings = snicholls::strings;
using strings::utf8_errc;
using strings::utf8_error;

constexpr utf8_error error_of(std::string_view s) { return strings::validate_utf8(s).unwrap_err(); }

// valid: every length, and the edges of Table 3-7
static_assert(strings::validate_utf8("").is_ok() && strings::validate_utf8("ascii").is_ok());
static_assert(strings::is_valid_utf8("\xC2\x80") && strings::is_valid_utf8("\xDF\xBF"));             // U+0080, U+07FF
static_assert(strings::is_valid_utf8("\xE0\xA0\x80") && strings::is_valid_utf8("\xED\x9F\xBF"));     // U+0800, U+D7FF
static_assert(strings::is_valid_utf8("\xEE\x80\x80") && strings::is_valid_utf8("\xEF\xBF\xBF"));     // U+E000, U+FFFF
static_assert(strings::is_valid_utf8("\xF0\x90\x80\x80") && strings::is_valid_utf8("\xF4\x8F\xBF\xBF"));   // U+10000, U+10FFFF

// every error kind, at its offset
static_assert(error_of("ab\xE2\x82") == utf8_error{utf8_errc::truncated, 2});
static_assert(error_of("\xC3\x28") == utf8_error{utf8_errc::bad_continuation, 0});
static_assert(error_of("a\x80") == utf8_error{utf8_errc::unexpected_continuation, 1});
static_assert(error_of("\xC0\xAF") == utf8_error{utf8_errc::overlong, 0} && error_of("\xC1\xBF").code == utf8_errc::overlong);
static_assert(error_of("\xE0\x80\xAF").code == utf8_errc::overlong && error_of("\xF0\x80\x80\xAF").code == utf8_errc::overlong);
static_assert(error_of("x\xED\xA0\x80") == utf8_error{utf8_errc::surrogate, 1} && error_of("\xED\xBF\xBF").code == utf8_errc::surrogate);
static_assert(error_of("\xF4\x90\x80\x80").code == utf8_errc::too_large && error_of("\xF5\x80\x80\x80").code == utf8_errc::too_large);
static_assert(error_of("\xF8\x88\x80\x80\x80").code == utf8_errc::invalid_byte && error_of("\xFF").code == utf8_errc::invalid_byte);
static_assert(error_of("\xE2\x28\xA1").code == utf8_errc::bad_continuation);

// decoding and encoding
static_assert(strings::decode_utf8("\xE2\x82\xAC", 0).code_point == U'€' && strings::decode_utf8("\xE2\x82\xAC", 0).length == 3);
static_assert(!strings::decode_utf8("\x80", 0).valid && strings::decode_utf8("\x80", 0).code_point == strings::replacement_character);
static_assert(strings::utf8_length(U'a') == 1 && strings::utf8_length(U'é') == 2 && strings::utf8_length(U'€') == 3 &&
              strings::utf8_length(U'\U0001F600') == 4 && strings::utf8_length(0x110000) == 3);
static_assert(strings::is_scalar_value(0x10FFFF) && !strings::is_scalar_value(0xD800) && !strings::is_scalar_value(0x110000));
static_assert([] {
    std::array<char, 4> b{};
    std::size_t n = 0;
    const bool ok = strings::encode_utf8_to(U'\U0001F600', [&](char c) { b[n++] = c; });
    return ok && n == 4 && std::string_view(b.data(), 4) == "\xF0\x9F\x98\x80";
}());
static_assert([] {
    std::size_t n = 0;
    return !strings::encode_utf8_to(0xDC00, [&](char) { ++n; }) && !strings::encode_utf8_to(0x110000, [&](char) { ++n; }) && n == 0;
}());
static_assert([] {
    char b[4]{};
    return strings::encode_utf8(0xD800, b) == 3 && std::string_view(b, 3) == "\xEF\xBF\xBD";   // U+FFFD
}());
static_assert([] {
    char32_t sum = 0;
    std::size_t n = 0;
    const auto r = strings::for_each_code_point("a\xC3\xA9\xE2\x82\xAC\x80z", [&](char32_t cp) { sum += cp; ++n; });
    return n == 3 && sum == U'a' + U'é' + U'€' && r.unwrap_err() == utf8_error{utf8_errc::unexpected_continuation, 6};
}());

// the checker agrees with the validator
constexpr bool checker_agrees(std::string_view s)
{
    strings::utf8_checker c;
    bool fed = true;
    for (const char b : s)
        fed = c.feed(b) && fed;
    return (fed && c.finish()) == strings::is_valid_utf8(s);
}
static_assert(checker_agrees("") && checker_agrees("a\xC3\xA9\xF0\x9F\x98\x80") && checker_agrees("\xE2\x82") && checker_agrees("\xC3\x28"));
static_assert(checker_agrees("\xED\xA0\x80") && checker_agrees("\xF4\x90\x80\x80") && checker_agrees("\xE0\x80\x80") && checker_agrees("\x80"));

TEST(StringsUtf8, EveryScalarValueRoundTrips)
{
    for (char32_t cp = 0; cp <= 0x10FFFF; ++cp) {
        if (!strings::is_scalar_value(cp))
            continue;
        std::string bytes;
        ASSERT_TRUE(strings::encode_utf8_to(cp, [&](char c) { bytes += c; }));
        ASSERT_EQ(bytes.size(), strings::utf8_length(cp));
        const auto d = strings::decode_utf8(bytes, 0);
        ASSERT_TRUE(d.valid && d.code_point == cp && d.length == bytes.size()) << static_cast<unsigned>(cp);
    }
}

TEST(StringsUtf8, TheCheckerAgreesOnEveryTwoByteInput)
{
    for (int a = 0; a < 256; ++a)
        for (int b = 0; b < 256; ++b) {
            const char s[2] = {static_cast<char>(a), static_cast<char>(b)};
            ASSERT_TRUE(checker_agrees(std::string_view(s, 2))) << a << " " << b;
        }
}

TEST(StringsUtf8, ReplaceInvalidIsLossyButValid)
{
    const std::string_view bad = "a\xFF" "b\xE2\x82";
    std::vector<char> out(3 * bad.size());
    const std::size_t n = strings::replace_invalid_utf8(bad, out);
    EXPECT_EQ(std::string_view(out.data(), n), "a\xEF\xBF\xBD" "b\xEF\xBF\xBD\xEF\xBF\xBD");
}

} // namespace
