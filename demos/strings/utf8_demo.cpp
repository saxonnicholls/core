//
//  utf8_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/strings/utf8.hpp>: a counterparty's name checked before it goes to the database, the
//  first bad byte found and named, and code points counted. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/strings/utf8.hpp>

#include <cstdio>
#include <string>
#include <string_view>

namespace {
int failures = 0;
void check(bool ok, const char* what)
{
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}
} // namespace

int main()
{
    namespace strings = snicholls::strings;
    std::printf("snicholls-core strings/utf8 demo\n");

    //! [utf8]
    static_assert(strings::validate_utf8("Zo\xC3\xAB \xF0\x9F\x98\x80").is_ok());            // "Zoë 😀"
    // Latin-1 bytes from a legacy feed: refused, with the reason and the offset.
    constexpr auto latin1 = strings::validate_utf8("Zo\xEB");
    static_assert(latin1.unwrap_err().code == strings::utf8_errc::truncated && latin1.unwrap_err().offset == 2);
    // Code points, not bytes.
    std::size_t letters = 0;
    const auto counted = strings::for_each_code_point("Zo\xC3\xAB", [&](char32_t) { ++letters; });   // 3, not 4
    //! [utf8]
    check(counted.is_ok() && letters == 3, "three code points in four bytes");
    std::string euro;
    check(strings::encode_utf8_to(U'€', [&](char c) { euro += c; }) && euro == "\xE2\x82\xAC", "the euro sign is three bytes");
    check(!strings::encode_utf8_to(0xD800, [](char) {}), "a surrogate is not encoded");
    strings::utf8_checker streamed;
    for (const char c : std::string_view("\xE2\x82\xAC")) static_cast<void>(streamed.feed(c));
    check(streamed.finish(), "fed a byte at a time");
    check(strings::decode_utf8("\xC3\xAB", 0).code_point == U'ë' && strings::utf8_length(U'ë') == 2, "decode and length");
    check(!strings::is_valid_utf8("\xC0\xAF") && strings::utf8_error_at("\xC0\xAF", 0) == strings::utf8_errc::overlong, "an overlong slash");
    char buffer[12]{};
    check(strings::replace_invalid_utf8("a\xFF", buffer) == 4 && strings::encode_utf8(U'a', buffer) == 1 &&
              strings::is_scalar_value(U'a'),
          "lossy repair");

    std::printf("%s\n", failures == 0 ? "all ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
