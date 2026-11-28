//
//  escape_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/strings/escape.hpp>: every context against its standard's rules and lodash 4.18's
//  examples, every refusal and its offset, the round trips, quote_identifier, and the compile-time outputs.
//

#include <snicholls/core/strings/escape.hpp>
#include <snicholls/core/strings/inplace.hpp>

#include <gtest/gtest.h>

#include <string>

namespace {
namespace strings = snicholls::strings;

static_assert(strings::escape_html("fred, barney, & pebbles") == "fred, barney, &amp; pebbles");
static_assert(strings::unescape_html("fred, barney, &amp; pebbles") == "fred, barney, & pebbles");
static_assert(strings::escape_html("<a href=\"x\">'</a>") == "&lt;a href=&quot;x&quot;&gt;&#39;&lt;/a&gt;");
static_assert(strings::unescape_html("&lt;&gt;&quot;&#39;&amp;") == "<>\"'&");
static_assert(strings::unescape_html("&amp;lt;") == "&lt;");                     // one level at a time
static_assert(strings::unescape_html("&apos; & &nbsp; &am") == "&apos; & &nbsp; &am");   // only the five
static_assert(strings::escape_html("") == "" && strings::escape_html("plain") == "plain");
static_assert(strings::escape_html.size("&") == 5 && strings::into<4>(strings::escape_html, "&").is_err());
static_assert(strings::fixed_v<strings::escape_html, "a<b"> == "a&lt;b");

using strings::text_errc;
using strings::text_error;
template <class C> constexpr auto esc(std::string_view s) { return strings::escape<C>(s); }
template <class C> constexpr auto unesc(std::string_view s) { return strings::unescape<C>(s); }

// escape_html is escape<html_text>, the same object
static_assert(&strings::escape_html == &strings::escape<strings::html_text> && &strings::unescape_html == &strings::unescape<strings::html_text>);

// html_attribute adds the backquote
static_assert(esc<strings::html_attribute>("`a` & 'b'") == "&#96;a&#96; &amp; &#39;b&#39;");
static_assert(unesc<strings::html_attribute>("&#96;&amp;") == "`&");

// XML: character data, attributes, and what XML 1.0 cannot carry
static_assert(esc<strings::xml_text>("a < b && c > d").unwrap() == "a &lt; b &amp;&amp; c &gt; d");
static_assert(esc<strings::xml_text>("\"quoted\" 'x'").unwrap() == "\"quoted\" 'x'");
static_assert(esc<strings::xml_attribute>("say \"it's\"\n\tnow").unwrap() == "say &quot;it&apos;s&quot;&#10;&#9;now");
static_assert(esc<strings::xml_text>("bell\x07").unwrap_err() == text_error{text_errc::not_allowed, 4});
static_assert(esc<strings::xml_text>("\xEF\xBF\xBE").unwrap_err().code == text_errc::not_allowed);   // U+FFFE
static_assert(esc<strings::xml_text>("\xEF\xBF\xBD").is_ok());                                       // U+FFFD is fine
static_assert(esc<strings::xml_attribute>("caf\xE9").unwrap_err() == text_error{text_errc::invalid_utf8, 3});

// JSON (RFC 8259 section 7), nlohmann::json's choices
static_assert(esc<strings::json_string>("a\"b\\c/d").unwrap() == "a\\\"b\\\\c/d");
static_assert(esc<strings::json_string>("\b\f\n\r\t\x01\x1F\x7F").unwrap() == "\\b\\f\\n\\r\\t\\u0001\\u001f\x7F");
static_assert(esc<strings::json_string>("caf\xC3\xA9 \xF0\x9F\x98\x80").unwrap() == "caf\xC3\xA9 \xF0\x9F\x98\x80");   // UTF-8 as it is
static_assert(esc<strings::json_string>("\xED\xA0\x80").unwrap_err() == text_error{text_errc::invalid_utf8, 0});   // never passed through
static_assert(unesc<strings::json_string>("a\\\"b\\\\c\\/d\\b\\f\\n\\r\\t").unwrap() == "a\"b\\c/d\b\f\n\r\t");
static_assert(unesc<strings::json_string>("\\u00e9\\u20AC\\ud83d\\ude00").unwrap() == "\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80");
static_assert(unesc<strings::json_string>("x\\ud83d").unwrap_err() == text_error{text_errc::malformed, 1});    // unpaired high
static_assert(unesc<strings::json_string>("\\ude00").unwrap_err().code == text_errc::malformed);               // a low first
static_assert(unesc<strings::json_string>("\\x41").unwrap_err().code == text_errc::malformed);
static_assert(unesc<strings::json_string>("\\u12").unwrap_err().code == text_errc::malformed && unesc<strings::json_string>("a\\").is_err());
static_assert(unesc<strings::json_string>("a\"b").unwrap_err() == text_error{text_errc::malformed, 1});        // a bare quote
static_assert(unesc<strings::json_string>("a\nb").unwrap_err().code == text_errc::malformed);                 // a raw control
static_assert(unesc<strings::json_string>("\xFF").unwrap_err().code == text_errc::invalid_utf8);

// URL components (RFC 3986)
static_assert(esc<strings::url_component>("a b&c=d/e?f").unwrap() == "a%20b%26c%3Dd%2Fe%3Ff");
static_assert(esc<strings::url_component>("AZaz09-._~").unwrap() == "AZaz09-._~");
static_assert(esc<strings::url_component>("\xE2\x82\xAC+").unwrap() == "%E2%82%AC%2B");
static_assert(esc<strings::url_component>("\xC3").unwrap_err() == text_error{text_errc::invalid_utf8, 0});
static_assert(unesc<strings::url_component>("a%20b%e2%82%ac+").unwrap() == "a b\xE2\x82\xAC+");   // + stays a plus
static_assert(unesc<strings::url_component>("50%").unwrap_err() == text_error{text_errc::malformed, 2});
static_assert(unesc<strings::url_component>("%G1").unwrap_err().code == text_errc::malformed);
static_assert(unesc<strings::url_component>("%C3%28").unwrap_err() == text_error{text_errc::invalid_utf8, 3});
static_assert(unesc<strings::url_component>("%E2%82").unwrap_err() == text_error{text_errc::invalid_utf8, 6});   // cut short

// CSV fields (RFC 4180)
static_assert(esc<strings::csv_field>("plain") == "plain" && esc<strings::csv_field>("") == "");
static_assert(esc<strings::csv_field>("a,b") == "\"a,b\"" && esc<strings::csv_field>("say \"hi\"") == "\"say \"\"hi\"\"\"");
static_assert(esc<strings::csv_field>("two\nlines") == "\"two\nlines\"");
static_assert(unesc<strings::csv_field>("\"say \"\"hi\"\"\"").unwrap() == "say \"hi\"" && unesc<strings::csv_field>("plain").unwrap() == "plain");
static_assert(unesc<strings::csv_field>("\"\"").unwrap() == "" && unesc<strings::csv_field>("").unwrap() == "");
static_assert(unesc<strings::csv_field>("\"open").unwrap_err() == text_error{text_errc::malformed, 5});
static_assert(unesc<strings::csv_field>("\"a\"b\"").unwrap_err() == text_error{text_errc::malformed, 2});
static_assert(unesc<strings::csv_field>("a,b").unwrap_err() == text_error{text_errc::malformed, 1});

// SQL identifiers
static_assert(strings::quote_identifier("a\"b") == "\"a\"\"b\"" && strings::quote_identifier("Price") == "\"Price\"");
static_assert(strings::quote_identifier("a`b", '`', '`') == "`a``b`" && strings::quote_identifier("a]b", '[', ']') == "[a]]b]");

// compile time, every output
static_assert(strings::fixed_v<strings::escape<strings::json_string>, "line\n"> == "line\\n");
static_assert(strings::fixed_v<strings::escape<strings::url_component>, "a b"> == "a%20b");
static_assert(strings::into<8>(strings::escape<strings::url_component>, "a b").unwrap() == "a%20b");
static_assert(strings::into<4>(strings::escape<strings::url_component>, "a b").unwrap_err().code == text_errc::too_long);

TEST(StringsEscape, EveryByteRoundTrips)
{
    std::string all;
    for (int b = 0; b < 256; ++b) all += static_cast<char>(b);
    const std::string escaped = strings::escape_html(all);
    EXPECT_EQ(escaped.find('<'), std::string::npos);
    EXPECT_EQ(strings::unescape_html(escaped), all);
    EXPECT_EQ(strings::unescape<strings::html_attribute>(strings::escape<strings::html_attribute>(all)), all);
    EXPECT_EQ(strings::unescape<strings::csv_field>(strings::escape<strings::csv_field>(all)).unwrap(), all);
    std::string ascii;
    for (int b = 0; b < 128; ++b) ascii += static_cast<char>(b);
    ascii += "\xC3\xA9\xF0\x9F\x98\x80";
    EXPECT_EQ(strings::unescape<strings::json_string>(strings::escape<strings::json_string>(ascii).unwrap()).unwrap(), ascii);
    EXPECT_EQ(strings::unescape<strings::url_component>(strings::escape<strings::url_component>(ascii).unwrap()).unwrap(), ascii);
}

} // namespace
