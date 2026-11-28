//
//  escape_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/strings/escape.hpp>: escape_html and unescape_html against lodash 4.18's examples, the
//  round trip for every byte, and the sequences unescape leaves alone.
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

TEST(StringsEscape, EveryByteRoundTrips)
{
    std::string all;
    for (int b = 0; b < 256; ++b) all += static_cast<char>(b);
    const std::string escaped = strings::escape_html(all);
    EXPECT_EQ(escaped.find('<'), std::string::npos);
    EXPECT_EQ(strings::unescape_html(escaped), all);
}

} // namespace
