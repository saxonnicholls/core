//
//  pad_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/strings/pad.hpp>: pad, pad_start, pad_end, truncate and repeat against lodash 4.18's
//  documented examples and the edges, at compile time.
//

#include <snicholls/core/strings/pad.hpp>

#include <snicholls/core/strings/inplace.hpp>

#include <gtest/gtest.h>

#include <string>
#include <string_view>

namespace {
namespace strings = snicholls::strings;

// lodash's examples
static_assert(strings::pad("abc", 8) == "  abc   " && strings::pad("abc", 8, "_-") == "_-abc_-_" && strings::pad("abc", 2) == "abc");
static_assert(strings::pad_start("abc", 6) == "   abc" && strings::pad_start("abc", 6, "_-") == "_-_abc" && strings::pad_start("abc", 2) == "abc");
static_assert(strings::pad_end("abc", 6) == "abc   " && strings::pad_end("abc", 6, "_-") == "abc_-_" && strings::pad_end("abc", 2) == "abc");
static_assert(strings::truncate("hi-diddly-ho there, neighborino", 24) == "hi-diddly-ho there, n...");
static_assert(strings::truncate("hi-diddly-ho there, neighborino", 24, " [...]") == "hi-diddly-ho there [...]");
static_assert(strings::repeat("*", 3) == "***" && strings::repeat("abc", 2) == "abcabc" && strings::repeat("abc", 0) == "");

// edges
static_assert(strings::pad_start("7", 3, "") == "7");                   // an empty set pads nothing
static_assert(strings::pad("", 3) == "   " && strings::pad("ab", 3) == "ab ");   // the odd one on the right
static_assert(strings::truncate("abc", 3) == "abc" && strings::truncate("abcd", 3) == "..." && strings::truncate("abcd", 0) == "...");
static_assert(strings::truncate("abcdef", 4, "~") == "abc~" && strings::truncate("abcdef", 4, "") == "abcd");
static_assert(strings::pad_start.size("42", 10) == 10 && strings::into<5>(strings::pad_start, "42", 5, "0").unwrap() == "00042");
static_assert(strings::into<4>(strings::pad_start, "42", 5, "0").is_err());

TEST(StringsPad, ARunTimeReportColumn)
{
    const std::string venue = "LMAX";
    EXPECT_EQ(strings::pad_end(venue, 8) + "|", "LMAX    |");
    EXPECT_EQ(strings::pad_start(std::string_view("12.5"), 8), "    12.5");
    EXPECT_EQ(strings::truncate(std::string("Interactive Brokers"), 12), "Interacti...");
}

} // namespace
