//
//  trim_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/strings/trim.hpp>: trim, trim_start and trim_end with the default and a given set, as
//  views into the input, at compile time.
//

#include <snicholls/core/strings/trim.hpp>

#include <gtest/gtest.h>

#include <string>
#include <string_view>
#include <type_traits>

namespace {
namespace strings = snicholls::strings;

static_assert(strings::trim("  abc  ") == "abc" && strings::trim_start("  abc  ") == "abc  " && strings::trim_end("  abc  ") == "  abc");
static_assert(strings::trim("-_-abc-_-", "_-") == "abc" && strings::trim_start("-_-abc-_-", "_-") == "abc-_-");
static_assert(strings::trim_end("-_-abc-_-", "_-") == "-_-abc");
static_assert(strings::trim("\t\r\n x \v\f") == "x");
static_assert(strings::trim("").empty() && strings::trim("   ").empty() && strings::trim_start(" ").empty() && strings::trim_end(" ").empty());
static_assert(strings::trim("abc", "") == "abc" && strings::trim("a b") == "a b");
static_assert(strings::trim("00042.5000", "0") == "42.5");
static_assert(noexcept(strings::trim(std::string_view())));

// a temporary owning string is refused: its view would dangle
template <class S>
concept trimmable = requires(S&& s) { strings::trim(std::forward<S>(s)); };
static_assert(trimmable<std::string&> && trimmable<std::string_view> && trimmable<const char*> && !trimmable<std::string>);

TEST(StringsTrim, TheResultViewsTheInput)
{
    const std::string line = "  ETH-PERP\r\n";
    const std::string_view t = strings::trim(line);
    EXPECT_EQ(t, "ETH-PERP");
    EXPECT_EQ(t.data(), line.data() + 2);
    EXPECT_EQ(strings::trim_end(line).size(), 10U);
}

} // namespace
