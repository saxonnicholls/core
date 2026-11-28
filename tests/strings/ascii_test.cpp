//
//  ascii_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/strings/ascii.hpp>: the ASCII classes, case folding, and case-insensitive equality and
//  order, at compile time and against <cctype> in the C locale for every byte.
//

#include <snicholls/core/strings/ascii.hpp>

#include <gtest/gtest.h>

#include <cctype>
#include <compare>
#include <string>
#include <string_view>

namespace {
namespace strings = snicholls::strings;

static_assert(strings::is_upper('A') && strings::is_upper('Z') && !strings::is_upper('a') && !strings::is_upper('@'));
static_assert(strings::is_lower('a') && strings::is_lower('z') && !strings::is_lower('{') && !strings::is_lower('`'));
static_assert(strings::is_digit('0') && strings::is_digit('9') && !strings::is_digit('/') && !strings::is_digit(':'));
static_assert(strings::is_alnum('q') && strings::is_alnum('7') && !strings::is_alnum('_'));
static_assert(strings::is_space(' ') && strings::is_space('\t') && strings::is_space('\r') && !strings::is_space('\0'));
static_assert(strings::whitespace.size() == 6);
static_assert(strings::lower_char('Q') == 'q' && strings::lower_char('q') == 'q' && strings::lower_char('1') == '1');
static_assert(strings::upper_char('q') == 'Q' && strings::upper_char('\xE9') == '\xE9');   // a UTF-8 byte is not a letter
static_assert(strings::iequals("Content-Type", "content-TYPE") && !strings::iequals("abc", "abd") && !strings::iequals("a", "ab"));
static_assert(strings::iequals("", ""));
static_assert(strings::icompare("apple", "BANANA") == std::weak_ordering::less);
static_assert(strings::icompare("Zed", "alpha") == std::weak_ordering::greater);   // case ignored, unlike <
static_assert(strings::icompare("ETH", "eth") == std::weak_ordering::equivalent);
static_assert(strings::icompare("ab", "ABC") == std::weak_ordering::less && strings::icompare("abc", "AB") == std::weak_ordering::greater);
static_assert(strings::icompare("\xFF", "a") == std::weak_ordering::greater);   // bytes compare as unsigned
static_assert(strings::istarts_with("Bearer abc", "bearer ") && !strings::istarts_with("Be", "bearer"));
static_assert(strings::iends_with("report.CSV", ".csv") && !strings::iends_with("csv", "x.csv"));
static_assert(noexcept(strings::iequals(std::string_view(), std::string_view())) && noexcept(strings::icompare(std::string_view(), std::string_view())));

TEST(StringsAscii, AgreesWithCctypeInTheCLocaleForEveryByte)
{
    for (int b = 0; b < 256; ++b) {
        const char c = static_cast<char>(b);
        EXPECT_EQ(strings::is_upper(c), std::isupper(b) != 0) << b;
        EXPECT_EQ(strings::is_lower(c), std::islower(b) != 0) << b;
        EXPECT_EQ(strings::is_digit(c), std::isdigit(b) != 0) << b;
        EXPECT_EQ(strings::is_alnum(c), std::isalnum(b) != 0) << b;
        EXPECT_EQ(strings::is_space(c), std::isspace(b) != 0) << b;
        EXPECT_EQ(static_cast<unsigned char>(strings::lower_char(c)), std::tolower(b)) << b;
        EXPECT_EQ(static_cast<unsigned char>(strings::upper_char(c)), std::toupper(b)) << b;
    }
}

TEST(StringsAscii, TakesEveryStringThatConvertsToAView)
{
    const std::string header = "X-Request-Id";
    const char* name = "x-request-id";
    EXPECT_TRUE(strings::iequals(header, name));
    EXPECT_EQ(strings::icompare(header, std::string_view("X-REQUEST-ID")), std::weak_ordering::equivalent);
}

} // namespace
