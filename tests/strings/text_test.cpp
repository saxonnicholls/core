//
//  text_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/strings/text.hpp>: text_fn's outputs over a writer of the test's own, every char carrier
//  as input, and fixed_v / fixed_from_v at compile time.
//

#include <snicholls/core/strings/text.hpp>

#include <snicholls/core/containers/inplace_string.hpp>   // an input that converts to std::string_view

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
namespace strings = snicholls::strings;
using snicholls::inplace_string;

// Each character twice, then the optional suffix.
struct twice_writer {
    template <class Put>
    static constexpr void write(std::string_view in, Put& put, std::string_view suffix = "") noexcept(noexcept(put('a')))
    {
        for (const char c : in) {
            put(c);
            put(c);
        }
        for (const char c : suffix) put(c);
    }
};
constexpr strings::text_fn<twice_writer> twice{};

static_assert(strings::char_text<std::string> && strings::char_text<const char*> && strings::char_text<const char (&)[4]>);
static_assert(strings::char_text<std::string_view> && strings::char_text<inplace_string<8>> && strings::char_text<std::array<char, 3>>);
static_assert(!strings::char_text<std::u8string> && !strings::char_text<std::wstring> && !strings::char_text<int>);
static_assert(strings::lasting_text<std::string&> && strings::lasting_text<std::string_view> && !strings::lasting_text<std::string>);
static_assert(strings::lasting_text<inplace_string<8>&> && !strings::lasting_text<inplace_string<8>>);

static_assert(twice.size("abc") == 6 && twice.size("abc", "!") == 7 && twice.size("") == 0);
static_assert(twice("ab") == "aabb");                                    // a std::string, transiently, by the compiler
static_assert(noexcept(twice.size("x")) && !noexcept(twice("x")));

constexpr auto id = strings::fixed_v<twice, "id">;
static_assert(std::is_same_v<std::remove_cv_t<decltype(id)>, snicholls::basic_fixed_string<char, 4>> && id == "iidd");
static_assert(strings::fixed_v<twice, "">.size() == 0);
constexpr auto with_suffix = strings::fixed_from_v<inplace_string<8>{"aabb!"}>;
static_assert(with_suffix.size() == 5 && with_suffix == "aabb!");
static_assert(strings::view_of(static_cast<const char*>(nullptr)).empty());

TEST(StringsText, EveryCharCarrierIsAccepted)
{
    const std::string s = "ab";
    const std::vector<char> v{'a', 'b'};
    const std::array<char, 2> a{'a', 'b'};
    const char* p = "ab";
    EXPECT_EQ(twice(s), "aabb");
    EXPECT_EQ(twice(v), "aabb");
    EXPECT_EQ(twice(a), "aabb");
    EXPECT_EQ(twice(std::span<const char>(v)), "aabb");
    EXPECT_EQ(twice(p), "aabb");
    EXPECT_EQ(twice(inplace_string<4>{"ab"}), "aabb");
    EXPECT_EQ(twice(static_cast<const char*>(nullptr)), "");
}

TEST(StringsText, WriteHandsEachCharacterToTheSink)
{
    std::string out;
    twice.write([&out](char c) { out += c; }, std::string_view("xy"), std::string_view("."));
    EXPECT_EQ(out, "xxyy.");
}

} // namespace
