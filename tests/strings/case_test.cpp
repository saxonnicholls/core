//
//  case_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/strings/case.hpp>: the word splitter and every conversion, against lodash 4.18's
//  documented examples and the boundary rules, at compile time and at run time.
//

#include <snicholls/core/strings/case.hpp>
#include <snicholls/core/strings/inplace.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
namespace strings = snicholls::strings;

template <std::size_t N>
constexpr std::array<std::string_view, N> words_of(std::string_view s)
{
    std::array<std::string_view, N> out{};
    std::size_t i = 0;
    strings::for_each_word(s, [&](std::string_view w) {
        if (i < N) out[i] = w;
        ++i;
    });
    return out;
}

// the splitter
static_assert(words_of<3>("fred, barney, & pebbles") == std::array<std::string_view, 3>{"fred", "barney", "pebbles"});
static_assert(words_of<2>("fooBar") == std::array<std::string_view, 2>{"foo", "Bar"});
static_assert(words_of<2>("XMLHttp") == std::array<std::string_view, 2>{"XML", "Http"});
static_assert(words_of<3>("utf8Encoder") == std::array<std::string_view, 3>{"utf", "8", "Encoder"});
static_assert(words_of<2>("__FOO_BAR__") == std::array<std::string_view, 2>{"FOO", "BAR"});
static_assert(words_of<2>("don't stop") == std::array<std::string_view, 2>{"don't", "stop"});
static_assert(words_of<1>("ABC") == std::array<std::string_view, 1>{"ABC"});
static_assert(strings::word_count("") == 0 && strings::word_count(" -_ ") == 0 && strings::word_count("'a") == 1);
static_assert(strings::word_count("na\xC3\xAFve") == 2);   // a UTF-8 byte separates: ASCII only

// lodash's examples
static_assert(strings::camel_case("Foo Bar") == "fooBar" && strings::camel_case("--foo-bar--") == "fooBar" &&
              strings::camel_case("__FOO_BAR__") == "fooBar");
static_assert(strings::kebab_case("Foo Bar") == "foo-bar" && strings::kebab_case("fooBar") == "foo-bar" &&
              strings::kebab_case("__FOO_BAR__") == "foo-bar");
static_assert(strings::snake_case("Foo Bar") == "foo_bar" && strings::snake_case("fooBar") == "foo_bar" &&
              strings::snake_case("--FOO-BAR--") == "foo_bar");
static_assert(strings::start_case("--foo-bar--") == "Foo Bar" && strings::start_case("fooBar") == "Foo Bar" &&
              strings::start_case("__FOO_BAR__") == "FOO BAR");
static_assert(strings::lower_case("--Foo-Bar--") == "foo bar" && strings::lower_case("__FOO_BAR__") == "foo bar");
static_assert(strings::upper_case("--foo-bar") == "FOO BAR" && strings::upper_case("fooBar") == "FOO BAR");
static_assert(strings::capitalize("FRED") == "Fred" && strings::upper_first("fred") == "Fred" && strings::upper_first("FRED") == "FRED");
static_assert(strings::lower_first("Fred") == "fred" && strings::lower_first("FRED") == "fRED");
static_assert(strings::to_lower("--Foo-Bar--") == "--foo-bar--" && strings::to_upper("fooBar") == "FOOBAR");

// the ones lodash composes, and the boundary rules
static_assert(strings::pascal_case("user_id") == "UserId" && strings::pascal_case("XMLHttp request") == "XmlHttpRequest");
static_assert(strings::constant_case("clientOrderId") == "CLIENT_ORDER_ID");
static_assert(strings::snake_case("utf8Encoder") == "utf_8_encoder" && strings::camel_case("user_id2") == "userId2");
static_assert(strings::kebab_case("don't stop") == "dont-stop");
static_assert(strings::camel_case("") == "" && strings::snake_case("___") == "" && strings::capitalize("") == "");

// the outputs
static_assert(strings::fixed_v<strings::snake_case, "clientOrderId"> == "client_order_id");
static_assert(strings::fixed_v<strings::camel_case, "client_order_id">.size() == 13);
static_assert(strings::into<8>(strings::camel_case, "client_order_id").is_err() && strings::into<13>(strings::camel_case, "client_order_id").is_ok());
static_assert(strings::snake_case.size("clientOrderId") == 15);

// the compile-time forms, each the run-time conversion of the same literal
namespace ct = strings::ct;
static_assert(ct::camel_case<"hello_Saxon"> == "helloSaxon" && ct::pascal_case<"hello_Saxon"> == "HelloSaxon");
static_assert(ct::kebab_case<"hello_Saxon"> == "hello-saxon" && ct::snake_case<"hello_Saxon"> == "hello_saxon");
static_assert(ct::constant_case<"hello_Saxon"> == "HELLO_SAXON" && ct::start_case<"hello_Saxon"> == "Hello Saxon");
static_assert(ct::lower_case<"hello_Saxon"> == "hello saxon" && ct::upper_case<"hello_Saxon"> == "HELLO SAXON");
static_assert(ct::to_lower<"hello_Saxon"> == "hello_saxon" && ct::to_upper<"hello_Saxon"> == "HELLO_SAXON");
static_assert(ct::capitalize<"eTH"> == "Eth" && ct::upper_first<"eTH"> == "ETH" && ct::lower_first<"ETH"> == "eTH");
static_assert(ct::snake_case<""> == "" && ct::snake_case<"___">.size() == 0);

template <snicholls::basic_fixed_string Name>
struct named {};
static_assert(std::is_same_v<named<ct::snake_case<"helloSaxon">>, named<ct::snake_case<"hello_Saxon">>>);
static_assert(std::is_same_v<named<ct::snake_case<"helloSaxon">>, named<"hello_saxon">>);
static_assert(!std::is_same_v<named<ct::snake_case<"helloSaxon">>, named<ct::camel_case<"helloSaxon">>>);
static_assert(noexcept(strings::into<4>(strings::snake_case, "a")) && noexcept(strings::word_count("a")));

TEST(StringsCase, WordsAreViewsIntoTheInput)
{
    const std::string s = "venueSymbol and XMLHttp";
    const std::vector<std::string_view> w = strings::words(s);
    ASSERT_EQ(w.size(), 5U);
    EXPECT_EQ(w[0], "venue");
    EXPECT_EQ(w[4], "Http");
    EXPECT_EQ(w[0].data(), s.data());
}

TEST(StringsCase, RunTimeStringsOfEveryCarrier)
{
    const std::string field = "SettlementDate";
    EXPECT_EQ(strings::snake_case(field), "settlement_date");
    EXPECT_EQ(strings::kebab_case(std::string_view("SettlementDate")), "settlement-date");
    const auto fixed = snicholls::fixed_string("settlement_date");
    EXPECT_EQ(strings::camel_case(fixed), "settlementDate");
    EXPECT_EQ(strings::constant_case(snicholls::inplace_string<16>{"settlementDate"}), "SETTLEMENT_DATE");
    EXPECT_EQ(strings::start_case(std::vector<char>{'a', '_', 'b'}), "A B");
}

} // namespace
