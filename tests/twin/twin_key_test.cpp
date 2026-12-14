//
//  twin_key_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/twin/twin_key.hpp>: names, the key over two string types, its text form both ways, and
//  the error texts.
//

#include <snicholls/core/twin/twin_key.hpp>

#include <gtest/gtest.h>

#include <string>
#include <string_view>

namespace {

using namespace snicholls;

struct named_interface_like {
    static constexpr std::string_view twin_name() noexcept { return "json_value"; }
};
struct badly_named {
    static constexpr std::string_view twin_name() noexcept { return "Json Value"; }
};
struct not_constant {
    static std::string_view twin_name() noexcept { return "json_value"; }
};

static_assert(is_twin_name("json_value") && is_twin_name("a") && is_twin_name("x9_y"));
static_assert(!is_twin_name("") && !is_twin_name("9x") && !is_twin_name("_x") && !is_twin_name("Json") && !is_twin_name("a-b") &&
              !is_twin_name("a:b") && !is_twin_name(std::string_view("abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklm")));
static_assert(has_twin_name<named_interface_like> && !has_twin_name<badly_named> && !has_twin_name<not_constant> && !has_twin_name<int>);
static_assert(twin_name_v<named_interface_like> == "json_value");
static_assert(parse_twin_key("json_value:nlohmann").unwrap_unchecked() == twin_key{"json_value", "nlohmann"});
static_assert(parse_twin_key("json_value").unwrap_unchecked() == twin_key{"json_value", ""});
static_assert(parse_twin_key("json_value:").unwrap_unchecked() == twin_key{"json_value", ""});
static_assert(parse_twin_key(":nlohmann").is_err() && parse_twin_key("Json:x").is_err() && parse_twin_key("a:b:c").is_err() &&
              parse_twin_key("").is_err());

TEST(TwinKey, TextReadsAndWritesBack)
{
    for (const std::string_view text : {std::string_view("json_value:nlohmann"), std::string_view("json_value")}) {
        const auto key = parse_twin_key(text);
        ASSERT_TRUE(key.is_ok()) << text;
        EXPECT_EQ(to_text(key.unwrap_unchecked()), text);
    }
    EXPECT_EQ(to_text(parse_twin_key("json_value:").unwrap_unchecked()), "json_value");   // the default, written short
}

TEST(TwinKey, AKeyIsAPairOfAnyStringType)
{
    const basic_twin_key<std::string> owned{"json_value", "core"};   // read from a file, say
    EXPECT_EQ(to_text(owned), "json_value:core");
    const twin_key viewed{owned.first, owned.second};
    EXPECT_EQ(viewed.first, "json_value");
    EXPECT_EQ(viewed.second, "core");
}

TEST(TwinKey, BadTextIsAnErrorValue)
{
    EXPECT_EQ(parse_twin_key("json value").unwrap_err_unchecked(), twin_error{twin_errc::bad_key_text});
    EXPECT_EQ(parse_twin_key("json_value:Nlohmann").unwrap_err_unchecked().code, twin_errc::bad_key_text);
}

TEST(TwinKey, EveryErrorHasAText)
{
    for (const twin_errc c : {twin_errc::bad_key_text, twin_errc::unknown_interface, twin_errc::unknown_implementation, twin_errc::wrong_interface,
                              twin_errc::empty_handle, twin_errc::no_candidate})
        EXPECT_FALSE(twin_error_text(c).empty());
    EXPECT_NE(twin_error_text(twin_errc::unknown_interface), twin_error_text(twin_errc::unknown_implementation));
}

} // namespace
