//
//  json_value_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/json/json_value.hpp>: reading, the kinds of number, errors and where, building, access,
//

//  equality, and reading and writing during compilation.

#include <snicholls/core/json/json_value.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <string_view>

namespace {

using namespace snicholls;
using J = basic_json_value;

static_assert(json_value<J> && is_json_value_v<J> && !is_json_value_v<int> && !is_json_value_v<std::string>);

// (Not with MSVC: its constant evaluator does not yet free this value's storage, and refuses the expression.)
#if defined(__cpp_lib_constexpr_string) && __cpp_lib_constexpr_string >= 201907L && defined(__cpp_lib_constexpr_vector) && !defined(_MSC_VER)
// ---- during compilation ----------------------------------------------------------------------------------------------
static_assert(J::parse(R"({"a":[1,2,{"b":null}],"c":-3,"d":"x\n"})").at("a").size() == 3);
static_assert(J::parse(R"({"a":[1,2,{"b":null}],"c":-3})").at("c").get<std::int64_t>() == -3);
static_assert(J::parse("1.5").get<double>() == 1.5 && J::parse("-2.5e-3").get<double>() == -0.0025 && J::parse("1e22").get<double>() == 1e22);
static_assert(J::parse(R"({"a":1,"b":[true,false,null],"s":"q\"\\"})").dump() == R"({"a":1,"b":[true,false,null],"s":"q\"\\"})");
static_assert(J::parse(" [ 1 , 2.5 , \"x\" ] ").dump() == R"([1,2.5,"x"])" && J::parse(R"("\u00e9\ud83d\ude00")").get<std::string>() == "\xc3\xa9\xf0\x9f\x98\x80");
static_assert(J::try_parse("[1,]").unwrap_err_unchecked() == json_error{json_errc::unexpected_character, 3});
static_assert(J::try_parse("1e300").unwrap_err_unchecked().code == json_errc::needs_run_time);       // not exact at compile time
static_assert([] {
    J j;
    j["name"] = "x";
    j["list"].push_back(1);
    j["list"].push_back(2.0);
    return j.dump() == R"({"name":"x","list":[1,2.0]})" && j == J::parse(R"({"list":[1,2],"name":"x"})");
}());
#endif

json_error why(std::string_view text) { return J::try_parse(text).unwrap_err_unchecked(); }

TEST(JsonValue, KindsOfNumberAsNlohmannReadsThem)
{
    EXPECT_EQ(J::parse("7").kind(), json_kind::unsigned_integer);
    EXPECT_EQ(J::parse("0").kind(), json_kind::unsigned_integer);
    EXPECT_EQ(J::parse("-7").kind(), json_kind::integer);
    EXPECT_EQ(J::parse("-0").kind(), json_kind::integer);
    EXPECT_EQ(J::parse("-0").dump(), "0");
    EXPECT_EQ(J::parse("-0.0").dump(), "-0.0");
    EXPECT_EQ(J::parse("7.0").kind(), json_kind::floating);
    EXPECT_EQ(J::parse("7e0").kind(), json_kind::floating);
    EXPECT_EQ(J::parse("18446744073709551615").get<std::uint64_t>(), 18446744073709551615ull);
    EXPECT_EQ(J::parse("-9223372036854775808").get<std::int64_t>(), -9223372036854775807ll - 1);
    EXPECT_EQ(J::parse("18446744073709551616").kind(), json_kind::floating);       // too large for 64 bits
    EXPECT_EQ(J::parse("-9223372036854775809").kind(), json_kind::floating);
    EXPECT_EQ(J::parse("18446744073709551616").dump(), "1.8446744073709552e+19");
    EXPECT_EQ(J::parse("0.1").get<double>(), 0.1);
    EXPECT_EQ(J::parse("1.7976931348623157e308").get<double>(), 1.7976931348623157e308);
    EXPECT_EQ(J::parse("5e-324").get<double>(), 5e-324);
    EXPECT_EQ(J::parse("1e-400").get<double>(), 0.0);                              // underflow is zero
    EXPECT_EQ(J::parse("123456789.123456789e-5").get<double>(), 1234.56789123456789);
}

TEST(JsonValue, NotJsonAndWhere)
{
    EXPECT_EQ(why(""), (json_error{json_errc::unexpected_end, 0}));
    EXPECT_EQ(why("  "), (json_error{json_errc::unexpected_end, 2}));
    EXPECT_EQ(why("[1,2"), (json_error{json_errc::unexpected_end, 4}));
    EXPECT_EQ(why("[1,]"), (json_error{json_errc::unexpected_character, 3}));
    EXPECT_EQ(why(R"({"a":1,})"), (json_error{json_errc::unexpected_character, 7}));
    EXPECT_EQ(why("{a:1}"), (json_error{json_errc::unexpected_character, 1}));
    EXPECT_EQ(why("01"), (json_error{json_errc::trailing_characters, 1}));
    EXPECT_EQ(why("-"), (json_error{json_errc::unexpected_end, 1}));
    EXPECT_EQ(why("-x"), (json_error{json_errc::invalid_number, 1}));
    EXPECT_EQ(why("1."), (json_error{json_errc::unexpected_end, 2}));
    EXPECT_EQ(why("1.x"), (json_error{json_errc::invalid_number, 2}));
    EXPECT_EQ(why("1e400"), (json_error{json_errc::invalid_number, 0}));
    EXPECT_EQ(why("tru"), (json_error{json_errc::unexpected_end, 0}));
    EXPECT_EQ(why("trux"), (json_error{json_errc::unexpected_character, 0}));
    EXPECT_EQ(why("\"a\tb\""), (json_error{json_errc::invalid_string, 2}));
    EXPECT_EQ(why(R"("\x")"), (json_error{json_errc::invalid_escape, 2}));
    EXPECT_EQ(why(R"("\u12g4")"), (json_error{json_errc::invalid_unicode, 3}));
    EXPECT_EQ(why(R"("\ud800")").code, json_errc::invalid_unicode);
    EXPECT_EQ(why(R"("\udc00")").code, json_errc::invalid_unicode);
    EXPECT_EQ(why("\"\xff\""), (json_error{json_errc::invalid_utf8, 1}));
    EXPECT_EQ(why("\"\xc0\x80\"").code, json_errc::invalid_utf8);                  // overlong
    EXPECT_EQ(why("\"\xed\xa0\x80\"").code, json_errc::invalid_utf8);              // a surrogate, encoded
    EXPECT_EQ(why("\"\xf4\x90\x80\x80\"").code, json_errc::invalid_utf8);          // past U+10FFFF
    EXPECT_EQ(why("[1] 2"), (json_error{json_errc::trailing_characters, 4}));
    EXPECT_EQ(why(std::string(257, '[')).code, json_errc::depth_exceeded);
    EXPECT_TRUE(J::try_parse(std::string(256, '[') + std::string(256, ']')).is_ok());
    EXPECT_THROW((void)J::parse("[1,"), json_parse_error);
    try {
        (void)J::parse("[1,]");
        FAIL();
    } catch (const json_parse_error& e) {
        EXPECT_EQ(e.error, (json_error{json_errc::unexpected_character, 3}));
    }
}

TEST(JsonValue, AByteOrderMarkAndWhiteSpaceAreSkipped)
{
    EXPECT_EQ(J::parse("\xEF\xBB\xBF{\"a\":1}").dump(), R"({"a":1})");
    EXPECT_EQ(J::parse("\t\r\n [ ] \n").dump(), "[]");
}

TEST(JsonValue, ANameWrittenTwiceKeepsItsFirstPlaceAndLastValue)
{
    EXPECT_EQ(J::parse(R"({"a":1,"b":2,"a":3})").dump(), R"({"a":3,"b":2})");
}

TEST(JsonValue, AccessAndWhatThrows)
{
    const J j = J::parse(R"({"name":"x","n":-3,"big":4000000000,"list":[1,2.5,"s",null,true],"o":{}})");
    EXPECT_TRUE(j.contains("name"));
    EXPECT_FALSE(j.contains("z"));
    EXPECT_EQ(j.at("name").get<std::string>(), "x");
    EXPECT_EQ(j.at("n").get<int>(), -3);
    EXPECT_EQ(j.at("list").at(0).get<std::uint8_t>(), 1);
    EXPECT_EQ(j.at("list").at(1).get<float>(), 2.5f);
    EXPECT_EQ(j.at("n").get<double>(), -3.0);                                       // a double from any number
    EXPECT_TRUE(j.at("list").at(4).get<bool>());
    EXPECT_EQ(j.size(), std::size_t{5});
    EXPECT_EQ(j.at("list").size(), std::size_t{5});
    EXPECT_EQ(j.at("o").size(), std::size_t{0});
    EXPECT_EQ(J().size(), std::size_t{0});
    EXPECT_EQ(j.at("name").size(), std::size_t{1});
    EXPECT_EQ(j.keys(), (std::vector<std::string>{"name", "n", "big", "list", "o"}));
    std::size_t members = 0;
    for (const J& value : j)
        members += value.is_null() ? 0 : 1;
    EXPECT_EQ(members, std::size_t{5});

    EXPECT_THROW((void)j.at("z"), json_access_error);
    EXPECT_THROW((void)j.at("list").at(9), json_access_error);
    EXPECT_THROW((void)j.at(0), json_access_error);                                 // not an array
    EXPECT_THROW((void)j.at("list").at("a"), json_access_error);                    // not an object
    EXPECT_THROW((void)j.at("name").get<int>(), json_access_error);                 // the wrong kind
    EXPECT_THROW((void)j.at("n").get<std::string>(), json_access_error);
    EXPECT_THROW((void)j.at("n").get<bool>(), json_access_error);
    EXPECT_THROW((void)j.at("n").get<unsigned>(), json_access_error);               // negative
    EXPECT_THROW((void)j.at("big").get<std::int32_t>(), json_access_error);         // does not fit
    EXPECT_THROW((void)j.at("list").at(1).get<int>(), json_access_error);           // a double is not an integer
}

TEST(JsonValue, BuildingAsNlohmannBuilds)
{
    J j;
    j["name"] = "x";
    j["n"] = 3;
    j["u"] = 3u;
    j["f"] = 1.0f;
    j["list"].push_back(1.5);
    j["list"].push_back(nullptr);
    j["o"] = J::object();
    j["a"] = J::array();
    j["n"] = -4;                                                                    // replaced where it stands
    EXPECT_EQ(j.dump(), R"({"name":"x","n":-4,"u":3,"f":1.0,"list":[1.5,null],"o":{},"a":[]})");
    EXPECT_EQ(j.at("n").kind(), json_kind::integer);
    EXPECT_EQ(j.at("u").kind(), json_kind::unsigned_integer);
    J scalar = 5;
    EXPECT_THROW(scalar["a"] = 1, json_access_error);
    EXPECT_THROW(scalar.push_back(1), json_access_error);
    j.at("list").at(0) = "changed";
    EXPECT_EQ(j.at("list").dump(), R"(["changed",null])");
}

TEST(JsonValue, EqualityIsByValue)
{
    EXPECT_EQ(J::parse("1"), J::parse("1.0"));
    EXPECT_EQ(J(1), J(1u));
    EXPECT_NE(J(-1), J(18446744073709551615ull));                                   // the same bits, not the same number
    EXPECT_EQ(J::parse(R"({"a":1,"b":[1,2]})"), J::parse(R"({"b":[1,2],"a":1})"));  // members in any order
    EXPECT_NE(J::parse("[1,2]"), J::parse("[2,1]"));
    EXPECT_NE(J::parse(R"({"a":1})"), J::parse(R"({"a":1,"b":2})"));
    EXPECT_NE(J("1"), J(1));
    EXPECT_EQ(J(), J(nullptr));
    EXPECT_NE(J(false), J());
}

TEST(JsonValue, WritesIntoALargerDocument)
{
    std::string out;
    json_writer w(out);
    w.begin_object().key("payload");
    J::parse(R"([1,{"a":null}])").write(w);
    w.member("ok", true).end_object();
    EXPECT_EQ(out, R"({"payload":[1,{"a":null}],"ok":true})");
}

} // namespace
