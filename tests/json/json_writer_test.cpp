//
//  json_writer_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/json/json_writer.hpp>: the forms of numbers and strings (the bytes nlohmann writes, checked
//

//  against nlohmann itself in core-adapters), commas and nesting, and all of it at compile time.

#include <snicholls/core/json/json_writer.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

namespace {

using namespace snicholls;

// ---- doubles, as nlohmann writes them ------------------------------------------------------------------------------
static_assert(json_double(0.0).view() == "0.0" && json_double(-0.0).view() == "-0.0" && json_double(1.0).view() == "1.0");
static_assert(json_double(-1.0).view() == "-1.0" && json_double(0.1).view() == "0.1" && json_double(0.3).view() == "0.3");
static_assert(json_double(0.30000000000000004).view() == "0.30000000000000004" && json_double(1.0 / 3).view() == "0.3333333333333333");
static_assert(json_double(123456789012345.0).view() == "123456789012345.0" && json_double(999999999999999.0).view() == "999999999999999.0");
static_assert(json_double(1e15).view() == "1e+15" && json_double(1e16).view() == "1e+16" && json_double(1e20).view() == "1e+20" && json_double(1.5e300).view() == "1.5e+300");
static_assert(json_double(0.001).view() == "0.001" && json_double(0.0001).view() == "0.0001" && json_double(0.00001).view() == "1e-05");
static_assert(json_double(1.5e-7).view() == "1.5e-07" && json_double(-2.5e-7).view() == "-2.5e-07" && json_double(12.34).view() == "12.34");
static_assert(json_double(5e-324).view() == "5e-324" && json_double(2.2250738585072014e-308).view() == "2.2250738585072014e-308");
static_assert(json_double(1.7976931348623157e308).view() == "1.7976931348623157e+308" && json_double(9007199254740993.0).view() == "9.007199254740992e+15");
static_assert(json_double(std::numeric_limits<double>::quiet_NaN()).view() == "null");
static_assert(json_double(std::numeric_limits<double>::infinity()).view() == "null" && json_double(-std::numeric_limits<double>::infinity()).view() == "null");

#if defined(__cpp_lib_constexpr_string) && __cpp_lib_constexpr_string >= 201907L
constexpr bool writes(std::string_view expected, auto&& f)
{
    std::string out;
    json_writer w(out);
    f(w);
    return out == expected;
}
static_assert(writes(R"({"a":1,"b":[true,null,"x"],"c":{}})", [](json_writer& w) {
    w.begin_object().member("a", 1).key("b").begin_array().value(true).value(nullptr).value("x").end_array().key("c").begin_object().end_object().end_object();
}));
static_assert(writes(R"("q\"\\\b\f\n\r\t\u0001\u001f /")", [](json_writer& w) { w.string("q\"\\\b\f\n\r\t\x01\x1f /"); }));
static_assert(writes("[-9223372036854775808,18446744073709551615,0]", [](json_writer& w) {
    w.begin_array().integer(std::numeric_limits<std::int64_t>::min()).unsigned_integer(std::numeric_limits<std::uint64_t>::max()).value(0).end_array();
}));
#endif

std::string written(auto&& f)
{
    std::string out;
    json_writer w(out);
    f(w);
    return out;
}

TEST(JsonWriter, ValuesByTheirType)
{
    EXPECT_EQ(written([](json_writer& w) { w.begin_array().value(nullptr).value(true).value(false).value(std::int8_t{-5}).value(std::uint16_t{7}).value(2.5f).value(1.0).value("s").value(std::string("t")).value(std::string_view("u")).end_array(); }),
              R"([null,true,false,-5,7,2.5,1.0,"s","t","u"])");
}

TEST(JsonWriter, CommasInArraysAndObjectsAtAnyDepth)
{
    EXPECT_EQ(written([](json_writer& w) { w.begin_array().end_array(); }), "[]");
    EXPECT_EQ(written([](json_writer& w) { w.begin_object().end_object(); }), "{}");
    EXPECT_EQ(written([](json_writer& w) {
                  w.begin_object().key("a").begin_array().begin_array().value(1).value(2).end_array().begin_object().member("b", 3).end_object().end_array().member("c", 4).member("d", 5).end_object();
              }),
              R"({"a":[[1,2],{"b":3}],"c":4,"d":5})");
    std::string deep;
    json_writer w(deep);
    for (int i = 0; i != 300; ++i)
        w.begin_array();
    for (int i = 0; i != 300; ++i)
        w.end_array();
    EXPECT_EQ(deep, std::string(300, '[') + std::string(300, ']'));          // no stack of its own: any depth
}

TEST(JsonWriter, AppendsAndTakesRawJson)
{
    std::string out = "data: ";
    json_writer w(out);
    w.begin_object().key("inner").raw(R"({"x":1})").member("n", 2).end_object();
    EXPECT_EQ(out, R"(data: {"inner":{"x":1},"n":2})");
}

TEST(JsonWriter, StringsPassUtf8ThroughAndEscapeControls)
{
    EXPECT_EQ(written([](json_writer& w) { w.string("caf\xc3\xa9 \xe2\x82\xac \xf0\x9f\x98\x80"); }), "\"caf\xc3\xa9 \xe2\x82\xac \xf0\x9f\x98\x80\"");
    EXPECT_EQ(written([](json_writer& w) { w.string(std::string_view("a\0b", 3)); }), R"("a\u0000b")");
    EXPECT_EQ(written([](json_writer& w) { w.key("k\"\n").value(1); }), R"("k\"\n":1)");
    std::string body;
    json_escape(body, "\x7f");
    EXPECT_EQ(body, "\x7f");                                                    // only what JSON requires
}

TEST(JsonWriter, EveryDoubleReadsBackAsItself)
{
    std::uint64_t state = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i != 200000; ++i) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        const double d = std::bit_cast<double>(state);
        if (!std::isfinite(d))
            continue;
        const json_double_text text = json_double(d);
        ASSERT_EQ(std::strtod(std::string(text.view()).c_str(), nullptr), d) << text.view();
        ASSERT_LE(text.size, std::size_t{25});
    }
}

} // namespace
