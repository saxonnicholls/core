//
//  json_value_codec_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/json/json_value_codec.hpp>: every type in its table there and back, the bytes written, big
//

//  integers as strings, what is refused, and core's codec kit.

#include <snicholls/core/json/json_value_codec.hpp>

#include <snicholls/core/concepts/value_codec.hpp>
#include <snicholls/core/containers/inplace_string.hpp>
#include <snicholls/core/interfaces/value_codec_conformance.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace codec_test {

struct leg {
    double price = 0;
    std::int64_t quantity = 0;
    bool operator==(const leg&) const = default;
};
enum class side : std::uint8_t { buy, sell };
struct quote {
    std::string symbol;
    double bid = 0, ask = 0;
    std::uint64_t sequence = 0;
    side way = side::buy;
    std::vector<leg> legs;
    std::optional<int> lot;
    snicholls::inplace_string<8> venue{};
    std::array<float, 2> range{};
    bool live = false;
    bool operator==(const quote&) const = default;
};

} // namespace codec_test

template <>
inline constexpr std::array<std::string_view, 10> snicholls::json_member_names<codec_test::quote> = {
    "symbol", "bid", "ask", "sequence", "way", "legs", "lot", "venue", "range", "live"};

namespace {

using namespace snicholls;
using codec_test::leg;
using codec_test::quote;
using codec_test::side;

static_assert(value_codec<json_value_codec, quote> && value_codec<json_value_codec, int> && value_codec<json_value_codec, std::string>);

const quote sample{"AUDUSD", 0.6512, 0.6514, 9007199254740993ull, side::sell, {{1.5, -3}, {2.0, 4}}, std::nullopt, "XASX", {0.5f, 2.0f}, true};

TEST(JsonValueCodec, AStructWithNamesIsAnObjectAndOneWithoutIsAnArray)
{
    const json_value_codec codec;
    std::string out = "what it held is gone";
    codec.encode(sample, out);
    EXPECT_EQ(out, R"({"symbol":"AUDUSD","bid":0.6512,"ask":0.6514,"sequence":9007199254740993,"way":1,"legs":[[1.5,-3],[2.0,4]],"lot":null,"venue":"XASX","range":[0.5,2.0],"live":true})");
    EXPECT_EQ(codec.decode<quote>(out), sample);
    codec.encode(leg{2.5, 7}, out);
    EXPECT_EQ(out, "[2.5,7]");
    EXPECT_EQ(codec.decode<leg>(out), (leg{2.5, 7}));
}

TEST(JsonValueCodec, ScalarsListsAndOptionals)
{
    const json_value_codec codec;
    std::string out;
    codec.encode(-5, out);
    EXPECT_EQ(out, "-5");
    EXPECT_EQ(codec.decode<int>(out), -5);
    codec.encode(std::string("a\"b"), out);
    EXPECT_EQ(out, R"("a\"b")");
    EXPECT_EQ(codec.decode<std::string>(out), "a\"b");
    codec.encode(std::vector<std::optional<double>>{1.0, std::nullopt, 2.5}, out);
    EXPECT_EQ(out, "[1.0,null,2.5]");
    EXPECT_EQ(codec.decode<std::vector<std::optional<double>>>(out), (std::vector<std::optional<double>>{1.0, std::nullopt, 2.5}));
    codec.encode(side::sell, out);
    EXPECT_EQ(out, "1");
    EXPECT_EQ(codec.decode<side>(out), side::sell);
    codec.encode(true, out);
    EXPECT_TRUE(codec.decode<bool>(out));
    EXPECT_EQ(codec.decode<double>("3"), 3.0);                                      // a double from an integer
}

TEST(JsonValueCodec, BigIntegersAsStringsForABrowser)
{
    const json_value_codec browser(json_codec_options{.big_integers_as_strings = true});
    std::string out;
    browser.encode(sample, out);
    EXPECT_NE(out.find(R"("sequence":"9007199254740993")"), std::string::npos);
    EXPECT_EQ(browser.decode<quote>(out), sample);                                  // read back from the string
    browser.encode(std::vector<std::int64_t>{9007199254740992, 9007199254740993, -9007199254740993, 5}, out);
    EXPECT_EQ(out, R"([9007199254740992,"9007199254740993","-9007199254740993",5])");
    EXPECT_EQ(json_value_codec().decode<std::int64_t>(R"("12")"), 12);              // either codec reads either form
}

TEST(JsonValueCodec, WhatIsNotThatTypeIsRefused)
{
    const json_value_codec codec;
    EXPECT_THROW((void)codec.decode<quote>("{"), json_parse_error);
    EXPECT_THROW((void)codec.decode<quote>(R"({"symbol":"x"})"), json_access_error);            // members missing
    EXPECT_THROW((void)codec.decode<quote>("[1,2]"), json_access_error);                        // not an object
    EXPECT_THROW((void)codec.decode<leg>("[1]"), json_access_error);                            // too short
    EXPECT_THROW((void)codec.decode<leg>(R"({"price":1,"quantity":2})"), json_access_error);    // it has no names
    EXPECT_THROW((void)codec.decode<int>("1.5"), json_access_error);
    EXPECT_THROW((void)codec.decode<std::uint8_t>("300"), json_access_error);
    EXPECT_THROW((void)codec.decode<std::string>("1"), json_access_error);
    EXPECT_THROW((void)codec.decode<std::vector<int>>("{}"), json_access_error);
    EXPECT_THROW((void)(codec.decode<std::array<int, 2>>("[1,2,3]")), json_access_error);
    EXPECT_THROW((void)codec.decode<inplace_string<4>>(R"("too long")"), json_access_error);
    std::string out;
    codec.encode(sample, out);
    out.insert(1, R"("extra":[1,2],)");                                                          // a member the struct has not: ignored
    EXPECT_EQ(codec.decode<quote>(out), sample);
}

TEST(JsonValueCodec, PassesTheCodecKit)
{
    const auto failures = check_value_codec(json_value_codec(), std::vector<quote>{sample, quote{}}, {"not json", "[]", "{}"});
    for (const std::string& f : failures)
        ADD_FAILURE() << f;
}

TEST(JsonValueCodec, WritesIntoALargerDocument)
{
    std::string out;
    json_writer w(out);
    w.begin_object().member("op", "upsert").key("row");
    json_value_codec().write(w, leg{1.5, 2});
    w.end_object();
    EXPECT_EQ(out, R"({"op":"upsert","row":[1.5,2]})");
    leg read{};
    json_value_codec().read(basic_json_value::parse(out).at("row"), read);
    EXPECT_EQ(read, (leg{1.5, 2}));
}

} // namespace
