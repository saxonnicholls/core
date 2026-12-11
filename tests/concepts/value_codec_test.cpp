//
//  value_codec_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/concepts/value_codec.hpp>: the concepts on the models and the non-models, at compile
//  time, and a codec of another shape (text) that fits the contract as it is.
//

#include <snicholls/core/concepts/value_codec.hpp>
#include <snicholls/core/interfaces/value_codec.hpp>
#include <snicholls/core/interfaces/value_codec_reference.hpp>

#include <gtest/gtest.h>

#include <charconv>
#include <stdexcept>
#include <string>
#include <string_view>

using namespace snicholls;

namespace {

struct quote {
    unsigned sequence;
    double bid;
    double ask;
};

template <typename C, typename T>
constexpr bool codec = value_codec<C, T> && is_value_codec_v<C, T>;
template <typename C, typename T>
constexpr bool viewing = viewing_value_codec<C, T> && is_viewing_value_codec_v<C, T>;
template <typename C, typename T>
constexpr bool neither = !value_codec<C, T> && !is_value_codec_v<C, T> && !viewing_value_codec<C, T> && !is_viewing_value_codec_v<C, T>;

static_assert(codec<raw_value_codec, int> && viewing<raw_value_codec, int>);
static_assert(codec<raw_value_codec, quote> && viewing<raw_value_codec, quote>);
static_assert(neither<raw_value_codec, std::string>, "not trivially copyable");
static_assert(codec<value_codec_interface<int>, int> && !viewing_value_codec<value_codec_interface<int>, int>);
static_assert(codec<value_codec_adapter<int, raw_value_codec>, int> && codec<value_codec_adapter<quote, raw_value_codec&>, quote>);
static_assert(codec<any_value_codec<quote>, quote> && neither<any_value_codec<quote>, int>);

// A codec of another shape: decimal text. It has no view.
struct decimal_text_codec {
    template <typename T>
    void encode(const T& value, std::string& out) const
    {
        out = std::to_string(value);
    }
    template <typename T>
    T decode(std::string_view bytes) const
    {
        T value{};
        const auto [end, error] = std::from_chars(bytes.data(), bytes.data() + bytes.size(), value);
        if (error != std::errc{} || end != bytes.data() + bytes.size())
            throw std::invalid_argument("not a number");
        return value;
    }
};
static_assert(codec<decimal_text_codec, int> && !viewing_value_codec<decimal_text_codec, int>);

struct no_decode {
    template <typename T>
    void encode(const T&, std::string&) const;
};
struct no_encode {
    template <typename T>
    T decode(std::string_view) const;
};
struct decode_returns_another_type {
    template <typename T>
    void encode(const T&, std::string&) const;
    template <typename T>
    long decode(std::string_view) const;
};
struct encode_is_not_const {
    template <typename T>
    void encode(const T&, std::string&);
    template <typename T>
    T decode(std::string_view) const;
};
struct encode_returns_its_bytes {   // not "replaces out": another contract
    template <typename T>
    std::string encode(const T&) const;
    template <typename T>
    T decode(std::string_view) const;
};
struct view_is_not_bytes {
    template <typename T>
    void encode(const T&, std::string&) const;
    template <typename T>
    T decode(std::string_view) const;
    template <typename T>
    int view(const T&) const;
};
static_assert(neither<no_decode, int>);
static_assert(neither<no_encode, int>);
static_assert(neither<decode_returns_another_type, int>);
static_assert(neither<encode_is_not_const, int>);
static_assert(neither<encode_returns_its_bytes, int>);
static_assert(codec<view_is_not_bytes, int> && !viewing_value_codec<view_is_not_bytes, int>);
static_assert(neither<int, int>);

// Generic code over the concept
template <typename T, value_codec<T> Codec>
T there_and_back(const Codec& codec, const T& value)
{
    std::string bytes = "stale";
    codec.encode(value, bytes);
    return codec.template decode<T>(bytes);
}

TEST(ValueCodecConcept, CodecsOfDifferentShapesServeTheSameCode)
{
    EXPECT_EQ(there_and_back(raw_value_codec{}, 42), 42);
    EXPECT_EQ(there_and_back(decimal_text_codec{}, 42), 42);
    EXPECT_EQ(there_and_back(decimal_text_codec{}, -7L), -7L);
    std::string text;
    decimal_text_codec{}.encode(31337, text);
    EXPECT_EQ(text, "31337");
    EXPECT_THROW(static_cast<void>(decimal_text_codec{}.decode<int>("12x")), std::invalid_argument);
}

} // namespace
