//
//  value_codec_reference_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/interfaces/value_codec_reference.hpp>: raw_value_codec's bytes are the value's own, in
//  place; a value comes back; a wrong length throws.
//

#include <snicholls/core/interfaces/value_codec_reference.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

using namespace snicholls;

namespace {

struct quote {
    std::uint64_t sequence;
    std::uint32_t instrument;
    float size;
    double bid;
    double ask;
    bool operator==(const quote&) const = default;
};
static_assert(sizeof(quote) == 32);

static_assert(std::is_empty_v<raw_value_codec> && std::is_trivially_copyable_v<raw_value_codec>);
static_assert(noexcept(raw_value_codec{}.view(1)));
static_assert(!noexcept(raw_value_codec{}.decode<int>(std::string_view{})));

template <typename T>
concept viewable = requires(const raw_value_codec& c, const T& v) { c.view(v); };
template <typename T>
concept decodable = requires(const raw_value_codec& c, std::string_view b) { c.template decode<T>(b); };
struct no_default {
    explicit no_default(int) {}
    int v = 0;
};
static_assert(viewable<int> && viewable<quote> && viewable<std::array<double, 4>>);
static_assert(!viewable<std::string>, "a std::string's bytes are not its value");
static_assert(decodable<quote> && !decodable<std::string>);
static_assert(viewable<no_default> && !decodable<no_default>, "decode needs somewhere to put the value");

TEST(RawValueCodec, ViewIsTheValuesOwnBytesInPlace)
{
    const quote q{7, 42, 100.0F, 99.5, 100.5};
    const std::string_view bytes = raw_value_codec{}.view(q);
    EXPECT_EQ(static_cast<const void*>(bytes.data()), static_cast<const void*>(&q));
    EXPECT_EQ(bytes.size(), sizeof(quote));
}

TEST(RawValueCodec, EncodeReplacesTheBufferAndDecodeGivesTheValueBack)
{
    const raw_value_codec codec;
    const quote q{7, 42, 100.0F, 99.5, 100.5};
    std::string bytes = "what was here before";
    codec.encode(q, bytes);
    ASSERT_EQ(bytes.size(), sizeof(quote));
    EXPECT_EQ(std::memcmp(bytes.data(), &q, sizeof(quote)), 0);
    EXPECT_EQ(std::string_view(bytes), codec.view(q));
    EXPECT_EQ(codec.decode<quote>(bytes), q);

    std::string number;
    codec.encode(std::uint32_t{0x01020304}, number);
    EXPECT_EQ(codec.decode<std::uint32_t>(number), 0x01020304u);
    EXPECT_EQ((codec.decode<std::array<std::uint8_t, 4>>(number).size()), 4u) << "bytes are bytes: the type is the caller's";
    std::string one;
    codec.encode('x', one);
    EXPECT_EQ(one, "x");
}

TEST(RawValueCodec, DecodeNeedsNoAlignment)
{
    const raw_value_codec codec;
    const quote q{1, 2, 3.0F, 4.0, 5.0};
    std::string padded = "x";
    padded.append(codec.view(q));
    EXPECT_EQ(codec.decode<quote>(std::string_view(padded).substr(1)), q) << "the bytes are copied, wherever they start";
}

TEST(RawValueCodec, AWrongLengthThrowsAndSaysBothLengths)
{
    const raw_value_codec codec;
    EXPECT_THROW(static_cast<void>(codec.decode<quote>("")), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(codec.decode<quote>(std::string(sizeof(quote) - 1, 'x'))), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(codec.decode<quote>(std::string(sizeof(quote) + 1, 'x'))), std::invalid_argument);
    try {
        static_cast<void>(codec.decode<quote>("abc"));
        FAIL() << "three bytes are not a quote";
    } catch (const std::invalid_argument& e) {
        EXPECT_STREQ(e.what(), "raw_value_codec: 3 bytes is not a value of 32");
    }
}

} // namespace
