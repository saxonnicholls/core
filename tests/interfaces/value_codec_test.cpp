//
//  value_codec_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/interfaces/value_codec.hpp>: the kit passes on the reference in every form, the adapter
//  forwards both operations, and the wrapper owns, moves and says when it is empty.
//

#include <snicholls/core/interfaces/value_codec.hpp>
#include <snicholls/core/interfaces/value_codec_conformance.hpp>
#include <snicholls/core/interfaces/value_codec_reference.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

using namespace snicholls;

namespace {

struct quote {
    std::uint64_t sequence;
    double bid;
    double ask;
    bool operator==(const quote&) const = default;
};

static_assert(std::is_abstract_v<value_codec_interface<quote>> && std::has_virtual_destructor_v<value_codec_interface<quote>>);
static_assert(std::is_same_v<value_codec_interface<quote>::value_type, quote>);
static_assert(std::is_move_constructible_v<any_value_codec<quote>> && !std::is_copy_constructible_v<any_value_codec<quote>>);

const std::vector<quote> quotes{{1, 99.5, 100.5}, {0, 0.0, 0.0}, {~std::uint64_t{0}, -1.0, 1e300}};
const std::vector<std::string> not_quotes{"", "short", std::string(sizeof(quote) + 1, 'x')};

std::string all(const std::vector<std::string>& failures)
{
    std::string text;
    for (const std::string& f : failures)
        text += f + "\n";
    return text;
}

TEST(ValueCodecInterface, TheKitPassesInEveryForm)
{
    const raw_value_codec model;
    const auto direct = check_value_codec(model, quotes, not_quotes);
    EXPECT_TRUE(direct.empty()) << all(direct);

    const value_codec_adapter<quote, raw_value_codec> owned;
    const value_codec_interface<quote>& virtual_form = owned;
    const auto through = check_value_codec(virtual_form, quotes, not_quotes);
    EXPECT_TRUE(through.empty()) << all(through);

    const value_codec_adapter<quote, const raw_value_codec&> view(model);
    const auto viewed = check_value_codec(view, quotes, not_quotes);
    EXPECT_TRUE(viewed.empty()) << all(viewed);

    const any_value_codec<quote> value = any_value_codec<quote>::of(raw_value_codec{});
    const auto wrapped = check_value_codec(value, quotes, not_quotes);
    EXPECT_TRUE(wrapped.empty()) << all(wrapped);
}

// A codec that counts its calls, to see the adapter forward them
struct counting_codec {
    mutable int encodes = 0;
    mutable int decodes = 0;
    template <typename T>
    void encode(const T& value, std::string& out) const
    {
        ++encodes;
        raw_value_codec{}.encode(value, out);
    }
    template <typename T>
    T decode(std::string_view bytes) const
    {
        ++decodes;
        return raw_value_codec{}.decode<T>(bytes);
    }
};

TEST(ValueCodecInterface, TheAdapterForwardsBothOperations)
{
    counting_codec model;
    value_codec_adapter<int, counting_codec&> view(model);
    const value_codec_interface<int>& codec = view;
    std::string bytes = "stale";
    codec.encode(31337, bytes);
    EXPECT_EQ(bytes.size(), sizeof(int));
    EXPECT_EQ(codec.decode_bytes(bytes), 31337);
    EXPECT_EQ(codec.decode<int>(bytes), 31337);
    EXPECT_EQ(codec.decode(bytes), 31337);
    EXPECT_EQ(model.encodes, 1);
    EXPECT_EQ(model.decodes, 3);
    EXPECT_EQ(&view.implementation(), &model);
    EXPECT_EQ(&std::as_const(view).implementation(), &model);
    EXPECT_THROW(static_cast<void>(codec.decode_bytes("x")), std::invalid_argument);
}

TEST(ValueCodecInterface, TheWrapperOwnsMovesAndSaysWhenItIsEmpty)
{
    any_value_codec<int> none;
    EXPECT_FALSE(static_cast<bool>(none));
    any_value_codec<int> codec(std::make_unique<value_codec_adapter<int, raw_value_codec>>());
    ASSERT_TRUE(static_cast<bool>(codec));
    std::string bytes;
    codec.encode(7, bytes);
    EXPECT_EQ(codec.decode<int>(bytes), 7);
    EXPECT_EQ(codec.get().decode_bytes(bytes), 7);

    any_value_codec<int> moved = std::move(codec);
    EXPECT_FALSE(static_cast<bool>(codec));   // NOLINT(bugprone-use-after-move): the moved-from state is the test
    EXPECT_EQ(moved.decode<int>(bytes), 7);
    none = std::move(moved);
    EXPECT_TRUE(static_cast<bool>(none));
    EXPECT_THROW(static_cast<void>(none.decode<int>("")), std::invalid_argument);
}

} // namespace
