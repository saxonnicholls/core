//
//  value_codec_conformance_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/interfaces/value_codec_conformance.hpp>: the kit passes the reference and names what is
//  wrong with a codec that breaks the contract.
//

#include <snicholls/core/interfaces/value_codec_conformance.hpp>
#include <snicholls/core/interfaces/value_codec_reference.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace snicholls;

namespace {

bool has(const std::vector<std::string>& failures, std::string_view part)
{
    return std::any_of(failures.begin(), failures.end(), [&](const std::string& f) { return f.find(part) != std::string::npos; });
}

const std::vector<int> numbers{0, 1, -1, 31337};
const std::vector<std::string> not_numbers{"", "abc", "12345"};

enum class fault { none, appends, forgets_the_sign, accepts_anything, wrong_view, encode_throws };

struct faulty_codec {
    fault f = fault::none;

    void encode(const int& value, std::string& out) const
    {
        if (f == fault::encode_throws)
            throw std::runtime_error("cannot encode");
        if (f != fault::appends)
            out.clear();
        const int written = f == fault::forgets_the_sign && value < 0 ? -value : value;
        out.append(raw_value_codec{}.view(written));
    }
    template <typename T>
    T decode(std::string_view bytes) const
    {
        if (f == fault::accepts_anything && bytes.size() != sizeof(T))
            return T{};
        return raw_value_codec{}.decode<T>(f == fault::appends ? bytes.substr(bytes.size() - std::min(bytes.size(), sizeof(T))) : bytes);
    }
};

struct faulty_viewing_codec : faulty_codec {
    std::string_view view(const int& value) const
    {
        static const int other = 99;
        return raw_value_codec{}.view(f == fault::wrong_view ? other : value);
    }
};

TEST(ValueCodecConformance, PassesTheReferenceAndAFaultlessCodec)
{
    EXPECT_TRUE(check_value_codec(raw_value_codec{}, numbers, not_numbers).empty());
    EXPECT_TRUE(check_value_codec(faulty_codec{}, numbers, not_numbers).empty());
    EXPECT_TRUE(check_value_codec(faulty_viewing_codec{}, numbers, not_numbers).empty());
    EXPECT_TRUE(check_value_codec(raw_value_codec{}, numbers).empty()) << "the bytes that are not values are optional";
    EXPECT_TRUE(check_value_codec(raw_value_codec{}, std::vector<int>{}).empty()) << "no values, no failures";
}

TEST(ValueCodecConformance, NamesAnEncodeThatAppends)
{
    const auto failures = check_value_codec(faulty_codec{fault::appends}, numbers);
    EXPECT_TRUE(has(failures, "value 0: encode replaces what the buffer held"));
    EXPECT_EQ(failures.size(), numbers.size());
}

TEST(ValueCodecConformance, NamesAValueThatDoesNotComeBack)
{
    const auto failures = check_value_codec(faulty_codec{fault::forgets_the_sign}, numbers);
    ASSERT_EQ(failures.size(), 1u);
    EXPECT_EQ(failures[0], "value 2: a value comes back from its own bytes");
}

TEST(ValueCodecConformance, NamesADecodeThatAcceptsBytesThatAreNotAValue)
{
    const auto failures = check_value_codec(faulty_codec{fault::accepts_anything}, numbers, not_numbers);
    ASSERT_EQ(failures.size(), 3u);
    EXPECT_EQ(failures[0], "bytes 0 (0 of them): decode throws for bytes that are not a value");
    EXPECT_TRUE(has(failures, "bytes 2 (5 of them)"));
}

TEST(ValueCodecConformance, NamesAViewThatIsNotTheEncodedBytes)
{
    faulty_viewing_codec codec;
    codec.f = fault::wrong_view;
    const auto failures = check_value_codec(codec, numbers);
    EXPECT_TRUE(has(failures, "value 0: view is the bytes encode writes"));
    EXPECT_EQ(failures.size(), numbers.size());
}

TEST(ValueCodecConformance, RecordsAnExceptionFromEncodeAsAFailure)
{
    const auto failures = check_value_codec(faulty_codec{fault::encode_throws}, numbers);
    ASSERT_EQ(failures.size(), numbers.size());
    EXPECT_EQ(failures[0], "value 0: encoding a value and decoding its own bytes does not throw (cannot encode)");
}

} // namespace
