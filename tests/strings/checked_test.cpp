//
//  checked_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/strings/checked.hpp>: checked_text_fn over a writer of the test's own (digits only,
//  doubled), every output's refusal, nothing written on an error, into<N> and fixed_v at compile time.
//

#include <snicholls/core/strings/checked.hpp>

#include <snicholls/core/strings/inplace.hpp>

#include <gtest/gtest.h>

#include <string>
#include <string_view>

namespace {
namespace strings = snicholls::strings;
using strings::text_errc;
using strings::text_error;

struct digits_twice {
    static constexpr snicholls::result<void, text_error> check(std::string_view in) noexcept
    {
        for (std::size_t i = 0; i < in.size(); ++i)
            if (in[i] < '0' || in[i] > '9')
                return snicholls::err(text_error{text_errc::not_allowed, i});
        return snicholls::ok();
    }
    template <class Put>
    static constexpr void write(std::string_view in, Put& put) noexcept(noexcept(put('a')))
    {
        for (const char c : in) {
            put(c);
            put(c);
        }
    }
};
constexpr strings::checked_text_fn<digits_twice> twice{};

static_assert(strings::checked_writer<digits_twice>);
static_assert(twice.check("123").is_ok() && twice.check("12a").unwrap_err() == text_error{text_errc::not_allowed, 2});
static_assert(twice("12").unwrap() == "1122" && twice("x").is_err());
static_assert(twice.size("123").unwrap() == 6 && twice.size("1x").unwrap_err().offset == 1);
static_assert(twice.exact_size("12") == 4);
static_assert(strings::fixed_v<twice, "42"> == "4422");
static_assert(strings::into<4>(twice, "12").unwrap() == "1122");
static_assert(strings::into<3>(twice, "12").unwrap_err() == text_error{text_errc::too_long, 3});
static_assert(strings::into<8>(twice, "1-").unwrap_err().code == text_errc::not_allowed);
static_assert(noexcept(twice.check("1")) && noexcept(twice.size("1")) && !noexcept(twice("1")));

TEST(StringsChecked, NothingIsWrittenOnAnError)
{
    std::string out;
    const auto r = twice.write([&out](char c) { out += c; }, std::string("12x"));
    EXPECT_TRUE(r.is_err());
    EXPECT_EQ(out, "");
    EXPECT_TRUE(twice.write([&out](char c) { out += c; }, std::string_view("7")).is_ok());
    EXPECT_EQ(out, "77");
    EXPECT_THROW(static_cast<void>(twice.exact_size("x")), std::logic_error);
}

} // namespace
