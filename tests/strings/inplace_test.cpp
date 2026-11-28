//
//  inplace_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/strings/inplace.hpp>: into<N> over a writer of the test's own and over the strings/
//  transformations, the too_long refusal at the boundary, and the same bytes as the std::string form.
//

#include <snicholls/core/strings/inplace.hpp>

#include <snicholls/core/strings/case.hpp>

#include <gtest/gtest.h>

#include <string>
#include <string_view>

namespace {
namespace strings = snicholls::strings;
using snicholls::inplace_string;
using snicholls::inplace_string_errc;

struct twice_writer {
    template <class Put>
    static constexpr void write(std::string_view in, Put& put, std::string_view suffix = "") noexcept(noexcept(put('a')))
    {
        for (const char c : in) {
            put(c);
            put(c);
        }
        for (const char c : suffix) put(c);
    }
};
constexpr strings::text_fn<twice_writer> twice{};

static_assert(strings::into<4>(twice, "ab").unwrap() == "aabb");                   // exactly full
static_assert(strings::into<4>(twice, "ab", "!").unwrap_err() == inplace_string_errc::too_long);   // refused, never cut
static_assert(strings::into<1>(twice, "").unwrap().empty());
static_assert(noexcept(strings::into<8>(twice, "x")));
static_assert(strings::into<16>(strings::snake_case, "clientOrderId").unwrap() == "client_order_id");
static_assert(strings::fixed_v<strings::snake_case, "clientOrderId"> ==
              strings::fixed_from_v<strings::into<16>(strings::snake_case, "clientOrderId").unwrap()>);

TEST(StringsInplace, TheSameBytesAsTheStdStringForm)
{
    const std::string name = "XMLHttpRequest2Id";
    const auto r = strings::into<32>(strings::kebab_case, name);
    ASSERT_TRUE(r.is_ok());
    EXPECT_EQ(std::string(r.unwrap().view()), strings::kebab_case(name));
    EXPECT_TRUE(strings::into<3>(strings::kebab_case, name).is_err());
}

} // namespace
