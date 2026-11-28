//
//  option_kind_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/finance/option_kind.hpp>: the enumerations' values and size, and that option_pricing.hpp
//  still names them.
//

#include <snicholls/core/finance/option_kind.hpp>

#include <snicholls/core/finance/option_pricing.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <type_traits>

namespace {

namespace finance = snicholls::finance;

static_assert(sizeof(finance::option_kind) == 1 && sizeof(finance::exercise_style) == 1);
static_assert(static_cast<std::uint8_t>(finance::option_kind::call) == 0 && static_cast<std::uint8_t>(finance::option_kind::put) == 1);
static_assert(static_cast<std::uint8_t>(finance::exercise_style::european) == 0 && static_cast<std::uint8_t>(finance::exercise_style::american) == 1);
static_assert(std::is_same_v<decltype(finance::vanilla_option<>{}.kind), finance::option_kind>);

TEST(FinanceOptionKind, TheDefaultOptionIsACall)
{
    EXPECT_EQ(finance::vanilla_option<>{}.kind, finance::option_kind::call);
    EXPECT_NE(finance::option_kind::call, finance::option_kind::put);
}

} // namespace
