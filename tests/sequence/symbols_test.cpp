//
//  symbols_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

#include <snicholls/core/sequence/symbols.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <list>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

namespace sq = snicholls::sequence;

// ---- compile time ------------------------------------------------------------------------------------------------

static_assert(sq::symbol_sequence<std::string>);
static_assert(sq::symbol_sequence<std::string_view>);
static_assert(sq::symbol_sequence<const char*>);
static_assert(sq::symbol_sequence<char[6]>);
static_assert(sq::symbol_sequence<std::u16string>);
static_assert(sq::symbol_sequence<std::vector<std::uint16_t>>);
static_assert(sq::symbol_sequence<std::span<const std::uint32_t>>);
static_assert(sq::symbol_sequence<std::array<std::uint8_t, 4>>);
static_assert(sq::symbol_range<std::vector<std::uint64_t>>);
static_assert(!sq::symbol_range<std::string>);   // a string goes by the string rules
static_assert(!sq::symbol_sequence<std::vector<bool>>);
static_assert(!sq::symbol_sequence<std::vector<double>>);
static_assert(!sq::symbol_sequence<std::list<char>>);   // not random access
static_assert(!sq::symbol_sequence<int>);

static_assert(sq::default_alphabet_v<char> == 256);
static_assert(sq::default_alphabet_v<std::uint16_t> == 65536);
static_assert(sq::default_alphabet_v<char16_t> == 65536);
static_assert(sq::default_alphabet_v<std::uint32_t> == 0);
static_assert(sq::default_alphabet_v<std::int64_t> == 0);

static_assert(std::is_same_v<sq::symbol_t<std::string>, unsigned char>);
static_assert(std::is_same_v<sq::symbol_t<std::vector<std::int16_t>>, std::uint16_t>);
static_assert(std::is_same_v<sq::symbol_t<const char*>, unsigned char>);

// A literal's NUL is not a symbol.
static_assert(std::ranges::size(sq::symbols("abc")) == 3);
static_assert(sq::symbol_at(sq::symbols("abc"), 2) == 'c');
static_assert(sq::symbol_at(sq::symbols("\xff"), 0) == 255);   // never negative
static_assert(noexcept(sq::symbols(std::string_view{})));

constexpr bool reads_a_range()
{
    const std::array<std::int8_t, 3> a{-1, 0, 5};
    const auto v = sq::symbols(a);
    return std::ranges::size(v) == 3 && sq::symbol_at(v, 0) == 255 && sq::symbol_at(v, 2) == 5;
}
static_assert(reads_a_range());

// ---- run time ----------------------------------------------------------------------------------------------------

TEST(SequenceSymbols, AStringIsAViewOfItsCharacters)
{
    const std::string s = "genome";
    const auto v = sq::symbols(s);
    EXPECT_EQ(v.data(), s.data());   // no copy
    EXPECT_EQ(std::ranges::size(v), 6u);
    EXPECT_EQ(sq::symbol_at(v, 0), 'g');
    const char* p = "acgt";
    EXPECT_EQ(std::ranges::size(sq::symbols(p)), 4u);
    const char* null = nullptr;
    EXPECT_EQ(std::ranges::size(sq::symbols(null)), 0u);   // a null C string is the empty string
}

TEST(SequenceSymbols, ARangeIsAViewOfItsElements)
{
    std::vector<std::uint16_t> tokens{1000, 2, 65535};
    const auto v = sq::symbols(tokens);
    EXPECT_EQ(std::ranges::size(v), 3u);
    EXPECT_EQ(sq::symbol_at(v, 2), 65535u);
    tokens[0] = 7;
    EXPECT_EQ(sq::symbol_at(v, 0), 7u);   // a view: no copy
}

} // namespace
