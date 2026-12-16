//
//  lcp_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

#include <snicholls/core/sequence/lcp.hpp>

#include <snicholls/core/sequence/suffix_array.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace sq = snicholls::sequence;

// ---- compile time ------------------------------------------------------------------------------------------------

constexpr bool banana_lcp()
{
    constexpr std::string_view t = "banana";
    std::array<unsigned, 6> sa{}, work{}, lcp{}, rank{}, plcp{}, from_plcp{};
    std::array<unsigned, 256> buckets{};
    if (!sq::sa_is(t, std::span<unsigned>(sa), std::span<unsigned>(buckets)).is_ok())
        return false;
    sq::kasai(t, std::span<const unsigned>(sa), std::span<unsigned>(lcp), std::span<unsigned>(rank));
    sq::plcp_phi(t, std::span<const unsigned>(sa), std::span<unsigned>(plcp));
    sq::lcp_from_plcp(std::span<const unsigned>(sa), std::span<const unsigned>(plcp), std::span<unsigned>(from_plcp));
    (void)work;
    // a, ana, anana, banana, na, nana
    return lcp == std::array<unsigned, 6>{0, 1, 3, 0, 0, 2} && from_plcp == lcp
        && plcp == std::array<unsigned, 6>{0, 3, 2, 1, 0, 0};
}
static_assert(banana_lcp());

static_assert(sq::lcp_of(std::string_view("banana"), 1, 3) == 3);
static_assert(sq::lcp_of(std::string_view("banana"), 0, 1) == 0);
static_assert(sq::lcp_of(std::string_view("aaa"), 0, 3) == 0);   // the empty suffix
static_assert(sq::lcp_of(std::string_view("abab"), 0, 2) == 2);
static_assert(noexcept(sq::lcp_of(std::string_view{}, 0, 0)));

// ---- helpers -----------------------------------------------------------------------------------------------------

template <typename T>
std::vector<std::uint32_t> suffix_array(const T& t, std::size_t sigma)
{
    const std::size_t n = std::ranges::size(sq::symbols(t));
    std::vector<std::uint32_t> sa(n), work(sq::sa_is_work_size(n, sigma));
    EXPECT_TRUE(sq::sa_is(t, sigma, std::span<std::uint32_t>(sa), std::span<std::uint32_t>(work)).is_ok());
    return sa;
}

template <typename T>
std::vector<std::uint32_t> naive_lcp(const T& t, const std::vector<std::uint32_t>& sa)
{
    std::vector<std::uint32_t> lcp(sa.size());
    for (std::size_t i = 1; i < sa.size(); ++i)
        lcp[i] = static_cast<std::uint32_t>(sq::lcp_of(t, sa[i - 1], sa[i]));
    return lcp;
}

template <typename T>
std::vector<std::uint32_t> by_kasai(const T& t, const std::vector<std::uint32_t>& sa)
{
    std::vector<std::uint32_t> lcp(sa.size()), rank(sa.size());
    sq::kasai(t, std::span<const std::uint32_t>(sa), std::span<std::uint32_t>(lcp), std::span<std::uint32_t>(rank));
    return lcp;
}

template <typename T>
std::vector<std::uint32_t> by_phi(const T& t, const std::vector<std::uint32_t>& sa)
{
    std::vector<std::uint32_t> plcp(sa.size()), lcp(sa.size());
    sq::plcp_phi(t, std::span<const std::uint32_t>(sa), std::span<std::uint32_t>(plcp));
    sq::lcp_from_plcp(std::span<const std::uint32_t>(sa), std::span<const std::uint32_t>(plcp),
                      std::span<std::uint32_t>(lcp));
    return lcp;
}

// ---- run time ----------------------------------------------------------------------------------------------------

TEST(SequenceLcp, KasaiAndPhiMatchTheNaiveComparisonOnRandomTexts)
{
    std::mt19937_64 g(11);
    for (std::uint32_t sigma : {1u, 2u, 4u, 26u})
        for (std::size_t n : {0u, 1u, 2u, 5u, 50u, 500u, 3000u}) {
            std::vector<std::uint8_t> t(n);
            for (auto& x : t)
                x = static_cast<std::uint8_t>(g() % sigma);
            const auto sa = suffix_array(t, 256);
            const auto expected = naive_lcp(t, sa);
            EXPECT_EQ(by_kasai(t, sa), expected) << "sigma " << sigma << " n " << n;
            EXPECT_EQ(by_phi(t, sa), expected) << "sigma " << sigma << " n " << n;
        }
}

TEST(SequenceLcp, RepetitiveTextsHaveLongCommonPrefixes)
{
    const std::string same(1000, 'a');
    const auto sa = suffix_array(same, 256);
    const auto lcp = by_kasai(same, sa);
    // sa is 999, 998, ..., 0: each suffix is the one before it plus an 'a'.
    for (std::size_t i = 1; i < lcp.size(); ++i)
        ASSERT_EQ(lcp[i], i);
    EXPECT_EQ(by_phi(same, sa), lcp);

    std::string periodic;
    for (int i = 0; i < 999; ++i)
        periodic += "abc"[i % 3];
    const auto psa = suffix_array(periodic, 256);
    EXPECT_EQ(by_kasai(periodic, psa), naive_lcp(periodic, psa));
    EXPECT_EQ(by_phi(periodic, psa), naive_lcp(periodic, psa));
}

TEST(SequenceLcp, TheLargestEntryIsTheLongestRepeat)
{
    const std::string_view t = "the cat sat on the mat; the cat ran";
    const auto sa = suffix_array(t, 256);
    const auto lcp = by_phi(t, sa);
    std::size_t best = 0, at = 0;
    for (std::size_t i = 1; i < lcp.size(); ++i)
        if (lcp[i] > best)
            best = lcp[i], at = sa[i];
    EXPECT_EQ(t.substr(at, best), "the cat ");
}

TEST(SequenceLcp, PlcpIsInTextOrder)
{
    const std::string_view t = "mississippi";
    const auto sa = suffix_array(t, 256);
    std::vector<std::uint32_t> plcp(t.size());
    sq::plcp_phi(t, std::span<const std::uint32_t>(sa), std::span<std::uint32_t>(plcp));
    for (std::size_t i = 0; i < sa.size(); ++i)
        EXPECT_EQ(plcp[sa[i]], i == 0 ? 0 : sq::lcp_of(t, sa[i - 1], sa[i]));
}

TEST(SequenceLcp, WorksOnTokenIds)
{
    const std::vector<std::uint16_t> tokens{500, 7, 500, 7, 500, 9};
    const auto sa = suffix_array(tokens, 65536);
    EXPECT_EQ(by_kasai(tokens, sa), naive_lcp(tokens, sa));
    EXPECT_EQ(sq::lcp_of(tokens, 0, 2), 3u);
}

} // namespace
