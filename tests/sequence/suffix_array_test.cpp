//
//  suffix_array_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

#include <snicholls/core/sequence/suffix_array.hpp>

#include <gtest/gtest.h>

#include <algorithm>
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

template <std::size_t N>
constexpr bool sorts_at_compile_time(std::string_view text, std::array<unsigned, N> expected)
{
    std::array<unsigned, N> sa{};
    std::array<unsigned, 256> work{};
    const auto r = sq::sa_is(text, std::span<unsigned>(sa), std::span<unsigned>(work));
    std::array<unsigned, N> naive{};
    sq::naive_suffix_array(text, std::span<unsigned>(naive));
    return r.is_ok() && sa == expected && naive == expected;
}
static_assert(sorts_at_compile_time<6>("banana", {5, 3, 1, 0, 4, 2}));
static_assert(sorts_at_compile_time<11>("mississippi", {10, 7, 4, 1, 0, 9, 8, 6, 3, 5, 2}));
static_assert(sorts_at_compile_time<1>("a", {0}));
static_assert(sorts_at_compile_time<5>("aaaaa", {4, 3, 2, 1, 0}));

constexpr bool empty_text_sorts()
{
    std::array<unsigned, 1> sa{7};
    std::array<unsigned, 1> work{};
    return sq::sa_is(std::string_view{}, std::span<unsigned>(sa), std::span<unsigned>(work)).is_ok() && sa[0] == 7;
}
static_assert(empty_text_sorts());

// Two levels of recursion at compile time: a period-two text whose LMS substrings repeat.
constexpr bool recursion_at_compile_time()
{
    constexpr std::string_view text = "abcabcabdabcabcabdabcabcabe";
    std::array<unsigned, text.size()> sa{}, naive{};
    std::array<unsigned, 256> work{};
    sq::naive_suffix_array(text, std::span<unsigned>(naive));
    return sq::sa_is(text, std::span<unsigned>(sa), std::span<unsigned>(work)).is_ok() && sa == naive;
}
static_assert(recursion_at_compile_time());

static_assert(sq::max_text_v<std::uint32_t> == 0x7fffffffu);
static_assert(sq::empty_v<std::uint16_t> == 0xffffu);
static_assert(sq::sa_is_work_size(0, 256) == 0);
static_assert(sq::sa_is_work_size(100, 256) == 256);
static_assert(sq::sa_is_work_size(1'000'000, 4) == 4 + 1'000'000 / 64 + 1024);
static_assert(sq::sa_is_work_size(1000, 4) == 500);
static_assert(sq::sa_is_work_bound(1000, 4) == 500 && sq::sa_is_work_bound(10, 256) == 256);
static_assert(noexcept(sq::sa_is(std::string_view{}, std::span<unsigned>{}, std::span<unsigned>{})));

// ---- helpers -----------------------------------------------------------------------------------------------------

template <typename Index = std::uint32_t, typename T>
std::vector<Index> by_sa_is(const T& text, std::size_t sigma, std::size_t work_size)
{
    const std::size_t n = std::ranges::size(sq::symbols(text));
    std::vector<Index> sa(n), work(work_size);
    const auto r = sq::sa_is(text, sigma, std::span<Index>(sa), std::span<Index>(work));
    EXPECT_TRUE(r.is_ok());
    return sa;
}

template <typename Index = std::uint32_t, typename T>
std::vector<Index> by_naive(const T& text)
{
    std::vector<Index> sa(std::ranges::size(sq::symbols(text)));
    sq::naive_suffix_array(text, std::span<Index>(sa));
    return sa;
}

std::vector<std::uint32_t> random_text(std::mt19937_64& g, std::size_t n, std::uint32_t sigma, int shape)
{
    std::vector<std::uint32_t> t(n);
    for (std::size_t i = 0; i < n; ++i) {
        switch (shape) {
        case 0: t[i] = static_cast<std::uint32_t>(g() % sigma); break;                                   // uniform
        case 1: t[i] = i % 3 == 0 ? 0 : static_cast<std::uint32_t>(g() % sigma); break;                 // a symbol every third place
        case 2: t[i] = i % 2 ? sigma - 1 : static_cast<std::uint32_t>(g() % sigma); break;              // period two
        default: t[i] = g() % 7 == 0 ? static_cast<std::uint32_t>(g() % sigma) : (i ? t[i - 1] : 0);    // long runs
        }
    }
    return t;
}

std::string fibonacci(std::size_t n)
{
    std::string a = "a", b = "ab";
    while (b.size() < n) {
        std::string c = b + a;
        a = std::move(b);
        b = std::move(c);
    }
    return b.substr(0, n);
}

// ---- run time ----------------------------------------------------------------------------------------------------

TEST(SequenceSuffixArray, MatchesTheNaiveSortOnRandomTexts)
{
    std::mt19937_64 g(1);
    for (std::uint32_t sigma : {1u, 2u, 3u, 4u, 26u, 200u})
        for (std::size_t n = 0; n < 160; ++n)
            for (int shape = 0; shape < 4; ++shape) {
                const auto t = random_text(g, n, sigma, shape);
                ASSERT_EQ(by_sa_is(t, sigma, sq::sa_is_work_size(n, sigma)), by_naive(t))
                    << "sigma " << sigma << " n " << n << " shape " << shape;
            }
}

TEST(SequenceSuffixArray, MatchesTheNaiveSortOnAdversarialTexts)
{
    for (std::size_t n : {1u, 2u, 3u, 100u, 2000u}) {
        const std::string same(n, 'x');
        EXPECT_EQ(by_sa_is(same, 256, 256), by_naive(same));
        std::string periodic;
        for (std::size_t i = 0; i < n; ++i)
            periodic += "abaab"[i % 5];
        EXPECT_EQ(by_sa_is(periodic, 256, 256), by_naive(periodic));
        const std::string fib = fibonacci(n);
        EXPECT_EQ(by_sa_is(fib, 256, 256), by_naive(fib));
    }
}

TEST(SequenceSuffixArray, TakesEveryKindOfText)
{
    const std::string s = "abracadabra";
    const auto expected = by_naive(s);
    EXPECT_EQ(by_naive(std::string_view(s)), expected);
    EXPECT_EQ(by_sa_is(s.c_str(), 256, 256), expected);   // a C string: one strlen
    EXPECT_EQ(by_sa_is("abracadabra", 256, 256), expected); // a literal: its NUL is not a symbol
    const std::vector<std::uint16_t> tokens(s.begin(), s.end());
    EXPECT_EQ(by_sa_is(tokens, 256, 256), expected);
    const std::vector<std::uint8_t> bytes(s.begin(), s.end());
    EXPECT_EQ(by_sa_is(bytes, 256, 256), expected);
    const std::string high = "\xff\x01\x80";                // chars read as unsigned: 0x01 < 0x80 < 0xff
    EXPECT_EQ(by_sa_is(high, 256, 256), (std::vector<std::uint32_t>{1, 2, 0}));
}

TEST(SequenceSuffixArray, SixtyFourBitAndSixteenBitIndexesAgree)
{
    std::mt19937_64 g(2);
    const auto t = random_text(g, 3000, 4, 0);
    const auto narrow = by_sa_is<std::uint16_t>(t, 4, sq::sa_is_work_size(3000, 4));
    const auto wide = by_sa_is<std::uint64_t>(t, 4, sq::sa_is_work_size(3000, 4));
    ASSERT_EQ(narrow.size(), wide.size());
    EXPECT_TRUE(std::equal(narrow.begin(), narrow.end(), wide.begin()));
    EXPECT_EQ(wide, by_naive<std::uint64_t>(t));
}

TEST(SequenceSuffixArray, UsesFreeSpacePastTheText)
{
    std::mt19937_64 g(3);
    const auto t = random_text(g, 5000, 200, 2);
    std::vector<std::uint32_t> sa(5000 + 5000), work(200);
    ASSERT_TRUE(sq::sa_is(t, 200, std::span<std::uint32_t>(sa), std::span<std::uint32_t>(work)).is_ok());
    sa.resize(5000);
    EXPECT_EQ(sa, by_naive(t));
}

TEST(SequenceSuffixArray, BoundedWorkNeverRunsShort)
{
    std::mt19937_64 g(4);
    for (std::size_t n : {10u, 100u, 1000u, 5000u})
        for (int shape = 0; shape < 4; ++shape) {
            const auto t = random_text(g, n, 256, shape);
            std::vector<std::uint32_t> sa(n), work(sq::sa_is_work_bound(n, 256));
            ASSERT_TRUE(sq::sa_is(t, 256, std::span<std::uint32_t>(sa), std::span<std::uint32_t>(work)).is_ok());
            EXPECT_EQ(sa, by_naive(t));
        }
}

TEST(SequenceSuffixArray, ReportsErrors)
{
    std::vector<std::uint32_t> sa(4), work(256), small(1);
    const std::string_view t = "abcde";
    EXPECT_EQ(sq::sa_is(t, std::span<std::uint32_t>(sa), std::span<std::uint32_t>(work)).unwrap_err(),
              sq::suffix_array_error::short_output);
    sa.resize(5);
    EXPECT_EQ(sq::sa_is(t, std::span<std::uint32_t>(sa), std::span<std::uint32_t>(small)).unwrap_err(),
              sq::suffix_array_error::short_work);
    EXPECT_EQ(sq::sa_is(t, 100, std::span<std::uint32_t>(sa), std::span<std::uint32_t>(work)).unwrap_err(),
              sq::suffix_array_error::symbol_out_of_range);   // 'a' is 97, 'e' 101
    // An 8-bit index sorts at most 127 symbols.
    const std::string long_text(128, 'a');
    std::vector<std::uint8_t> sa8(128), work8(256);
    EXPECT_EQ(sq::sa_is(long_text, std::span<std::uint8_t>(sa8), std::span<std::uint8_t>(work8)).unwrap_err(),
              sq::suffix_array_error::text_too_long);
    EXPECT_TRUE(sq::sa_is(long_text.substr(0, 127), std::span<std::uint8_t>(sa8), std::span<std::uint8_t>(work8))
                    .is_ok());
}

TEST(SequenceSuffixArray, ShortWorkOnAnAdversarialTextBelowTheBound)
{
    // Period two over many symbols: every other position is LMS and nearly every LMS substring distinct, so the
    // level below needs counters for almost half the text and the space inside sa is short.
    std::vector<std::uint32_t> t;
    for (std::uint32_t i = 0; i < 400; ++i) {
        t.push_back(0);
        t.push_back(1 + (i % 150));
    }
    std::vector<std::uint32_t> sa(t.size()), work(151);
    const auto r = sq::sa_is(t, 151, std::span<std::uint32_t>(sa), std::span<std::uint32_t>(work));
    if (!r.is_ok()) {
        EXPECT_EQ(r.unwrap_err(), sq::suffix_array_error::short_work);
    }
    work.resize(sq::sa_is_work_bound(t.size(), 151));
    ASSERT_TRUE(sq::sa_is(t, 151, std::span<std::uint32_t>(sa), std::span<std::uint32_t>(work)).is_ok());
    EXPECT_EQ(sa, by_naive(t));
}

// The final induced sort run as a parallel driver would: rounds of a block, each gathered in two halves (two
// workers) and placed in order. Every block size gives sa_is's array.
template <typename T>
std::vector<std::uint32_t> by_blocks(const T& t, std::size_t sigma, std::size_t block)
{
    const std::size_t n = std::ranges::size(t);
    std::vector<std::uint32_t> sa(n), work(sq::sa_is_work_bound(n, sigma)), b(sigma);
    std::vector<sq::induced<std::uint32_t>> cache(block);
    const auto lms = sq::sort_lms(t, sigma, std::span<std::uint32_t>(sa), std::span<std::uint32_t>(work));
    EXPECT_TRUE(lms.is_ok());
    if (n == 0)
        return sa;
    const std::span<std::uint32_t> s(sa), h(b);
    sq::bucket_heads(t, h);
    sq::induce_seed(t, s, h);
    for (std::size_t f = 0; f < n; f += block) {
        const std::size_t l = std::min(n, f + block), mid = f + (l - f) / 2;
        sq::gather_l(t, s, f, mid, std::span(cache));
        sq::gather_l(t, s, mid, l, std::span(cache).subspan(mid - f));
        sq::place_l(t, s, f, l, std::span(cache), h);
    }
    sq::bucket_tails(t, h);
    for (std::size_t l = n; l > 0;) {
        const std::size_t f = l > block ? l - block : 0, mid = f + (l - f) / 2;
        sq::gather_s(t, s, f, mid, std::span(cache));
        sq::gather_s(t, s, mid, l, std::span(cache).subspan(mid - f));
        sq::place_s(t, s, f, l, std::span(cache), h);
        l = f;
    }
    return sa;
}

TEST(SequenceSuffixArray, PerBlockInduceEqualsSaIsForEveryBlockSize)
{
    std::mt19937_64 g(5);
    for (std::uint32_t sigma : {2u, 4u, 200u})
        for (std::size_t n : {1u, 2u, 7u, 100u, 3000u})
            for (int shape = 0; shape < 4; ++shape) {
                const auto t = random_text(g, n, sigma, shape);
                // Shape 2 (period two over many symbols) is the case that needs the bound.
                const auto expected = by_sa_is(t, sigma, sq::sa_is_work_bound(n, sigma));
                for (std::size_t block : {1u, 2u, 3u, 64u, 1000u, 100000u})
                    ASSERT_EQ(by_blocks(t, sigma, block), expected)
                        << "sigma " << sigma << " n " << n << " shape " << shape << " block " << block;
            }
}

TEST(SequenceSuffixArray, SequentialScansEqualSaIs)
{
    std::mt19937_64 g(6);
    const auto t = random_text(g, 4000, 4, 0);
    std::vector<std::uint32_t> sa(t.size()), work(sq::sa_is_work_size(t.size(), 4)), b(4);
    ASSERT_TRUE(sq::sort_lms(t, 4, std::span<std::uint32_t>(sa), std::span<std::uint32_t>(work)).is_ok());
    const std::span<std::uint32_t> s(sa), h(b);
    sq::bucket_heads(t, h);
    sq::induce_seed(t, s, h);
    sq::induce_l(t, s, 0, 2000, h);   // two consecutive ranges, as one scan
    sq::induce_l(t, s, 2000, 4000, h);
    sq::bucket_tails(t, h);
    sq::induce_s(t, s, 2000, 4000, h);
    sq::induce_s(t, s, 0, 2000, h);
    EXPECT_EQ(sa, by_naive(t));
}

TEST(SequenceSuffixArray, SortLmsLeavesTheLmsSuffixesAtTheirBucketEnds)
{
    const std::string_view t = "mississippi";   // LMS suffixes 1 (ississippi), 4 (issippi), 7 (ippi)
    std::vector<std::uint32_t> sa(t.size()), work(256);
    const auto m = sq::sort_lms(t, 256, std::span<std::uint32_t>(sa), std::span<std::uint32_t>(work));
    ASSERT_TRUE(m.is_ok());
    EXPECT_EQ(m.unwrap(), 3u);
    constexpr std::uint32_t e = sq::empty_v<std::uint32_t>;
    // Bucket i is [0, 4): the sorted LMS suffixes 7, 4, 1 at its end.
    EXPECT_EQ(sa, (std::vector<std::uint32_t>{e, 7, 4, 1, e, e, e, e, e, e, e}));
}

TEST(SequenceSuffixArray, BucketBoundsCountEachSymbol)
{
    std::vector<std::uint32_t> heads(4), tails(4);
    const std::vector<std::uint8_t> t{2, 0, 2, 3, 2};
    sq::bucket_heads(t, std::span<std::uint32_t>(heads));
    sq::bucket_tails(t, std::span<std::uint32_t>(tails));
    EXPECT_EQ(heads, (std::vector<std::uint32_t>{0, 1, 1, 4}));
    EXPECT_EQ(tails, (std::vector<std::uint32_t>{1, 1, 4, 5}));
}

TEST(SequenceSuffixArray, PrefetchDistanceDoesNotChangeTheResult)
{
    std::mt19937_64 g(7);
    const auto t = random_text(g, 5000, 256, 0);
    std::vector<std::uint32_t> a(t.size()), b(t.size()), work(sq::sa_is_work_size(t.size(), 256));
    ASSERT_TRUE(sq::sa_is<1>(t, 256, std::span<std::uint32_t>(a), std::span<std::uint32_t>(work)).is_ok());
    ASSERT_TRUE(sq::sa_is<256>(t, 256, std::span<std::uint32_t>(b), std::span<std::uint32_t>(work)).is_ok());
    EXPECT_EQ(a, b);
    EXPECT_EQ(a, by_naive(t));
}

} // namespace
