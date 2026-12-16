//
//  parallel_suffix_array_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

#include <snicholls/core/sequence/parallel_suffix_array.hpp>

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

// Runs the blocks last to first: a result that depended on the order would differ.
struct backwards_runner {
    template <typename F>
    void operator()(std::size_t count, F&& f) const
    {
        for (std::size_t i = count; i-- > 0;)
            f(i);
    }
};

// Runs the even blocks, then the odd ones.
struct interleaved_runner {
    template <typename F>
    void operator()(std::size_t count, F&& f) const
    {
        for (std::size_t i = 0; i < count; i += 2)
            f(i);
        for (std::size_t i = 1; i < count; i += 2)
            f(i);
    }
};

static_assert(sq::block_runner<sq::sequential_runner>);
static_assert(sq::block_runner<backwards_runner>);
static_assert(!sq::block_runner<int>);
static_assert(sq::parallel_scratch_size(256, {4, 100}) == 2 * 400 + 4 * 256 + 4);

// ---- compile time ------------------------------------------------------------------------------------------------

template <std::size_t N>
constexpr bool sorts_at_compile_time(std::string_view text, sq::parallel_layout layout)
{
    std::array<unsigned, N> sa{}, naive{};
    std::array<unsigned, 256> work{};
    std::array<unsigned, 2 * 4 * 4 + 4 * 256 + 4> scratch{};
    sq::naive_suffix_array(text, std::span<unsigned>(naive));
    const auto r = sq::sa_is_parallel(text, 256, std::span<unsigned>(sa), std::span<unsigned>(work),
                                      std::span<unsigned>(scratch), layout, sq::sequential_runner{});
    return r.is_ok() && sa == naive;
}
static_assert(sorts_at_compile_time<11>("mississippi", {4, 2}));
static_assert(sorts_at_compile_time<27>("abcabcabdabcabcabdabcabcabe", {4, 3}));
static_assert(sorts_at_compile_time<20>("aaaaaaaaaaaaaaaaaaaa", {2, 4}));

// ---- helpers -----------------------------------------------------------------------------------------------------

template <typename Run>
std::vector<unsigned> parallel(const std::vector<unsigned>& t, std::size_t sigma, sq::parallel_layout layout,
                               Run run)
{
    std::vector<unsigned> sa(t.size()), work(sq::sa_is_work_bound(t.size(), sigma));
    std::vector<unsigned> scratch(sq::parallel_scratch_size(sigma, layout));
    const auto r = sq::sa_is_parallel(t, sigma, std::span<unsigned>(sa), std::span<unsigned>(work),
                                      std::span<unsigned>(scratch), layout, run);
    EXPECT_TRUE(r.is_ok());
    return sa;
}

std::vector<unsigned> sequential(const std::vector<unsigned>& t, std::size_t sigma)
{
    std::vector<unsigned> sa(t.size()), work(sq::sa_is_work_bound(t.size(), sigma));
    EXPECT_TRUE(sq::sa_is(t, sigma, std::span<unsigned>(sa), std::span<unsigned>(work)).is_ok());
    return sa;
}

std::vector<unsigned> shaped(std::mt19937_64& g, std::size_t n, std::size_t sigma, int shape)
{
    std::vector<unsigned> t(n);
    for (std::size_t i = 0; i < n; ++i) {
        switch (shape) {
        case 0: t[i] = static_cast<unsigned>(g() % sigma); break;                       // random
        case 1: t[i] = i % 7 == 0 ? static_cast<unsigned>(g() % sigma) : 0U; break;     // long runs
        case 2: t[i] = static_cast<unsigned>((i % 3) % sigma); break;                   // periodic
        default: t[i] = static_cast<unsigned>((i * i / 5 + (g() % 13 == 0)) % sigma); // repeats, mutated
        }
    }
    return t;
}

// ---- equal to sa_is ----------------------------------------------------------------------------------------------

TEST(SequenceParallelSuffixArray, EqualsSaIsForEveryShapeLayoutAndOrder)
{
    std::mt19937_64 g(2026);
    for (int it = 0; it < 600; ++it) {
        const std::size_t n = 1 + g() % 2500;
        const std::size_t sigma = std::array<std::size_t, 5>{2, 3, 4, 20, 256}[g() % 5];
        const auto t = shaped(g, n, sigma, it % 4);
        const sq::parallel_layout layout{1 + g() % 6, 1 + g() % 64};
        const auto expected = sequential(t, sigma);
        ASSERT_EQ(parallel(t, sigma, layout, sq::sequential_runner{}), expected) << "n " << n << " sigma " << sigma;
        ASSERT_EQ(parallel(t, sigma, layout, backwards_runner{}), expected) << "n " << n << " sigma " << sigma;
        ASSERT_EQ(parallel(t, sigma, layout, interleaved_runner{}), expected) << "n " << n << " sigma " << sigma;
    }
}

TEST(SequenceParallelSuffixArray, EqualsTheNaiveSortOnBytes)
{
    std::mt19937_64 g(9);
    std::string text(20000, ' ');
    for (char& c : text)
        c = "ACGT"[g() & 3];
    const sq::parallel_layout layout{8, 512};
    std::vector<unsigned> sa(text.size()), naive(text.size()), work(sq::sa_is_work_size(text.size(), 256));
    std::vector<unsigned> scratch(sq::parallel_scratch_size(256, layout));
    ASSERT_TRUE(sq::sa_is_parallel(text, 256, std::span<unsigned>(sa), std::span<unsigned>(work),
                                   std::span<unsigned>(scratch), layout, backwards_runner{})
                    .is_ok());
    sq::naive_suffix_array(text, std::span<unsigned>(naive));
    EXPECT_EQ(sa, naive);
}

TEST(SequenceParallelSuffixArray, LevelsBelowWiderThanTheRowsGatherInParallelAndPlaceInOrder)
{
    // Over two symbols the names of the level below outnumber the rows' 2 columns, so its scans and counts take the
    // wide path; a period-five pattern with mutations makes several levels.
    std::mt19937_64 g(11);
    std::vector<unsigned> t(40000);
    for (std::size_t i = 0; i < t.size(); ++i)
        t[i] = static_cast<unsigned>((i % 5 == 1 || i % 5 == 3) ^ (g() % 97 == 0));
    const auto expected = sequential(t, 2);
    EXPECT_EQ(parallel(t, 2, {7, 300}, backwards_runner{}), expected);
    EXPECT_EQ(parallel(t, 2, {3, 4096}, interleaved_runner{}), expected);
}

TEST(SequenceParallelSuffixArray, WideIntegerAlphabet)
{
    std::mt19937_64 g(13);
    std::vector<unsigned> t(30000);
    for (auto& x : t)
        x = static_cast<unsigned>(g() % 5000);
    for (std::size_t i = 10000; i < 20000; ++i) // a long repeat, for a level below
        t[i] = t[i - 10000];
    EXPECT_EQ(parallel(t, 5000, {6, 1000}, backwards_runner{}), sequential(t, 5000));
}

TEST(SequenceParallelSuffixArray, OneSymbolRunsFallBackToTheSequentialScan)
{
    // Every L suffix of a run induces the next entry: each round cuts at once and a block is scanned in order.
    const std::vector<unsigned> t(5000, 1);
    EXPECT_EQ(parallel(t, 2, {4, 16}, backwards_runner{}), sequential(t, 2));
}

TEST(SequenceParallelSuffixArray, OneBlockOrOneEntryABlockIsTheSequentialScan)
{
    std::mt19937_64 g(3);
    const auto t = shaped(g, 3000, 4, 3);
    const auto expected = sequential(t, 4);
    EXPECT_EQ(parallel(t, 4, {1, 1U << 16}, sq::sequential_runner{}), expected);
    EXPECT_EQ(parallel(t, 4, {5, 1}, backwards_runner{}), expected);
    EXPECT_EQ(parallel(t, 4, {0, 0}, backwards_runner{}), expected); // both clamped to 1
}

TEST(SequenceParallelSuffixArray, SixteenBitIndex)
{
    std::mt19937_64 g(5);
    const std::string text = [&] {
        std::string s(3000, ' ');
        for (char& c : s)
            c = static_cast<char>('a' + g() % 3);
        return s;
    }();
    const sq::parallel_layout layout{3, 50};
    std::vector<std::uint16_t> sa(text.size()), naive(text.size()), work(sq::sa_is_work_bound(text.size(), 256));
    std::vector<std::uint16_t> scratch(sq::parallel_scratch_size(256, layout));
    ASSERT_TRUE(sq::sa_is_parallel(text, 256, std::span<std::uint16_t>(sa), std::span<std::uint16_t>(work),
                                   std::span<std::uint16_t>(scratch), layout, interleaved_runner{})
                    .is_ok());
    sq::naive_suffix_array(text, std::span<std::uint16_t>(naive));
    EXPECT_EQ(sa, naive);
}

// ---- errors ------------------------------------------------------------------------------------------------------

TEST(SequenceParallelSuffixArray, ShortScratchIsAnError)
{
    const std::string text = "banana";
    const sq::parallel_layout layout{2, 8};
    std::vector<unsigned> sa(6), work(256), scratch(sq::parallel_scratch_size(256, layout) - 1);
    const auto r = sq::sa_is_parallel(text, 256, std::span<unsigned>(sa), std::span<unsigned>(work),
                                      std::span<unsigned>(scratch), layout, sq::sequential_runner{});
    ASSERT_FALSE(r.is_ok());
    EXPECT_EQ(r.unwrap_err(), sq::suffix_array_error::short_scratch);
}

TEST(SequenceParallelSuffixArray, SaIsErrorsComeThrough)
{
    const std::vector<unsigned> t{0, 1, 9};
    const sq::parallel_layout layout{2, 8};
    std::vector<unsigned> sa(3), work(16), scratch(sq::parallel_scratch_size(4, layout));
    const auto r = sq::sa_is_parallel(t, 4, std::span<unsigned>(sa), std::span<unsigned>(work),
                                      std::span<unsigned>(scratch), layout, sq::sequential_runner{});
    ASSERT_FALSE(r.is_ok());
    EXPECT_EQ(r.unwrap_err(), sq::suffix_array_error::symbol_out_of_range);
}

TEST(SequenceParallelSuffixArray, EmptyTextIsNothingToDo)
{
    std::vector<unsigned> sa(1, 7), work(4), scratch(sq::parallel_scratch_size(4, {}));
    const std::vector<unsigned> t;
    EXPECT_TRUE(sq::sa_is_parallel(t, 4, std::span<unsigned>(sa), std::span<unsigned>(work),
                                   std::span<unsigned>(scratch), {}, sq::sequential_runner{})
                    .is_ok());
    EXPECT_EQ(sa[0], 7U);
}

} // namespace
