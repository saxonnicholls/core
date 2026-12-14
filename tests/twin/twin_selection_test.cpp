//
//  twin_selection_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/twin/twin_selection.hpp>: capability sets, where a description is found, every verdict,
//  the tie-breaks, a cost model over the facts, and the same choice at compile time and run time.
//

#include <snicholls/core/twin/twin_selection.hpp>
#include <snicholls/core/twin/twin_bindings.hpp>

#include <gtest/gtest.h>

#include <string_view>
#include <type_traits>

namespace {

using namespace snicholls;

struct sorter {
    virtual ~sorter() = default;
    static constexpr std::string_view twin_name() noexcept { return "sorter"; }
    enum class capability : std::uint8_t { stable, in_place, parallel };
};
using cap = sorter::capability;

constexpr std::uint64_t has_simd = 1;

struct merge final : sorter {
    static constexpr twin_selection<cap> selection{.provides = {cap::stable}, .rank = 1};
};
struct quick final : sorter {
    static constexpr twin_selection<cap> selection{.provides = {cap::in_place}, .rank = 2};
};
struct vector_sort final : sorter {   // fastest when the CPU has the feature, and only for large inputs
    static constexpr int by_size(const twin_facts& f) { return f.size > 1000 ? 10 : 0; }
    static constexpr twin_selection<cap> selection{.provides = {cap::in_place}, .needs_features = has_simd, .score = &by_size};
};
struct gpu_sort final : sorter {
    static constexpr twin_selection<cap> selection{.provides = {cap::in_place, cap::parallel}, .available = false, .rank = 99};
};
struct plain final : sorter {};   // no description at all
struct heap final : sorter {};    // described from outside
} // namespace

template <>
struct snicholls::twin_selection_traits<heap> {
    static constexpr twin_selection<cap> value{.provides = {cap::in_place}, .rank = 2};
};

namespace {

static_assert(capability_set<cap>{cap::stable, cap::parallel}.contains(cap::parallel) && !capability_set<cap>{cap::stable}.contains(cap::in_place));
static_assert(capability_set<cap>{cap::stable, cap::in_place}.contains_all({cap::in_place}) && capability_set<cap>{}.empty());
static_assert(capability_set<cap>{cap::stable}.missing({cap::stable, cap::parallel}) == capability_set<cap>{cap::parallel});
static_assert(std::is_same_v<twin_capability_t<sorter>, cap> && std::is_same_v<twin_capability_t<int>, twin_no_capability>);
static_assert(twin_selection_of<merge, cap>().rank == 1 && twin_selection_of<heap, cap>().rank == 2);
static_assert(twin_selection_of<plain, cap>().provides.empty() && twin_selection_of<plain, cap>().available);

using sorters = twin_bindings<sorter, named<"merge", merge>, named<"quick", quick>, named<"vector", vector_sort>, named<"gpu", gpu_sort>,
                              named<"plain", plain>, named<"heap", heap>>;

constexpr twin_request<cap> stable_request{.needs = {cap::stable}};
constexpr twin_request<cap> in_place_large{.needs = {cap::in_place}, .facts = {.features = has_simd, .size = 1'000'000}};

// The choices, recorded: binding a new sorter that changes one of these is a reviewed difference
static_assert(std::is_same_v<twin_selected_t<sorters, stable_request>, merge>);
static_assert(std::is_same_v<twin_selected_t<sorters, twin_request<cap>{.needs = {cap::in_place}}>, heap>);   // rank 2 ties quick: "heap" < "quick"
static_assert(std::is_same_v<twin_selected_t<sorters, in_place_large>, vector_sort>);
static_assert(std::is_same_v<twin_selected_t<sorters, twin_request<cap>{}>, heap>);
static_assert(twin_select<sorters>(stable_request).unwrap_unchecked() == twin_key{"sorter", "merge"});

TEST(TwinSelection, EveryCandidateHasAVerdict)
{
    const auto c = twin_explain<sorters>({.needs = {cap::in_place}, .facts = {.size = 1'000'000}});   // no SIMD in the facts
    EXPECT_EQ(c[0].name, "merge");
    EXPECT_EQ(c[0].verdict, twin_verdict::missing_capabilities);
    EXPECT_EQ(c[0].missing, capability_set<cap>{cap::in_place});
    EXPECT_EQ(c[1].verdict, twin_verdict::outranked);       // quick: rank 2, loses the tie to heap by name
    EXPECT_EQ(c[2].verdict, twin_verdict::missing_features);
    EXPECT_EQ(c[2].preference, 10);                          // its score for these facts, though it cannot run
    EXPECT_EQ(c[3].verdict, twin_verdict::unavailable);
    EXPECT_EQ(c[4].verdict, twin_verdict::missing_capabilities);
    EXPECT_EQ(c[5].verdict, twin_verdict::chosen);
}

TEST(TwinSelection, TheFactsDecideAtRunTime)
{
    twin_request<cap> r{.needs = {cap::in_place}, .facts = {.features = has_simd, .size = 10}};
    EXPECT_EQ(twin_select<sorters>(r).unwrap_unchecked().second, "heap");     // small: the cost model says 0
    r.facts.size = 50'000;
    EXPECT_EQ(twin_select<sorters>(r).unwrap_unchecked().second, "vector");   // large: 10 beats rank 2
}

TEST(TwinSelection, NothingQualifyingIsAnError)
{
    const auto r = twin_select<sorters>({.needs = {cap::parallel}});   // only the unavailable gpu_sort has it
    EXPECT_EQ(r.unwrap_err_unchecked().code, twin_errc::no_candidate);
    for (const auto& c : twin_explain<sorters>({.needs = {cap::parallel}}))
        EXPECT_NE(c.verdict, twin_verdict::chosen);
}

TEST(TwinSelection, TheChoiceIsMadeByName)
{
    const twin_key key = twin_select<sorters>(stable_request).unwrap();
    auto made = sorters::make(key.second);
    ASSERT_TRUE(made.is_ok());
    EXPECT_NE(dynamic_cast<merge*>(made.unwrap_unchecked().get()), nullptr);
}

} // namespace
