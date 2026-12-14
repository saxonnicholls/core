//
//  twin_selection_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/twin/twin_selection.hpp>: three solvers that say when they should be chosen, chosen at
//  compile time and at run time, with the reasons. Exits non-zero if a choice is not the one documented.
//

#include <snicholls/core/twin/twin_bindings.hpp>
#include <snicholls/core/twin/twin_selection.hpp>

#include <cstdio>
#include <string_view>
#include <type_traits>

namespace {

using namespace snicholls;

struct solver {
    virtual ~solver() = default;
    static constexpr std::string_view twin_name() noexcept { return "solver"; }
    enum class capability : std::uint8_t { exact, sparse };
};
using cap = solver::capability;
constexpr std::uint64_t avx2 = 1;

//! [selection]
// Each implementation says when it should be chosen
struct dense final : solver {
    static constexpr twin_selection<cap> selection{.provides = {cap::exact}, .rank = 1};
};
struct sparse final : solver {
    static constexpr int by_size(const twin_facts& f) { return f.size > 10'000 ? 5 : 0; }   // a cost model
    static constexpr twin_selection<cap> selection{.provides = {cap::exact, cap::sparse}, .score = &by_size};
};
struct vectorised final : solver {
    static constexpr twin_selection<cap> selection{.provides = {cap::exact}, .needs_features = avx2, .rank = 3};
};
using solvers = twin_bindings<solver, named<"dense", dense>, named<"sparse", sparse>, named<"vectorised", vectorised>>;

// At compile time: a type, at no run-time cost
using for_sparse = twin_selected_t<solvers, twin_request<cap>{.needs = {cap::sparse}}>;
static_assert(std::is_same_v<for_sparse, sparse>);

// At run time: the facts only the running program knows, given by the caller
constexpr twin_request<cap> here{.needs = {cap::exact}, .facts = {.features = avx2, .size = 500}};
//! [selection]

constexpr std::string_view verdict_text(twin_verdict v)
{
    switch (v) {
    case twin_verdict::chosen: return "chosen";
    case twin_verdict::unavailable: return "unavailable";
    case twin_verdict::missing_features: return "missing a feature";
    case twin_verdict::missing_capabilities: return "missing a capability";
    case twin_verdict::outranked: return "outranked";
    }
    return "?";
}

} // namespace

int main()
{
    std::printf("snicholls-core twin_selection demo\n");
    const auto chosen = twin_select<solvers>(here);
    std::printf("  exact, AVX2, 500 rows -> %s\n", to_text(chosen.unwrap()).c_str());
    for (const auto& c : twin_explain<solvers>({.needs = {cap::exact}, .facts = {.size = 50'000}}))   // no AVX2 here
        std::printf("  exact, 50000 rows: %-10.*s %-20.*s preference %d\n", static_cast<int>(c.name.size()), c.name.data(),
                    static_cast<int>(verdict_text(c.verdict).size()), verdict_text(c.verdict).data(), c.preference);
    const auto none = twin_select<solvers>({.needs = {cap::sparse}, .facts = {.size = 5}});
    const bool ok = chosen.unwrap().second == "vectorised" && twin_select<solvers>({.needs = {cap::exact}, .facts = {.size = 50'000}}).unwrap().second == "sparse" &&
                    none.is_ok() && none.unwrap().second == "sparse" && twin_select<solvers>({.needs = {cap::exact}}).unwrap().second == "dense" &&
                    capability_set<cap>{cap::exact}.missing({cap::sparse}) == capability_set<cap>{cap::sparse} &&
                    twin_selection_of<dense, cap>().preference(twin_facts{}) == 1;
    std::printf(ok ? "twin_selection demo: ok\n" : "twin_selection demo: FAILED\n");
    return ok ? 0 : 1;
}
