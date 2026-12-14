//
//  twin_bindings_benchmark.cpp
//  snicholls-core
//
//  Making one of eight implementations of an interface by a name known only at run time, 4096 names in a fixed
//  shuffled order: twin_bindings::make (a perfect hash built by the compiler), a hand-written chain of name
//  comparisons, and a std::unordered_map of makers. And choosing among four described implementations for a request
//  at run time: twin_select against the same choice written by hand. The fairness check compares the sums.
//

#include <snicholls/core/twin/twin_bindings.hpp>
#include <snicholls/core/twin/twin_selection.hpp>

#include <benchmark/benchmark.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

using namespace snicholls;

struct venue {
    virtual ~venue() = default;
    static constexpr std::string_view twin_name() noexcept { return "venue"; }
    enum class capability : std::uint8_t { auctions, dark, options };
    [[nodiscard]] virtual int id() const = 0;
};
template <int Id>
struct venue_impl final : venue {
    [[nodiscard]] int id() const override { return Id; }
};

using venues = twin_bindings<venue, named<"asx", venue_impl<1>>, named<"chix", venue_impl<2>>, named<"lse", venue_impl<3>>,
                             named<"nyse", venue_impl<4>>, named<"nasdaq", venue_impl<5>>, named<"cme", venue_impl<6>>,
                             named<"eurex", venue_impl<7>>, named<"sgx", venue_impl<8>>>;

const std::vector<std::string_view> queries = [] {
    std::vector<std::string_view> q;
    std::uint64_t x = 0x243f6a8885a308d3ULL;
    for (std::size_t i = 0; i < 4096; ++i) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        q.push_back(venues::names[x % venues::count]);
    }
    return q;
}();

std::unique_ptr<venue> by_hand(std::string_view name)
{
    if (name == "asx") return std::make_unique<venue_impl<1>>();
    if (name == "chix") return std::make_unique<venue_impl<2>>();
    if (name == "lse") return std::make_unique<venue_impl<3>>();
    if (name == "nyse") return std::make_unique<venue_impl<4>>();
    if (name == "nasdaq") return std::make_unique<venue_impl<5>>();
    if (name == "cme") return std::make_unique<venue_impl<6>>();
    if (name == "eurex") return std::make_unique<venue_impl<7>>();
    if (name == "sgx") return std::make_unique<venue_impl<8>>();
    return nullptr;
}

template <int Id>
std::unique_ptr<venue> make_venue()
{
    return std::make_unique<venue_impl<Id>>();
}
const std::unordered_map<std::string_view, std::unique_ptr<venue> (*)()> makers{
    {"asx", &make_venue<1>}, {"chix", &make_venue<2>}, {"lse", &make_venue<3>}, {"nyse", &make_venue<4>},
    {"nasdaq", &make_venue<5>}, {"cme", &make_venue<6>}, {"eurex", &make_venue<7>}, {"sgx", &make_venue<8>}};

std::uint64_t via_twin()
{
    std::uint64_t s = 0;
    for (const auto q : queries)
        s += static_cast<std::uint64_t>(venues::make(q).unwrap_unchecked()->id());
    return s;
}

std::uint64_t via_hand()
{
    std::uint64_t s = 0;
    for (const auto q : queries)
        s += static_cast<std::uint64_t>(by_hand(q)->id());
    return s;
}

std::uint64_t via_unordered()
{
    std::uint64_t s = 0;
    for (const auto q : queries)
        s += static_cast<std::uint64_t>(makers.find(q)->second()->id());
    return s;
}

// ---- choosing: four described venues, requests that vary at run time ----
using cap = venue::capability;
struct lit final : venue {
    static constexpr twin_selection<cap> selection{.provides = {cap::auctions}, .rank = 1};
    [[nodiscard]] int id() const override { return 1; }
};
struct dark_pool final : venue {
    static constexpr twin_selection<cap> selection{.provides = {cap::dark}, .rank = 2};
    [[nodiscard]] int id() const override { return 2; }
};
struct options_venue final : venue {
    static constexpr twin_selection<cap> selection{.provides = {cap::options, cap::auctions}, .needs_features = 1, .rank = 3};
    [[nodiscard]] int id() const override { return 3; }
};
struct everything final : venue {
    static constexpr twin_selection<cap> selection{.provides = {cap::auctions, cap::dark, cap::options}, .rank = 0};
    [[nodiscard]] int id() const override { return 4; }
};
using choices = twin_bindings<venue, named<"lit", lit>, named<"dark", dark_pool>, named<"options", options_venue>, named<"all", everything>>;

const std::vector<twin_request<cap>> requests = [] {
    std::vector<twin_request<cap>> r;
    std::uint64_t x = 0x9e3779b97f4a7c15ULL;
    for (std::size_t i = 0; i < 4096; ++i) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        twin_request<cap> q;
        q.needs.bits = x & 7;
        q.facts.features = (x >> 3) & 1;
        r.push_back(q);
    }
    return r;
}();

// The same rule, written for these four: preference, then rank, then name
int choose_by_hand(const twin_request<cap>& r)
{
    const std::uint64_t needs = r.needs.bits;
    const bool feature = (r.facts.features & 1) != 0;
    if (feature && (needs & ~std::uint64_t{0b101}) == 0) return 3;   // options: rank 3
    if ((needs & ~std::uint64_t{0b010}) == 0) return 2;               // dark: rank 2
    if ((needs & ~std::uint64_t{0b001}) == 0) return 1;               // lit: rank 1
    return 4;                                                         // all: rank 0, provides everything
}

std::uint64_t select_twin()
{
    std::uint64_t s = 0;
    for (const auto& r : requests) {
        const std::string_view n = twin_select<choices>(r).unwrap_unchecked().second;
        s += n == "lit" ? 1 : n == "dark" ? 2 : n == "options" ? 3 : 4;
    }
    return s;
}

std::uint64_t select_hand()
{
    std::uint64_t s = 0;
    for (const auto& r : requests)
        s += static_cast<std::uint64_t>(choose_by_hand(r));
    return s;
}

template <std::uint64_t (*Run)()>
void run(benchmark::State& state)
{
    for (auto _ : state)
        benchmark::DoNotOptimize(Run());
    state.SetItemsProcessed(state.iterations() * 4096);
}

BENCHMARK(run<via_twin>)->Name("BM_Make_TwinBindings");
BENCHMARK(run<via_hand>)->Name("BM_Make_IfChainByHand");
BENCHMARK(run<via_unordered>)->Name("BM_Make_StdUnorderedMap");
BENCHMARK(run<select_twin>)->Name("BM_Select_TwinSelect");
BENCHMARK(run<select_hand>)->Name("BM_Select_ByHand");

} // namespace

int main(int argc, char** argv)
{
    if (via_twin() != via_hand() || via_unordered() != via_hand() || select_twin() != select_hand()) {
        std::fprintf(stderr, "twin_bindings benchmark: fairness check FAILED - the results disagree\n");
        return 1;
    }
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv))
        return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
