//
//  type_vectors_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Three kinds of market event, 4,096 of each, added interleaved; then one pass summing a different expression per
//  kind. snicholls::containers::type_vectors against three std::vectors written by hand, a std::vector of
//  std::variant visited, and a type_index-keyed map of vectors (the design core's replaces). Every approach adds the
//  same events in the same order and sums each kind in that order, so the results are identical to the bit; the
//  fairness check refuses to run if any differs.
//

#include <snicholls/core/containers/type_vectors.hpp>

#include <snicholls/core/overloaded.hpp>

#include <benchmark/benchmark.h>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <typeindex>
#include <unordered_map>
#include <variant>
#include <vector>

namespace {

struct trade {
    double price, quantity;
};
struct quote {
    double bid, ask;
};
struct cancel {
    std::uint64_t id;
};

constexpr int per_kind = 4096;

trade trade_at(int i) { return {100.0 + i * 0.01, 1.0 + (i % 7)}; }
quote quote_at(int i) { return {99.5 + i * 0.01, 100.5 + i * 0.01}; }
cancel cancel_at(int i) { return {static_cast<std::uint64_t>(i) * 3}; }

struct sums {
    double t = 0, q = 0, c = 0;
    double total() const { return t + q + c; }
    void add(const trade& x) { t += x.price * x.quantity; }
    void add(const quote& x) { q += x.ask - x.bid; }
    void add(const cancel& x) { c += static_cast<double>(x.id); }
};

// ---- the four containers, filled the same way ----

using core_events = snicholls::containers::type_vectors<trade, quote, cancel>;

struct by_hand_events {
    std::vector<trade> t;
    std::vector<quote> q;
    std::vector<cancel> c;
};

using variant_events = std::vector<std::variant<trade, quote, cancel>>;

class type_index_events {   // asoMonoRepo1's heterogeneous_container, the parts used here
    std::unordered_map<std::type_index, std::shared_ptr<void>> items_;

public:
    template <class T>
    void push_back(const T& x)
    {
        auto& p = items_[std::type_index(typeid(T))];
        if (!p)
            p = std::make_shared<std::vector<T>>();
        std::static_pointer_cast<std::vector<T>>(p)->push_back(x);
    }
    template <class T>
    const std::vector<T>& get_items() const
    {
        return *std::static_pointer_cast<std::vector<T>>(items_.at(std::type_index(typeid(T))));
    }
};

template <class Add>
void fill(Add&& add)
{
    for (int i = 0; i < per_kind; ++i) {
        add(trade_at(i));
        add(quote_at(i));
        add(cancel_at(i));
    }
}

core_events build_core()
{
    core_events e;
    fill([&](const auto& x) { e.push_back(x); });
    return e;
}
by_hand_events build_by_hand()
{
    by_hand_events e;
    fill(snicholls::overloaded{[&](const trade& x) { e.t.push_back(x); }, [&](const quote& x) { e.q.push_back(x); },
                               [&](const cancel& x) { e.c.push_back(x); }});
    return e;
}
variant_events build_variant()
{
    variant_events e;
    fill([&](const auto& x) { e.push_back(x); });
    return e;
}
type_index_events build_type_index()
{
    type_index_events e;
    fill([&](const auto& x) { e.push_back(x); });
    return e;
}

// ---- one pass ----

double pass(const core_events& e)
{
    sums s;
    e.for_each([&](const auto& x) { s.add(x); });
    return s.total();
}
double pass(const by_hand_events& e)
{
    sums s;
    for (const trade& x : e.t)
        s.add(x);
    for (const quote& x : e.q)
        s.add(x);
    for (const cancel& x : e.c)
        s.add(x);
    return s.total();
}
double pass(const variant_events& e)
{
    sums s;
    for (const auto& v : e)
        std::visit([&](const auto& x) { s.add(x); }, v);
    return s.total();
}
double pass(const type_index_events& e)
{
    sums s;
    for (const trade& x : e.get_items<trade>())
        s.add(x);
    for (const quote& x : e.get_items<quote>())
        s.add(x);
    for (const cancel& x : e.get_items<cancel>())
        s.add(x);
    return s.total();
}

const core_events core_data = build_core();
const by_hand_events by_hand_data = build_by_hand();
const variant_events variant_data = build_variant();
const type_index_events type_index_data = build_type_index();

void BM_TypeVectors_Pass_Core(benchmark::State& s) { for (auto _ : s) benchmark::DoNotOptimize(pass(core_data)); }
void BM_TypeVectors_Pass_ByHand(benchmark::State& s) { for (auto _ : s) benchmark::DoNotOptimize(pass(by_hand_data)); }
void BM_TypeVectors_Pass_VectorOfVariant(benchmark::State& s) { for (auto _ : s) benchmark::DoNotOptimize(pass(variant_data)); }
void BM_TypeVectors_Pass_TypeIndexMap(benchmark::State& s) { for (auto _ : s) benchmark::DoNotOptimize(pass(type_index_data)); }
BENCHMARK(BM_TypeVectors_Pass_Core);
BENCHMARK(BM_TypeVectors_Pass_ByHand);
BENCHMARK(BM_TypeVectors_Pass_VectorOfVariant);
BENCHMARK(BM_TypeVectors_Pass_TypeIndexMap);

void BM_TypeVectors_Fill_Core(benchmark::State& s) { for (auto _ : s) benchmark::DoNotOptimize(build_core()); }
void BM_TypeVectors_Fill_ByHand(benchmark::State& s) { for (auto _ : s) benchmark::DoNotOptimize(build_by_hand()); }
void BM_TypeVectors_Fill_VectorOfVariant(benchmark::State& s) { for (auto _ : s) benchmark::DoNotOptimize(build_variant()); }
void BM_TypeVectors_Fill_TypeIndexMap(benchmark::State& s) { for (auto _ : s) benchmark::DoNotOptimize(build_type_index()); }
BENCHMARK(BM_TypeVectors_Fill_Core);
BENCHMARK(BM_TypeVectors_Fill_ByHand);
BENCHMARK(BM_TypeVectors_Fill_VectorOfVariant);
BENCHMARK(BM_TypeVectors_Fill_TypeIndexMap);

} // namespace

int main(int argc, char** argv)
{
    const double want = pass(by_hand_data);
    if (pass(core_data) != want || pass(variant_data) != want || pass(type_index_data) != want ||
        core_data.size() != 3u * per_kind) {
        std::fprintf(stderr, "type_vectors benchmark: fairness check FAILED\n");
        return 1;
    }
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv))
        return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
