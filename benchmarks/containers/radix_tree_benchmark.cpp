//
//  radix_tree_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  snicholls::containers::radix_tree against the hand-written prefix cache it replaces: a node per token with a
//  std::map of children (llama.cpp's naive_trie, over token ids), holding the same KV slot per token. Same data: 64
//  system prompts of 256 tokens, each continued by 16 conversations of 512 tokens (a 50,000-token vocabulary). Each
//  query is a stored conversation's first 384 tokens and a 64-token new turn; both answer the matched length and the
//  matched slots, summed. main() refuses to benchmark if the answers differ.
//

#include <snicholls/core/containers/radix_tree.hpp>
#include <snicholls/core/stats/random.hpp>

#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <span>
#include <vector>

namespace {

using token = std::uint32_t;
using slot = std::int32_t;

struct node_trie   // a node per token
{
    std::map<token, std::unique_ptr<node_trie>> children;
    slot value = -1;

    void insert(std::span<const token> keys, std::span<const slot> values)
    {
        node_trie* n = this;
        for (std::size_t i = 0; i < keys.size(); ++i) {
            auto& c = n->children[keys[i]];
            if (!c) {
                c = std::make_unique<node_trie>();
                c->value = values[i];
            }
            n = c.get();
        }
    }

    std::size_t match(std::span<const token> keys, std::span<slot> values) const
    {
        const node_trie* n = this;
        std::size_t i = 0;
        for (; i < keys.size(); ++i) {
            const auto it = n->children.find(keys[i]);
            if (it == n->children.end())
                break;
            n = it->second.get();
            values[i] = n->value;
        }
        return i;
    }
};

struct data_t
{
    snicholls::containers::radix_tree<token, slot> radix;
    node_trie nodes;
    std::vector<std::vector<token>> queries;
};

data_t& data()
{
    static data_t d = [] {
        data_t made;
        snicholls::stats::wyrand rng(20261221);
        const auto random_tokens = [&](std::size_t n) {
            std::vector<token> t(n);
            for (auto& x : t)
                x = token(rng() % 50000);
            return t;
        };
        slot next = 0;
        for (int p = 0; p < 64; ++p) {
            const auto prompt = random_tokens(256);
            for (int c = 0; c < 16; ++c) {
                auto seq = prompt;
                const auto turn = random_tokens(512);
                seq.insert(seq.end(), turn.begin(), turn.end());
                std::vector<slot> slots(seq.size());
                for (auto& s : slots)
                    s = next++;
                made.radix.insert(seq, slots);
                made.nodes.insert(seq, slots);
                auto q = std::vector<token>(seq.begin(), seq.begin() + 384);
                const auto tail = random_tokens(64);
                q.insert(q.end(), tail.begin(), tail.end());
                made.queries.push_back(std::move(q));
            }
        }
        return made;
    }();
    return d;
}

std::uint64_t radix_matches(data_t& d)
{
    std::vector<slot> out(448);
    std::uint64_t sum = 0;
    for (const auto& q : d.queries) {
        const auto m = d.radix.match(q, out);
        sum += m.length;
        for (std::size_t i = 0; i < m.length; ++i)
            sum += std::uint64_t(out[i]);
    }
    return sum;
}

std::uint64_t node_matches(const data_t& d)
{
    std::vector<slot> out(448);
    std::uint64_t sum = 0;
    for (const auto& q : d.queries) {
        const std::size_t n = d.nodes.match(q, out);
        sum += n;
        for (std::size_t i = 0; i < n; ++i)
            sum += std::uint64_t(out[i]);
    }
    return sum;
}

void BM_RadixTreeMatch(benchmark::State& state)
{
    auto& d = data();
    for (auto _ : state)
        benchmark::DoNotOptimize(radix_matches(d));
    state.SetItemsProcessed(std::int64_t(state.iterations()) * std::int64_t(d.queries.size()));
}
BENCHMARK(BM_RadixTreeMatch);

void BM_NodePerTokenMapMatch(benchmark::State& state)
{
    const auto& d = data();
    for (auto _ : state)
        benchmark::DoNotOptimize(node_matches(d));
    state.SetItemsProcessed(std::int64_t(state.iterations()) * std::int64_t(d.queries.size()));
}
BENCHMARK(BM_NodePerTokenMapMatch);

} // namespace

int main(int argc, char** argv)
{
    if (radix_matches(data()) != node_matches(data())) {
        std::fprintf(stderr, "radix_tree benchmark: fairness check FAILED - the answers differ; not benchmarking\n");
        return 1;
    }
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
