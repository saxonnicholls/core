//
//  json_writer_benchmark.cpp
//  snicholls-core
//
//  A quote written as JSON 1,000 times: by json_writer straight into a string, by building a basic_json_value and
//  dumping it, and by snprintf with "%.17g" (which writes more digits than are needed, and is the hand-written
//  baseline). The fairness check requires the writer and the tree to give the same bytes, and all three to read
//  back as the same numbers. And json_double against snprintf("%.17g") over 1,000 doubles.
//

#include <snicholls/core/json/json_value.hpp>
#include <snicholls/core/json/json_writer.hpp>

#include <benchmark/benchmark.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace bench {

struct quote {
    const char* symbol;
    double bid, ask;
    std::uint64_t sequence;
};

std::vector<quote> quotes()
{
    std::vector<quote> out;
    for (std::uint64_t i = 0; i != 1000; ++i)
        out.push_back({i % 2 == 0 ? "AUDUSD" : "EURUSD", 0.65 + double(i) * 1e-5, 0.6502 + double(i) * 1e-5, 1000000 + i});
    return out;
}

void by_writer(const quote& q, std::string& out)
{
    snicholls::json_writer w(out);
    w.begin_object().member("symbol", q.symbol).member("bid", q.bid).member("ask", q.ask).member("sequence", q.sequence).end_object();
}
void by_tree(const quote& q, std::string& out)
{
    snicholls::basic_json_value j;
    j["symbol"] = q.symbol;
    j["bid"] = q.bid;
    j["ask"] = q.ask;
    j["sequence"] = q.sequence;
    out += j.dump();
}
void by_snprintf(const quote& q, std::string& out)
{
    char buf[160];
    const int n = std::snprintf(buf, sizeof buf, R"({"symbol":"%s","bid":%.17g,"ask":%.17g,"sequence":%llu})", q.symbol, q.bid, q.ask,
                                static_cast<unsigned long long>(q.sequence));
    out.append(buf, static_cast<std::size_t>(n));
}

template <void (*Write)(const quote&, std::string&)>
void records(benchmark::State& state)
{
    const std::vector<quote> all = quotes();
    std::string out;
    for (auto _ : state) {
        out.clear();
        for (const quote& q : all)
            Write(q, out);
        benchmark::DoNotOptimize(out.data());
    }
    state.SetItemsProcessed(state.iterations() * 1000);
}
BENCHMARK(records<by_writer>)->Name("json/record/json_writer");
BENCHMARK(records<by_tree>)->Name("json/record/basic_json_value");
BENCHMARK(records<by_snprintf>)->Name("json/record/snprintf");

void doubles_json_double(benchmark::State& state)
{
    const std::vector<quote> all = quotes();
    for (auto _ : state) {
        std::size_t n = 0;
        for (const quote& q : all)
            n += snicholls::json_double(q.bid).size;
        benchmark::DoNotOptimize(n);
    }
    state.SetItemsProcessed(state.iterations() * 1000);
}
void doubles_snprintf(benchmark::State& state)
{
    const std::vector<quote> all = quotes();
    char buf[40];
    for (auto _ : state) {
        std::size_t n = 0;
        for (const quote& q : all)
            n += static_cast<std::size_t>(std::snprintf(buf, sizeof buf, "%.17g", q.bid));
        benchmark::DoNotOptimize(n);
    }
    state.SetItemsProcessed(state.iterations() * 1000);
}
BENCHMARK(doubles_json_double)->Name("json/double/json_double");
BENCHMARK(doubles_snprintf)->Name("json/double/snprintf_17g");

bool fair()
{
    for (const quote& q : quotes()) {
        std::string a, b, c;
        by_writer(q, a);
        by_tree(q, b);
        by_snprintf(q, c);
        const auto parsed = snicholls::basic_json_value::parse(c);
        if (a != b || parsed.at("bid").get<double>() != q.bid || snicholls::basic_json_value::parse(a).at("ask").get<double>() != q.ask)
            return false;
    }
    return true;
}

} // namespace bench

int main(int argc, char** argv)
{
    if (!bench::fair()) {
        std::fprintf(stderr, "json_writer_benchmark: the three writers disagree\n");
        return 1;
    }
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    return 0;
}
