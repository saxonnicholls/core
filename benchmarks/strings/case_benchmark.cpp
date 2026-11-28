//
//  case_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Benchmark for <snicholls/core/strings/case.hpp>: strings::into<64>(snake_case, ...) of 256 camel-case field names against the
//  same split and join written by hand into a char buffer.
//
//  Like for like: the same names, the same word rules (separators, a small letter then a capital, letters against
//  digits, the last capital of a run before a small letter), the same lower-casing, and the same 64-byte buffer with
//  no allocation; the fairness check compares every result byte for byte.
//

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

#include <benchmark/benchmark.h>

#include <snicholls/core/containers/inplace_string.hpp>
#include <snicholls/core/strings/case.hpp>
#include <snicholls/core/strings/inplace.hpp>

namespace {

namespace strings = snicholls::strings;
constexpr std::size_t count = 256;

struct buffer {
    std::array<char, 64> chars{};
    std::size_t size = 0;
    std::string_view view() const { return {chars.data(), size}; }
};

bool is_up(char c) { return c >= 'A' && c <= 'Z'; }
bool is_low(char c) { return c >= 'a' && c <= 'z'; }
bool is_dig(char c) { return c >= '0' && c <= '9'; }
bool is_word(char c) { return is_up(c) || is_low(c) || is_dig(c); }

// snake_case by hand: walk, break where the rules say, lower-case, join with '_'.
bool snake_hand_written(std::string_view s, buffer& out)
{
    out.size = 0;
    bool first_word = true;
    std::size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && !is_word(s[i])) ++i;
        if (i == s.size()) break;
        if (!first_word) {
            if (out.size == out.chars.size()) return false;
            out.chars[out.size++] = '_';
        }
        first_word = false;
        std::size_t j = i;
        do {
            const char c = s[j];
            if (out.size == out.chars.size()) return false;
            out.chars[out.size++] = is_up(c) ? static_cast<char>(c - 'A' + 'a') : c;
            ++j;
        } while (j < s.size() && is_word(s[j]) && !(is_low(s[j - 1]) && is_up(s[j])) && is_dig(s[j - 1]) == is_dig(s[j]) &&
                 !(is_up(s[j - 1]) && is_up(s[j]) && j + 1 < s.size() && is_low(s[j + 1])));
        i = j;
    }
    return true;
}

const std::array<std::string, count> names = [] {
    constexpr std::array<std::string_view, 8> parts{"client", "Order", "Id", "XML", "Http", "venue", "Symbol", "2"};
    std::array<std::string, count> out;
    std::uint32_t x = 7;
    for (auto& n : out) {
        for (int k = 0; k < 4; ++k) {
            x = x * 1664525u + 1013904223u;
            n += parts[(x >> 16) % parts.size()];
        }
    }
    return out;
}();

void snake_case_into(benchmark::State& state)
{
    for (auto _ : state)
        for (const std::string& n : names) {
            auto r = strings::into<64>(strings::snake_case, n);
            benchmark::DoNotOptimize(r);
        }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) * static_cast<std::int64_t>(count));
}

void snake_case_hand(benchmark::State& state)
{
    buffer out;
    for (auto _ : state)
        for (const std::string& n : names) {
            bool ok = snake_hand_written(n, out);
            benchmark::DoNotOptimize(ok);
            benchmark::DoNotOptimize(out);
        }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) * static_cast<std::int64_t>(count));
}

BENCHMARK(snake_case_into)->Name("strings/snake_case_into_64");
BENCHMARK(snake_case_hand)->Name("strings/snake_case_hand_written");

bool fairness_check()
{
    buffer out;
    for (const std::string& n : names) {
        const auto r = strings::into<64>(strings::snake_case, n);
        if (!snake_hand_written(n, out) || !r.is_ok() || r.unwrap().view() != out.view()) {
            std::fprintf(stderr, "fairness check failed: %s\n", n.c_str());
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    if (!fairness_check()) return 1;
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
