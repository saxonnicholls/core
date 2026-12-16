//
//  kmeans_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  stats::lloyd on 4,096 2-D points in 8 clusters from fixed starts, against the same algorithm written by hand
//  over a flat double array (the same assignment by strict <, the same sums in point order, the same divisions, the
//  same stopping rule and final measurement). main() runs a fairness check first and refuses to benchmark if the
//  two disagree on a centroid, the distortion or the pass count by a single bit (CLAUDE.md "Zero overhead").
//

#include <snicholls/core/stats/kmeans.hpp>

#include <snicholls/core/linalg/fixed.hpp>

#include <benchmark/benchmark.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

namespace st = snicholls::stats;
using v2 = snicholls::linalg::fixed_vector<double, 2>;
constexpr std::size_t n = 4096, k = 8;

std::vector<v2> make_points()
{
    std::vector<v2> out(n);
    std::uint64_t x = 0x243f6a8885a308d3ULL;
    auto uniform = [&] { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return static_cast<double>(x >> 11) * 0x1.0p-53; };
    for (std::size_t i = 0; i < n; ++i) {
        const double c = static_cast<double>(i % k);
        out[i] = v2{{10 * c + 3 * uniform(), 5 * std::fmod(c * 3, 8.0) + 3 * uniform()}};
    }
    return out;
}

const std::vector<v2>& points()
{
    static const auto p = make_points();
    return p;
}

struct outcome {
    std::array<double, 2 * k> centroids{};
    double distortion = 0;
    std::size_t passes = 0;
    std::size_t kept = 0;
};

outcome by_core()
{
    std::array<v2, k> c{};
    for (std::size_t j = 0; j < k; ++j) c[j] = points()[j];
    std::vector<std::size_t> labels(n);
    std::array<std::size_t, k> counts{};
    const auto r = st::lloyd(points(), c, labels, counts).unwrap();
    outcome o{{}, r.distortion, r.iterations, r.k};
    for (std::size_t j = 0; j < r.k; ++j) { o.centroids[2 * j] = c[j][0]; o.centroids[2 * j + 1] = c[j][1]; }
    return o;
}

double assign_by_hand(const double* p, const double* c, std::size_t kc, std::size_t* labels)
{
    double total = 0;
    for (std::size_t i = 0; i < n; ++i) {
        double best = 0;
        std::size_t at = 0;
        for (std::size_t j = 0; j < kc; ++j) {
            const double e0 = c[2 * j] - p[2 * i], e1 = c[2 * j + 1] - p[2 * i + 1];
            double d2 = 0;
            d2 += e0 * e0;
            d2 += e1 * e1;
            if (j == 0 || d2 < best) { best = d2; at = j; }
        }
        labels[i] = at;
        total += std::sqrt(best);
    }
    return total / static_cast<double>(n);
}

outcome by_hand()
{
    const double* p = &points()[0][0];
    outcome o{};
    double* c = o.centroids.data();
    for (std::size_t j = 0; j < 2 * k; ++j) c[j] = p[j];
    std::vector<std::size_t> labels(n);
    std::array<std::size_t, k> counts{};
    std::size_t kc = k;
    double previous = std::numeric_limits<double>::infinity(), diff = previous;
    while (diff > 1e-5) {
        const double mean = assign_by_hand(p, c, kc, labels.data());
        for (std::size_t j = 0; j < kc; ++j) { c[2 * j] = c[2 * j + 1] = 0; counts[j] = 0; }
        for (std::size_t i = 0; i < n; ++i) { ++counts[labels[i]]; c[2 * labels[i]] += p[2 * i]; c[2 * labels[i] + 1] += p[2 * i + 1]; }
        std::size_t kept = 0;
        for (std::size_t j = 0; j < kc; ++j)
            if (counts[j] != 0) {
                c[2 * kept] = c[2 * j] / static_cast<double>(counts[j]);
                c[2 * kept + 1] = c[2 * j + 1] / static_cast<double>(counts[j]);
                ++kept;
            }
        kc = kept;
        diff = previous > mean ? previous - mean : mean - previous;
        previous = mean;
        ++o.passes;
    }
    o.distortion = assign_by_hand(p, c, kc, labels.data());
    o.kept = kc;
    for (std::size_t j = 2 * kc; j < 2 * k; ++j) c[j] = 0;
    return o;
}

void kmeans_lloyd(benchmark::State& s) { for (auto _ : s) { auto o = by_core(); benchmark::DoNotOptimize(o); } }
void kmeans_lloyd_by_hand(benchmark::State& s) { for (auto _ : s) { auto o = by_hand(); benchmark::DoNotOptimize(o); } }

BENCHMARK(kmeans_lloyd);
BENCHMARK(kmeans_lloyd_by_hand);

} // namespace

int main(int argc, char** argv)
{
    const outcome a = by_core(), b = by_hand();
    if (a.centroids != b.centroids || a.distortion != b.distortion || a.passes != b.passes || a.kept != b.kept) {
        std::fprintf(stderr, "kmeans_benchmark: the fairness check failed: the sides disagree\n");
        return 1;
    }
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
