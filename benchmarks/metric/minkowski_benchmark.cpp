//
//  minkowski_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The gradient of metric::euclidean with respect to one point, by one dual<double, 3> pass of the metric itself,
//  against the gradient written by hand ((x - y) / ‖x - y‖), over 4,096 pairs of 3-D points drawn at random; and the
//  double distance alone, to show what the dual pass costs over it. main() runs a fairness check first and refuses to
//  benchmark if the gradients differ by more than 1e-15 relative (CLAUDE.md "Zero overhead").
//

#include <snicholls/core/metric/minkowski.hpp>

#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/math/autodiff.hpp>

#include <benchmark/benchmark.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

namespace la = snicholls::linalg;
namespace math = snicholls::math;
namespace mt = snicholls::metric;
using vec = la::fixed_vector<double, 3>;

struct pair_of {
    vec x{}, y{};
};

std::vector<pair_of> make_pairs()
{
    std::vector<pair_of> out(4096);
    std::uint64_t s = 0x13198a2e03707344ULL;
    auto uniform = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return static_cast<double>(s >> 11) * 0x1.0p-53; };
    for (pair_of& p : out)
        for (std::size_t i = 0; i < 3; ++i) {
            p.x[i] = 200 * uniform() - 100;
            p.y[i] = 200 * uniform() - 100;
        }
    return out;
}

const std::vector<pair_of>& pairs()
{
    static const auto p = make_pairs();
    return p;
}

vec gradient_dual(const pair_of& p) noexcept
{
    return math::gradient([&](const auto& x) { return mt::euclidean{}(x, p.y); }, p.x);
}

vec gradient_hand(const pair_of& p) noexcept
{
    const double d0 = p.x[0] - p.y[0], d1 = p.x[1] - p.y[1], d2 = p.x[2] - p.y[2];
    const double r = std::sqrt(d0 * d0 + d1 * d1 + d2 * d2);
    return vec{{d0 / r, d1 / r, d2 / r}};
}

double distance_only(const pair_of& p) noexcept { return mt::euclidean{}(p.x, p.y); }

template <typename F>
void run(benchmark::State& state, F f)
{
    for (auto _ : state)
        for (const pair_of& p : pairs()) {
            auto v = f(p);
            benchmark::DoNotOptimize(v);
        }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(pairs().size()));
}

void euclidean_gradient_dual(benchmark::State& state) { run(state, gradient_dual); }
void euclidean_gradient_hand(benchmark::State& state) { run(state, gradient_hand); }
void euclidean_distance_double(benchmark::State& state) { run(state, distance_only); }

BENCHMARK(euclidean_gradient_dual);
BENCHMARK(euclidean_gradient_hand);
BENCHMARK(euclidean_distance_double);

} // namespace

int main(int argc, char** argv)
{
    for (const pair_of& p : pairs()) {
        const vec a = gradient_dual(p), b = gradient_hand(p);
        for (std::size_t i = 0; i < 3; ++i)
            if (!(std::fabs(a[i] - b[i]) <= 1e-15 * (1 + std::fabs(b[i])))) {
                std::fprintf(stderr, "minkowski_benchmark: the fairness check failed: the two sides disagree\n");
                return 1;
            }
    }
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
