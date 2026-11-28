//
//  generated_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The Jacobians a tracking filter needs, generated from the models' formulae by one dual pass
//  (tracking::measurement_jacobian, tracking::transition_jacobian) against the models' hand-written Jacobians: a
//  6-state elevation-bearing-range sensor (3 x 6) and the 5-state constant-turn model (5 x 5), over 4,096 states drawn
//  at random. main() runs a fairness check first and refuses to benchmark if any generated Jacobian differs from the
//  hand-written one by more than 1e-12 relative (CLAUDE.md "Zero overhead").
//

#include <snicholls/core/tracking/generated.hpp>

#include <snicholls/core/geometry/coordinates.hpp>
#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/tracking/measurement.hpp>
#include <snicholls/core/tracking/transition.hpp>

#include <benchmark/benchmark.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

namespace tr = snicholls::tracking;
namespace la = snicholls::linalg;
using v6 = la::fixed_vector<double, 6>;
using v5 = la::fixed_vector<double, 5>;
using sensor = tr::elevation_bearing_range<double, 6, std::array<std::size_t, 3>{0, 2, 4}>;

const sensor& radar()
{
    static const sensor s{{}, {{10.0, -20.0, 5.0}}, snicholls::geometry::sensor_rotation(0.01, 0.05, 0.6)};
    return s;
}
const tr::constant_turn<double> motion{0.1, 0.1, 1e-3};

struct states {
    std::vector<v6> six;
    std::vector<v5> five;
    states()
    {
        std::uint64_t x = 0xa4093822299f31d0ULL;
        auto u = [&] { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return static_cast<double>(x >> 11) * 0x1.0p-53; };
        six.resize(4096);
        five.resize(4096);
        for (v6& s : six)
            for (double& e : s.elements) e = 2000 * u() - 1000;
        for (v5& s : five) s = v5{{200 * u() - 100, 60 * u() - 30, 200 * u() - 100, 60 * u() - 30, 0.4 * u() - 0.2}};
    }
};

const states& data()
{
    static const states s;
    return s;
}

template <typename F, typename V>
void run(benchmark::State& state, const std::vector<V>& xs, F f)
{
    for (auto _ : state)
        for (const V& x : xs) {
            auto j = f(x);
            benchmark::DoNotOptimize(j);
        }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(xs.size()));
}

void sensor_jacobian_generated(benchmark::State& state) { run(state, data().six, [](const v6& x) { return tr::measurement_jacobian(radar(), x); }); }
void sensor_jacobian_hand(benchmark::State& state) { run(state, data().six, [](const v6& x) { return radar().jacobian(x); }); }
void turn_jacobian_generated(benchmark::State& state) { run(state, data().five, [](const v5& x) { return tr::transition_jacobian(motion, x, 1.0); }); }
void turn_jacobian_hand(benchmark::State& state) { run(state, data().five, [](const v5& x) { return motion.jacobian(x, 1.0); }); }

BENCHMARK(sensor_jacobian_generated);
BENCHMARK(sensor_jacobian_hand);
BENCHMARK(turn_jacobian_generated);
BENCHMARK(turn_jacobian_hand);

template <std::size_t R, std::size_t C>
bool agree(const la::fixed_matrix<double, R, C>& a, const la::fixed_matrix<double, R, C>& b)
{
    double big = 0, diff = 0;
    for (std::size_t i = 0; i < R * C; ++i) {
        big = std::fabs(b.elements[i]) > big ? std::fabs(b.elements[i]) : big;
        diff = std::fabs(a.elements[i] - b.elements[i]) > diff ? std::fabs(a.elements[i] - b.elements[i]) : diff;
    }
    return diff <= 1e-12 * (1 + big);
}

} // namespace

int main(int argc, char** argv)
{
    for (const v6& x : data().six)
        if (!agree(tr::measurement_jacobian(radar(), x), radar().jacobian(x))) {
            std::fprintf(stderr, "generated_benchmark: the fairness check failed: the sensor Jacobians disagree\n");
            return 1;
        }
    for (const v5& x : data().five)
        if (!agree(tr::transition_jacobian(motion, x, 1.0), motion.jacobian(x, 1.0))) {
            std::fprintf(stderr, "generated_benchmark: the fairness check failed: the turn Jacobians disagree\n");
            return 1;
        }
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
