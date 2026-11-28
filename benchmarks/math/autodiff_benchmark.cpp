//
//  autodiff_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  math::linearise of a range-bearing measurement (value and 2x2 Jacobian in one dual<double, 2> pass) against the same
//  forward-mode arithmetic written out by hand (every tangent product, sum and quotient in the order dual performs
//  them, the seeds' ones and zeros included), and against the hand-written closed-form Jacobian, over 4,096 points
//  drawn at random. main() runs a fairness check first and refuses to benchmark if the dual pass and its hand-written
//  copy disagree on any point by a single bit (CLAUDE.md "Zero overhead").
//

#include <snicholls/core/math/autodiff.hpp>

#include <snicholls/core/linalg/fixed.hpp>

#include <benchmark/benchmark.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

namespace math = snicholls::math;
namespace op = math::op;
namespace linalg = snicholls::linalg;
using point = linalg::fixed_vector<double, 2>;

// value (range, bearing) and the Jacobian, row-major
struct answer {
    std::array<double, 2> value{};
    std::array<double, 4> jacobian{};
    bool operator==(const answer&) const = default;
};

std::vector<point> make_points()
{
    std::vector<point> out(4096);
    std::uint64_t x = 0x243f6a8885a308d3ULL;
    auto uniform = [&] { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return static_cast<double>(x >> 11) * 0x1.0p-53; };
    for (point& p : out) p = point{{2000 * uniform() - 1000, 2000 * uniform() - 1000}};
    return out;
}

const std::vector<point>& points()
{
    static const auto p = make_points();
    return p;
}

constexpr auto model = [](const auto& p) { return linalg::make_vector(op::sqrt(p[0] * p[0] + p[1] * p[1]), op::atan2(p[1], p[0])); };

answer by_dual(const point& p) noexcept
{
    const auto l = math::linearise(model, p);
    return {{l.value[0], l.value[1]}, {l.jacobian(0, 0), l.jacobian(0, 1), l.jacobian(1, 0), l.jacobian(1, 1)}};
}

// dual's arithmetic, by hand: x = (x, 1, 0), y = (y, 0, 1)
answer by_hand_forward(const point& p) noexcept
{
    const double x = p[0], y = p[1];
    const double xx = x * x, xx0 = 1.0 * x + x * 1.0, xx1 = 0.0 * x + x * 0.0;
    const double yy = y * y, yy0 = 0.0 * y + y * 0.0, yy1 = 1.0 * y + y * 1.0;
    const double s = xx + yy, s0 = xx0 + yy0, s1 = xx1 + yy1;
    const double r = std::sqrt(s), slope = 1.0 / (r + r);
    const double r2 = x * x + y * y;
    return {{r, math::atan2(y, x)}, {s0 * slope, s1 * slope, (x * 0.0 - y * 1.0) / r2, (x * 1.0 - y * 0.0) / r2}};
}

// the closed form a tracking model writes by hand
answer by_hand_closed(const point& p) noexcept
{
    const double x = p[0], y = p[1], r2 = x * x + y * y, r = std::sqrt(r2);
    return {{r, math::atan2(y, x)}, {x / r, y / r, -y / r2, x / r2}};
}

template <typename F>
void run(benchmark::State& state, F f)
{
    for (auto _ : state)
        for (const point& p : points()) {
            auto v = f(p);
            benchmark::DoNotOptimize(v);
        }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(points().size()));
}

void linearise_dual(benchmark::State& state) { run(state, by_dual); }
void linearise_hand_forward(benchmark::State& state) { run(state, by_hand_forward); }
void linearise_hand_closed_form(benchmark::State& state) { run(state, by_hand_closed); }

BENCHMARK(linearise_dual);
BENCHMARK(linearise_hand_forward);
BENCHMARK(linearise_hand_closed_form);

} // namespace

int main(int argc, char** argv)
{
    for (const point& p : points()) {
        const answer a = by_dual(p), b = by_hand_closed(p);
        bool close = true;
        for (std::size_t i = 0; i < 4; ++i) close = close && std::fabs(a.jacobian[i] - b.jacobian[i]) <= 1e-15 * (1 + std::fabs(b.jacobian[i]));
        if (!(a == by_hand_forward(p)) || !close) {
            std::fprintf(stderr, "autodiff_benchmark: the fairness check failed: the two sides disagree\n");
            return 1;
        }
    }
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
