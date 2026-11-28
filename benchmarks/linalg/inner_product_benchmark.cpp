//
//  inner_product_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  linalg::inner under a 6 x 6 spd tensor against the same loops written by hand over raw arrays (identical
//  arithmetic in the same order), and the gradient of a 6-dimensional Mahalanobis distance by one dual<double, 6>
//  pass of linalg::distance against the gradient written by hand (S⁻¹ d / ‖d‖ by two triangular solves), over 4,096
//  points drawn at random. main() runs a fairness check first and refuses to benchmark if the inner products differ by
//  a bit or the gradients by more than 1e-12 relative (CLAUDE.md "Zero overhead").
//

#include <snicholls/core/linalg/inner_product.hpp>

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
constexpr std::size_t n = 6;
using vec = la::fixed_vector<double, n>;
using mat = la::fixed_matrix<double, n, n>;

double uniform()
{
    static std::uint64_t x = 0x243f6a8885a308d3ULL;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return static_cast<double>(x >> 11) * 0x1.0p-53;
}

// a covariance: A Aᵀ + I, so positive definite
mat make_covariance()
{
    mat a{};
    for (double& e : a.elements) e = 2 * uniform() - 1;
    return a * la::transpose(a) + mat::identity();
}

struct data {
    mat covariance = make_covariance();
    la::spd<mat> tensor{covariance};
    la::spd<mat, la::spd_form::inverse_cholesky> maha = *la::spd_from_covariance(covariance);
    vec centre{};
    std::vector<vec> points;
    data()
    {
        for (double& e : centre.elements) e = uniform();
        points.resize(4096);
        for (vec& p : points)
            for (double& e : p.elements) e = 10 * uniform() - 5;
    }
};

const data& d()
{
    static const data x;
    return x;
}

double inner_core(const vec& a, const vec& b) noexcept { return la::inner(d().tensor, a, b); }

double inner_hand(const vec& a, const vec& b) noexcept
{
    const double* g = d().covariance.elements.data();
    double s = 0;
    for (std::size_t i = 0; i < n; ++i) {
        double row = 0;
        for (std::size_t j = 0; j < n; ++j) row += g[i * n + j] * b[j];
        s += a[i] * row;
    }
    return s;
}

vec gradient_dual(const vec& x) noexcept
{
    const auto& c = d();
    return math::gradient([&](const auto& p) { return la::distance(c.maha, p, la::element_cast<math::dual<double, n>>(c.centre)); }, x);
}

vec gradient_hand(const vec& x) noexcept
{
    const double* l = d().maha.matrix.elements.data();
    std::array<double, n> y{}, z{};
    double ss = 0;
    for (std::size_t i = 0; i < n; ++i) {
        double s = x[i] - d().centre[i];
        for (std::size_t k = 0; k < i; ++k) s -= l[i * n + k] * y[k];
        y[i] = s / l[i * n + i];
        ss += y[i] * y[i];
    }
    for (std::size_t i = n; i-- > 0;) {
        double s = y[i];
        for (std::size_t k = i + 1; k < n; ++k) s -= l[k * n + i] * z[k];
        z[i] = s / l[i * n + i];
    }
    const double dist = std::sqrt(ss);
    vec g{};
    for (std::size_t i = 0; i < n; ++i) g[i] = z[i] / dist;
    return g;
}

template <typename F>
void run_inner(benchmark::State& state, F f)
{
    const auto& p = d().points;
    for (auto _ : state)
        for (std::size_t i = 0; i + 1 < p.size(); ++i) {
            double v = f(p[i], p[i + 1]);
            benchmark::DoNotOptimize(v);
        }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(p.size() - 1));
}

template <typename F>
void run_gradient(benchmark::State& state, F f)
{
    for (auto _ : state)
        for (const vec& x : d().points) {
            vec g = f(x);
            benchmark::DoNotOptimize(g);
        }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(d().points.size()));
}

void inner_spd_core(benchmark::State& state) { run_inner(state, inner_core); }
void inner_spd_hand(benchmark::State& state) { run_inner(state, inner_hand); }
void mahalanobis_gradient_dual(benchmark::State& state) { run_gradient(state, gradient_dual); }
void mahalanobis_gradient_hand(benchmark::State& state) { run_gradient(state, gradient_hand); }

BENCHMARK(inner_spd_core);
BENCHMARK(inner_spd_hand);
BENCHMARK(mahalanobis_gradient_dual);
BENCHMARK(mahalanobis_gradient_hand);

} // namespace

int main(int argc, char** argv)
{
    const auto& p = d().points;
    for (std::size_t i = 0; i + 1 < p.size(); ++i) {
        bool same = inner_core(p[i], p[i + 1]) == inner_hand(p[i], p[i + 1]);
        const vec a = gradient_dual(p[i]), b = gradient_hand(p[i]);
        for (std::size_t k = 0; k < n; ++k) same = same && std::fabs(a[k] - b[k]) <= 1e-12 * (1 + std::fabs(b[k]));
        if (!same) {
            std::fprintf(stderr, "inner_product_benchmark: the fairness check failed: the two sides disagree\n");
            return 1;
        }
    }
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
