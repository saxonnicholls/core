//
//  particle_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  snicholls::tracking::particle_predict_factored and particle_update for 4096 particles of a 2-D constant-velocity
//  target, (x, ẋ, y, ẏ), with a position sensor, against the same arithmetic written by hand, element by element,
//  in the same order: F x per axis, four normals by the inverse CDF, x + L z over the lower triangle, then the 2 x 2
//  Cholesky of R, its log-determinant, each particle's residual, whitened squared norm and log-likelihood, and the
//  log-sum-exp normalisation. The process noise's factor is formed once, outside both, as a caller does for a fixed dt.
//  main() runs a fairness check first and refuses to benchmark unless every particle and weight agrees to the bit.
//

#include <snicholls/core/tracking/particle.hpp>

#include <snicholls/core/geometry/angle.hpp>
#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/math/constexpr_math.hpp>
#include <snicholls/core/stats/normal.hpp>
#include <snicholls/core/stats/random.hpp>
#include <snicholls/core/tracking/measurement.hpp>
#include <snicholls/core/tracking/transition.hpp>

#include <benchmark/benchmark.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

namespace {

namespace tr = snicholls::tracking;
namespace la = snicholls::linalg;
namespace st = snicholls::stats;

constexpr std::size_t n = 4096;
constexpr double dt = 0.5;
constexpr std::array<std::size_t, 2> pos{0, 2};
using v4 = la::fixed_vector<double, 4>;
using cv = tr::constant_velocity<double>;
const auto model = tr::combine(cv{0.2}, cv{0.3});
const tr::linear_gaussian<double, 4, pos> sensor{la::fixed_matrix<double, 2, 2>{{0.5, 0.1, 0.1, 0.4}}};
const la::fixed_vector<double, 2> z{{1.0, 0.5}};
const la::fixed_matrix<double, 4, 4> l_q = *la::cholesky(model.covariance(dt));

struct particles {
    std::vector<v4> x;
    std::vector<double> lw;
};

particles start()
{
    particles p{std::vector<v4>(n), std::vector<double>(n, -std::log(double(n)))};
    st::wyrand g(3);
    for (auto& v : p.x)
        for (std::size_t j = 0; j < 4; ++j)
            v[j] = st::normal_inverse_cdf{}(g);
    return p;
}

void core(particles& p, st::wyrand& g)
{
    tr::particle_predict_factored(std::span<v4>(p.x), model, dt, l_q, st::normal_inverse_cdf{}, g);
    benchmark::DoNotOptimize(tr::particle_update(std::span<const v4>(p.x), std::span<double>(p.lw), z, sensor));
}

void by_hand(particles& p, st::wyrand& g)
{
    // Predict: F x per axis (the matrix product's order: 0 + F(i, 0) x0 + F(i, 1) x1), then x + L z
    for (std::size_t i = 0; i < n; ++i) {
        v4& x = p.x[i];
        double y[4];
        for (std::size_t a = 0; a < 2; ++a) {
            const double x0 = x[2 * a], x1 = x[2 * a + 1];
            y[2 * a] = 0.0 + 1.0 * x0 + dt * x1;
            y[2 * a + 1] = 0.0 + 0.0 * x0 + 1.0 * x1;
        }
        double w[4];
        for (double& v : w)
            v = snicholls::math::normal_quantile(static_cast<double>((g() >> 12) * 2 + 1) * 0x1.0p-53);
        for (std::size_t r = 0; r < 4; ++r)
            for (std::size_t c = 0; c <= r; ++c)
                y[r] += l_q(r, c) * w[c];
        for (std::size_t r = 0; r < 4; ++r)
            x[r] = y[r];
    }
    // Update: R's Cholesky, log det, each particle's log-likelihood, then normalise
    const double r00 = 0.5, r10 = 0.1, r11 = 0.4;
    const double l00 = std::sqrt(r00), l10 = r10 / l00, l11 = std::sqrt(r11 - l10 * l10);
    double logdet = 0;
    logdet += std::log(l00);
    logdet += std::log(l11);
    logdet = 2 * logdet;
    const double c = -(logdet + 2.0 * snicholls::math::log(2.0 * snicholls::geometry::pi<double>)) / 2;
    double* lw = p.lw.data();
    for (std::size_t i = 0; i < n; ++i) {
        const v4& x = p.x[i];
        const double e0 = z[0] - x[0], e1 = z[1] - x[2];
        const double y0 = e0 / l00, y1 = (e1 - l10 * y0) / l11;
        double d2 = 0;
        d2 += y0 * y0;
        d2 += y1 * y1;
        lw[i] += c - d2 / 2;
    }
    double m = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i)
        if (lw[i] > m)
            m = lw[i];
    double s = 0;
    for (std::size_t i = 0; i < n; ++i)
        s += std::exp(lw[i] - m);
    const double zn = m + std::log(s);
    for (std::size_t i = 0; i < n; ++i)
        lw[i] -= zn;
}

template <void (*Step)(particles&, st::wyrand&)>
void BM_Step(benchmark::State& state)
{
    particles p = start();
    st::wyrand g(1);
    for (auto _ : state) {
        Step(p, g);
        for (double& v : p.lw)  // keep the weights from collapsing over iterations
            v = -std::log(double(n));
        benchmark::DoNotOptimize(p.x.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * std::int64_t(n));
}
BENCHMARK(BM_Step<core>)->Name("BM_ParticlePredictUpdate_Core")->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Step<by_hand>)->Name("BM_ParticlePredictUpdate_HandWritten")->Unit(benchmark::kMicrosecond);

bool fair()
{
    particles a = start(), b = start();
    st::wyrand ga(1), gb(1);
    for (int k = 0; k < 3; ++k) {
        core(a, ga);
        by_hand(b, gb);
    }
    return std::memcmp(a.x.data(), b.x.data(), n * sizeof(v4)) == 0 && std::memcmp(a.lw.data(), b.lw.data(), n * sizeof(double)) == 0;
}

} // namespace

int main(int argc, char** argv)
{
    if (!fair()) {
        std::fprintf(stderr, "particle benchmark: fairness check FAILED - the pairs disagree; not benchmarking\n");
        return 1;
    }
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv))
        return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
