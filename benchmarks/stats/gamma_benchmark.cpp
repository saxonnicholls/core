//
//  gamma_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  snicholls::stats::gamma against the same draws written by hand over the same wyrand stream (the same normal
//  quantile, the same uniforms, the same squeeze and logarithm, the same boost below shape 1), a million draws at
//  shape 2.5 and at shape 0.4. main() runs a fairness check first and refuses to benchmark unless every draw agrees
//  to the bit.
//

#include <snicholls/core/stats/gamma.hpp>

#include <snicholls/core/math/constexpr_math.hpp>
#include <snicholls/core/stats/random.hpp>

#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

namespace st = snicholls::stats;
namespace md = snicholls::math::detail;
constexpr std::size_t n = 1 << 20;

template <int Tenths>
void core(std::vector<double>& out)
{
    st::wyrand g(1);
    for (double& x : out)
        x = st::gamma(g, Tenths / 10.0);
}

double by_hand_mt(st::wyrand& g, double a)
{
    const double d = a - 1.0 / 3.0, c = 1.0 / md::sqrt_ct(9.0 * d);
    for (;;) {
        double x = 0, v = 0;
        do {
            x = snicholls::math::normal_quantile(static_cast<double>((g() >> 12) * 2 + 1) * 0x1.0p-53);
            v = 1.0 + c * x;
        } while (v <= 0);
        v = v * v * v;
        const double u = 1.0 - static_cast<double>(g() >> 11) * 0x1.0p-53, x2 = x * x;
        if (u < 1.0 - 0.0331 * x2 * x2)
            return d * v;
        if (md::log_ct(u) < 0.5 * x2 + d * (1.0 - v + md::log_ct(v)))
            return d * v;
    }
}

template <int Tenths>
void by_hand(std::vector<double>& out)
{
    st::wyrand g(1);
    constexpr double a = Tenths / 10.0;
    for (double& x : out) {
        if (a >= 1) {
            x = by_hand_mt(g, a);
        } else {
            const double y = by_hand_mt(g, a + 1);
            x = y * md::exp_ct(md::log_ct(1.0 - static_cast<double>(g() >> 11) * 0x1.0p-53) / a);
        }
    }
}

template <void (*Draw)(std::vector<double>&)>
void BM_Draws(benchmark::State& state)
{
    std::vector<double> out(n);
    for (auto _ : state) {
        Draw(out);
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * std::int64_t(n));
}
BENCHMARK(BM_Draws<core<25>>)->Name("BM_GammaShape2_5_Core")->Unit(benchmark::kMillisecond);
BENCHMARK(BM_Draws<by_hand<25>>)->Name("BM_GammaShape2_5_HandWritten")->Unit(benchmark::kMillisecond);
BENCHMARK(BM_Draws<core<4>>)->Name("BM_GammaShape0_4_Core")->Unit(benchmark::kMillisecond);
BENCHMARK(BM_Draws<by_hand<4>>)->Name("BM_GammaShape0_4_HandWritten")->Unit(benchmark::kMillisecond);

bool fair()
{
    std::vector<double> a(n), b(n), c(n), d(n);
    core<25>(a);
    by_hand<25>(b);
    core<4>(c);
    by_hand<4>(d);
    return std::memcmp(a.data(), b.data(), n * sizeof(double)) == 0 && std::memcmp(c.data(), d.data(), n * sizeof(double)) == 0;
}

} // namespace

int main(int argc, char** argv)
{
    if (!fair()) {
        std::fprintf(stderr, "gamma benchmark: fairness check FAILED - the pairs disagree; not benchmarking\n");
        return 1;
    }
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv))
        return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
