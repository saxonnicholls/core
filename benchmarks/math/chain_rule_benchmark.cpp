//
//  chain_rule_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  math::chain of a platform offset (an affine map of the 4-state) and a bearing-range measurement model, value and
//  2 x 4 Jacobian per state, against the same arithmetic written by hand (the offset, the model's measure and
//  jacobian at the offset state, the product with the offset's matrix, in that order), and against linearise of the
//  fused formula in dual<double, 4>, over 4,096 states drawn at random. main() runs a fairness check first and
//  refuses to benchmark if chain and the hand-written product disagree on any state by a single bit, or the fused
//  dual pass by more than rounding (CLAUDE.md "Zero overhead").
//

#include <snicholls/core/math/chain_rule.hpp>

#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/tracking/measurement.hpp>

#include <benchmark/benchmark.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

namespace math = snicholls::math;
namespace linalg = snicholls::linalg;
namespace tracking = snicholls::tracking;
using state = linalg::fixed_vector<double, 4>;
using radar = tracking::bearing_range<double, 4, std::array<std::size_t, 2>{0, 2}>;
using answer = math::value_and_jacobian<double, 2, 4>;

std::vector<state> make_states()
{
    std::vector<state> out(4096);
    std::uint64_t x = 0x243f6a8885a308d3ULL;
    auto uniform = [&] { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return static_cast<double>(x >> 11) * 0x1.0p-53; };
    for (state& s : out) s = state{{2000 * uniform() - 1000, 20 * uniform() - 10, 2000 * uniform() - 1000, 20 * uniform() - 10}};
    return out;
}

const std::vector<state>& states()
{
    static const auto s = make_states();
    return s;
}

const radar sensor{{{1e-4, 0, 0, 4}}, {{-100.0, 50.0}}};
// The platform's offset: a lever arm and a small shear between the position and velocity
const linalg::fixed_matrix<double, 4, 4> offset_a{{1, 0.5, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0.5, 0, 0, 0, 1}};
const state offset_b{{12.0, 0.0, -7.0, 0.0}};

const auto composed = math::chain(math::linearised(sensor), math::affine(offset_a, offset_b));

answer by_chain(const state& x) noexcept { return composed(x); }

answer by_hand(const state& x) noexcept
{
    const state y = offset_a * x + offset_b;
    return {sensor.measure(y), sensor.jacobian(y) * offset_a};
}

answer by_fused_duals(const state& x) noexcept
{
    return math::linearise([](const auto& s) { return sensor.h(linalg::element_cast<typename std::remove_cvref_t<decltype(s)>::value_type>(offset_a) * s +
                                                                linalg::element_cast<typename std::remove_cvref_t<decltype(s)>::value_type>(offset_b)); },
                           x);
}

template <typename F>
void run(benchmark::State& st, F f)
{
    for (auto _ : st)
        for (const state& s : states()) {
            auto v = f(s);
            benchmark::DoNotOptimize(v);
        }
    st.SetItemsProcessed(st.iterations() * static_cast<std::int64_t>(states().size()));
}

void chain_linearised_models(benchmark::State& st) { run(st, by_chain); }
void chain_by_hand(benchmark::State& st) { run(st, by_hand); }
void chain_fused_duals(benchmark::State& st) { run(st, by_fused_duals); }

BENCHMARK(chain_linearised_models);
BENCHMARK(chain_by_hand);
BENCHMARK(chain_fused_duals);

} // namespace

int main(int argc, char** argv)
{
    for (const state& s : states()) {
        const answer a = by_chain(s), b = by_hand(s), c = by_fused_duals(s);
        bool close = true;
        for (std::size_t i = 0; i < 2; ++i)
            for (std::size_t j = 0; j < 4; ++j) close = close && std::fabs(c.jacobian(i, j) - b.jacobian(i, j)) <= 1e-12 * (1 + std::fabs(b.jacobian(i, j)));
        if (a.value != b.value || a.jacobian != b.jacobian || !close) {
            std::fprintf(stderr, "chain_rule_benchmark: the fairness check failed: the sides disagree\n");
            return 1;
        }
    }
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
