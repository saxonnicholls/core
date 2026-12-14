//
//  poisson.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::stats::poisson`: a Poisson(λ) count from a full-range generator, for any λ ≥ 0, the same on every platform.
/// \ingroup core
///
/// **Overview.** Counts of independent events in a window: clutter detections per scan, target births per step,
/// arrivals per second. `poisson(g, lambda)` is NumPy's `random.poisson(lambda)` in method, not in stream (NumPy draws
/// its uniforms differently), and works for any rate:
///
/// - λ < 10: inversion by sequential search from 0, one uniform per draw;
/// - λ ≥ 10: Hörmann's transformed rejection with squeeze (PTRS, 1993), two uniforms per attempt, about 1.1 attempts
///   per draw for every λ, so the cost does not grow with the rate.
///
/// \snippet stats/poisson_demo.cpp poisson
///
/// **Relationships.** `stats/random.hpp` (the generators, `uniform_real`), `stats/normal.hpp` (the normal draws),
/// `stats/multivariate_normal.hpp`; `stats/bootstrap.hpp` keeps its own Poisson(1) table, tuned for 32-bit draws.
/// Group: \ref core.
///
/// **Guarantees.** `constexpr`, `noexcept` when the generator is, no allocation, no state between draws. The
/// uniforms are consumed in a documented order (one `uniform_real` for λ < 10; for λ ≥ 10, per attempt, `U` then
/// `V`), and every operation after them is core's own IEEE arithmetic (`math`'s compile-time `exp` and `log`
/// kernels, never `<cmath>`'s), so a seed gives the same counts on every platform, as `normal_inverse_cdf` does.
///
/// **Errors.** None. \pre `0 <= lambda < 2^52` (asserted).
///
/// **Performance.** Not benchmarked. λ < 10: about λ + 1 multiply-adds and one `exp`; λ ≥ 10: two uniforms, a
/// handful of multiplies and, in about one draw in eight, three logarithms and a Stirling series.
///
/// **Tests and demos.** `tests/stats/poisson_test.cpp`, `demos/stats/poisson_demo.cpp`.
///
/// **Dependencies.** `<cassert>`, `<cstdint>`, `math/constexpr_math.hpp`, `stats/random.hpp`.
///
/// **Known issues.** A compiler that contracts `a * b + c` into a fused multiply-add (Clang's default on ARM64) may
/// round a few operations differently; an accept-or-reject decision changes only when a draw lands within an ulp
/// of the boundary.
///
/// **Status.** Experimental, new in 0.35.0.

#ifndef snicholls_core_stats_poisson_hpp
#define snicholls_core_stats_poisson_hpp

#include <snicholls/core/math/constexpr_math.hpp>
#include <snicholls/core/stats/random.hpp>

#include <cassert>
#include <cstdint>

namespace snicholls::stats {

    namespace detail::poisson {
        // Core's own kernels, at run time too, so the draws do not follow the platform's <cmath>.
        constexpr double exp(double x) noexcept { return math::detail::exp_ct(x); }
        constexpr double log(double x) noexcept { return math::detail::log_ct(x); }
        constexpr double sqrt(double x) noexcept { return math::detail::sqrt_ct(x); }

        // log k!: exact products up to 15! (exact in a double), Stirling's series for log Γ(k + 1) beyond, its first
        // omitted term below 1e-12.
        constexpr double log_factorial(double k) noexcept
        {
            if (k < 16) {
                double f = 1;
                for (double i = 2; i <= k; ++i)
                    f *= i;
                return log(f);
            }
            const double x = k + 1, r = 1 / (x * x);
            return (x - 0.5) * log(x) - x + 0.91893853320467274178 + (1.0 / 12 - (1.0 / 360 - r / 1260) * r) / x;
        }

        // A uniform in (0, 1]: its logarithm is finite.
        template <typename G>
        constexpr double half_open_above(G& g) noexcept(noexcept(g()))
        {
            return static_cast<double>((random_u64(g) >> 11) + 1) * 0x1.0p-53;
        }
    } // namespace detail::poisson

    /// \brief A Poisson(λ) count: inversion below λ = 10, Hörmann's PTRS from 10.
    /// \ingroup core
    /// \tparam G A `full_range_generator`.
    /// \param g The generator: for λ < 10 one `uniform_real`; for λ ≥ 10, per attempt, `U = uniform_real - 1/2`
    ///          then `V` in `(0, 1]` from one more 64-bit draw.
    /// \param lambda The mean, `0 <= lambda < 2^52`.
    /// \return The count.
    template <full_range_generator G>
    [[nodiscard]] constexpr std::uint64_t poisson(G& g, double lambda) noexcept(noexcept(g()))
    {
        namespace d = detail::poisson;
        assert(lambda >= 0 && lambda < 0x1.0p52 && "snicholls::stats::poisson: the mean is in [0, 2^52)");
        if (lambda < 10) {
            const double u = uniform_real(g);
            double p = d::exp(-lambda), f = p;
            std::uint64_t k = 0;
            while (u >= f && p > 0) {   // p reaches 0 only if rounding left f below u: k is then far in the tail
                ++k;
                p *= lambda / static_cast<double>(k);
                f += p;
            }
            return k;
        }
        const double s = d::sqrt(lambda), log_lambda = d::log(lambda);
        const double b = 0.931 + 2.53 * s, a = -0.059 + 0.02483 * b;
        const double log_alpha = d::log(1.1239 + 1.1328 / (b - 3.4)), vr = 0.9277 - 3.6224 / (b - 2);
        for (;;) {
            const double u = uniform_real(g) - 0.5;
            const double v = d::half_open_above(g);
            const double us = 0.5 - (u < 0 ? -u : u);
            const double k = math::floor((2 * a / us + b) * u + lambda + 0.43);
            if (us >= 0.07 && v <= vr)
                return static_cast<std::uint64_t>(k);
            if (k < 0 || (us < 0.013 && v > us))
                continue;
            if (d::log(v) + log_alpha - d::log(a / (us * us) + b) <= -lambda + k * log_lambda - d::log_factorial(k))
                return static_cast<std::uint64_t>(k);
        }
    }

} // namespace snicholls::stats

#endif /* snicholls_core_stats_poisson_hpp */
