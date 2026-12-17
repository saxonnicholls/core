//
//  gamma.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::stats::gamma`, `exponential` and `beta`: Gamma(shape, scale), exponential and Beta draws from a full-range generator, reproducible from a seed.
/// \ingroup core
///
/// **Overview.** The Gamma law is the conjugate prior of a Poisson rate (`tracking/poisson_gamma.hpp`), the waiting
/// time to the k-th arrival, and, as a ratio of two, the Beta law of a bounded state (the stationary law of
/// `stochastic/jacobi.hpp`, and its simulation step). The draws:
///
/// - `gamma(g, shape, scale)`: Marsaglia and Tsang's method (*A simple method for generating gamma variables*, ACM
///   TOMS 26(3), 2000): `d = shape - 1/3`, `c = 1/sqrt(9d)`; draw a standard normal `x` until `v = 1 + c x > 0`, then
///   a uniform `u`; accept `d v³` if `u < 1 - 0.0331 x⁴` (the squeeze) or `log u < x²/2 + d (1 - v³ + log v³)`.
///   About 1.02 attempts per draw at shape 1, fewer above. For `shape < 1`, the boost: a draw at `shape + 1` times
///   `u^(1/shape)` for one more uniform.
/// - `exponential(g, rate)`: `-log(u) / rate`, one uniform in `(0, 1]`.
/// - `beta(g, a, b)`: `X / (X + Y)` for `X ~ Gamma(a)`, `Y ~ Gamma(b)`; when a shape is below 1, in logarithms, so
///   two draws that both underflow to zero still give a Beta draw.
///
/// The normals are `normal_inverse_cdf` (one generator call each), the uniforms `1 - uniform_real(g)` in `(0, 1]`
/// (so their logarithm is finite), and every operation after them is core's own IEEE arithmetic (`math`'s
/// compile-time `exp`, `log` and `sqrt` kernels, never `<cmath>`'s), so a seed gives the same draws everywhere the
/// normals are the same. `normal_quantile` itself calls `<cmath>`'s `log`, `sqrt` and `exp` at run time, so the last
/// bits of a draw can differ between standard libraries, and between a constant expression and a run-time call
/// (pinned draws are tested to 1e-13).
///
/// \snippet stats/gamma_demo.cpp gamma
///
/// **Relationships.** `stats/random.hpp` (the generators, `uniform_real`), `stats/normal.hpp` (`normal_inverse_cdf`),
/// `stats/poisson.hpp` (a Poisson draw from a Gamma rate is a negative binomial one: the Cox process of
/// `tracking/poisson_gamma.hpp`), `stochastic/jacobi.hpp` (its Beta step). Group: \ref core.
///
/// **Implementations.** One: Marsaglia-Tsang with the shape-below-one boost. A caller who wants a different normal
/// method (Box-Muller is four times faster) gives up the same-on-every-platform guarantee, so it is not offered.
///
/// **Guarantees.** `constexpr`, `noexcept` when the generator is, no allocation, no state between draws. Draw order
/// is documented: for `shape >= 1`, per attempt, the normal (repeated while `v <= 0`, which needs `x < -3 sqrt(d)`)
/// then the uniform; for `shape < 1`, the draw at `shape + 1`, then the boost's uniform; `beta` draws `X` then `Y`.
///
/// **Errors.** None. \pre `shape > 0`, `scale > 0`, `rate > 0`, `a > 0`, `b > 0` (asserted).
///
/// **Performance.** Against the same draws written by hand over the same stream, after a bit-for-bit check, a million
/// draws each (`benchmarks/stats/gamma_benchmark.cpp`; Release, Apple clang 17, Xeon W-3245, a shared and loaded
/// machine, 2026-12-17): shape 2.5, 10.4 million draws a second (by hand 9.1); shape 0.4, 4.0 million (by hand 3.9).
/// The normal's inverse CDF is most of the cost above shape 1; below it, the boost's logarithm and exponential
/// (core's own kernels, slower than `<cmath>`'s) more than double it.
///
/// **Tests and demos.** `tests/stats/gamma_test.cpp`, `demos/stats/gamma_demo.cpp`.
///
/// **Dependencies.** `<cassert>`, `math/constexpr_math.hpp`, `stats/normal.hpp`, `stats/random.hpp`.
///
/// **Known issues.** The draws follow the normal quantile's last bits (Overview). For a shape below about 0.01 a Gamma draw underflows to zero with visible probability (`u^(1/a)`
/// below the smallest double); `beta` is safe there, `gamma` returns the zero. A compiler that contracts `a * b + c`
/// into a fused multiply-add (Clang's default on ARM64) may round a few operations differently; an accept-or-reject
/// decision changes only when a draw lands within an ulp of the boundary.
///
/// **Status.** Experimental, new in 0.47.0.

#ifndef snicholls_core_stats_gamma_hpp
#define snicholls_core_stats_gamma_hpp

#include <snicholls/core/math/constexpr_math.hpp>
#include <snicholls/core/stats/normal.hpp>
#include <snicholls/core/stats/random.hpp>

#include <cassert>

namespace snicholls::stats {

    namespace detail::gamma {
        // Core's own kernels, at run time too, so the draws do not follow the platform's <cmath>.
        constexpr double exp(double x) noexcept { return math::detail::exp_ct(x); }
        constexpr double log(double x) noexcept { return math::detail::log_ct(x); }
        constexpr double sqrt(double x) noexcept { return math::detail::sqrt_ct(x); }

        // A uniform in (0, 1]: 1 - k 2^-53 is exact for every k, and its logarithm is finite.
        template <typename G>
        constexpr double unit_above(G& g) noexcept(noexcept(g()))
        {
            return 1.0 - uniform_real(g);
        }

        // Marsaglia-Tsang for shape >= 1, scale 1.
        template <typename G>
        constexpr double marsaglia_tsang(G& g, double shape) noexcept(noexcept(g()))
        {
            const double d = shape - 1.0 / 3.0, c = 1.0 / sqrt(9.0 * d);
            for (;;) {
                double x = 0, v = 0;
                do {
                    x = normal_inverse_cdf{}(g);
                    v = 1.0 + c * x;
                } while (v <= 0);
                v = v * v * v;
                const double u = unit_above(g), x2 = x * x;
                if (u < 1.0 - 0.0331 * x2 * x2)
                    return d * v;
                if (log(u) < 0.5 * x2 + d * (1.0 - v + log(v)))
                    return d * v;
            }
        }

        // The logarithm of a Gamma(shape, 1) draw, in the same draw order as stats::gamma.
        template <typename G>
        constexpr double log_gamma_draw(G& g, double shape) noexcept(noexcept(g()))
        {
            if (shape >= 1)
                return log(marsaglia_tsang(g, shape));
            const double y = marsaglia_tsang(g, shape + 1);
            return log(y) + log(unit_above(g)) / shape;
        }
    } // namespace detail::gamma

    /// \brief An exponential draw, `-log(u) / rate` for one uniform `u` in `(0, 1]`.
    /// \ingroup core
    /// \tparam G A `full_range_generator`.
    /// \param g The generator: one call.
    /// \param rate The rate, above zero (the mean is `1 / rate`).
    /// \return The draw, at least zero and finite.
    template <full_range_generator G>
    [[nodiscard]] constexpr double exponential(G& g, double rate = 1.0) noexcept(noexcept(g()))
    {
        assert(rate > 0 && "snicholls::stats::exponential: the rate is above zero");
        return -detail::gamma::log(detail::gamma::unit_above(g)) / rate;
    }

    /// \brief A Gamma(shape, scale) draw: Marsaglia and Tsang's method, boosted below shape 1.
    /// \ingroup core
    /// \tparam G A `full_range_generator`.
    /// \param g The generator: per attempt a normal then a uniform; below shape 1, one more uniform after.
    /// \param shape The shape `k`, above zero.
    /// \param scale The scale `θ`, above zero: the mean is `k θ`, the variance `k θ²`.
    /// \return The draw.
    template <full_range_generator G>
    [[nodiscard]] constexpr double gamma(G& g, double shape, double scale = 1.0) noexcept(noexcept(g()))
    {
        namespace d = detail::gamma;
        assert(shape > 0 && scale > 0 && "snicholls::stats::gamma: the shape and the scale are above zero");
        if (shape >= 1)
            return d::marsaglia_tsang(g, shape) * scale;
        const double y = d::marsaglia_tsang(g, shape + 1);
        return y * d::exp(d::log(d::unit_above(g)) / shape) * scale;
    }

    /// \brief A Beta(a, b) draw: `X / (X + Y)` for Gamma draws `X` and `Y`, in logarithms when a shape is below 1.
    /// \ingroup core
    /// \tparam G A `full_range_generator`.
    /// \param g The generator: the draws of `X`, then those of `Y`.
    /// \param a The first shape, above zero.
    /// \param b The second shape, above zero: the mean is `a / (a + b)`.
    /// \return The draw, in `[0, 1]`.
    template <full_range_generator G>
    [[nodiscard]] constexpr double beta(G& g, double a, double b) noexcept(noexcept(g()))
    {
        namespace d = detail::gamma;
        assert(a > 0 && b > 0 && "snicholls::stats::beta: the shapes are above zero");
        if (a >= 1 && b >= 1) {
            const double x = d::marsaglia_tsang(g, a);
            const double y = d::marsaglia_tsang(g, b);
            return x / (x + y);
        }
        const double lx = d::log_gamma_draw(g, a);
        const double ly = d::log_gamma_draw(g, b);
        return 1.0 / (1.0 + d::exp(ly - lx));
    }

} // namespace snicholls::stats

#endif /* snicholls_core_stats_gamma_hpp */
