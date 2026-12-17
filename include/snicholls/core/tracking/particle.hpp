//
//  particle.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::tracking::particle_predict`, `particle_update`, `particle_estimate` and `particle_resample`: the bootstrap particle filter's steps over the caller's particles and log weights.
/// \ingroup core
///
/// **Overview.** When the state's law is not Gaussian (a rate seen through counts, a multimodal position, a bounded
/// state), a particle filter carries it as weighted samples. These are the steps of the bootstrap filter (Gordon,
/// Salmond and Smith, 1993), Stone Soup's `ParticlePredictor` and `ParticleUpdater` with an `ESSResampler`, on spans
/// the caller owns:
///
/// - `particle_predict(particles, model, dt, sampler, g)`: each particle moved by the `transition_model` and given
///   process noise drawn from `N(0, Q(dt))` (Stone Soup's `DynamicsProposal`, `function(..., noise=True)`). `Q` is
///   factorised once by Cholesky; a zero `Q` adds no noise. `particle_predict_factored(..., l, ...)` takes the
///   factor already formed (for many steps of the same `dt`, or a singular `Q` whose square root the caller knows).
/// - `particle_update(particles, log_weights, z, sensor)`: `log wᵢ += log N(z ⊖ h(xᵢ); 0, R)`, then the weights
///   are normalised; it returns the log marginal likelihood of `z`, `log Σ wᵢ p(z | xᵢ)` (the weights normalised
///   before). Residuals wrap as the sensor's `kinds` say. `particle_update(particles, log_weights, log_likelihood)`
///   does the same for any likelihood: a count seen through a Poisson law, a classifier's score.
/// - `particle_estimate(particles, log_weights)`: the weighted mean and covariance as a `gaussian` (Stone Soup's
///   `ParticleState.mean` and `covar`: `np.average`, `np.cov(ddof=0, aweights=w)`).
/// - `particle_effective_sample_size(log_weights)` = `(Σ w)² / Σ w²`, and `particle_resample(particles,
///   log_weights, indices, scratch, g)`: systematic resampling, the weights reset to `1 / N`. Resample when the
///   effective sample size falls below half the particle count (Stone Soup's default threshold).
///
/// Particles are `fixed_vector`s for the model and sensor forms, any copyable type for the generic ones. Weights are
/// kept as logarithms, normalised so that their exponentials sum to one.
///
/// \snippet tracking/particle_demo.cpp particle
///
/// **Relationships.** `tracking/transition.hpp` (the models; `mean_reverting` for a level such as `log λ`),
/// `tracking/measurement.hpp` (the sensors), `tracking/gaussian.hpp` (`gaussian`, `whitened_squared_norm`),
/// `stats/resample.hpp` (the resampling schemes and `normalise_log_weights`), `stats/multivariate_normal.hpp`
/// (`multivariate_normal_factored`, the noise), `stats/normal.hpp` (the normal method). Ported from Stone Soup's
/// `predictor/particle.py`, `updater/particle.py` and `resampler/particle.py`; its regulariser, constraint function
/// and the multi-model, Bernoulli and PHD variants are not ported. Group: \ref core.
///
/// **Implementations.** The bootstrap filter: the transition is the proposal. The update reuses one Cholesky factor
/// of `R` for every particle. Resampling converts the log weights to weights in place (scaled by the largest), draws
/// the indices with `stats::systematic_resample`, and gathers the particles through `scratch`.
///
/// **Guarantees.** `constexpr`, no allocation: every buffer is the caller's. `noexcept` when the generator, the
/// sampler and the number type are. The draws are in a documented order: particle 0 first, each particle's `N`
/// normals in state order; `particle_resample` takes one uniform. With `normal_inverse_cdf` and a `wyrand` stream a
/// run reproduces on every platform.
///
/// **Errors.** `particle_predict` returns `linalg::error::not_positive_definite` when `Q(dt)` is nonzero and not
/// positive definite, and `particle_update`'s model form when `R` is not, the particles and weights unchanged. A
/// measurement that no particle explains leaves every log weight at minus infinity and returns minus infinity:
/// reinitialise. `particle_resample` returns `false`, changing nothing, when every log weight is minus infinity or
/// one is NaN. \pre The spans have equal lengths (asserted).
///
/// **Performance.** A 2-D constant-velocity predict (the factored form) and position update of 4096 particles,
/// against the same arithmetic written by hand, after a bit-for-bit check of every particle and weight
/// (`benchmarks/tracking/particle_benchmark.cpp`; Release, Apple clang 17, Xeon W-3245, a shared and loaded machine,
/// 2026-12-17): 3.8 million particles a second (by hand 3.8). The four normal draws per particle are most of it.
///
/// **Tests and demos.** `tests/tracking/particle_test.cpp`, `demos/tracking/particle_demo.cpp`.
///
/// **Dependencies.** `<cassert>`, `<cstddef>`, `<limits>`, `<span>`, `<type_traits>`, `geometry/angle.hpp`,
/// `linalg/fixed.hpp`, `math/constexpr_math.hpp`, `result.hpp`, `stats/multivariate_normal.hpp`,
/// `stats/normal.hpp`, `stats/random.hpp`, `stats/resample.hpp`, `tracking/gaussian.hpp`, `tracking/measurement.hpp`,
/// `tracking/transition.hpp`.
///
/// **Known issues.** The weighted covariance of `particle_estimate` is the biased (`ddof = 0`) one, as Stone Soup's;
/// with few effective particles it underestimates the spread.
///
/// **Status.** Experimental, new in 0.47.0.

#ifndef snicholls_core_tracking_particle_hpp
#define snicholls_core_tracking_particle_hpp

#include <snicholls/core/geometry/angle.hpp>
#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/math/constexpr_math.hpp>
#include <snicholls/core/result.hpp>
#include <snicholls/core/stats/multivariate_normal.hpp>
#include <snicholls/core/stats/normal.hpp>
#include <snicholls/core/stats/random.hpp>
#include <snicholls/core/stats/resample.hpp>
#include <snicholls/core/tracking/gaussian.hpp>
#include <snicholls/core/tracking/measurement.hpp>
#include <snicholls/core/tracking/transition.hpp>

#include <cassert>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>

namespace snicholls::tracking {

    namespace detail::particle {
        // The largest log weight; minus infinity for none, NaN if any is NaN
        template <typename T>
        constexpr T max_log_weight(std::span<const T> lw) noexcept(linalg::detail::nothrow_scalar<T>)
        {
            T m = -std::numeric_limits<T>::infinity();
            for (const T v : lw) {
                if (v != v)
                    return v;
                if (v > m)
                    m = v;
            }
            return m;
        }
    } // namespace detail::particle

    /// \brief Moves every particle by the model and adds process noise `L z`, `L Lᵀ = Q(dt)` already formed.
    /// \ingroup core
    /// \tparam M A `transition_model`.
    /// \tparam S A `normal_sampler`.
    /// \tparam G A `full_range_generator`.
    /// \param particles The particles, changed in place.
    /// \param model The motion model.
    /// \param dt The time step.
    /// \param l A lower-triangular square root of the process noise; only the lower triangle is read.
    /// \param sampler The normal method (by reference: Box-Muller keeps its spare).
    /// \param g The generator: `dim` normals per particle, particle 0 first.
    template <transition_model M, typename S, stats::full_range_generator G>
        requires stats::normal_sampler<std::remove_reference_t<S>, G>
    constexpr void particle_predict_factored(std::span<linalg::fixed_vector<typename M::value_type, M::dim>> particles, const M& model, typename M::value_type dt,
                                             const linalg::fixed_matrix<typename M::value_type, M::dim, M::dim>& l, S&& sampler,
                                             G& g) noexcept(noexcept(sampler(g)) && linalg::detail::nothrow_scalar<typename M::value_type>)
    {
        for (auto& x : particles)
            x = stats::multivariate_normal_factored(sampler, g, model.apply(x, dt), l);
    }

    /// \brief Moves every particle by the model and adds process noise drawn from `N(0, Q(dt))` (Stone Soup's
    /// `ParticlePredictor`).
    /// \ingroup core
    /// \tparam M A `transition_model`.
    /// \tparam S A `normal_sampler`.
    /// \tparam G A `full_range_generator`.
    /// \param particles The particles, changed in place.
    /// \param model The motion model.
    /// \param dt The time step.
    /// \param sampler The normal method.
    /// \param g The generator: `dim` normals per particle, particle 0 first; none when `Q(dt)` is zero.
    /// \return Nothing, or `linalg::error::not_positive_definite` (the particles unchanged) when `Q(dt)` is nonzero
    ///         and not positive definite.
    template <transition_model M, typename S, stats::full_range_generator G>
        requires stats::normal_sampler<std::remove_reference_t<S>, G>
    constexpr result<void, linalg::error> particle_predict(std::span<linalg::fixed_vector<typename M::value_type, M::dim>> particles, const M& model,
                                                           typename M::value_type dt, S&& sampler,
                                                           G& g) noexcept(noexcept(sampler(g)) && linalg::detail::nothrow_scalar<typename M::value_type>)
    {
        using T = typename M::value_type;
        const auto q = model.covariance(dt);
        bool zero = true;
        for (std::size_t i = 0; i < M::dim; ++i)
            for (std::size_t j = 0; j < M::dim; ++j)
                zero = zero && q(i, j) == T(0);
        if (zero) {
            for (auto& x : particles)
                x = model.apply(x, dt);
            return ok();
        }
        const auto l = linalg::cholesky(q);
        if (!l)
            return err(l.unwrap_err_unchecked());
        particle_predict_factored(particles, model, dt, *l, sampler, g);
        return ok();
    }

    /// \brief Reweights the particles by any likelihood and normalises: `log wᵢ += log_likelihood(xᵢ)`.
    /// \ingroup core
    /// \tparam X The particle type.
    /// \tparam T The number type of the weights.
    /// \tparam F A callable `T(const X&)`.
    /// \param particles The predicted particles.
    /// \param log_weights Their log weights, normalised; changed to the posterior's.
    /// \param log_likelihood `log p(z | x)` for the measurement in hand.
    /// \return The log marginal likelihood `log Σ wᵢ p(z | xᵢ)`; minus infinity when no particle explains `z`.
    template <typename X, typename T, typename F>
    constexpr T particle_update(std::span<const X> particles, std::span<T> log_weights, F&& log_likelihood) noexcept(noexcept(T(log_likelihood(particles[0]))) &&
                                                                                                                     linalg::detail::nothrow_scalar<T>)
    {
        assert(particles.size() == log_weights.size() && "snicholls::tracking::particle_update: one log weight per particle");
        for (std::size_t i = 0; i < particles.size(); ++i)
            log_weights[i] += T(log_likelihood(particles[i]));
        return stats::normalise_log_weights(log_weights);
    }

    /// \brief Reweights the particles by a sensor's Gaussian likelihood and normalises (Stone Soup's
    /// `ParticleUpdater`): `log wᵢ += log N(z ⊖ h(xᵢ); 0, R)`.
    /// \ingroup core
    /// \tparam S A `measurement_model`.
    /// \param particles The predicted particles.
    /// \param log_weights Their log weights, normalised; changed to the posterior's.
    /// \param z The measurement.
    /// \param sensor The sensor model.
    /// \return The log marginal likelihood of `z`, or `linalg::error::not_positive_definite` (nothing changed) when
    ///         `R` is not positive definite.
    template <measurement_model S>
    constexpr result<typename S::value_type, linalg::error> particle_update(std::span<const linalg::fixed_vector<typename S::value_type, S::state_dim>> particles,
                                                                            std::span<typename S::value_type> log_weights,
                                                                            const linalg::fixed_vector<typename S::value_type, S::measurement_dim>& z,
                                                                            const S& sensor) noexcept(linalg::detail::nothrow_scalar<typename S::value_type>)
    {
        using T = typename S::value_type;
        constexpr std::size_t M = S::measurement_dim;
        const auto l = linalg::cholesky(sensor.covariance());
        if (!l)
            return err(l.unwrap_err_unchecked());
        const T log_2pi = static_cast<T>(math::log(T(2) * geometry::pi<T>));
        const T c = -(linalg::cholesky_log_det(*l) + static_cast<T>(M) * log_2pi) / T(2);
        return ok(particle_update(particles, log_weights, [&](const linalg::fixed_vector<T, S::state_dim>& x) {
            return c - whitened_squared_norm(geometry::residual<S::kinds>(z, sensor.measure(x)), *l) / T(2);
        }));
    }

    /// \brief The particles' weighted mean and covariance (Stone Soup's `ParticleState.mean` and `covar`).
    /// \ingroup core
    /// \tparam T The number type.
    /// \tparam N The state dimension.
    /// \param particles The particles, at least one.
    /// \param log_weights Their log weights, not necessarily normalised, not all minus infinity.
    /// \return `{Σ wᵢ xᵢ, Σ wᵢ (xᵢ - x̄)(xᵢ - x̄)ᵀ}` with the weights normalised (the biased covariance, `ddof = 0`).
    template <linalg::scalar T, std::size_t N>
    [[nodiscard]] constexpr gaussian<T, N> particle_estimate(std::span<const linalg::fixed_vector<T, N>> particles,
                                                             std::span<const T> log_weights) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        assert(particles.size() == log_weights.size() && !particles.empty() && "snicholls::tracking::particle_estimate: one log weight per particle");
        const T top = detail::particle::max_log_weight(log_weights);
        gaussian<T, N> g{};
        T sum(0);
        for (std::size_t i = 0; i < particles.size(); ++i) {
            const T w = static_cast<T>(math::exp(log_weights[i] - top));
            sum += w;
            g.mean += particles[i] * w;
        }
        g.mean = g.mean / sum;
        for (std::size_t i = 0; i < particles.size(); ++i) {
            const T w = static_cast<T>(math::exp(log_weights[i] - top)) / sum;
            const auto d = particles[i] - g.mean;
            for (std::size_t r = 0; r < N; ++r)
                for (std::size_t c = 0; c < N; ++c)
                    g.covariance(r, c) += w * d[r] * d[c];
        }
        return g;
    }

    /// \brief The effective sample size of log weights, `(Σ w)² / Σ w²`.
    /// \ingroup core
    /// \tparam T The number type.
    /// \param log_weights The log weights, not necessarily normalised.
    /// \return Between 1 and the particle count; 0 when every log weight is minus infinity.
    template <typename T>
    [[nodiscard]] constexpr T particle_effective_sample_size(std::span<const T> log_weights) noexcept(linalg::detail::nothrow_scalar<T>)
    {
        const T top = detail::particle::max_log_weight(log_weights);
        if (!(top > -std::numeric_limits<T>::infinity()))
            return T(0);
        T s(0), s2(0);
        for (const T v : log_weights) {
            const T w = static_cast<T>(math::exp(v - top));
            s += w;
            s2 += w * w;
        }
        return s * s / s2;
    }

    /// \brief Systematic resampling of the particles by their weights; the log weights reset to `-log N`.
    /// \ingroup core
    /// \tparam X The particle type.
    /// \tparam T The number type of the weights.
    /// \tparam G A `full_range_generator`.
    /// \param particles The particles, replaced by the resampled ones.
    /// \param log_weights Their log weights, reset.
    /// \param indices Scratch for the drawn indices, one per particle; left holding them.
    /// \param scratch Scratch for the gathered particles, one per particle.
    /// \param g The generator: one uniform.
    /// \return Whether the weights allowed a draw; nothing changes when they did not.
    template <typename X, typename T, stats::full_range_generator G>
    constexpr bool particle_resample(std::span<X> particles, std::span<T> log_weights, std::span<std::size_t> indices, std::span<X> scratch,
                                     G& g) noexcept(noexcept(g()) && std::is_nothrow_copy_assignable_v<X> && linalg::detail::nothrow_scalar<T>)
    {
        assert(particles.size() == log_weights.size() && indices.size() == particles.size() && scratch.size() == particles.size() &&
               "snicholls::tracking::particle_resample: one log weight, index and scratch slot per particle");
        const T top = detail::particle::max_log_weight(std::span<const T>(log_weights));
        if (!(top > -std::numeric_limits<T>::infinity()) || top == std::numeric_limits<T>::infinity())
            return false;
        for (T& v : log_weights)
            v = static_cast<T>(math::exp(v - top));
        static_cast<void>(stats::systematic_resample(std::span<const T>(log_weights), indices, g));
        for (std::size_t i = 0; i < particles.size(); ++i)
            scratch[i] = particles[indices[i]];
        const T uniform = -static_cast<T>(math::log(static_cast<T>(particles.size())));
        for (std::size_t i = 0; i < particles.size(); ++i) {
            particles[i] = scratch[i];
            log_weights[i] = uniform;
        }
        return true;
    }

} // namespace snicholls::tracking

#endif /* snicholls_core_tracking_particle_hpp */
