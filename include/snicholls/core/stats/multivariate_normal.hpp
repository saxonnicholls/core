//
//  multivariate_normal.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::stats::multivariate_normal`: a draw from N(μ, Σ) of a fixed dimension, `μ + L z` with `L` Cholesky's factor of Σ.
/// \ingroup core
///
/// **Overview.** Correlated Gaussian noise: process noise for a transition model, measurement noise for a sensor,
/// a scenario for a risk factor. Both forms take any `normal_sampler`, so the method of the underlying normal draws
/// (the inverse CDF, Box-Muller, a quasi-random sequence) is the caller's choice:
///
/// - `multivariate_normal(sampler, g, mean, cov)` factors Σ and draws once: `error::not_positive_definite` if Σ has
///   no Cholesky factor;
/// - `multivariate_normal_factored(sampler, g, mean, l)` draws from a factor already computed, for many draws with
///   one covariance (factor once with `linalg::cholesky`, draw many times). Any `L` with `L Lᵀ = Σ` works, so a
///   semi-definite Σ (a noise-free component) is drawn from a factor the caller builds another way.
///
/// The draw is `x[i] = μ[i] + Σ_{j ≤ i} L(i, j) z[j]`, with `z[0]`, `z[1]`, ..., `z[N - 1]` taken from the sampler
/// in that order, so a seed reproduces, and a draw of dimension 1 is `μ + σ z`.
///
/// \snippet stats/multivariate_normal_demo.cpp multivariate_normal
///
/// **Relationships.** `stats/normal.hpp` (`normal_sampler`), `stats/random.hpp`, `linalg/fixed.hpp` (`fixed_vector`,
/// `fixed_matrix`, `cholesky`); `tracking/` models whose noise this draws. Group: \ref core.
///
/// **Guarantees.** `constexpr`; `noexcept` when the sampler and `T`'s arithmetic are; no allocation. Exactly `N`
/// normal draws per call, whatever the factor's zeros. NumPy's `multivariate_normal` factors Σ by SVD, so the same
/// normals give a different (equally distributed) vector there.
///
/// **Errors.** `multivariate_normal` returns `linalg::error::not_positive_definite` when Σ is not symmetric positive
/// definite to `linalg::cholesky`'s tolerance; no normals are drawn then. The factored form has no errors.
///
/// **Performance.** Not benchmarked: `N` normal draws and `N (N + 1) / 2` multiply-adds, plus `N³ / 6` for the
/// factorisation in the unfactored form.
///
/// **Tests and demos.** `tests/stats/multivariate_normal_test.cpp`, `demos/stats/multivariate_normal_demo.cpp`.
///
/// **Dependencies.** `<cstddef>`, `<type_traits>`, `linalg/fixed.hpp`, `linalg/types.hpp`, `result.hpp`,
/// `stats/normal.hpp`, `stats/random.hpp`.
///
/// **Known issues.** The normals are `double`, converted to `T`.
///
/// **Status.** Experimental, new in 0.35.0.

#ifndef snicholls_core_stats_multivariate_normal_hpp
#define snicholls_core_stats_multivariate_normal_hpp

#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/linalg/types.hpp>
#include <snicholls/core/result.hpp>
#include <snicholls/core/stats/normal.hpp>
#include <snicholls/core/stats/random.hpp>

#include <cstddef>
#include <type_traits>

namespace snicholls::stats {

    /// \brief A draw from N(μ, L Lᵀ): `μ + L z`, the normals `z[0]` to `z[N - 1]` drawn in order.
    /// \ingroup core
    /// \tparam S A `normal_sampler`.
    /// \tparam G A `full_range_generator`.
    /// \tparam T The number type.
    /// \tparam N The dimension.
    /// \param sampler The normal method (by reference: Box-Muller keeps its spare).
    /// \param g The generator.
    /// \param mean μ.
    /// \param l A lower-triangular `L` with `L Lᵀ = Σ`; only the lower triangle is read.
    /// \return The draw.
    template <typename S, full_range_generator G, typename T, std::size_t N>
        requires normal_sampler<std::remove_reference_t<S>, G>
    [[nodiscard]] constexpr linalg::fixed_vector<T, N> multivariate_normal_factored(S&& sampler, G& g, const linalg::fixed_vector<T, N>& mean,
                                                                                    const linalg::fixed_matrix<T, N, N>& l) noexcept(noexcept(sampler(g)) &&
                                                                                                                                      linalg::nothrow_scalar_v<T>)
    {
        linalg::fixed_vector<T, N> z{};
        for (std::size_t i = 0; i < N; ++i)
            z[i] = static_cast<T>(sampler(g));
        linalg::fixed_vector<T, N> x = mean;
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = 0; j <= i; ++j)
                x[i] += l(i, j) * z[j];
        return x;
    }

    /// \brief A draw from N(μ, Σ): Cholesky's factor of Σ, then `multivariate_normal_factored`.
    /// \ingroup core
    /// \tparam S A `normal_sampler`.
    /// \tparam G A `full_range_generator`.
    /// \tparam T The number type.
    /// \tparam N The dimension.
    /// \param sampler The normal method.
    /// \param g The generator: `N` normal draws, none if Σ fails.
    /// \param mean μ.
    /// \param cov Σ, symmetric positive definite.
    /// \return The draw, or `linalg::error::not_positive_definite`.
    template <typename S, full_range_generator G, typename T, std::size_t N>
        requires normal_sampler<std::remove_reference_t<S>, G>
    [[nodiscard]] constexpr result<linalg::fixed_vector<T, N>, linalg::error> multivariate_normal(S&& sampler, G& g, const linalg::fixed_vector<T, N>& mean,
                                                                                                  const linalg::fixed_matrix<T, N, N>& cov) noexcept(noexcept(sampler(g)) &&
                                                                                                                                                       linalg::nothrow_scalar_v<T>)
    {
        const auto l = linalg::cholesky(cov);
        if (!l)
            return err(l.unwrap_err_unchecked());
        return ok(multivariate_normal_factored(sampler, g, mean, *l));
    }

} // namespace snicholls::stats

#endif /* snicholls_core_stats_multivariate_normal_hpp */
