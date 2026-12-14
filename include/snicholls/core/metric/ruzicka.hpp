//
//  ruzicka.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::metric::ruzicka_similarity` and `weighted_jaccard`: the Jaccard index and distance of two non-negative weight vectors.
/// \ingroup core
///
/// **Overview.** The weighted Jaccard (Ruzicka) similarity of two non-negative vectors is
/// `Σ min(aᵢ, bᵢ) / Σ max(aᵢ, bᵢ)`: the overlap of two histograms, two discrete distributions, two bags of weighted
/// features. On 0/1 vectors it is the Jaccard index of the sets they mark. `weighted_jaccard` is the distance
/// `1 - ruzicka_similarity`, a metric on the non-negative orthant (Kosub 2019), so any search structure or set metric
/// takes it as its base metric.
///
/// | Function | Value | `is_metric` |
/// |---|---|---|
/// | `ruzicka_similarity(a, b)` | `Σ min(aᵢ, bᵢ) / Σ max(aᵢ, bᵢ)`, in `[0, 1]`; 1 for two all-zero vectors | (a similarity) |
/// | `weighted_jaccard{}(a, b)` | `1 - ruzicka_similarity(a, b)`, in `[0, 1]`; 0 for two all-zero vectors | yes |
///
/// Identical vectors give similarity 1; vectors with disjoint supports give 0. Two all-zero vectors are taken as
/// identical (similarity 1, distance 0), as `jaccard` takes two empty bit sets. For bit sets packed in words use
/// `jaccard` (`metric/binary.hpp`), which counts bits instead.
///
/// The sums run in index order, the minima and the maxima each in one accumulator, so the result agrees to the last
/// bit with `np.minimum(a, b).sum() / np.maximum(a, b).sum()` while NumPy sums sequentially (fewer than 8 elements;
/// above that NumPy sums pairwise).
///
/// \snippet metric/ruzicka_demo.cpp ruzicka
///
/// **Relationships.** `metric/concepts.hpp` (any `point`: `std::array`, `std::span`, `linalg::fixed_vector`, a type
/// of the caller's), `metric/binary.hpp` (`jaccard` on bits), `metric/sets.hpp`. Group: \ref core.
///
/// **Guarantees.** `constexpr`, `noexcept` when the coordinate reads are, no allocation. Computed in `distance_t`:
/// the common floating type, `double` for integer weights, or a number class such as `math::dual`.
///
/// **Errors.** None. \pre Every coordinate is non-negative, and the points are of one length; a negative weight
/// gives a value outside `[0, 1]`.
///
/// **Performance.** Not benchmarked: two comparisons and two additions per coordinate, one division.
///
/// **Tests and demos.** `tests/metric/ruzicka_test.cpp`, `demos/metric/ruzicka_demo.cpp`.
///
/// **Dependencies.** `<cstddef>`, `metric/concepts.hpp`.
///
/// **Known issues.** A NaN coordinate gives NaN. Not differentiable where `aᵢ = bᵢ` (a min and a max meet).
///
/// **Status.** Experimental, new in 0.36.1.

#ifndef snicholls_core_metric_ruzicka_hpp
#define snicholls_core_metric_ruzicka_hpp

#include <snicholls/core/metric/concepts.hpp>

#include <cstddef>

namespace snicholls::metric {

    /// \brief The weighted Jaccard (Ruzicka) similarity `Σ min(aᵢ, bᵢ) / Σ max(aᵢ, bᵢ)` of two non-negative vectors.
    /// \ingroup core
    /// \tparam A A `point` of non-negative coordinates.
    /// \tparam B A compatible `point` of non-negative coordinates.
    /// \param a One vector.
    /// \param b The other, of the same length.
    /// \return In `[0, 1]`: 1 when `a == b`, including two all-zero vectors; 0 when the supports are disjoint.
    /// \pre Every `aᵢ` and `bᵢ` is non-negative.
    template <point A, point B>
        requires compatible_points<A, B>
    [[nodiscard]] constexpr distance_t<A, B> ruzicka_similarity(const A& a, const B& b) noexcept(noexcept(coordinate(a, 0)) && noexcept(coordinate(b, 0)))
    {
        using T = distance_t<A, B>;
        T low(0), high(0);
        const std::size_t n = dimension(a);
        for (std::size_t i = 0; i < n; ++i) {
            const T x = static_cast<T>(coordinate(a, i)), y = static_cast<T>(coordinate(b, i));
            low = low + (x < y ? x : y);
            high = high + (x < y ? y : x);
        }
        return high == T(0) ? T(1) : low / high;
    }

    /// \brief The weighted Jaccard distance `1 - Σ min(aᵢ, bᵢ) / Σ max(aᵢ, bᵢ)`: a metric on non-negative vectors.
    /// \ingroup core
    struct weighted_jaccard {
        static constexpr bool is_metric = true;  ///< It obeys the triangle inequality on the non-negative orthant.
        /// \brief The distance. \tparam A A `point`. \tparam B A compatible `point`. \param a One vector.
        /// \param b The other. \return `1 - ruzicka_similarity(a, b)`, in `[0, 1]`; 0 for two all-zero vectors.
        /// \pre Every coordinate is non-negative.
        template <point A, point B>
            requires compatible_points<A, B>
        [[nodiscard]] constexpr distance_t<A, B> operator()(const A& a, const B& b) const noexcept(noexcept(coordinate(a, 0)) && noexcept(coordinate(b, 0)))
        {
            return distance_t<A, B>(1) - ruzicka_similarity(a, b);
        }
    };

} // namespace snicholls::metric

#endif // snicholls_core_metric_ruzicka_hpp
