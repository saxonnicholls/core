//
//  kmeans.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::stats::kmeans`, `lloyd` and `assign`: k-means clustering as SciPy's `scipy.cluster.vq.kmeans` does it.
/// \ingroup core
///
/// **Overview.** k-means splits points into `k` clusters, each represented by its centroid, so that the mean
/// distance from a point to its nearest centroid (the *distortion*) is small. Lloyd's algorithm alternates two
/// steps from a starting set of centroids: assign each point to its nearest centroid, then move each centroid to
/// the mean of its points. `kmeans` runs it from several random starts and keeps the best.
///
/// The semantics are SciPy 1.18.1's (`scipy/cluster/vq/_vq_impl.py`, `_vq.pyx`), detail for detail, so a result
/// can be checked against Python:
///
/// - `assign` is SciPy's `vq`: the Euclidean distance `sqrt(sum (c - o)^2)` over the features in order, the
///   nearest centroid by strict `<` (a tie goes to the lower index); it returns the mean distance.
/// - `lloyd` is SciPy's `_kmeans`: it passes until the mean distance changes by no more than `thresh` from the
///   pass before, so it makes at least two passes. Each pass assigns, then replaces every centroid by the mean of
///   its points, summed in point order, and drops a centroid that has no points (the rest keep their order). The
///   distortion returned is measured once more, on the final centroids.
/// - `kmeans` is SciPy's `kmeans` with an integer `k`: `restarts` runs (SciPy's `iter`), each from `k` distinct
///   points chosen by the caller's `pick`, and the first run of lowest distortion wins (strict `<`).
///
/// \snippet stats/kmeans_demo.cpp kmeans
///
/// The starting points come from `pick(indices, n)`, which fills `indices` with distinct indices below `n`.
/// `random_points(g)` draws them with Floyd's algorithm through `uniform_index`; a recorded set of SciPy's starts
/// is replayed by a `pick` that copies them, which is how parity is tested.
///
/// **Relationships.** `linalg/fixed.hpp` (`fixed_vector`, the point type), `stats/random.hpp` (`uniform_index`),
/// `result.hpp`. Group: \ref core.
///
/// **Guarantees.** `constexpr`, no allocation: the caller passes every buffer. `noexcept` except through `pick`.
/// Reproducible for a given `pick`. `assign`: O(n k D). `lloyd`: O(n k D) per pass. `kmeans`: `restarts` times that.
///
/// **Errors.** `kmeans_error::no_points`, `no_clusters` (k = 0), `too_many_clusters` (k > n), `short_buffer` (a
/// buffer shorter than its documented length).
///
/// **Performance.** See `benchmarks/stats/kmeans_benchmark.cpp` and `BENCHMARKS.md`.
///
/// **Tests and demos.** `tests/stats/kmeans_test.cpp`, `demos/stats/kmeans_demo.cpp`.
///
/// **Dependencies.** `<concepts>`, `<cstddef>`, `<cstdint>`, `<limits>`, `<ranges>`, `<span>`, `<type_traits>`,
/// `linalg/fixed.hpp`, `math/constexpr_math.hpp`, `result.hpp`, `stats/random.hpp`.
///
/// **Known issues.** SciPy measures distance with BLAS's expansion `|o|^2 - 2 o.c + |c|^2` when there are five
/// features or more; core always uses the direct form, which is more accurate, so for `D >= 5` parity is to
/// rounding and a near-tie may go the other way. NumPy's `mean` sums pairwise and core sums in order: parity is to
/// rounding (about 1e-15 relative). k-means++ and mini-batch are not here.
///
/// **Status.** Experimental, new in 0.39.0.

#ifndef snicholls_core_stats_kmeans_hpp
#define snicholls_core_stats_kmeans_hpp

#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/math/constexpr_math.hpp>
#include <snicholls/core/result.hpp>
#include <snicholls/core/stats/random.hpp>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ranges>
#include <span>
#include <type_traits>

namespace snicholls::stats {

    namespace detail::kmeans {
        template <typename P>
        inline constexpr bool is_point = false;
        template <std::floating_point T, std::size_t D>
        inline constexpr bool is_point<linalg::fixed_matrix<T, D, 1>> = true;
        template <typename P>
        using scalar_t = typename std::ranges::range_value_t<P>::value_type;
    } // namespace detail::kmeans

    /// \brief A contiguous, sized range of points, each a `linalg::fixed_vector<T, D>` of a floating-point `T`.
    /// \ingroup core
    template <typename R>
    concept point_range = std::ranges::contiguous_range<R> && std::ranges::sized_range<R>
        && detail::kmeans::is_point<std::remove_cv_t<std::ranges::range_value_t<R>>>;

    /// \brief Why k-means could not run.
    /// \ingroup core
    enum class kmeans_error : std::uint8_t {
        no_points = 1,          ///< There are no points.
        no_clusters = 2,        ///< `k` is 0.
        too_many_clusters = 3,  ///< `k` is more than the points.
        short_buffer = 4,       ///< A buffer is shorter than its documented length.
    };

    /// \brief What a clustering found.
    /// \ingroup core
    /// \tparam T The element type.
    template <typename T>
    struct kmeans_result {
        std::size_t k = 0;          ///< The centroids kept, at most the `k` asked for: the first `k` of the caller's buffer.
        T distortion{};             ///< The mean distance from a point to its nearest kept centroid.
        std::size_t iterations = 0; ///< The passes of the run kept (at least 2).
    };

    /// \brief Assigns each point to its nearest centroid (SciPy's `vq`).
    /// \ingroup core
    /// \tparam P A `point_range`.
    /// \tparam C A `point_range` of the same point type.
    /// \param points The points.
    /// \param centroids The centroids. \pre not empty.
    /// \param labels Receives each point's centroid index; at least as long as the points (\pre).
    /// \return The mean distance from a point to its centroid, 0 for no points.
    template <point_range P, point_range C>
        requires std::same_as<std::ranges::range_value_t<P>, std::remove_cv_t<std::ranges::range_value_t<C>>>
    [[nodiscard]] constexpr auto assign(const P& points, const C& centroids, std::span<std::size_t> labels) noexcept
    {
        using point = std::ranges::range_value_t<P>;
        using T = typename point::value_type;
        const std::span<const point> ps(points);
        const std::span<const point> cs(centroids);
        T total{};
        for (std::size_t i = 0; i < ps.size(); ++i) {
            T best{};
            std::size_t at = 0;
            for (std::size_t c = 0; c < cs.size(); ++c) {
                T d2{};
                for (std::size_t f = 0; f < point::rows; ++f) {
                    const T e = cs[c][f] - ps[i][f];
                    d2 += e * e;
                }
                if (c == 0 || d2 < best) {
                    best = d2;
                    at = c;
                }
            }
            labels[i] = at;
            total += math::sqrt(best);
        }
        return ps.empty() ? T{} : total / static_cast<T>(ps.size());
    }

    /// \brief Lloyd's algorithm from the caller's starting centroids (SciPy's `_kmeans`).
    /// \ingroup core
    /// \tparam P A `point_range`.
    /// \tparam C A mutable `point_range` of the same point type.
    /// \param points The points.
    /// \param centroids The starting centroids, `k` of them; receives the result's centroids in its first `k`.
    /// \param labels Receives each point's centroid among those kept; at least as long as the points.
    /// \param counts Working space; at least `k` long.
    /// \param thresh Stop when the mean distance changes by no more than this from one pass to the next.
    /// \return The result, or a `kmeans_error`.
    template <point_range P, point_range C>
        requires std::same_as<std::ranges::range_value_t<P>, std::ranges::range_value_t<C>>
    [[nodiscard]] constexpr auto lloyd(const P& points, C&& centroids, std::span<std::size_t> labels, std::span<std::size_t> counts,
                                       detail::kmeans::scalar_t<P> thresh = detail::kmeans::scalar_t<P>(1e-5)) noexcept
        -> result<kmeans_result<detail::kmeans::scalar_t<P>>, kmeans_error>
    {
        using point = std::ranges::range_value_t<P>;
        using T = typename point::value_type;
        const std::span<const point> ps(points);
        std::span<point> cs(centroids);
        if (ps.empty())
            return err(kmeans_error::no_points);
        if (cs.empty())
            return err(kmeans_error::no_clusters);
        if (labels.size() < ps.size() || counts.size() < cs.size())
            return err(kmeans_error::short_buffer);
        T previous = std::numeric_limits<T>::infinity();
        T diff = previous;
        std::size_t passes = 0;
        while (diff > thresh) {
            const T mean = stats::assign(ps, cs, labels);
            for (std::size_t c = 0; c < cs.size(); ++c) {
                cs[c] = point{};
                counts[c] = 0;
            }
            for (std::size_t i = 0; i < ps.size(); ++i) {
                ++counts[labels[i]];
                for (std::size_t f = 0; f < point::rows; ++f)
                    cs[labels[i]][f] += ps[i][f];
            }
            std::size_t kept = 0;
            for (std::size_t c = 0; c < cs.size(); ++c) {
                if (counts[c] == 0)
                    continue;
                for (std::size_t f = 0; f < point::rows; ++f)
                    cs[kept][f] = cs[c][f] / static_cast<T>(counts[c]);
                ++kept;
            }
            cs = cs.first(kept);
            diff = previous > mean ? previous - mean : mean - previous;
            previous = mean;
            ++passes;
        }
        return ok(kmeans_result<T>{cs.size(), stats::assign(ps, cs, labels), passes});
    }

    /// \brief k-means from `restarts` starts of `k` distinct points each (SciPy's `kmeans` with an integer `k`).
    /// \ingroup core
    /// \tparam P A `point_range`.
    /// \tparam B A mutable `point_range` of the same point type.
    /// \tparam W A mutable `point_range` of the same point type.
    /// \tparam Pick `pick(std::span<std::size_t> indices, std::size_t n)` fills `indices` with distinct indices below `n`.
    /// \param points The points.
    /// \param k The clusters wanted.
    /// \param pick Chooses each start.
    /// \param restarts The runs, at least 1 (0 is taken as 1).
    /// \param best Receives the best run's centroids in its first `k`; at least `k` long.
    /// \param trial Working space; at least `k` long.
    /// \param labels Receives each point's centroid in `best`; at least as long as the points.
    /// \param counts Working space; at least `k` long.
    /// \param thresh As for `lloyd`.
    /// \return The best run's result, or a `kmeans_error`.
    template <point_range P, point_range B, point_range W, typename Pick>
        requires std::same_as<std::ranges::range_value_t<P>, std::ranges::range_value_t<B>>
        && std::same_as<std::ranges::range_value_t<P>, std::ranges::range_value_t<W>> && std::invocable<Pick&, std::span<std::size_t>, std::size_t>
    [[nodiscard]] constexpr auto kmeans(const P& points, std::size_t k, Pick&& pick, std::size_t restarts, B&& best, W&& trial,
                                        std::span<std::size_t> labels, std::span<std::size_t> counts,
                                        detail::kmeans::scalar_t<P> thresh = detail::kmeans::scalar_t<P>(1e-5))
        noexcept(std::is_nothrow_invocable_v<Pick&, std::span<std::size_t>, std::size_t>)
        -> result<kmeans_result<detail::kmeans::scalar_t<P>>, kmeans_error>
    {
        using point = std::ranges::range_value_t<P>;
        using T = typename point::value_type;
        const std::span<const point> ps(points);
        const std::span<point> bs(best);
        const std::span<point> ts(trial);
        if (ps.empty())
            return err(kmeans_error::no_points);
        if (k == 0)
            return err(kmeans_error::no_clusters);
        if (k > ps.size())
            return err(kmeans_error::too_many_clusters);
        if (bs.size() < k || ts.size() < k || labels.size() < ps.size() || counts.size() < k)
            return err(kmeans_error::short_buffer);
        kmeans_result<T> kept{};
        for (std::size_t r = 0; r == 0 || r < restarts; ++r) {
            pick(counts.first(k), ps.size());
            for (std::size_t c = 0; c < k; ++c)
                ts[c] = ps[counts[c]];
            const auto run = stats::lloyd(ps, ts.first(k), labels, counts, thresh).unwrap_unchecked();
            if (r == 0 || run.distortion < kept.distortion) {
                kept = run;
                for (std::size_t c = 0; c < run.k; ++c)
                    bs[c] = ts[c];
            }
        }
        static_cast<void>(stats::assign(ps, bs.first(kept.k), labels));
        return ok(kept);
    }

    /// \brief A `pick` for `kmeans` drawing distinct indices uniformly with Floyd's algorithm through `uniform_index`.
    /// \ingroup core
    /// \tparam G A `full_range_generator`.
    /// \param g The generator, held by reference: it must outlive the picker.
    /// \return The picker: `k` draws per start, in no particular order, without allocation.
    template <full_range_generator G>
    [[nodiscard]] constexpr auto random_points(G& g) noexcept
    {
        return [&g](std::span<std::size_t> indices, std::size_t n) noexcept(noexcept(g())) {
            const std::size_t k = indices.size();
            for (std::size_t j = n - k, filled = 0; j < n; ++j, ++filled) {
                std::size_t t = static_cast<std::size_t>(uniform_index(g, j + 1));
                for (std::size_t q = 0; q < filled; ++q)
                    if (indices[q] == t)
                        t = j;
                indices[filled] = t;
            }
        };
    }

} // namespace snicholls::stats

#endif /* snicholls_core_stats_kmeans_hpp */
