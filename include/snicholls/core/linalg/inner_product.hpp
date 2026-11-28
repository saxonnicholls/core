//
//  inner_product.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief Inner products as types, each defined by its metric tensor G: `euclidean`, `weighted`, `spd` (Mahalanobis), `minkowski_eta` and a position-dependent `metric_field`, with `inner`, `norm`, `distance`, `angle`, `project` and `gram_schmidt` over `fixed_vector`.
/// \ingroup core
///
/// **Overview.** An inner product is `⟨a, b⟩ = aᵀ G b` for a symmetric metric tensor G. Which G is a compile-time
/// choice, so it is a type, and every function below is one template over it:
///
/// | Type | G | definite | Use |
/// |---|---|---|---|
/// | `euclidean` | the identity | yes | `inner(euclidean{}, a, b)` is `linalg::dot(a, b)`, bit for bit |
/// | `weighted<W>` | `diag(w)`, W a `fixed_vector` of positive weights | yes | scaled features, per-axis units |
/// | `spd<M>` | a symmetric positive definite matrix M | yes | any fixed Riemannian metric |
/// | `spd<M, spd_form::inverse_cholesky>` | `S⁻¹`, held as `L` with `L Lᵀ = S` | yes | Mahalanobis: S a covariance, never inverted |
/// | `tensor<M>` | any symmetric M | no | an indefinite metric read from a field |
/// | `minkowski_eta<Space, signature>` | `diag(-1, 1, 1, 1)` (or `diag(1, -1, -1, -1)`) | no | special relativity's interval |
/// | `metric_field<F>` | `g(x)`, a callable of the position | as declared | curved spaces: `at(x)` is the tensor there |
///
/// - `inner(G, a, b)`, `squared_norm(G, a)` and `squared_distance(G, a, b)` for every G (the last two may be negative
///   when G is indefinite: the Minkowski interval).
/// - For a definite G: `norm(G, a)`, `distance(G, a, b)`, `angle(G, a, b)` (in `[0, π]`, 0 when either is zero),
///   `project(G, a, onto)` (also for an indefinite G, away from null vectors) and `gram_schmidt(G, columns)`
///   (modified Gram-Schmidt: the columns made G-orthonormal, a dependent column becomes zero).
/// - `make_weighted(w)`, `make_spd(g)`, `spd_from_covariance(S)` (Cholesky, so `result`), `make_metric_field(f)`.
/// - A metric field: `inner(G, x, a, b)`, `squared_norm(G, x, a)` and `norm(G, x, a)` at the point x, and
///   `distance(G, a, b)` with the tensor at the midpoint (exact for a constant field, a local approximation of the
///   geodesic distance otherwise).
///
/// Every function is a template on the vectors' element type, a closed scalar: `double`, `float`, and `math::dual`,
/// so a distance under any of these metrics differentiates by `math::gradient`. The tensor's elements may be of a
/// plainer type than the vectors' (a `double` tensor and dual vectors): they are converted, as constants.
///
/// \snippet linalg/inner_product_demo.cpp inner_product
///
/// **Relationships.** `linalg/fixed.hpp` (`fixed_vector`, `dot`, `lower_solve`, `cholesky`), `math/scalar.hpp`
/// (`op::sqrt`, `op::acos`, `op::select`), `math/autodiff.hpp` (gradients through these), `metric/` (whose `dot`,
/// `euclidean` and `mahalanobis` are the Euclidean and `spd` cases here, on any point type). A G of the caller's is
/// any type with `static constexpr bool definite` and a member `inner(a, b)`. Group: \ref core.
///
/// **Implementations.** `euclidean` calls `dot`. `weighted` sums `w_i a_i b_i`. `spd` in tensor form computes
/// `Σ_i a_i (Σ_j G_ij b_j)`; in inverse-Cholesky form it solves `L y = a` and `L z = b` and returns `y·z`, and its
/// squared norm is `‖L⁻¹ a‖²` from one solve, the arithmetic of `tracking::whitened_squared_norm`. `minkowski_eta`
/// adds or subtracts `a_i b_i` by the sign of axis i. `angle` is `acos` of the cosine clamped to `[-1, 1]`.
///
/// **Guarantees.** `constexpr`, allocation-free, recursion-free, `noexcept` exactly when the element type's arithmetic
/// is (`float`, `double`). Each inner product is a loop of compile-time length. The types are aggregates, trivially
/// copyable when their tensor is. `\pre` for `spd`: the matrix is symmetric positive definite (not checked; build it
/// with `spd_from_covariance` to have the factorisation checked). Complexity: O(N) for the diagonal metrics, O(N²)
/// for `spd` and `tensor`, O(N² K) for `gram_schmidt` of K columns.
///
/// **Errors.** `spd_from_covariance`: `error::not_positive_definite`. Nothing else fails: a zero vector has angle 0
/// and projects onto nothing (the zero vector), a dependent column of `gram_schmidt` becomes zero.
///
/// **Performance.** `benchmarks/linalg/inner_product_benchmark.cpp`, 4,096 points (Intel Xeon W-3245, macOS 26, Apple clang 17, Release, 2026-11-29): `inner` under a
/// 6 x 6 `spd` 58.3 million a second, the same loops by hand 56.2 million (bit-identical); the gradient of a 6-D
/// Mahalanobis distance by one `dual<double, 6>` pass 4.6 million a second, written by hand (two triangular solves)
/// 13.0 million. Where a gradient is on the hot path and N is large, write it by hand.
///
/// **Tests and demos.** `tests/linalg/inner_product_test.cpp` (every metric at compile time, `dot` and `metric::dot`
/// as the Euclidean case, Gram-Schmidt orthonormality, gradients by dual against closed forms and central
/// differences), `demos/linalg/inner_product_demo.cpp`.
///
/// **Dependencies.** `<concepts>`, `<cstddef>`, `<cstdint>`, `<type_traits>`, `linalg/fixed.hpp`, `math/scalar.hpp`,
/// `result.hpp` (for `spd_from_covariance`; the heaviest part).
///
/// **Known issues.** Not differentiable where a norm is zero (`norm` and `distance` at `a == b`: the square root's
/// derivative is infinite, a dual gives NaN or infinity) and `angle` at 0 and π (`acos`' derivative is infinite):
/// optimise `squared_distance`, which is smooth everywhere. Symbolic values cannot be `fixed_matrix` elements, so
/// these functions take closed scalars only.
///
/// **Status.** New in 0.29.0, experimental.

#ifndef snicholls_core_linalg_inner_product_hpp
#define snicholls_core_linalg_inner_product_hpp

#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/math/scalar.hpp>
#include <snicholls/core/result.hpp>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace snicholls::linalg {

    /// \cond SNICHOLLS_DETAIL
    namespace detail::ip {
        template <typename U>
        inline constexpr bool nt = linalg::detail::nothrow_scalar<U>;

        // aᵀ M b for a square matrix of another element type, converted
        template <typename U, typename T, std::size_t N>
        constexpr U quadratic(const fixed_matrix<T, N, N>& m, const fixed_vector<U, N>& a, const fixed_vector<U, N>& b) noexcept(nt<U>)
        {
            U s(0);
            for (std::size_t i = 0; i < N; ++i) {
                U row(0);
                for (std::size_t j = 0; j < N; ++j)
                    row += static_cast<U>(m(i, j)) * b[j];
                s += a[i] * row;
            }
            return s;
        }

        template <typename X>
        constexpr X clamp_unit(const X& c) noexcept(nt<X>)
        {
            return c > X(1) ? X(1) : c < X(-1) ? X(-1) : c;
        }
    } // namespace detail::ip
    /// \endcond

    /// \brief An inner product: a type with `static constexpr bool definite` (G positive definite) and a member `inner(a, b)`.
    /// \ingroup core
    /// \tparam G The type.
    template <typename G>
    concept inner_product_space = requires {
        { std::remove_cvref_t<G>::definite } -> std::convertible_to<bool>;
    };

    /// \brief An inner product whose G is positive definite: it has a norm, a distance and angles.
    /// \ingroup core
    /// \tparam G The type.
    template <typename G>
    concept definite_inner_product = inner_product_space<G> && bool(std::remove_cvref_t<G>::definite);

    /// \brief The standard inner product, G the identity: `inner(euclidean{}, a, b)` is `dot(a, b)`.
    /// \ingroup core
    struct euclidean {
        static constexpr bool definite = true;   ///< G = I is positive definite.

        /// \brief `aᵀ b`. \tparam U The element type. \tparam N The dimension.
        /// \param a A vector. \param b Another. \return `dot(a, b)`.
        template <scalar U, std::size_t N>
        [[nodiscard]] constexpr U inner(const fixed_vector<U, N>& a, const fixed_vector<U, N>& b) const noexcept(detail::ip::nt<U>)
        {
            return dot(a, b);
        }
    };

    /// \brief A diagonal metric, G = diag(w): `Σ w_i a_i b_i`.
    /// \ingroup core
    /// \tparam W The weights' type, a `fixed_vector<T, N>`.
    template <typename W>
    struct weighted {
        static constexpr bool definite = true;            ///< Positive definite, for positive weights.
        static constexpr std::size_t dimension = W::rows; ///< N.
        W weights{};                                      ///< `w`, one positive weight per axis.

        /// \brief `Σ w_i a_i b_i`. \tparam U The element type (the weights are converted to it).
        /// \param a A vector. \param b Another. \return The inner product.
        template <scalar U>
        [[nodiscard]] constexpr U inner(const fixed_vector<U, dimension>& a, const fixed_vector<U, dimension>& b) const noexcept(detail::ip::nt<U>)
        {
            U s(0);
            for (std::size_t i = 0; i < dimension; ++i)
                s += static_cast<U>(weights[i]) * a[i] * b[i];
            return s;
        }
    };

    /// \brief How an `spd` holds its tensor.
    /// \ingroup core
    enum class spd_form : std::uint8_t {
        tensor = 0,            ///< The matrix is G itself.
        inverse_cholesky = 1,  ///< The matrix is `L`, lower triangular with `L Lᵀ = S` and G = `S⁻¹` (Mahalanobis).
    };

    /// \brief A symmetric positive definite metric tensor: `aᵀ G b`.
    /// \ingroup core
    /// \tparam M The matrix type, a square `fixed_matrix<T, N, N>`.
    /// \tparam Form Whether the matrix is G, or the Cholesky factor of G's inverse.
    template <typename M, spd_form Form = spd_form::tensor>
    struct spd {
        static_assert(M::rows == M::cols, "snicholls::linalg::spd: the metric tensor is square");
        static constexpr bool definite = true;              ///< Positive definite, by precondition.
        static constexpr std::size_t dimension = M::rows;   ///< N.
        static constexpr spd_form form = Form;              ///< How `matrix` is read.
        M matrix{};                                         ///< G, or `L` with `L Lᵀ = G⁻¹`.

        /// \brief `aᵀ G b`. \tparam U The element type (the matrix is converted to it).
        /// \param a A vector. \param b Another. \return The inner product.
        template <scalar U>
        [[nodiscard]] constexpr U inner(const fixed_vector<U, dimension>& a, const fixed_vector<U, dimension>& b) const noexcept(detail::ip::nt<U>)
            requires(Form == spd_form::tensor)
        {
            return detail::ip::quadratic(matrix, a, b);
        }
        /// \brief `(L⁻¹ a)·(L⁻¹ b)` = `aᵀ S⁻¹ b`. \tparam U The element type.
        /// \param a A vector. \param b Another. \return The inner product.
        template <scalar U>
        [[nodiscard]] constexpr U inner(const fixed_vector<U, dimension>& a, const fixed_vector<U, dimension>& b) const noexcept(detail::ip::nt<U>)
            requires(Form == spd_form::inverse_cholesky)
        {
            const auto l = element_cast<U>(matrix);
            return dot(lower_solve(l, a), lower_solve(l, b));
        }
        /// \brief `‖L⁻¹ a‖²` = `aᵀ S⁻¹ a`, from one solve. \tparam U The element type.
        /// \param a The vector. \return The squared norm.
        template <scalar U>
        [[nodiscard]] constexpr U squared_norm(const fixed_vector<U, dimension>& a) const noexcept(detail::ip::nt<U>)
            requires(Form == spd_form::inverse_cholesky)
        {
            return linalg::squared_norm(lower_solve(element_cast<U>(matrix), a));
        }
    };

    /// \brief Any symmetric metric tensor, not necessarily definite (Lorentzian, or read from a field): `aᵀ G b`.
    /// \ingroup core
    /// \tparam M The matrix type, a square `fixed_matrix<T, N, N>`.
    template <typename M>
    struct tensor {
        static_assert(M::rows == M::cols, "snicholls::linalg::tensor: the metric tensor is square");
        static constexpr bool definite = false;             ///< Not assumed definite.
        static constexpr std::size_t dimension = M::rows;   ///< N.
        M matrix{};                                         ///< G.

        /// \brief `aᵀ G b`. \tparam U The element type. \param a A vector. \param b Another. \return The inner product.
        template <scalar U>
        [[nodiscard]] constexpr U inner(const fixed_vector<U, dimension>& a, const fixed_vector<U, dimension>& b) const noexcept(detail::ip::nt<U>)
        {
            return detail::ip::quadratic(matrix, a, b);
        }
    };

    /// \brief The sign convention of a Lorentzian metric.
    /// \ingroup core
    enum class signature : std::uint8_t {
        mostly_plus = 0,   ///< `diag(-1, 1, ..., 1)`: spacelike intervals positive (MTW, Wald).
        mostly_minus = 1,  ///< `diag(1, -1, ..., -1)`: timelike intervals positive (particle physics).
    };

    /// \brief The Minkowski metric η on `1 + Space` dimensions, time first: `±(-a₀b₀ + Σ aᵢbᵢ)`.
    /// \ingroup core
    /// \tparam Space The spatial dimensions, 3 by default.
    /// \tparam S The signature.
    template <std::size_t Space = 3, signature S = signature::mostly_plus>
    struct minkowski_eta {
        static constexpr bool definite = false;              ///< Indefinite: intervals may be negative or null.
        static constexpr std::size_t dimension = Space + 1;  ///< N, time included.
        static constexpr signature sign_convention = S;      ///< The signature.

        /// \brief η's diagonal element on axis i. \param i The axis, 0 for time. \return -1 or +1.
        [[nodiscard]] static constexpr int component(std::size_t i) noexcept
        {
            const bool time = i == 0;
            return (time == (S == signature::mostly_plus)) ? -1 : 1;
        }

        /// \brief `Σ η_ii a_i b_i`. \tparam U The element type.
        /// \param a A vector. \param b Another. \return The inner product.
        template <scalar U>
        [[nodiscard]] constexpr U inner(const fixed_vector<U, dimension>& a, const fixed_vector<U, dimension>& b) const noexcept(detail::ip::nt<U>)
        {
            U s(0);
            for (std::size_t i = 0; i < dimension; ++i) {
                const U t = a[i] * b[i];
                s = component(i) < 0 ? s - t : s + t;
            }
            return s;
        }
    };

    /// \brief A metric that depends on the position: `g(x)` is the tensor at x, a `fixed_matrix<U, N, N>` for a vector of `U`.
    /// \ingroup core
    /// \tparam F The field, a callable generic in the element type (so that x may be a vector of duals).
    /// \tparam Definite Whether `g(x)` is positive definite everywhere (a Riemannian metric) or not (Lorentzian).
    template <typename F, bool Definite = true>
    struct metric_field {
        static constexpr bool definite_everywhere = Definite;   ///< As declared (not `definite`: a field is not itself an inner product).
        F field{};                                   ///< `x -> g(x)`.

        /// \brief The tensor at x: an `spd` (definite) or a `tensor`. \param x The position. \return It.
        template <scalar U, std::size_t N>
        [[nodiscard]] constexpr auto at(const fixed_vector<U, N>& x) const noexcept(noexcept(field(x)))
        {
            using M = std::remove_cvref_t<decltype(field(x))>;
            using G = std::conditional_t<Definite, spd<M>, tensor<M>>;
            return G{field(x)};
        }
    };

    /// \brief A diagonal metric from its weights. \tparam T The element type. \tparam N The dimension.
    /// \ingroup core
    /// \param w The positive weights. \return `weighted{w}`.
    template <scalar T, std::size_t N>
    [[nodiscard]] constexpr weighted<fixed_vector<T, N>> make_weighted(const fixed_vector<T, N>& w) noexcept(detail::ip::nt<T>)
    {
        return {w};
    }

    /// \brief An SPD metric from its tensor, unchecked. \tparam T The element type. \tparam N The dimension.
    /// \ingroup core
    /// \param g G, symmetric positive definite. \return `spd{g}`.
    template <scalar T, std::size_t N>
    [[nodiscard]] constexpr spd<fixed_matrix<T, N, N>> make_spd(const fixed_matrix<T, N, N>& g) noexcept(detail::ip::nt<T>)
    {
        return {g};
    }

    /// \brief The Mahalanobis metric of a covariance S: G = `S⁻¹`, held as S's Cholesky factor.
    /// \ingroup core
    /// \tparam T The element type. \tparam N The dimension.
    /// \param s The covariance, symmetric positive definite.
    /// \return The metric, or `error::not_positive_definite`.
    template <scalar T, std::size_t N>
    [[nodiscard]] constexpr result<spd<fixed_matrix<T, N, N>, spd_form::inverse_cholesky>, error> spd_from_covariance(const fixed_matrix<T, N, N>& s) noexcept(detail::ip::nt<T>)
    {
        const auto l = cholesky(s);
        if (!l)
            return err(l.unwrap_err_unchecked());
        return ok(spd<fixed_matrix<T, N, N>, spd_form::inverse_cholesky>{*l});
    }

    /// \brief A metric field from a callable. \tparam Definite Whether g(x) is positive definite.
    /// \ingroup core
    /// \tparam F The callable. \param f `x -> g(x)`. \return The field.
    template <bool Definite = true, typename F>
    [[nodiscard]] constexpr metric_field<std::decay_t<F>, Definite> make_metric_field(F&& f) noexcept(std::is_nothrow_constructible_v<std::decay_t<F>, F&&>)
    {
        return {static_cast<F&&>(f)};
    }

    /// \brief The inner product `⟨a, b⟩ = aᵀ G b`.
    /// \ingroup core
    /// \tparam G The inner product. \tparam U The element type. \tparam N The dimension.
    /// \param g The inner product. \param a A vector. \param b Another.
    /// \return `⟨a, b⟩`.
    template <inner_product_space G, scalar U, std::size_t N>
        requires requires(const G& g, const fixed_vector<U, N>& a) { { g.inner(a, a) } -> std::same_as<U>; }
    [[nodiscard]] constexpr U inner(const G& g, const fixed_vector<U, N>& a, const fixed_vector<U, N>& b) noexcept(noexcept(g.inner(a, b)))
    {
        return g.inner(a, b);
    }

    /// \brief `⟨a, a⟩`, by the metric's own member when it has one (`spd`'s inverse-Cholesky form solves once).
    /// \ingroup core
    /// \tparam G The inner product. \tparam U The element type. \tparam N The dimension.
    /// \param g The inner product. \param a The vector.
    /// \return `⟨a, a⟩`: negative or zero for a timelike or null vector under an indefinite G.
    template <inner_product_space G, scalar U, std::size_t N>
        requires requires(const G& g, const fixed_vector<U, N>& a) { { g.squared_norm(a) } -> std::same_as<U>; }
    [[nodiscard]] constexpr U squared_norm(const G& g, const fixed_vector<U, N>& a) noexcept(noexcept(g.squared_norm(a)))
    {
        return g.squared_norm(a);
    }

    /// \brief `⟨a, a⟩`, as `inner(g, a, a)`.
    /// \ingroup core
    /// \tparam G The inner product. \tparam U The element type. \tparam N The dimension.
    /// \param g The inner product. \param a The vector. \return `⟨a, a⟩`.
    template <inner_product_space G, scalar U, std::size_t N>
        requires(!requires(const G& g, const fixed_vector<U, N>& a) { g.squared_norm(a); }) &&
                requires(const G& g, const fixed_vector<U, N>& a) { { g.inner(a, a) } -> std::same_as<U>; }
    [[nodiscard]] constexpr U squared_norm(const G& g, const fixed_vector<U, N>& a) noexcept(noexcept(g.inner(a, a)))
    {
        return g.inner(a, a);
    }

    /// \brief `‖a‖_G = √⟨a, a⟩`, for a definite G.
    /// \ingroup core
    /// \tparam G The inner product. \tparam U The element type. \tparam N The dimension.
    /// \param g The inner product. \param a The vector. \return The norm.
    template <definite_inner_product G, scalar U, std::size_t N>
    [[nodiscard]] constexpr U norm(const G& g, const fixed_vector<U, N>& a) noexcept(noexcept(squared_norm(g, a)))
    {
        return static_cast<U>(math::op::sqrt(squared_norm(g, a)));
    }

    /// \brief `⟨a - b, a - b⟩`: the squared distance, or the interval under an indefinite G. Smooth everywhere: what to optimise.
    /// \ingroup core
    /// \tparam G The inner product. \tparam U The element type. \tparam N The dimension.
    /// \param g The inner product. \param a A point. \param b Another. \return The squared distance.
    template <inner_product_space G, scalar U, std::size_t N>
    [[nodiscard]] constexpr U squared_distance(const G& g, const fixed_vector<U, N>& a, const fixed_vector<U, N>& b) noexcept(noexcept(squared_norm(g, a)))
    {
        return squared_norm(g, a - b);
    }

    /// \brief `‖a - b‖_G`, for a definite G. Not differentiable at `a == b`.
    /// \ingroup core
    /// \tparam G The inner product. \tparam U The element type. \tparam N The dimension.
    /// \param g The inner product. \param a A point. \param b Another. \return The distance.
    template <definite_inner_product G, scalar U, std::size_t N>
    [[nodiscard]] constexpr U distance(const G& g, const fixed_vector<U, N>& a, const fixed_vector<U, N>& b) noexcept(noexcept(squared_norm(g, a)))
    {
        return norm(g, a - b);
    }

    /// \brief The angle between two vectors under a definite G, in `[0, π]`; 0 when either is zero.
    /// \ingroup core
    /// \tparam G The inner product. \tparam U The element type. \tparam N The dimension.
    /// \param g The inner product. \param a A vector. \param b Another.
    /// \return `acos(⟨a, b⟩ / (‖a‖ ‖b‖))`, the cosine clamped to `[-1, 1]`.
    template <definite_inner_product G, scalar U, std::size_t N>
    [[nodiscard]] constexpr U angle(const G& g, const fixed_vector<U, N>& a, const fixed_vector<U, N>& b) noexcept(noexcept(inner(g, a, b)))
    {
        const U aa = squared_norm(g, a), bb = squared_norm(g, b);
        if (!(aa > U(0)) || !(bb > U(0)))
            return U(0);
        const U c = inner(g, a, b) / static_cast<U>(math::op::sqrt(aa * bb));
        return static_cast<U>(math::op::acos(detail::ip::clamp_unit(c)));
    }

    /// \brief The projection of `a` onto `onto` under G: `(⟨a, u⟩ / ⟨u, u⟩) u`; zero when `⟨u, u⟩` is zero.
    /// \ingroup core
    /// \tparam G The inner product. \tparam U The element type. \tparam N The dimension.
    /// \param g The inner product. \param a The vector. \param onto The direction u.
    /// \return The component of `a` along `u`.
    template <inner_product_space G, scalar U, std::size_t N>
    [[nodiscard]] constexpr fixed_vector<U, N> project(const G& g, const fixed_vector<U, N>& a, const fixed_vector<U, N>& onto) noexcept(noexcept(inner(g, a, onto)))
    {
        const U uu = squared_norm(g, onto);
        if (!(uu > U(0)) && !(uu < U(0)))
            return fixed_vector<U, N>{};
        return onto * (inner(g, a, onto) / uu);
    }

    /// \brief The columns made G-orthonormal by modified Gram-Schmidt, in order; a column dependent on the earlier ones becomes zero.
    /// \ingroup core
    /// \tparam G The inner product, definite. \tparam U The element type. \tparam N The dimension. \tparam K The columns.
    /// \param g The inner product. \param columns The vectors, as the columns of an N x K matrix.
    /// \param tolerance A column whose remaining norm is at most this, relative to its original norm, counts as dependent.
    /// \return Q with `⟨q_i, q_j⟩ = δ_ij` for the nonzero columns, spanning what the first columns span.
    template <definite_inner_product G, scalar U, std::size_t N, std::size_t K>
    [[nodiscard]] constexpr fixed_matrix<U, N, K> gram_schmidt(const G& g, const fixed_matrix<U, N, K>& columns, std::type_identity_t<U> tolerance = U(1e-12)) noexcept(
        noexcept(inner(g, std::declval<const fixed_vector<U, N>&>(), std::declval<const fixed_vector<U, N>&>())))
    {
        fixed_matrix<U, N, K> q{};
        for (std::size_t k = 0; k < K; ++k) {
            fixed_vector<U, N> v{};
            for (std::size_t i = 0; i < N; ++i)
                v[i] = columns(i, k);
            const U original = norm(g, v);
            for (std::size_t j = 0; j < k; ++j) {
                fixed_vector<U, N> e{};
                for (std::size_t i = 0; i < N; ++i)
                    e[i] = q(i, j);
                v -= e * inner(g, v, e);
            }
            const U n = norm(g, v);
            if (!(n > tolerance * original))
                continue;
            for (std::size_t i = 0; i < N; ++i)
                q(i, k) = v[i] / n;
        }
        return q;
    }

    /// \brief `⟨a, b⟩` at the point x of a metric field: `aᵀ g(x) b`.
    /// \ingroup core
    /// \tparam F The field. \tparam D Whether it is definite. \tparam U The element type. \tparam N The dimension.
    /// \param g The field. \param x The point. \param a A tangent vector at x. \param b Another.
    /// \return The inner product.
    template <typename F, bool D, scalar U, std::size_t N>
    [[nodiscard]] constexpr U inner(const metric_field<F, D>& g, const fixed_vector<U, N>& x, const fixed_vector<U, N>& a, const fixed_vector<U, N>& b) noexcept(noexcept(g.at(x)))
    {
        return inner(g.at(x), a, b);
    }

    /// \brief `⟨a, a⟩` at the point x of a metric field.
    /// \ingroup core
    /// \tparam F The field. \tparam D Whether it is definite. \tparam U The element type. \tparam N The dimension.
    /// \param g The field. \param x The point. \param a A tangent vector at x. \return The squared norm.
    template <typename F, bool D, scalar U, std::size_t N>
    [[nodiscard]] constexpr U squared_norm(const metric_field<F, D>& g, const fixed_vector<U, N>& x, const fixed_vector<U, N>& a) noexcept(noexcept(g.at(x)))
    {
        return squared_norm(g.at(x), a);
    }

    /// \brief `‖a‖` at the point x of a definite metric field.
    /// \ingroup core
    /// \tparam F The field. \tparam U The element type. \tparam N The dimension.
    /// \param g The field. \param x The point. \param a A tangent vector at x. \return The norm.
    template <typename F, scalar U, std::size_t N>
    [[nodiscard]] constexpr U norm(const metric_field<F, true>& g, const fixed_vector<U, N>& x, const fixed_vector<U, N>& a) noexcept(noexcept(g.at(x)))
    {
        return norm(g.at(x), a);
    }

    /// \brief The distance between nearby points of a definite metric field, with the tensor at the midpoint: `‖b - a‖_{g((a + b) / 2)}`.
    ///
    /// Exact for a constant field; otherwise a local approximation of the geodesic distance, good while g changes
    /// little between a and b. Geodesics themselves (integrating the geodesic equation) are not here.
    /// \ingroup core
    /// \tparam F The field. \tparam U The element type. \tparam N The dimension.
    /// \param g The field. \param a A point. \param b Another. \return The approximate distance.
    template <typename F, scalar U, std::size_t N>
    [[nodiscard]] constexpr U distance(const metric_field<F, true>& g, const fixed_vector<U, N>& a, const fixed_vector<U, N>& b) noexcept(noexcept(g.at(a)))
    {
        return norm(g.at((a + b) / U(2)), a - b);
    }

} // namespace snicholls::linalg

#endif // snicholls_core_linalg_inner_product_hpp
