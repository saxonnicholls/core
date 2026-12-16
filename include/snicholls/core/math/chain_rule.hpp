//
//  chain_rule.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief The chain rule as function composition: maps that carry their Jacobians, composed, fanned out and run side by side.
/// \ingroup core
///
/// **Overview.** A *linearised map* is any callable `f(x)` that returns `value_and_jacobian<T, M, N>`: its value at
/// `x` and its Jacobian there (the shape `linearise` returns). This header composes them as functions, so the chain
/// rule is written once, here, and never by hand at a call site:
///
/// | Combinator            | Value                       | Jacobian                                    |
/// |-----------------------|-----------------------------|---------------------------------------------|
/// | `chain(g, f)`         | `g(f(x))`                   | `J_g(f(x)) · J_f(x)`, right to left          |
/// | `fanout(f, g)`        | `(f(x), g(x))` stacked      | `J_f` above `J_g`                            |
/// | `parallel<N1>(f, g)`  | `(f(x₁), g(x₂))` stacked    | `diag(J_f, J_g)`, `x₁` the first `N1` inputs |
///
/// The two mistakes a hand-written chain rule makes cannot be written: `J_g` is evaluated at `f(x)`, never at `x`,
/// and the product is `(K x M)(M x N)`, so a shape mismatch is a compile error. `chain(h, g, f)` folds right to left
/// as `fn::compose` does; `fanout` takes any number of maps.
///
/// Maps come from:
///
/// - `by_duals(f)`: a template lambda, differentiated by `linearise` (dual numbers);
/// - `linearised(model)`: anything with `state_dim`, `measure(x)` and `jacobian(x)` (core's measurement models);
/// - `linearised(model, dt)`: anything with `dim`, `apply(x, dt)` and `jacobian(x, dt)`, the step bound;
/// - `from_parts(f, df)`: a value function and its Jacobian function;
/// - `affine(a, b)`, `linear(a)`: `x -> A x + b`, whose Jacobian is `A`.
///
/// Two companions: `jvp(f, x, v)`, the directional derivative `J v` of a template lambda without forming `J` (one
/// tangent instead of N), and `linearise_inverse(f, x)`, the Jacobian of `f⁻¹` at `f(x)`, which is `J_f(x)⁻¹`.
///
/// \snippet math/chain_rule_demo.cpp chain
///
/// Use it when the pieces already have Jacobians (a tracking model's analytic `jacobian`, a coordinate conversion,
/// a platform's pose ahead of a sensor model) or come from different places. When the whole composition is one
/// formula you can write as a template, `linearise(fused, x)` is the same derivative in one dual pass;
/// `fn::compose` composes template lambdas before `linearise` or `jvp` sees them. Reverse mode (one output over many
/// inputs) needs a tape and is not here, as in `math/autodiff.hpp`.
///
/// **Relationships.** `math/autodiff.hpp` (`value_and_jacobian`, `linearise`), `linalg/fixed.hpp` (`stack`,
/// `block_diagonal`, `inverse`), `functional/combinators.hpp` (`fn::compose`, the same fold for plain functions),
/// `tracking/measurement.hpp` and `tracking/transition.hpp` (models that `linearised` adapts). Group: \ref core.
///
/// **Guarantees.** Everything is `constexpr`, allocation-free and recursion-free at run time; a combinator holds its
/// maps by value; building one is `noexcept` exactly when copying them is, and calling one exactly when they and the
/// matrix arithmetic are. `chain` costs one evaluation of
/// each map and one matrix product per link. Numerically, `chain` is associative up to rounding (exactly so where
/// the products are exact).
///
/// **Errors.** `linearise_inverse`: `linalg::error::singular` when `J_f(x)` is singular. Nothing else fails.
///
/// **Performance.** `benchmarks/math/chain_rule_benchmark.cpp`, a platform offset (affine, 4 x 4) then a
/// bearing-range model, value and 2 x 4 Jacobian per state over 4,096 states: `chain(linearised(model), affine(...))`
/// 53 ns, the identical arithmetic by hand 62 ns (bit-for-bit the same answer; the difference is noise), `linearise`
/// of the fused formula in `dual<double, 4>` 175 ns (Intel Xeon W-3245, macOS 26, Apple clang 17, Release,
/// 2026-12-16, a loaded machine). Chaining analytic Jacobians is the fast path; duals pay N tangents through every
/// operation, the sensor's rotation included.
///
/// **Tests and demos.** `tests/math/chain_rule_test.cpp` (each combinator against `linearise` of the fused formula and
/// against central differences, associativity, `det(J_{g∘f}) = det J_g · det J_f`, the inverse identity, the
/// adapters on core's tracking models, `noexcept` propagation), `demos/math/chain_rule_demo.cpp`.
///
/// **Dependencies.** `<array>`, `<cstddef>`, `<type_traits>`, `<utility>`, `math/autodiff.hpp` (which brings
/// `linalg/fixed.hpp` and `result.hpp`, the heavy part).
///
/// **Known issues.** Each link forms its Jacobian whole, so a `chain` of `by_duals` pieces does a matrix product per
/// link that `linearise` of the fused formula does not; where every piece is a template lambda, fuse them with
/// `fn::compose` and differentiate once. Where the pieces have analytic Jacobians, `chain` is the faster route.
///
/// **Status.** New in 0.38.0, experimental.

#ifndef snicholls_core_math_chain_rule_hpp
#define snicholls_core_math_chain_rule_hpp

#include <snicholls/core/math/autodiff.hpp>

#include <array>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace snicholls::math {

    namespace detail::chain_rule {

        template <typename R>
        struct is_value_and_jacobian : std::false_type {};
        template <typename T, std::size_t M, std::size_t N>
        struct is_value_and_jacobian<value_and_jacobian<T, M, N>> : std::true_type {};

        template <typename T>
        inline constexpr bool nt = linalg::detail::nothrow_scalar<T>;

        // g after f: J_g at f(x), times J_f at x
        template <typename G, typename F>
        struct chained {
            G g;
            F f;
            template <scalar T, std::size_t N>
            [[nodiscard]] constexpr auto operator()(const linalg::fixed_vector<T, N>& x) const
                noexcept(noexcept(std::declval<const F&>()(x)) && noexcept(std::declval<const G&>()(std::declval<const F&>()(x).value)) && nt<T>)
            {
                const auto inner = f(x);
                const auto outer = g(inner.value);
                const auto j = outer.jacobian * inner.jacobian;
                return value_and_jacobian<T, decltype(j)::rows, N>{outer.value, j};
            }
        };

        // f and g of the same input, stacked
        template <typename F, typename G>
        struct fanned {
            F f;
            G g;
            template <scalar T, std::size_t N>
            [[nodiscard]] constexpr auto operator()(const linalg::fixed_vector<T, N>& x) const
                noexcept(noexcept(std::declval<const F&>()(x)) && noexcept(std::declval<const G&>()(x)) && nt<T>)
            {
                const auto a = f(x);
                const auto b = g(x);
                const auto j = linalg::stack(a.jacobian, b.jacobian);
                return value_and_jacobian<T, decltype(j)::rows, N>{linalg::stack(a.value, b.value), j};
            }
        };

        // f of the first N1 inputs, g of the rest
        template <std::size_t N1, typename F, typename G>
        struct side_by_side {
            F f;
            G g;
            template <scalar T, std::size_t N>
            [[nodiscard]] constexpr auto operator()(const linalg::fixed_vector<T, N>& x) const
                noexcept(noexcept(std::declval<const F&>()(std::declval<linalg::fixed_vector<T, N1>>())) &&
                         noexcept(std::declval<const G&>()(std::declval<linalg::fixed_vector<T, N - N1>>())) && nt<T>)
            {
                static_assert(N1 > 0 && N1 < N, "snicholls::math::parallel: the split N1 must leave inputs on both sides");
                const auto a = f(linalg::block<0, 0, N1, 1>(x));
                const auto b = g(linalg::block<N1, 0, N - N1, 1>(x));
                const auto j = linalg::block_diagonal(a.jacobian, b.jacobian);
                return value_and_jacobian<T, decltype(j)::rows, N>{linalg::stack(a.value, b.value), j};
            }
        };

        template <typename F>
        struct duals {
            F f;
            template <scalar T, std::size_t N>
            [[nodiscard]] constexpr auto operator()(const linalg::fixed_vector<T, N>& x) const noexcept(noexcept(linearise(std::declval<const F&>(), x)))
            {
                return linearise(f, x);
            }
        };

        template <typename F, typename D>
        struct parts {
            F f;
            D df;
            template <scalar T, std::size_t N>
            [[nodiscard]] constexpr auto operator()(const linalg::fixed_vector<T, N>& x) const
                noexcept(noexcept(std::declval<const F&>()(x)) && noexcept(std::declval<const D&>()(x)) && nt<T>)
            {
                auto j = df(x);
                return value_and_jacobian<T, decltype(j)::rows, N>{f(x), j};
            }
        };

        template <typename T, std::size_t M, std::size_t N>
        struct affine_map {
            linalg::fixed_matrix<T, M, N> a{};
            linalg::fixed_vector<T, M> b{};
            [[nodiscard]] constexpr value_and_jacobian<T, M, N> operator()(const linalg::fixed_vector<T, N>& x) const noexcept(nt<T>)
            {
                return {a * x + b, a};
            }
        };

        template <typename T, std::size_t M, std::size_t N>
        struct linear_map {
            linalg::fixed_matrix<T, M, N> a{};
            [[nodiscard]] constexpr value_and_jacobian<T, M, N> operator()(const linalg::fixed_vector<T, N>& x) const noexcept(nt<T>)
            {
                return {a * x, a};
            }
        };

        template <typename Model>
        struct measurement {
            Model m;
            using T = typename Model::value_type;
            [[nodiscard]] constexpr value_and_jacobian<T, Model::measurement_dim, Model::state_dim> operator()(const linalg::fixed_vector<T, Model::state_dim>& x) const
                noexcept(noexcept(m.measure(x)) && noexcept(m.jacobian(x)) && nt<T>)
            {
                return {m.measure(x), m.jacobian(x)};
            }
        };

        template <typename Model>
        struct transition {
            Model m;
            using T = typename Model::value_type;
            T dt;
            [[nodiscard]] constexpr value_and_jacobian<T, Model::dim, Model::dim> operator()(const linalg::fixed_vector<T, Model::dim>& x) const
                noexcept(noexcept(m.apply(x, dt)) && noexcept(m.jacobian(x, dt)) && nt<T>)
            {
                return {m.apply(x, dt), m.jacobian(x, dt)};
            }
        };

        struct chain_fn {
            template <typename F>
            [[nodiscard]] constexpr std::decay_t<F> operator()(F&& f) const noexcept(std::is_nothrow_constructible_v<std::decay_t<F>, F>)
            {
                return std::forward<F>(f);
            }
            template <typename G, typename F, typename... H>
            [[nodiscard]] constexpr auto operator()(G&& g, F&& f, H&&... h) const
                noexcept(std::is_nothrow_constructible_v<std::decay_t<G>, G> && std::is_nothrow_constructible_v<std::decay_t<F>, F> &&
                         (std::is_nothrow_constructible_v<std::decay_t<H>, H> && ...))
            {
                using inner = decltype((*this)(std::forward<F>(f), std::forward<H>(h)...));
                return chained<std::decay_t<G>, inner>{std::forward<G>(g), (*this)(std::forward<F>(f), std::forward<H>(h)...)};
            }
        };

        struct fanout_fn {
            template <typename F>
            [[nodiscard]] constexpr std::decay_t<F> operator()(F&& f) const noexcept(std::is_nothrow_constructible_v<std::decay_t<F>, F>)
            {
                return std::forward<F>(f);
            }
            template <typename F, typename G, typename... H>
            [[nodiscard]] constexpr auto operator()(F&& f, G&& g, H&&... h) const
                noexcept(std::is_nothrow_constructible_v<std::decay_t<F>, F> && std::is_nothrow_constructible_v<std::decay_t<G>, G> &&
                         (std::is_nothrow_constructible_v<std::decay_t<H>, H> && ...))
            {
                using rest = decltype((*this)(std::forward<G>(g), std::forward<H>(h)...));
                return fanned<std::decay_t<F>, rest>{std::forward<F>(f), (*this)(std::forward<G>(g), std::forward<H>(h)...)};
            }
        };

    } // namespace detail::chain_rule

    /// \brief A callable that returns its value and Jacobian at a `fixed_vector<T, N>`: `f(x)` is a `value_and_jacobian<T, M, N>`.
    /// \ingroup core
    /// \tparam F The callable. \tparam T The number type. \tparam N The inputs.
    template <typename F, typename T, std::size_t N>
    concept linearised_map = std::invocable<const F&, const linalg::fixed_vector<T, N>&> &&
                             detail::chain_rule::is_value_and_jacobian<std::remove_cvref_t<std::invoke_result_t<const F&, const linalg::fixed_vector<T, N>&>>>::value;

    /// \brief `chain(g, f)(x)`: the value `g(f(x))` and the Jacobian `J_g(f(x)) · J_f(x)`; `chain(h, g, f)` folds right to left.
    /// \ingroup core
    ///
    /// A function object, so it can itself be passed and curried. `chain(f)` is a copy of `f`. Each map is stored by
    /// value. A shape mismatch between links is a compile error; the result is a linearised map.
    inline constexpr detail::chain_rule::chain_fn chain{};

    /// \brief `fanout(f, g)(x)`: `f(x)` above `g(x)`, values and Jacobians stacked (Haskell's `&&&`); any number of maps.
    /// \ingroup core
    ///
    /// For a composite measurement of one state by several sensors. Each map is stored by value.
    inline constexpr detail::chain_rule::fanout_fn fanout{};

    /// \brief `parallel<N1>(f, g)(x)`: `f` of the first `N1` inputs and `g` of the rest, values stacked, Jacobian block-diagonal (`***`).
    /// \ingroup core
    /// \tparam N1 The inputs that go to `f`; a compile error unless `0 < N1 < N`.
    /// \param f The first map. \param g The second map. \return The linearised map of the pair.
    template <std::size_t N1, typename F, typename G>
    [[nodiscard]] constexpr auto parallel(F&& f, G&& g)
        noexcept(std::is_nothrow_constructible_v<std::decay_t<F>, F> && std::is_nothrow_constructible_v<std::decay_t<G>, G>)
    {
        return detail::chain_rule::side_by_side<N1, std::decay_t<F>, std::decay_t<G>>{std::forward<F>(f), std::forward<G>(g)};
    }

    /// \brief A template lambda as a linearised map: `by_duals(f)(x)` is `linearise(f, x)`.
    /// \ingroup core
    /// \param f A function written once as a template over the number type. \return The linearised map.
    template <typename F>
    [[nodiscard]] constexpr auto by_duals(F&& f) noexcept(std::is_nothrow_constructible_v<std::decay_t<F>, F>)
    {
        return detail::chain_rule::duals<std::decay_t<F>>{std::forward<F>(f)};
    }

    /// \brief A value function and its Jacobian function as one linearised map.
    /// \ingroup core
    /// \param f `x -> fixed_vector<T, M>`. \param df `x -> fixed_matrix<T, M, N>`. \return The linearised map.
    template <typename F, typename D>
    [[nodiscard]] constexpr auto from_parts(F&& f, D&& df)
        noexcept(std::is_nothrow_constructible_v<std::decay_t<F>, F> && std::is_nothrow_constructible_v<std::decay_t<D>, D>)
    {
        return detail::chain_rule::parts<std::decay_t<F>, std::decay_t<D>>{std::forward<F>(f), std::forward<D>(df)};
    }

    /// \brief `x -> A x + b`, whose Jacobian is `A` everywhere.
    /// \ingroup core
    /// \param a The matrix. \param b The offset. \return The linearised map.
    template <scalar T, std::size_t M, std::size_t N>
    [[nodiscard]] constexpr detail::chain_rule::affine_map<T, M, N> affine(const linalg::fixed_matrix<T, M, N>& a, const linalg::fixed_vector<T, M>& b)
        noexcept(detail::chain_rule::nt<T>)
    {
        return {a, b};
    }

    /// \brief `x -> A x`, whose Jacobian is `A` everywhere.
    /// \ingroup core
    /// \param a The matrix. \return The linearised map.
    template <scalar T, std::size_t M, std::size_t N>
    [[nodiscard]] constexpr detail::chain_rule::linear_map<T, M, N> linear(const linalg::fixed_matrix<T, M, N>& a) noexcept(detail::chain_rule::nt<T>)
    {
        return {a};
    }

    /// \brief A measurement model as a linearised map: `measure(x)` and its analytic `jacobian(x)`.
    /// \ingroup core
    /// \param model Anything with `value_type`, `state_dim`, `measurement_dim`, `measure(x)` and `jacobian(x)`, copied.
    /// \return The linearised map from the state to the measurement.
    template <typename Model>
        requires requires(const Model& m, const linalg::fixed_vector<typename Model::value_type, Model::state_dim>& x) {
            m.measure(x);
            m.jacobian(x);
        }
    [[nodiscard]] constexpr auto linearised(const Model& model) noexcept(std::is_nothrow_copy_constructible_v<Model>)
    {
        return detail::chain_rule::measurement<Model>{model};
    }

    /// \brief A transition model over a fixed step as a linearised map: `apply(x, dt)` and its analytic `jacobian(x, dt)`.
    /// \ingroup core
    /// \param model Anything with `value_type`, `dim`, `apply(x, dt)` and `jacobian(x, dt)`, copied. \param dt The step.
    /// \return The linearised map from the state to the predicted state.
    template <typename Model>
        requires requires(const Model& m, const linalg::fixed_vector<typename Model::value_type, Model::dim>& x, typename Model::value_type dt) {
            m.apply(x, dt);
            m.jacobian(x, dt);
        }
    [[nodiscard]] constexpr auto linearised(const Model& model, typename Model::value_type dt)
        noexcept(std::is_nothrow_copy_constructible_v<Model> && std::is_nothrow_copy_constructible_v<typename Model::value_type>)
    {
        return detail::chain_rule::transition<Model>{model, dt};
    }

    /// \brief A function's value and its derivative along one direction.
    /// \ingroup core
    /// \tparam T The number type. \tparam M The outputs.
    template <scalar T, std::size_t M>
    struct value_and_tangent {
        linalg::fixed_vector<T, M> value{};    ///< `f(x)`.
        linalg::fixed_vector<T, M> tangent{};  ///< `J_f(x) v`.
    };

    /// \brief The Jacobian-vector product `J_f(x) v` of a template lambda, without forming `J`: one dual tangent, seeded along `v`.
    /// \ingroup core
    /// \param f A function written once as a template over the number type, returning a `fixed_vector`.
    /// \param x The point. \param v The direction. \return The value and `J v`.
    template <typename F, scalar T, std::size_t N>
    [[nodiscard]] constexpr auto jvp(F&& f, const linalg::fixed_vector<T, N>& x, const linalg::fixed_vector<T, N>& v)
        noexcept(noexcept(f(std::declval<const linalg::fixed_vector<dual<T, 1>, N>&>())))
    {
        linalg::fixed_vector<dual<T, 1>, N> s{};
        for (std::size_t i = 0; i < N; ++i) s[i] = dual<T, 1>(x[i], std::array<T, 1>{v[i]});
        const auto y = f(s);
        constexpr std::size_t M = decltype(y)::rows;
        value_and_tangent<T, M> out{};
        for (std::size_t i = 0; i < M; ++i) {
            out.value[i] = y[i].v;
            out.tangent[i] = y[i].d[0];
        }
        return out;
    }

    /// \brief The linearisation of `f⁻¹` at `y = f(x)`: the value `x` and the Jacobian `J_f(x)⁻¹` (the inverse function theorem).
    /// \ingroup core
    /// \param f A linearised map from N inputs to N outputs. \param x The point. \return `{x, J_f(x)⁻¹}`, or
    /// `linalg::error::singular` when `J_f(x)` is singular (f is not locally invertible there).
    template <typename F, scalar T, std::size_t N>
        requires linearised_map<F, T, N>
    [[nodiscard]] constexpr result<value_and_jacobian<T, N, N>, linalg::error> linearise_inverse(const F& f, const linalg::fixed_vector<T, N>& x)
        noexcept(noexcept(f(x)) && detail::chain_rule::nt<T>)
    {
        const auto l = f(x);
        static_assert(decltype(l.value)::rows == N, "snicholls::math::linearise_inverse: f must map N inputs to N outputs");
        auto inv = linalg::inverse(l.jacobian);
        if (!inv.is_ok())
            return err(inv.unwrap_err_unchecked());
        return ok(value_and_jacobian<T, N, N>{x, *inv});
    }

} // namespace snicholls::math

#endif // snicholls_core_math_chain_rule_hpp
