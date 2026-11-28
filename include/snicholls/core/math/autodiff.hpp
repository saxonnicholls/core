//
//  autodiff.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief Derivatives of vector functions by dual numbers: gradients, Jacobians, linearisations and Hessians in one pass, and central differences to check them.
/// \ingroup core
///
/// **Overview.** The drivers over `linalg::fixed_vector` for the dual numbers of `math/dual.hpp`: they seed every
/// input, call a function written once as a template (`[](const auto& x) { ... }`, a formula on `op::`), and read
/// the tangents back. One pass gives the whole Jacobian, at about `N + 1` times the cost of the function:
///
/// - `seed(x)`, `gradient(f, x)`, `jacobian(f, x)`, `linearise(f, x)` (value and Jacobian), and `hessian(f, x)`
///   (forward over forward: `dual<dual<T, N>, N>`);
/// - `jacobian_fd` and `gradient_fd`, central differences, to check a model's hand-written derivatives (and core's
///   tests' second oracle).
///
/// \snippet math/autodiff_demo.cpp gradient
///
/// Use it where derivatives are needed and N is small (greeks, a tracking model's Jacobian, an optimiser's
/// gradient, N up to a dozen or two). Reverse mode, for one output over many inputs, needs a tape and is not here.
/// A formula that needs only `dual`, `variable` or `solve_tangent` includes `math/dual.hpp`, which is far lighter.
///
/// **Relationships.** `math/dual.hpp` (the numbers, `derivative`, `solve_tangent`), `linalg/fixed.hpp`
/// (`fixed_vector`, `fixed_matrix`, which take duals as elements), `optim/lbfgs.hpp` (a gradient without writing
/// one). Group: \ref core.
///
/// **Guarantees.** Everything is `constexpr`, allocation-free, recursion-free and exception-free; a driver is
/// `noexcept` exactly when `f` is. Sizes are in the types: M, the outputs, is read from `f`'s result.
///
/// **Errors.** None: a derivative where the function has none is whatever the chain rule gives (`math/dual.hpp`).
///
/// **Performance.** `benchmarks/math/autodiff_benchmark.cpp`, a range-bearing model's value and 2x2 Jacobian per
/// point over 4,096 points: `linearise` in `dual<double, 2>` 28 ns, the same forward-mode arithmetic by hand 32 ns,
/// the hand-written closed-form Jacobian 30 ns (Intel Xeon W-3245, macOS 26, Apple clang 17, Release, 2026-11-28,
/// a loaded machine).
///
/// **Tests and demos.** `tests/math/autodiff_test.cpp` (the drivers on known gradients, Jacobians and Hessians at
/// compile time, a 6-state measurement Jacobian against central differences, duals through a Cholesky factor),
/// `demos/math/autodiff_demo.cpp`.
///
/// **Dependencies.** `<cstddef>`, `<type_traits>`, `<utility>`, `linalg/fixed.hpp` (which brings `result.hpp`, the
/// heavy part), `math/dual.hpp`.
///
/// **Known issues.** A second derivative by nesting holds `(N + 1)^2` values: fine to about N = 8.
///
/// **Status.** New in 0.29.0, experimental.

#ifndef snicholls_core_math_autodiff_hpp
#define snicholls_core_math_autodiff_hpp

#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/math/dual.hpp>

#include <cstddef>
#include <type_traits>
#include <utility>

namespace snicholls::math {

    /// \brief Every element of `x` as an input: element `i` has tangent `i` one.
    /// \ingroup core
    /// \tparam T The value type. \tparam N The inputs.
    /// \param x The point.
    /// \return The seeded vector.
    template <scalar T, std::size_t N>
    [[nodiscard]] constexpr linalg::fixed_vector<dual<T, N>, N> seed(const linalg::fixed_vector<T, N>& x) noexcept(std::is_nothrow_copy_constructible_v<T>)
    {
        linalg::fixed_vector<dual<T, N>, N> out{};
        for (std::size_t i = 0; i < N; ++i) {
            out[i] = dual<T, N>(x[i]);
            out[i].d[i] = T(1);
        }
        return out;
    }

    /// \brief A function's value and Jacobian at a point.
    /// \ingroup core
    /// \tparam T The value type. \tparam M The outputs. \tparam N The inputs.
    template <scalar T, std::size_t M, std::size_t N>
    struct value_and_jacobian {
        linalg::fixed_vector<T, M> value{};       ///< `f(x)`.
        linalg::fixed_matrix<T, M, N> jacobian{}; ///< `df_i / dx_j`.
    };

    /// \brief The gradient of a scalar function of `N` inputs, in one pass.
    /// \ingroup core
    /// \param f A function generic in its argument, taking `fixed_vector<dual<T, N>, N>` and returning `dual<T, N>`.
    /// \param x The point.
    /// \return `df / dx_j`.
    template <typename F, scalar T, std::size_t N>
    [[nodiscard]] constexpr linalg::fixed_vector<T, N> gradient(F&& f, const linalg::fixed_vector<T, N>& x) noexcept(noexcept(f(seed(x))))
    {
        const dual<T, N> y = f(seed(x));
        linalg::fixed_vector<T, N> g{};
        for (std::size_t j = 0; j < N; ++j) g[j] = y.d[j];
        return g;
    }

    /// \brief A function's value and Jacobian, in one pass: `f` maps `fixed_vector<U, N>` to `fixed_vector<U, M>`.
    /// \ingroup core
    /// \param f A function generic in its element type.
    /// \param x The point.
    /// \return `f(x)` and `J(i, j) = df_i / dx_j`; M is read from `f`'s result.
    template <typename F, scalar T, std::size_t N>
    [[nodiscard]] constexpr auto linearise(F&& f, const linalg::fixed_vector<T, N>& x) noexcept(noexcept(f(seed(x))))
    {
        const auto y = f(seed(x));
        constexpr std::size_t M = decltype(y)::rows;
        value_and_jacobian<T, M, N> out{};
        for (std::size_t i = 0; i < M; ++i) {
            out.value[i] = y[i].v;
            for (std::size_t j = 0; j < N; ++j) out.jacobian(i, j) = y[i].d[j];
        }
        return out;
    }

    /// \brief The Jacobian of a vector function, in one pass.
    /// \ingroup core
    /// \param f A function generic in its element type, from `fixed_vector<U, N>` to `fixed_vector<U, M>`.
    /// \param x The point.
    /// \return `J(i, j) = df_i / dx_j`, M by N.
    template <typename F, scalar T, std::size_t N>
    [[nodiscard]] constexpr auto jacobian(F&& f, const linalg::fixed_vector<T, N>& x) noexcept(noexcept(f(seed(x))))
    {
        return linearise(f, x).jacobian;
    }

    /// \brief The Hessian of a scalar function, forward over forward (`dual<dual<T, N>, N>`), in one pass.
    /// \ingroup core
    /// \param f A function generic in its element type, returning a scalar of it.
    /// \param x The point.
    /// \return `H(i, j) = d2f / dx_i dx_j`.
    template <typename F, scalar T, std::size_t N>
    [[nodiscard]] constexpr linalg::fixed_matrix<T, N, N> hessian(F&& f, const linalg::fixed_vector<T, N>& x)
        noexcept(noexcept(f(std::declval<linalg::fixed_vector<dual<dual<T, N>, N>, N>>())))
    {
        using inner = dual<T, N>;
        using outer = dual<inner, N>;
        linalg::fixed_vector<outer, N> xx{};
        for (std::size_t i = 0; i < N; ++i) {
            inner value(x[i]);
            value.d[i] = T(1);
            xx[i] = outer(value);
            xx[i].d[i] = inner(T(1));
        }
        const outer y = f(xx);
        linalg::fixed_matrix<T, N, N> h{};
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = 0; j < N; ++j) h(i, j) = y.d[j].d[i];
        return h;
    }

    /// \brief The Jacobian of a vector function by central differences: `(f(x + h e_j) - f(x - h e_j)) / 2h`.
    /// \ingroup core
    /// \param f A function from `fixed_vector<T, N>` to `fixed_vector<T, M>`.
    /// \param x The point.
    /// \param step The step h, in the units of every input; the error is O(h^2) plus rounding O(eps / h).
    /// \return The approximate Jacobian, M by N.
    template <typename F, scalar T, std::size_t N>
    [[nodiscard]] constexpr auto jacobian_fd(F&& f, const linalg::fixed_vector<T, N>& x, std::type_identity_t<T> step) noexcept(noexcept(f(x)))
    {
        using R = decltype(f(x));
        constexpr std::size_t M = R::rows;
        linalg::fixed_matrix<T, M, N> j{};
        for (std::size_t c = 0; c < N; ++c) {
            auto up = x, down = x;
            up[c] += step;
            down[c] -= step;
            const R fu = f(up), fd = f(down);
            for (std::size_t r = 0; r < M; ++r) j(r, c) = (fu[r] - fd[r]) / (step + step);
        }
        return j;
    }

    /// \brief The gradient of a scalar function by central differences.
    /// \ingroup core
    /// \param f A function from `fixed_vector<T, N>` to `T`.
    /// \param x The point.
    /// \param step The step h.
    /// \return The approximate gradient.
    template <typename F, scalar T, std::size_t N>
    [[nodiscard]] constexpr linalg::fixed_vector<T, N> gradient_fd(F&& f, const linalg::fixed_vector<T, N>& x, std::type_identity_t<T> step) noexcept(noexcept(f(x)))
    {
        linalg::fixed_vector<T, N> g{};
        for (std::size_t c = 0; c < N; ++c) {
            auto up = x, down = x;
            up[c] += step;
            down[c] -= step;
            g[c] = (static_cast<T>(f(up)) - static_cast<T>(f(down))) / (step + step);
        }
        return g;
    }

} // namespace snicholls::math

#endif // snicholls_core_math_autodiff_hpp
