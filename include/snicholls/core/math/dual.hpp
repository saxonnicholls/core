//
//  dual.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief Forward-mode dual numbers: `math::dual<T, N>`, seeding, the derivative of a scalar function, and a root's derivatives by `solve_tangent`.
/// \ingroup core
///
/// **Overview.** A `dual<T, N>` is a value and `N` tangents. Arithmetic and every `op::` function carry the chain
/// rule, so a function written once as a template (`[](const auto& x) { ... }`, or a formula on `op::`) gives its
/// exact derivatives when called with duals: one pass for all N tangents, at about `N + 1` times the cost of the
/// function. `variable<I, N>(x)` seeds an input, `constant<N>(x)` holds one, `derivative(f, x)` is the one-input
/// driver, and `solve_tangent(f, root, theta...)` gives a root found by any solver its exact derivatives (the
/// implicit-function theorem, one Newton step in dual), never by differentiating the solver's iterations. The
/// vector drivers (`gradient`, `jacobian`, `linearise`, `hessian`, central differences) are in `math/autodiff.hpp`.
///
/// \snippet math/dual_demo.cpp dual
///
/// \snippet math/dual_demo.cpp solve_tangent
///
/// This header is deliberately light (the scalar layer and a few standard headers, about 9,000 preprocessed lines),
/// since every formula that returns a root as a dual includes it.
///
/// **Relationships.** `math/scalar.hpp` (a dual is a `math::scalar`; its functions are the `op::` customisation
/// points), `math/autodiff.hpp` (the vector drivers, `linalg::fixed_matrix` of duals), `math/roots.hpp` (find a root
/// in `T`, then `solve_tangent`), `finance/black76.hpp`, `finance/bond.hpp`. Group: \ref core.
///
/// **Guarantees.** Everything is `constexpr`, allocation-free, recursion-free and exception-free; `derivative` is
/// `noexcept` exactly when `f` is. `dual<T, N>` is trivially copyable and standard layout when `T` is,
/// `sizeof == (N + 1) * sizeof(T)` (no padding for an IEEE `T`), and models `std::regular`: `==` compares the value
/// and every tangent; `<`, `>`, `<=`, `>=` compare values only. `std::numeric_limits` and `math_limits` are
/// specialised, so a dual is a `linalg::scalar`.
///
/// **Errors.** None. A derivative where the function has none is whatever the chain rule gives: `sqrt` at zero has
/// an infinite tangent; `abs`, `select` and `positive_part` take the chosen branch's derivative (one-sided at a
/// kink); `pow(a, b)` with a dual exponent needs `a > 0`.
///
/// **Performance.** `benchmarks/math/autodiff_benchmark.cpp` (a model's value and Jacobian in `dual<double, 2>`
/// against the same arithmetic by hand: 28 ns against 32 ns per point; Intel Xeon W-3245, macOS 26, Apple clang 17,
/// Release, 2026-11-28). A `dual<double, N>` operation is `N + 1` scalar operations (a product `2N + 1`); a
/// function call adds `N` multiplications by its derivative.
///
/// **Tests and demos.** `tests/math/dual_test.cpp` (the layout, the arithmetic and every function's tangent against
/// the closed form and central differences, `solve_tangent` against the implicit-function theorem),
/// `demos/math/dual_demo.cpp`.
///
/// **Dependencies.** `<array>`, `<compare>`, `<concepts>`, `<cstddef>`, `<limits>`, `<type_traits>`, `<utility>`,
/// `math/scalar.hpp`.
///
/// **Known issues.** `math::exp(d)` and the other `math::` kernels, called qualified, do not take a dual: call
/// `op::exp(d)`. Second order by nesting (`dual<dual<T, N>, N>`) holds `(N + 1)^2` values: fine to about N = 8. A
/// mixed equality (`dual == double`) is deliberately absent, since member-wise equality with a constant is rarely
/// what is meant; compare `x.v`.
///
/// **Status.** New in 0.29.0, experimental.

#ifndef snicholls_core_math_dual_hpp
#define snicholls_core_math_dual_hpp

#include <snicholls/core/math/scalar.hpp>

#include <array>
#include <compare>
#include <concepts>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

namespace snicholls::math {

    template <scalar T, std::size_t N>
    struct dual;

    namespace detail {
        template <typename T>
        struct innermost { using type = T; };
        template <typename T, std::size_t N>
        struct innermost<dual<T, N>> : innermost<T> {};
    } // namespace detail

    /// \brief A value and `N` tangents: forward-mode automatic differentiation.
    /// \ingroup core
    /// \tparam T The value type, a closed scalar (`double`, `float`, or another dual for second order).
    /// \tparam N The tangents, at least 1.
    template <scalar T, std::size_t N>
    struct dual {
        static_assert(N >= 1, "snicholls::math::dual: a dual carries at least one tangent");

        /// \brief The value type.
        using value_type = T;
        /// \brief The innermost arithmetic type.
        using scalar_type = typename detail::innermost<T>::type;
        static constexpr std::size_t size = N;                        ///< The tangents.

        T v;                    ///< The value.
        std::array<T, N> d;     ///< The tangents: `d[i]` is the derivative along the i-th seed.

        /// \brief Uninitialised, as a `double` is; `dual{}` is zero.
        constexpr dual() noexcept = default;

        /// \brief A constant: the value, every tangent zero.
        /// \param x The value, anything `T` is constructible from (`double`, an integer, an inner dual).
        template <typename U>
            requires(!std::same_as<std::remove_cvref_t<U>, dual> && std::constructible_from<T, const U&>)
        explicit constexpr dual(const U& x) noexcept(std::is_nothrow_constructible_v<T, const U&>) : v(static_cast<T>(x)), d{}
        {
        }

        /// \brief A value and its tangents.
        /// \param value The value. \param tangent The tangents.
        constexpr dual(const T& value, const std::array<T, N>& tangent) noexcept(std::is_nothrow_copy_constructible_v<T>) : v(value), d(tangent) {}

        /// \brief Member-wise equality: the value and every tangent. \return Whether they are all equal.
        friend constexpr bool operator==(const dual&, const dual&) = default;
        /// \brief The values' order; tangents are ignored. \return `a.v <=> b.v`.
        friend constexpr std::partial_ordering operator<=>(const dual& a, const dual& b) { return a.v <=> b.v; }
        /// \brief A value's order against a constant. \return `a.v <=> b`.
        friend constexpr std::partial_ordering operator<=>(const dual& a, const T& b) { return a.v <=> b; }
        /// \brief A value's order against an arithmetic constant. \return `a.v <=> b`.
        template <typename U>
            requires(std::is_arithmetic_v<U> && !std::same_as<U, T>)
        friend constexpr std::partial_ordering operator<=>(const dual& a, const U& b)
        {
            return a.v <=> static_cast<scalar_type>(b);
        }

        // ---- arithmetic ------------------------------------------------------------------------------------------
        /// \brief Unary plus. \return `a`.
        friend constexpr dual operator+(const dual& a) { return a; }
        /// \brief Negation. \return `-a`.
        friend constexpr dual operator-(const dual& a)
        {
            dual r{};
            r.v = -a.v;
            for (std::size_t i = 0; i < N; ++i) r.d[i] = -a.d[i];
            return r;
        }
        /// \brief The sum. \return `a + b`.
        friend constexpr dual operator+(const dual& a, const dual& b)
        {
            dual r{};
            r.v = a.v + b.v;
            for (std::size_t i = 0; i < N; ++i) r.d[i] = a.d[i] + b.d[i];
            return r;
        }
        /// \brief The difference. \return `a - b`.
        friend constexpr dual operator-(const dual& a, const dual& b)
        {
            dual r{};
            r.v = a.v - b.v;
            for (std::size_t i = 0; i < N; ++i) r.d[i] = a.d[i] - b.d[i];
            return r;
        }
        /// \brief The product: `d(ab) = a db + b da`. \return `a * b`.
        friend constexpr dual operator*(const dual& a, const dual& b)
        {
            dual r{};
            r.v = a.v * b.v;
            for (std::size_t i = 0; i < N; ++i) r.d[i] = a.d[i] * b.v + a.v * b.d[i];
            return r;
        }
        /// \brief The quotient: `d(a/b) = (da - (a/b) db) / b`. \return `a / b`.
        friend constexpr dual operator/(const dual& a, const dual& b)
        {
            dual r{};
            r.v = a.v / b.v;
            for (std::size_t i = 0; i < N; ++i) r.d[i] = (a.d[i] - r.v * b.d[i]) / b.v;
            return r;
        }
        /// \brief A dual plus a constant. \return `a + s`.
        friend constexpr dual operator+(const dual& a, const T& s) { return {a.v + s, a.d}; }
        /// \brief A constant plus a dual. \return `s + a`.
        friend constexpr dual operator+(const T& s, const dual& a) { return {s + a.v, a.d}; }
        /// \brief A dual minus a constant. \return `a - s`.
        friend constexpr dual operator-(const dual& a, const T& s) { return {a.v - s, a.d}; }
        /// \brief A constant minus a dual. \return `s - a`.
        friend constexpr dual operator-(const T& s, const dual& a)
        {
            dual r = -a;
            r.v = s - a.v;
            return r;
        }
        /// \brief A dual times a constant. \return `a * s`.
        friend constexpr dual operator*(const dual& a, const T& s)
        {
            dual r{};
            r.v = a.v * s;
            for (std::size_t i = 0; i < N; ++i) r.d[i] = a.d[i] * s;
            return r;
        }
        /// \brief A constant times a dual. \return `s * a`.
        friend constexpr dual operator*(const T& s, const dual& a)
        {
            dual r{};
            r.v = s * a.v;
            for (std::size_t i = 0; i < N; ++i) r.d[i] = s * a.d[i];
            return r;
        }
        /// \brief A dual over a constant. \return `a / s`.
        friend constexpr dual operator/(const dual& a, const T& s)
        {
            dual r{};
            r.v = a.v / s;
            for (std::size_t i = 0; i < N; ++i) r.d[i] = a.d[i] / s;
            return r;
        }
        /// \brief A constant over a dual: `d(s/b) = -(s/b) db / b`. \return `s / b`.
        friend constexpr dual operator/(const T& s, const dual& b)
        {
            dual r{};
            r.v = s / b.v;
            for (std::size_t i = 0; i < N; ++i) r.d[i] = -r.v * b.d[i] / b.v;
            return r;
        }
        /// \brief With an arithmetic constant of another type (an `int`, a `double` in a nested dual): as with `T`.
        /// \return `a + s`.
        template <typename U> requires(std::is_arithmetic_v<U> && !std::same_as<U, T>)
        friend constexpr dual operator+(const dual& a, const U& s) { return a + T(static_cast<scalar_type>(s)); }
        /// \brief `s + a`. \return The sum.
        template <typename U> requires(std::is_arithmetic_v<U> && !std::same_as<U, T>)
        friend constexpr dual operator+(const U& s, const dual& a) { return T(static_cast<scalar_type>(s)) + a; }
        /// \brief `a - s`. \return The difference.
        template <typename U> requires(std::is_arithmetic_v<U> && !std::same_as<U, T>)
        friend constexpr dual operator-(const dual& a, const U& s) { return a - T(static_cast<scalar_type>(s)); }
        /// \brief `s - a`. \return The difference.
        template <typename U> requires(std::is_arithmetic_v<U> && !std::same_as<U, T>)
        friend constexpr dual operator-(const U& s, const dual& a) { return T(static_cast<scalar_type>(s)) - a; }
        /// \brief `a * s`. \return The product.
        template <typename U> requires(std::is_arithmetic_v<U> && !std::same_as<U, T>)
        friend constexpr dual operator*(const dual& a, const U& s) { return a * T(static_cast<scalar_type>(s)); }
        /// \brief `s * a`. \return The product.
        template <typename U> requires(std::is_arithmetic_v<U> && !std::same_as<U, T>)
        friend constexpr dual operator*(const U& s, const dual& a) { return T(static_cast<scalar_type>(s)) * a; }
        /// \brief `a / s`. \return The quotient.
        template <typename U> requires(std::is_arithmetic_v<U> && !std::same_as<U, T>)
        friend constexpr dual operator/(const dual& a, const U& s) { return a / T(static_cast<scalar_type>(s)); }
        /// \brief `s / a`. \return The quotient.
        template <typename U> requires(std::is_arithmetic_v<U> && !std::same_as<U, T>)
        friend constexpr dual operator/(const U& s, const dual& a) { return T(static_cast<scalar_type>(s)) / a; }

        /// \brief `*this = *this + b`. \param b A dual or a constant. \return `*this`.
        template <typename B> constexpr dual& operator+=(const B& b) requires requires(const dual& x) { { x + b } -> std::same_as<dual>; } { return *this = *this + b; }
        /// \brief `*this = *this - b`. \param b A dual or a constant. \return `*this`.
        template <typename B> constexpr dual& operator-=(const B& b) requires requires(const dual& x) { { x - b } -> std::same_as<dual>; } { return *this = *this - b; }
        /// \brief `*this = *this * b`. \param b A dual or a constant. \return `*this`.
        template <typename B> constexpr dual& operator*=(const B& b) requires requires(const dual& x) { { x * b } -> std::same_as<dual>; } { return *this = *this * b; }
        /// \brief `*this = *this / b`. \param b A dual or a constant. \return `*this`.
        template <typename B> constexpr dual& operator/=(const B& b) requires requires(const dual& x) { { x / b } -> std::same_as<dual>; } { return *this = *this / b; }

    private:
        // f(a) given f(a.v) and f'(a.v): every tangent times the slope
        static constexpr dual chain(const dual& a, const T& value, const T& slope)
        {
            dual r{};
            r.v = value;
            for (std::size_t i = 0; i < N; ++i) r.d[i] = a.d[i] * slope;
            return r;
        }
        static constexpr T one() { return T(1); }
        static constexpr const T& as_value(const T& s) { return s; }
        template <typename U> requires std::is_arithmetic_v<U>
        static constexpr T as_value(const U& s) { return T(static_cast<scalar_type>(s)); }

    public:
        // ---- functions, found by op:: through ADL ----------------------------------------------------------------
        /// \brief `|a|`, one-sided at zero (the positive branch). \return The absolute value.
        friend constexpr dual abs(const dual& a) { return a.v < T(0) ? -a : a; }
        /// \brief `sqrt(a)`: tangent `da / (2 sqrt a)`, infinite at zero. \return The root.
        friend constexpr dual sqrt(const dual& a) { const T s = op::sqrt(a.v); return chain(a, s, one() / (s + s)); }
        /// \brief `cbrt(a)`: tangent `da / (3 cbrt(a)^2)`. \return The cube root.
        friend constexpr dual cbrt(const dual& a) { const T c = op::cbrt(a.v); return chain(a, c, one() / (T(3) * c * c)); }
        /// \brief `e^a`: tangent `e^a da`. \return The exponential.
        friend constexpr dual exp(const dual& a) { const T e = op::exp(a.v); return chain(a, e, e); }
        /// \brief `e^a - 1`. \return It.
        friend constexpr dual expm1(const dual& a) { return chain(a, op::expm1(a.v), op::exp(a.v)); }
        /// \brief `log a`: tangent `da / a`. \return The logarithm.
        friend constexpr dual log(const dual& a) { return chain(a, op::log(a.v), one() / a.v); }
        /// \brief `log(1 + a)`. \return It.
        friend constexpr dual log1p(const dual& a) { return chain(a, op::log1p(a.v), one() / (one() + a.v)); }
        /// \brief `sin a`. \return It.
        friend constexpr dual sin(const dual& a) { return chain(a, op::sin(a.v), op::cos(a.v)); }
        /// \brief `cos a`. \return It.
        friend constexpr dual cos(const dual& a) { return chain(a, op::cos(a.v), -op::sin(a.v)); }
        /// \brief `tan a`: tangent `da / cos^2 a`. \return It.
        friend constexpr dual tan(const dual& a) { const T c = op::cos(a.v); return chain(a, op::tan(a.v), one() / (c * c)); }
        /// \brief `asin a`. \return It.
        friend constexpr dual asin(const dual& a) { return chain(a, op::asin(a.v), one() / op::sqrt(one() - a.v * a.v)); }
        /// \brief `acos a`. \return It.
        friend constexpr dual acos(const dual& a) { return chain(a, op::acos(a.v), -one() / op::sqrt(one() - a.v * a.v)); }
        /// \brief `atan a`. \return It.
        friend constexpr dual atan(const dual& a) { return chain(a, op::atan(a.v), one() / (one() + a.v * a.v)); }
        /// \brief `sinh a`. \return It.
        friend constexpr dual sinh(const dual& a) { return chain(a, op::sinh(a.v), op::cosh(a.v)); }
        /// \brief `cosh a`. \return It.
        friend constexpr dual cosh(const dual& a) { return chain(a, op::cosh(a.v), op::sinh(a.v)); }
        /// \brief `tanh a`: tangent `(1 - tanh^2 a) da`. \return It.
        friend constexpr dual tanh(const dual& a) { const T t = op::tanh(a.v); return chain(a, t, one() - t * t); }
        /// \brief `asinh a`. \return It.
        friend constexpr dual asinh(const dual& a) { return chain(a, op::asinh(a.v), one() / op::sqrt(a.v * a.v + one())); }
        /// \brief `acosh a`. \return It.
        friend constexpr dual acosh(const dual& a) { return chain(a, op::acosh(a.v), one() / op::sqrt(a.v * a.v - one())); }
        /// \brief `atanh a`. \return It.
        friend constexpr dual atanh(const dual& a) { return chain(a, op::atanh(a.v), one() / (one() - a.v * a.v)); }
        /// \brief `erf a`: tangent `2/sqrt(pi) e^{-a^2} da`. \return It.
        friend constexpr dual erf(const dual& a) { return chain(a, op::erf(a.v), T(2) * op::inv_sqrt_pi(a.v) * op::exp(-a.v * a.v)); }
        /// \brief `erfc a`. \return It.
        friend constexpr dual erfc(const dual& a) { return chain(a, op::erfc(a.v), -T(2) * op::inv_sqrt_pi(a.v) * op::exp(-a.v * a.v)); }
        /// \brief The normal distribution function: tangent `normal_pdf(a) da`. \return It.
        friend constexpr dual normal_cdf(const dual& a) { return chain(a, op::normal_cdf(a.v), op::normal_pdf(a.v)); }
        /// \brief The normal density: tangent `-a normal_pdf(a) da`. \return It.
        friend constexpr dual normal_pdf(const dual& a) { const T p = op::normal_pdf(a.v); return chain(a, p, -a.v * p); }

        /// \brief `a^b` for `a > 0`: `exp(b log a)`, both tangents. \return The power.
        friend constexpr dual pow(const dual& a, const dual& b)
        {
            const T p = op::pow(a.v, b.v), la = op::log(a.v);
            dual r{};
            r.v = p;
            for (std::size_t i = 0; i < N; ++i) r.d[i] = p * (b.d[i] * la + b.v * a.d[i] / a.v);
            return r;
        }
        /// \brief `a^n` for an integer `n`, by repeated squaring (the tangent `n a^{n-1} da` follows). \return The power.
        template <std::integral I>
        friend constexpr dual pow(const dual& a, I n)
        {
            using W = std::conditional_t<std::is_signed_v<I>, long long, unsigned long long>;
            const bool invert = n < I(0);
            W e = invert ? W(0) - static_cast<W>(n) : static_cast<W>(n);
            dual result(1), base = a;
            while (e) {
                if (e & W(1)) result = result * base;
                base = base * base;
                e >>= 1;
            }
            return invert ? one() / result : result;
        }
        /// \brief `a^s` for a floating constant `s`: tangent `s a^{s-1} da`. \return The power.
        template <typename U> requires(std::floating_point<U> || std::same_as<U, T>)
        friend constexpr dual pow(const dual& a, const U& s)
        {
            const T e = as_value(s);
            const T p = op::pow(a.v, e);
            return chain(a, p, e * p / a.v);
        }
        /// \brief `s^b` for a constant `s > 0`: tangent `s^b log s db`. \return The power.
        template <typename U> requires(std::floating_point<U> || std::integral<U> || std::same_as<U, T>)
        friend constexpr dual pow(const U& s, const dual& b)
        {
            const T base = as_value(s);
            const T p = op::pow(base, b.v);
            return chain(b, p, p * op::log(base));
        }
        /// \brief The angle of `(x, y)`, y first: tangent `(x dy - y dx) / (x^2 + y^2)`. \return It.
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable : 4723)   // "potential divide by 0": MSVC warns on a branch its caller never takes (x = y = 0)
#endif
        friend constexpr dual atan2(const dual& y, const dual& x)
        {
            const T r2 = x.v * x.v + y.v * y.v;
            dual r{};
            r.v = op::atan2(y.v, x.v);
            for (std::size_t i = 0; i < N; ++i) r.d[i] = (x.v * y.d[i] - y.v * x.d[i]) / r2;
            return r;
        }
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif
        /// \brief `atan2` with a constant abscissa. \return It.
        template <typename U> requires(std::is_arithmetic_v<U> || std::same_as<U, T>)
        friend constexpr dual atan2(const dual& y, const U& x) { return atan2(y, dual(x)); }
        /// \brief `atan2` with a constant ordinate. \return It.
        template <typename U> requires(std::is_arithmetic_v<U> || std::same_as<U, T>)
        friend constexpr dual atan2(const U& y, const dual& x) { return atan2(dual(y), x); }
        /// \brief `sqrt(a^2 + b^2)` without overflow: tangent `(a da + b db) / h`. \return It.
        friend constexpr dual hypot(const dual& a, const dual& b)
        {
            const T h = op::hypot(a.v, b.v);
            dual r{};
            r.v = h;
            for (std::size_t i = 0; i < N; ++i) r.d[i] = (a.v * a.d[i] + b.v * b.d[i]) / h;
            return r;
        }
    };

    /// \brief `math_limits` for a dual: it is a `math_number`, its own compute type. The qualified `math::` kernels do
    /// not take it (call `op::`); this is what `linalg::scalar` asks for.
    /// \ingroup core
    template <scalar T, std::size_t N>
    struct math_limits<dual<T, N>> {
        using compute_type = dual<T, N>;   ///< Itself.
    };

    /// \brief The input `I` of `N`: `x` with tangent `I` one and the others zero.
    /// \ingroup core
    /// \tparam I The input's index, below `N`. \tparam N The inputs. \tparam T The value type.
    /// \param x The value.
    /// \return The seeded dual.
    template <std::size_t I, std::size_t N, scalar T>
    [[nodiscard]] constexpr dual<T, N> variable(const T& x) noexcept(std::is_nothrow_copy_constructible_v<T>)
    {
        static_assert(I < N, "snicholls::math::variable: the index must be below the number of inputs");
        dual<T, N> r(x);
        r.d[I] = T(1);
        return r;
    }

    /// \brief A constant among `N` inputs: every tangent zero.
    /// \ingroup core
    /// \tparam N The inputs. \tparam T The value type.
    /// \param x The value.
    /// \return The dual.
    template <std::size_t N, scalar T>
    [[nodiscard]] constexpr dual<T, N> constant(const T& x) noexcept(std::is_nothrow_copy_constructible_v<T>)
    {
        return dual<T, N>(x);
    }

    /// \brief The derivative of a scalar function at a point.
    /// \ingroup core
    /// \param f A function generic in its argument, returning `dual<T, 1>` when given one.
    /// \param x The point.
    /// \return `f'(x)`.
    template <typename F, scalar T>
    [[nodiscard]] constexpr T derivative(F&& f, T x) noexcept(noexcept(f(std::declval<dual<T, 1>>())))
    {
        return f(variable<0, 1>(x)).d[0];
    }

    /// \brief A dual's value.
    /// \ingroup core
    /// \param x The dual. \return `x.v`.
    template <scalar T, std::size_t N>
    [[nodiscard]] constexpr const T& value_of(const dual<T, N>& x) noexcept { return x.v; }

    /// \brief A constant's value: itself, so generic code reads a value from a dual or a plain number alike.
    /// \ingroup core
    /// \param x The number. \return `x`.
    template <scalar T>
    [[nodiscard]] constexpr const T& value_of(const T& x) noexcept { return x; }

    /// \brief `X` is `T` or `dual<T, N>`: a parameter of a solver that returns its root as a dual.
    /// \ingroup core
    /// \tparam X The parameter's type. \tparam T The value type. \tparam N The tangents.
    template <typename X, typename T, std::size_t N>
    concept dual_or_value = std::same_as<std::remove_cvref_t<X>, T> || std::same_as<std::remove_cvref_t<X>, dual<T, N>>;

    /// \brief The derivative of a root through the implicit-function theorem: one Newton step in dual.
    ///
    /// Given `root`, a zero of `f(x, theta...)` found in `T` by any solver, returns `x` as a `dual<T, N>` whose
    /// tangents are `dx/dtheta = -f_theta / f_x`, carried along the tangents of the dual parameters. The value is
    /// `root - f / f_x`, the root refined once. The solver's iterations are never differentiated, so their count
    /// does not matter.
    /// \ingroup core
    /// \tparam N The tangents of the dual parameters.
    /// \param f A function generic in all its arguments: `f(x, theta...)`.
    /// \param root The root in `T`.
    /// \param theta The parameters: each a `dual<T, N>` (a sensitivity is wanted) or a `T` (a constant).
    /// \return The root, as a dual.
    template <std::size_t N, typename F, scalar T, typename... Theta>
    [[nodiscard]] constexpr dual<T, N> solve_tangent(F&& f, const T& root, const Theta&... theta)
    {
        const T fx = derivative([&](const auto& x) { return f(x, dual<T, 1>(value_of(theta))...); }, root);
        const dual<T, N> g = f(dual<T, N>(root), dual<T, N>(theta)...);
        return dual<T, N>(root) - g / fx;
    }

} // namespace snicholls::math
namespace std {
    /// \brief `numeric_limits` of a dual: the value type's, as constants (zero tangents).
    template <snicholls::math::scalar T, std::size_t N>
    struct numeric_limits<snicholls::math::dual<T, N>> : numeric_limits<T> {
        using D = snicholls::math::dual<T, N>;   ///< The dual.
        static constexpr D min() noexcept { return D(numeric_limits<T>::min()); } ///< \brief The value type's. \return It, as a constant.
        static constexpr D max() noexcept { return D(numeric_limits<T>::max()); } ///< \brief The value type's. \return It, as a constant.
        static constexpr D lowest() noexcept { return D(numeric_limits<T>::lowest()); } ///< \brief The value type's. \return It, as a constant.
        static constexpr D epsilon() noexcept { return D(numeric_limits<T>::epsilon()); } ///< \brief The value type's. \return It, as a constant.
        static constexpr D round_error() noexcept { return D(numeric_limits<T>::round_error()); } ///< \brief The value type's. \return It, as a constant.
        static constexpr D infinity() noexcept { return D(numeric_limits<T>::infinity()); } ///< \brief The value type's. \return It, as a constant.
        static constexpr D quiet_NaN() noexcept { return D(numeric_limits<T>::quiet_NaN()); } ///< \brief The value type's. \return It, as a constant.
        static constexpr D signaling_NaN() noexcept { return D(numeric_limits<T>::signaling_NaN()); } ///< \brief The value type's. \return It, as a constant.
        static constexpr D denorm_min() noexcept { return D(numeric_limits<T>::denorm_min()); } ///< \brief The value type's. \return It, as a constant.
    };
} // namespace std

#endif // snicholls_core_math_dual_hpp
