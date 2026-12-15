//
//  scalar.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `math::scalar` and `math::op`: one formula, written once, for `double`, `float`, `long double`, dual numbers and symbolic expressions.
/// \ingroup core
///
/// **Overview.** A formula in core is a template on its numbers, so one definition prices in `double`, differentiates
/// in `math::dual` and is read symbolically by an expression library that pins core. What a formula may call is
/// fixed here:
///
/// - **Functions** are objects in `snicholls::math::op`: `abs sqrt cbrt exp expm1 log log1p pow sin cos tan asin
///   acos atan atan2 sinh cosh tanh asinh acosh atanh hypot erf erfc normal_cdf normal_pdf`. Each one tries, first
///   match wins (ranked overloads, never an `if constexpr` chain): `scalar_traits<T>::exp(x)` if the traits declare it;
///   else `exp(x)` found by argument-dependent lookup on a class type (`dual`'s hidden friends, an expression
///   library's free functions); else the `math::exp` kernel for an arithmetic type or a `math_number`, so a `double`
///   result is bit-identical to calling `math::exp` itself. Call them qualified (`op::exp(x)`) or with
///   `using namespace snicholls::math::op;` at function scope: either way ordinary lookup finds the object, so no
///   stray overload is picked by ADL.
/// - **Comparisons** are functions: `op::less`, `less_equal`, `greater`, `greater_equal`, `equal`, combined by
///   `op::both`, `op::either` and `op::negate`. A closed scalar gives `bool`; a symbolic value its own condition,
///   through `scalar_traits`.
/// - **Branches** are `op::select(cond, a, b)`, never `?:`, `if` or `std::max` on a number. Both branches are
///   evaluated, so both must be finite: guard a logarithm by selecting its argument, not its result. `op::max`,
///   `op::min` and `op::positive_part` (`max(x, 0)`, a payoff) are built on it.
/// - **Intermediates and results** go through `op::eval`: `const auto d1 = op::eval(...)`, `return op::eval(...)`.
///   A lazy expression type (autodiff's `dual` builds one per operation, holding a named dual by reference) is
///   materialised before the locals it refers to go out of scope; for every other number `eval` is the value itself,
///   so a `double` formula is unchanged. A formula that returns an unevaluated expression built on its own locals
///   returns dangling references.
/// - **Constants** are `op::lit<V>(like)`: the `double` V in the family of `like` (`T(V)`, a constant dual, a
///   symbolic constant), and the named ones, `op::pi(like)`, `sqrt2`, `inv_sqrt2`, `sqrt_2pi`, `inv_sqrt_pi`,
///   which read `math_limits<T>` for an arithmetic type.
///
/// Two kinds of number, two tiers of formula. A **closed scalar** (`math::scalar`: `float`, `double`,
/// `long double`, `dual<T, N>`) is closed under arithmetic and compares to `bool`, so loops, solvers and
/// `linalg::fixed_matrix` take it. A **symbolic value** (`math::formula_value` with `scalar_traits<T>::symbolic`)
/// makes a new type of every operation and has no relational operators; only closed-form (tier A) formulas,
/// written with `auto` and `op::` throughout, compile for it. Core never includes an expression library: its tests
/// check every tier A formula on a stand-in of that shape (`tests/math/support/expr_standin.hpp`).
///
/// \snippet math/scalar_demo.cpp formula
///
/// \snippet math/scalar_demo.cpp eval
///
/// **Relationships.** `math/constexpr_math.hpp` (the kernels), `math/autodiff.hpp` (`dual`, the first class type
/// with hidden friends), `linalg/types.hpp` (`linalg::scalar` is `math::scalar` with `numeric_limits`),
/// the formulae in `finance/` (`black76.hpp`, `bachelier.hpp`,
/// `option_pricing.hpp`, `compounding.hpp`). Group: \ref core.
///
/// **Implementations.** A type joins in one of three ways: as an arithmetic type or a `math_number` (nothing to
/// do), with free functions of the same names in its own namespace (found by ADL), or by specialising
/// `scalar_traits<T>` with any subset of the functions, `less` ... `negate`, `select`, `lit<V>()`, the constants and
/// `symbolic` and `eval`. A constrained partial specialisation (`template <class T> requires my::expr<T> struct
/// scalar_traits<T>`) covers a whole family of expression types. A class type that has `erf` and `exp` but not
/// `erfc`, `normal_cdf` or `normal_pdf` (autodiff's `dual` and its expressions) gets them from what it has:
/// `erfc(x) = 1 - erf(x)`, `normal_cdf(x) = erfc(-x/√2) / 2`, `normal_pdf(x) = e^(-x²/2) / √(2π)`, so the
/// formulae in `finance/` compile for it unchanged. A function of the type's own always wins over these. `op::eval`
/// is `scalar_traits<T>::eval(x)`, else `eval(x)` by ADL on a class type that is not a `symbolic_value` (autodiff's;
/// an expression library's one-argument `eval` gives a `double`, so symbolic values skip it), else `x`.
///
/// **Guarantees.** Every object is `constexpr` and stateless; a call adds no work to the function it reaches
/// (one inline call, removed at -O1). For `double`, `float` and `long double` every result is the `math::` kernel's
/// to the bit. `select` on a `bool` evaluates both arguments before choosing. Thread-safe: no state.
///
/// **Errors.** None: a domain error is what the function reached returns (NaN for the kernels). A type no step
/// accepts is a compile error at the call (the objects are constrained, so `std::is_invocable` is false).
///
/// **Performance.** No run-time footprint for the arithmetic types: `benchmarks/finance/option_pricing_benchmark.cpp`
/// times `black_scholes` through `op::` against the same arithmetic written with `math::` directly.
///
/// **Tests and demos.** `tests/math/scalar_test.cpp` (bit-identity with the kernels, the dispatch order, the
/// stand-in through the traits), `demos/math/scalar_demo.cpp`.
///
/// **Dependencies.** `<cmath>` (run-time `cbrt`, `asinh`, `acosh`, `atanh`, `hypot`), `<concepts>`, `<type_traits>`,
/// `math/constexpr_math.hpp`; nothing else, since every formula includes it (about 8,000 preprocessed lines, most of
/// them `<cmath>`).
///
/// **Known issues.** `cbrt`, `asinh`, `acosh`, `atanh` and `hypot` have no `math::` kernel: at run time they are
/// `<cmath>`'s, during constant evaluation they are built from `exp`, `log` and `sqrt` and good to a few units in
/// the last place. The derived `erfc` of a class type without one is `1 - erf`, which loses the far tail (below about
/// 1e-16 it is 0): give the type an `erfc` where the tail matters. A class type with an unrelated one-argument `eval` in its namespace would have it called by `op::eval`: declare `scalar_traits<T>::eval` to override. `op::select` is not short-circuiting, by design: a symbolic branch has no short circuit either.
///
/// **Status.** New in 0.29.0, experimental; the derived `erfc`, `normal_cdf` and `normal_pdf`, and `eval`,
/// new in 0.37.0.

#ifndef snicholls_core_math_scalar_hpp
#define snicholls_core_math_scalar_hpp

#include <snicholls/core/math/constexpr_math.hpp>

#include <cmath>
#include <concepts>
#include <type_traits>
#include <utility>

namespace snicholls::math {

    /// \brief How a number type takes part in formulae: specialise it to map `op::` onto a type's own spelling.
    ///
    /// The primary template is empty, and every member of a specialisation is optional: `static constexpr bool
    /// symbolic`, any of the `op::` functions as static members (`static auto log(const T&)`), `less`,
    /// `less_equal`, `greater`, `greater_equal`, `equal`, `both`, `either`, `negate`, `select(c, a, b)`,
    /// `template <double V> static auto lit()`, and the constants `pi()`, `sqrt2()`, `inv_sqrt2()`, `sqrt_2pi()`,
    /// `inv_sqrt_pi()`, and `eval(x)`. A member present wins over every other step.
    /// \ingroup core
    /// \tparam T The number type, without cv or reference.
    template <typename T>
    struct scalar_traits {};

    /// \brief A symbolic value: `scalar_traits<T>::symbolic` is true (an expression library's terms).
    /// \ingroup core
    /// \tparam T The type.
    template <typename T>
    concept symbolic_value = requires { requires bool(scalar_traits<std::remove_cvref_t<T>>::symbolic); };

    /// \cond SNICHOLLS_DETAIL
    namespace detail::op_impl {
        template <typename X>
        using traits_t = scalar_traits<std::remove_cvref_t<X>>;

        // A class type found by ADL: never an arithmetic type, which has no associated namespace.
        template <typename X>
        concept class_value = std::is_class_v<std::remove_cvref_t<X>>;

        // The poison pills: an unqualified call below sees these deleted functions, not the op:: objects and not
        // snicholls::math's kernels, so it is ADL alone.
        void abs() = delete; void sqrt() = delete; void cbrt() = delete; void exp() = delete; void expm1() = delete;
        void log() = delete; void log1p() = delete; void pow() = delete; void sin() = delete; void cos() = delete;
        void tan() = delete; void asin() = delete; void acos() = delete; void atan() = delete; void atan2() = delete;
        void sinh() = delete; void cosh() = delete; void tanh() = delete; void asinh() = delete; void acosh() = delete;
        void atanh() = delete; void hypot() = delete; void erf() = delete; void erfc() = delete;
        void normal_cdf() = delete; void normal_pdf() = delete; void eval() = delete;

        // The functions without a math:: kernel: <cmath> at run time, a formula during constant evaluation.
        template <typename T>
        constexpr T cbrt_k(T x)
        {
            if (std::is_constant_evaluated()) {
                if (x == T(0) || math::is_nan(x) || math::is_inf(x)) return x;
                const T a = math::abs(x), r = math::exp(math::log(a) / T(3));
                const T y = r - (r * r * r - a) / (T(3) * r * r);   // one Newton step
                return x < T(0) ? -y : y;
            }
            return std::cbrt(x);
        }
        template <typename T>
        constexpr T asinh_k(T x)
        {
            if (std::is_constant_evaluated()) {
                const T a = math::abs(x), y = math::log1p(a + a * a / (T(1) + math::sqrt(T(1) + a * a)));
                return x < T(0) ? -y : y;
            }
            return std::asinh(x);
        }
        template <typename T>
        constexpr T acosh_k(T x)
        {
            if (std::is_constant_evaluated())
                return math::log(x + math::sqrt(x - T(1)) * math::sqrt(x + T(1)));
            return std::acosh(x);
        }
        template <typename T>
        constexpr T atanh_k(T x)
        {
            if (std::is_constant_evaluated())
                return math::log1p(T(2) * x / (T(1) - x)) / T(2);
            return std::atanh(x);
        }
        template <typename T>
        constexpr T hypot_k(T x, T y)
        {
            if (std::is_constant_evaluated()) {
                const T a = math::abs(x), b = math::abs(y), big = a > b ? a : b, small = a > b ? b : a;
                if (big == T(0) || math::is_inf(big)) return big;
                const T r = small / big;
                return big * math::sqrt(T(1) + r * r);
            }
            return std::hypot(x, y);
        }

        template <typename X>
        concept kernel_value = math_argument<std::remove_cvref_t<X>>;
        template <typename X>
        using real_of = real_t<std::remove_cvref_t<X>>;

        // The order of the steps: an overload taking rank<N> beats one taking rank<M < N>, and an overload whose
        // return type or constraint fails is not a candidate. An overload set, not an if constexpr chain.
        template <unsigned N>
        struct rank : rank<N - 1> {};
        template <>
        struct rank<0> {};

        // eval: the traits' member, else ADL on a class type that is not symbolic (autodiff's eval, which turns a
        // lazy expression into a dual; an expression library's one-argument eval gives a number, so it is skipped),
        // else the value itself.
        struct eval_fn {
            template <typename X>
            static constexpr auto call(rank<2>, X&& v) -> decltype(traits_t<X>::eval(std::forward<X>(v))) { return traits_t<X>::eval(std::forward<X>(v)); }
            template <typename X>
                requires class_value<X> && (!symbolic_value<X>)
            static constexpr auto call(rank<1>, X&& v) -> decltype(eval(std::forward<X>(v))) { return eval(std::forward<X>(v)); }
            template <typename X>
            static constexpr std::remove_cvref_t<X> call(rank<0>, X&& v) { return std::forward<X>(v); }
            template <typename X>
            constexpr auto operator()(X&& x) const -> decltype(call(rank<2>{}, std::forward<X>(x))) { return call(rank<2>{}, std::forward<X>(x)); }
        };

// One unary function object: the traits' member, else ADL on a class type, else the kernel.
#define SNICHOLLS_MATH_OP_UNARY(name, kernel)                                                                         \
    struct name##_fn {                                                                                                \
        template <typename X>                                                                                         \
        static constexpr auto call(rank<2>, const X& v) -> decltype(traits_t<X>::name(v)) { return traits_t<X>::name(v); } \
        template <typename X>                                                                                         \
            requires class_value<X>                                                                                   \
        static constexpr auto call(rank<1>, const X& v) -> decltype(name(v)) { return name(v); }                      \
        template <typename X>                                                                                         \
            requires kernel_value<X>                                                                                  \
        static constexpr auto call(rank<0>, const X& v) -> decltype(kernel) { return kernel; }                        \
        template <typename X>                                                                                         \
        constexpr auto operator()(const X& x) const -> decltype(call(rank<2>{}, x)) { return call(rank<2>{}, x); }    \
    };

// A special function a class type may lack (autodiff has erf, but not erfc or the normal's): the three steps of
// SNICHOLLS_MATH_OP_UNARY, then, for a class type none of them takes, a formula in the functions it has, with plain
// double constants (an expression type need not be constructible from a double), evaluated before it is returned:
// a lazy expression would hold references to the temporaries inside the formula.
#define SNICHOLLS_MATH_OP_DERIVED(name, kernel, formula)                                                              \
    struct name##_fn {                                                                                                \
        template <typename X>                                                                                         \
        static constexpr auto call(rank<3>, const X& v) -> decltype(traits_t<X>::name(v)) { return traits_t<X>::name(v); } \
        template <typename X>                                                                                         \
            requires class_value<X>                                                                                   \
        static constexpr auto call(rank<2>, const X& v) -> decltype(name(v)) { return name(v); }                      \
        template <typename X>                                                                                         \
            requires kernel_value<X>                                                                                  \
        static constexpr auto call(rank<1>, const X& v) -> decltype(kernel) { return kernel; }                        \
        template <typename X>                                                                                         \
            requires class_value<X>                                                                                   \
        static constexpr auto call(rank<0>, const X& v) -> decltype(eval_fn{}(formula)) { return eval_fn{}(formula); } \
        template <typename X>                                                                                         \
        constexpr auto operator()(const X& x) const -> decltype(call(rank<3>{}, x)) { return call(rank<3>{}, x); }    \
    };

// One binary function object: either argument's traits, else ADL when either is a class type, else the kernel.
#define SNICHOLLS_MATH_OP_BINARY(name, kernel)                                                                        \
    struct name##_fn {                                                                                                \
        template <typename A, typename B>                                                                             \
        static constexpr auto call(rank<3>, const A& x, const B& y) -> decltype(traits_t<A>::name(x, y)) { return traits_t<A>::name(x, y); } \
        template <typename A, typename B>                                                                             \
        static constexpr auto call(rank<2>, const A& x, const B& y) -> decltype(traits_t<B>::name(x, y)) { return traits_t<B>::name(x, y); } \
        template <typename A, typename B>                                                                             \
            requires(class_value<A> || class_value<B>)                                                                \
        static constexpr auto call(rank<1>, const A& x, const B& y) -> decltype(name(x, y)) { return name(x, y); }    \
        template <typename A, typename B>                                                                             \
            requires(kernel_value<A> && kernel_value<B>)                                                              \
        static constexpr auto call(rank<0>, const A& x, const B& y) -> decltype(kernel) { return kernel; }            \
        template <typename A, typename B>                                                                             \
        constexpr auto operator()(const A& a, const B& b) const -> decltype(call(rank<3>{}, a, b)) { return call(rank<3>{}, a, b); } \
    };

        SNICHOLLS_MATH_OP_UNARY(abs, math::abs(v))
        SNICHOLLS_MATH_OP_UNARY(sqrt, math::sqrt(v))
        SNICHOLLS_MATH_OP_UNARY(cbrt, cbrt_k(real_of<X>(v)))
        SNICHOLLS_MATH_OP_UNARY(exp, math::exp(v))
        SNICHOLLS_MATH_OP_UNARY(expm1, math::expm1(v))
        SNICHOLLS_MATH_OP_UNARY(log, math::log(v))
        SNICHOLLS_MATH_OP_UNARY(log1p, math::log1p(v))
        SNICHOLLS_MATH_OP_UNARY(sin, math::sin(v))
        SNICHOLLS_MATH_OP_UNARY(cos, math::cos(v))
        SNICHOLLS_MATH_OP_UNARY(tan, math::tan(v))
        SNICHOLLS_MATH_OP_UNARY(asin, math::asin(v))
        SNICHOLLS_MATH_OP_UNARY(acos, math::acos(v))
        SNICHOLLS_MATH_OP_UNARY(atan, math::atan(v))
        SNICHOLLS_MATH_OP_UNARY(sinh, math::sinh(v))
        SNICHOLLS_MATH_OP_UNARY(cosh, math::cosh(v))
        SNICHOLLS_MATH_OP_UNARY(tanh, math::tanh(v))
        SNICHOLLS_MATH_OP_UNARY(asinh, asinh_k(real_of<X>(v)))
        SNICHOLLS_MATH_OP_UNARY(acosh, acosh_k(real_of<X>(v)))
        SNICHOLLS_MATH_OP_UNARY(atanh, atanh_k(real_of<X>(v)))
        SNICHOLLS_MATH_OP_UNARY(erf, math::erf(v))
        SNICHOLLS_MATH_OP_DERIVED(erfc, math::erfc(v), 1.0 - erf_fn{}(v))
        SNICHOLLS_MATH_OP_DERIVED(normal_cdf, math::normal_cdf(v), 0.5 * erfc_fn{}(-(v * 0.70710678118654752440)))
        SNICHOLLS_MATH_OP_DERIVED(normal_pdf, math::normal_pdf(v), exp_fn{}(-(v * v) * 0.5) * 0.39894228040143267794)
        SNICHOLLS_MATH_OP_BINARY(pow, math::pow(x, y))
        SNICHOLLS_MATH_OP_BINARY(atan2, math::atan2(x, y))
        SNICHOLLS_MATH_OP_BINARY(hypot, (hypot_k<real_t<std::common_type_t<A, B>>>(x, y)))

#undef SNICHOLLS_MATH_OP_UNARY
#undef SNICHOLLS_MATH_OP_DERIVED
#undef SNICHOLLS_MATH_OP_BINARY

// A comparison: either argument's traits (a condition value), else the operator, as bool.
#define SNICHOLLS_MATH_OP_COMPARE(name, symbol)                                                                       \
    struct name##_fn {                                                                                                \
        template <typename A, typename B>                                                                             \
        static constexpr auto call(rank<2>, const A& x, const B& y) -> decltype(traits_t<A>::name(x, y)) { return traits_t<A>::name(x, y); } \
        template <typename A, typename B>                                                                             \
        static constexpr auto call(rank<1>, const A& x, const B& y) -> decltype(traits_t<B>::name(x, y)) { return traits_t<B>::name(x, y); } \
        template <typename A, typename B>                                                                             \
            requires requires(const A& x, const B& y) { { x symbol y } -> std::convertible_to<bool>; }                \
        static constexpr bool call(rank<0>, const A& x, const B& y) { return static_cast<bool>(x symbol y); }        \
        template <typename A, typename B>                                                                             \
        constexpr auto operator()(const A& a, const B& b) const -> decltype(call(rank<2>{}, a, b)) { return call(rank<2>{}, a, b); } \
    };

        SNICHOLLS_MATH_OP_COMPARE(less, <)
        SNICHOLLS_MATH_OP_COMPARE(less_equal, <=)
        SNICHOLLS_MATH_OP_COMPARE(greater, >)
        SNICHOLLS_MATH_OP_COMPARE(greater_equal, >=)
        SNICHOLLS_MATH_OP_COMPARE(equal, ==)
#undef SNICHOLLS_MATH_OP_COMPARE

// A connective of conditions: the traits' member, else on bool.
#define SNICHOLLS_MATH_OP_CONNECTIVE(name, expression)                                                                \
    struct name##_fn {                                                                                                \
        template <typename A, typename B>                                                                             \
        static constexpr auto call(rank<1>, const A& x, const B& y) -> decltype(traits_t<A>::name(x, y)) { return traits_t<A>::name(x, y); } \
        static constexpr bool call(rank<0>, bool x, bool y) { return expression; }                                   \
        template <typename A, typename B>                                                                             \
        constexpr auto operator()(const A& a, const B& b) const -> decltype(call(rank<1>{}, a, b)) { return call(rank<1>{}, a, b); } \
    };

        SNICHOLLS_MATH_OP_CONNECTIVE(both, x && y)
        SNICHOLLS_MATH_OP_CONNECTIVE(either, x || y)
#undef SNICHOLLS_MATH_OP_CONNECTIVE

        struct negate_fn {
            template <typename A>
            static constexpr auto call(rank<1>, const A& x) -> decltype(traits_t<A>::negate(x)) { return traits_t<A>::negate(x); }
            static constexpr bool call(rank<0>, bool x) { return !x; }
            template <typename A>
            constexpr auto operator()(const A& a) const -> decltype(call(rank<1>{}, a)) { return call(rank<1>{}, a); }
        };

        // select on a bool: both arguments of one type, or an arithmetic one lifted to the other's (a dual) type.
        struct select_fn {
            template <typename C, typename A, typename B>
            static constexpr auto call(rank<3>, const C& k, const A& x, const B& y) -> decltype(traits_t<C>::select(k, x, y)) { return traits_t<C>::select(k, x, y); }
            template <typename T>
            static constexpr T call(rank<2>, bool k, const T& x, const T& y) { return k ? x : y; }
            template <typename T, typename U>
                requires std::is_arithmetic_v<T>
            static constexpr U call(rank<1>, bool k, const T& x, const U& y) { return k ? U(x) : y; }
            template <typename T, typename U>
                requires std::is_arithmetic_v<U>
            static constexpr T call(rank<0>, bool k, const T& x, const U& y) { return k ? x : T(y); }
            template <typename C, typename A, typename B>
            constexpr auto operator()(const C& c, const A& a, const B& b) const -> decltype(call(rank<3>{}, c, a, b)) { return call(rank<3>{}, c, a, b); }
        };

        // lit<V>(like): the traits' constant, else V converted to like's type.
        template <double V>
        struct lit_fn {
            template <typename L>
            static constexpr auto call(rank<1>, const L&) -> decltype(traits_t<L>::template lit<V>()) { return traits_t<L>::template lit<V>(); }
            template <typename L>
                requires std::constructible_from<L, double>
            static constexpr L call(rank<0>, const L&) { return L(V); }
            template <typename L>
            constexpr auto operator()(const L& like) const -> decltype(call(rank<1>{}, like)) { return call(rank<1>{}, like); }
        };

// A named constant: the traits' member, else math_limits for an arithmetic type, else the value type's constant
// (a dual's), converted.
#define SNICHOLLS_MATH_OP_CONSTANT(name)                                                                              \
    struct name##_fn {                                                                                                \
        template <typename L>                                                                                         \
        static constexpr auto call(rank<2>, const L&) -> decltype(traits_t<L>::name()) { return traits_t<L>::name(); } \
        template <typename L>                                                                                         \
            requires requires { math_limits<detail::compute_t<real_t<L>>>::name; }                                    \
        static constexpr L call(rank<1>, const L&) { return static_cast<L>(math_limits<detail::compute_t<real_t<L>>>::name); } \
        template <typename L>                                                                                         \
            requires requires { typename L::value_type; }                                                             \
        static constexpr L call(rank<0>, const L&) { return L(name##_fn{}(typename L::value_type{})); }               \
        template <typename L>                                                                                         \
        constexpr auto operator()(const L& like) const { return call(rank<2>{}, like); }                              \
    };

        SNICHOLLS_MATH_OP_CONSTANT(pi)
        SNICHOLLS_MATH_OP_CONSTANT(sqrt2)
        SNICHOLLS_MATH_OP_CONSTANT(inv_sqrt2)
        SNICHOLLS_MATH_OP_CONSTANT(sqrt_2pi)
        SNICHOLLS_MATH_OP_CONSTANT(inv_sqrt_pi)
#undef SNICHOLLS_MATH_OP_CONSTANT
    } // namespace detail::op_impl
    /// \endcond

    /// \brief The customisation points: what a formula calls, found by ordinary lookup, dispatched as the file overview says.
    /// \ingroup core
    namespace op {
        inline constexpr detail::op_impl::abs_fn abs{};                 ///< \brief `|x|`.
        inline constexpr detail::op_impl::sqrt_fn sqrt{};               ///< \brief The square root.
        inline constexpr detail::op_impl::cbrt_fn cbrt{};               ///< \brief The cube root.
        inline constexpr detail::op_impl::exp_fn exp{};                 ///< \brief `e^x`.
        inline constexpr detail::op_impl::expm1_fn expm1{};             ///< \brief `e^x - 1`.
        inline constexpr detail::op_impl::log_fn log{};                 ///< \brief The natural logarithm.
        inline constexpr detail::op_impl::log1p_fn log1p{};             ///< \brief `log(1 + x)`.
        inline constexpr detail::op_impl::pow_fn pow{};                 ///< \brief `a^b`.
        inline constexpr detail::op_impl::sin_fn sin{};                 ///< \brief The sine.
        inline constexpr detail::op_impl::cos_fn cos{};                 ///< \brief The cosine.
        inline constexpr detail::op_impl::tan_fn tan{};                 ///< \brief The tangent.
        inline constexpr detail::op_impl::asin_fn asin{};               ///< \brief The arc sine.
        inline constexpr detail::op_impl::acos_fn acos{};               ///< \brief The arc cosine.
        inline constexpr detail::op_impl::atan_fn atan{};               ///< \brief The arc tangent.
        inline constexpr detail::op_impl::atan2_fn atan2{};             ///< \brief The angle of (x, y), y first, as C's.
        inline constexpr detail::op_impl::sinh_fn sinh{};               ///< \brief The hyperbolic sine.
        inline constexpr detail::op_impl::cosh_fn cosh{};               ///< \brief The hyperbolic cosine.
        inline constexpr detail::op_impl::tanh_fn tanh{};               ///< \brief The hyperbolic tangent.
        inline constexpr detail::op_impl::asinh_fn asinh{};             ///< \brief The inverse hyperbolic sine.
        inline constexpr detail::op_impl::acosh_fn acosh{};             ///< \brief The inverse hyperbolic cosine.
        inline constexpr detail::op_impl::atanh_fn atanh{};             ///< \brief The inverse hyperbolic tangent.
        inline constexpr detail::op_impl::hypot_fn hypot{};             ///< \brief `sqrt(x^2 + y^2)` without overflow.
        inline constexpr detail::op_impl::erf_fn erf{};                 ///< \brief The error function.
        inline constexpr detail::op_impl::erfc_fn erfc{};               ///< \brief `1 - erf(x)`, accurate in the tail.
        inline constexpr detail::op_impl::normal_cdf_fn normal_cdf{};   ///< \brief The standard normal distribution function.
        inline constexpr detail::op_impl::normal_pdf_fn normal_pdf{};   ///< \brief The standard normal density.

        inline constexpr detail::op_impl::less_fn less{};                     ///< \brief `a < b`: a `bool`, or the traits' condition.
        inline constexpr detail::op_impl::less_equal_fn less_equal{};         ///< \brief `a <= b`.
        inline constexpr detail::op_impl::greater_fn greater{};               ///< \brief `a > b`.
        inline constexpr detail::op_impl::greater_equal_fn greater_equal{};   ///< \brief `a >= b`.
        inline constexpr detail::op_impl::equal_fn equal{};                   ///< \brief `a == b`.
        inline constexpr detail::op_impl::both_fn both{};                     ///< \brief Both conditions hold.
        inline constexpr detail::op_impl::either_fn either{};                 ///< \brief Either condition holds.
        inline constexpr detail::op_impl::negate_fn negate{};                 ///< \brief The condition does not hold.

        /// \brief The value of `x`, materialised: a lazy expression (autodiff's) becomes its number, anything else is itself.
        ///
        /// A formula that keeps a named intermediate (`const auto d1 = op::eval(...)`) or returns `auto` wraps it in
        /// `eval`, so no expression outlives the locals and temporaries it refers to. Dispatch:
        /// `scalar_traits<T>::eval(x)`, else `eval(x)` by ADL on a class type that is not a `symbolic_value`, else a
        /// copy of `x`, so a `double` or a `math::dual` costs nothing.
        inline constexpr detail::op_impl::eval_fn eval{};

        /// \brief `cond ? a : b` for every kind of number: both are evaluated; a symbolic condition gives a piecewise value.
        inline constexpr detail::op_impl::select_fn select{};

        /// \brief The constant `V` in the family of `like`: `T(V)` for a closed scalar, the traits' constant for a symbolic one.
        /// \tparam V The value, a `double`.
        template <double V>
        inline constexpr detail::op_impl::lit_fn<V> lit{};

        inline constexpr detail::op_impl::pi_fn pi{};                   ///< \brief pi, in the family of the argument.
        inline constexpr detail::op_impl::sqrt2_fn sqrt2{};             ///< \brief sqrt(2), in the family of the argument.
        inline constexpr detail::op_impl::inv_sqrt2_fn inv_sqrt2{};     ///< \brief 1 / sqrt(2), in the family of the argument.
        inline constexpr detail::op_impl::sqrt_2pi_fn sqrt_2pi{};       ///< \brief sqrt(2 pi), in the family of the argument.
        inline constexpr detail::op_impl::inv_sqrt_pi_fn inv_sqrt_pi{}; ///< \brief 1 / sqrt(pi), in the family of the argument.

        /// \brief The larger of two values: `select(greater(a, b), a, b)`, so `a` on a tie.
        /// \param a A value. \param b Another. \return The larger.
        template <typename A, typename B>
        [[nodiscard]] constexpr auto max(const A& a, const B& b) -> decltype(select(greater(a, b), a, b))
        {
            return select(greater(a, b), a, b);
        }

        /// \brief The smaller of two values: `select(less(a, b), a, b)`, so `b` on a tie.
        /// \param a A value. \param b Another. \return The smaller.
        template <typename A, typename B>
        [[nodiscard]] constexpr auto min(const A& a, const B& b) -> decltype(select(less(a, b), a, b))
        {
            return select(less(a, b), a, b);
        }

        /// \brief `max(x, 0)`, a payoff: `select(greater(x, 0), x, 0)`, so its derivative at the kink is the right one's, zero.
        /// \param x The value. \return `x` when positive, else zero in `x`'s family.
        template <typename X>
        [[nodiscard]] constexpr auto positive_part(const X& x) -> decltype(select(greater(x, lit<0.0>(x)), x, lit<0.0>(x)))
        {
            const auto zero = lit<0.0>(x);
            return select(greater(x, zero), x, zero);
        }
    } // namespace op

    /// \brief A closed scalar: closed under `+ - * /` and negation, mixing with `double`, compared to `bool`, and every `op::` function returning `T`.
    ///
    /// `float`, `double`, `long double` and `math::dual<T, N>`; not an integer. Solvers, loops and
    /// `linalg::fixed_matrix` take it. The functions are checked through `abs`, `sqrt`, `exp` and `log`.
    /// \ingroup core
    /// \tparam T The type.
    template <typename T>
    concept scalar = !std::integral<T> && std::copyable<T> &&
                     requires(const T a, const T b, const double s) {
                         { a + b } -> std::same_as<T>;
                         { a - b } -> std::same_as<T>;
                         { a * b } -> std::same_as<T>;
                         { a / b } -> std::same_as<T>;
                         { -a } -> std::same_as<T>;
                         { a < b } -> std::convertible_to<bool>;
                         { a == b } -> std::convertible_to<bool>;
                         { op::abs(a) } -> std::same_as<T>;
                         { op::sqrt(a) } -> std::same_as<T>;
                         { op::exp(a) } -> std::same_as<T>;
                         { op::log(a) } -> std::same_as<T>;
                     } &&
                     (std::floating_point<T> || requires(const T a, const double s) {
                         { a * s } -> std::same_as<T>;
                         { s * a } -> std::same_as<T>;
                         { a + s } -> std::same_as<T>;
                         { s - a } -> std::same_as<T>;
                     });

    /// \brief What a closed-form (tier A) formula accepts: a closed scalar, or a symbolic value.
    /// \ingroup core
    /// \tparam T The type.
    template <typename T>
    concept formula_value = scalar<std::remove_cvref_t<T>> || symbolic_value<T>;

} // namespace snicholls::math

#endif // snicholls_core_math_scalar_hpp
