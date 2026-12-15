//
//  lazy_dual.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Test-only: a forward-mode dual number with lazy expression templates of autodiff's shape, so that op::eval and
//  the formulae that use it are tested without autodiff in core's build. Its shape:
//
//  - arithmetic, exp, log, sqrt and erf build expression nodes; nothing is computed until a node is converted to a
//    dual or passed to eval;
//  - a node holds a named dual (an lvalue) by reference and everything else by value, as autodiff's PreventExprRef
//    does, so a formula that returns a node built on its own locals returns dangling references;
//  - eval(x), found by ADL, turns a node into a dual and passes a dual through, as autodiff's eval does;
//  - no erfc, normal_cdf or normal_pdf, and no scalar_traits.
//

#ifndef snicholls_core_tests_math_support_lazy_dual_hpp
#define snicholls_core_tests_math_support_lazy_dual_hpp

#include <cmath>
#include <concepts>
#include <type_traits>
#include <utility>

namespace lazy {

    struct dual;

    template <typename T>
    concept node = requires { typename std::remove_cvref_t<T>::lazy_node; };
    template <typename T>
    concept operand = node<T> || std::is_arithmetic_v<std::remove_cvref_t<T>>;

    // A named dual by reference, anything else by value.
    template <typename T>
    using hold = std::conditional_t<std::is_lvalue_reference_v<T> && std::same_as<std::remove_cvref_t<T>, dual>, const dual&,
                                    std::remove_cvref_t<T>>;

    struct dual {
        using lazy_node = void;
        double val = 0, d = 0;
        constexpr dual() = default;
        constexpr dual(double v, double dv) : val(v), d(dv) {}
        constexpr explicit dual(double v) : val(v) {}
        template <node E>
            requires(!std::same_as<std::remove_cvref_t<E>, dual>)
        constexpr dual(const E& e) : dual(e.value()) {}   // NOLINT: implicit, as autodiff's
        constexpr dual value() const { return *this; }
    };

    constexpr dual value_of(const dual& x) { return x; }
    constexpr dual value_of(double x) { return {x, 0}; }
    template <node E>
        requires(!std::same_as<E, dual>)
    constexpr dual value_of(const E& e) { return e.value(); }

    struct add { constexpr dual operator()(dual a, dual b) const { return {a.val + b.val, a.d + b.d}; } };
    struct sub { constexpr dual operator()(dual a, dual b) const { return {a.val - b.val, a.d - b.d}; } };
    struct mul { constexpr dual operator()(dual a, dual b) const { return {a.val * b.val, a.d * b.val + a.val * b.d}; } };
    struct div { constexpr dual operator()(dual a, dual b) const { return {a.val / b.val, (a.d * b.val - a.val * b.d) / (b.val * b.val)}; } };
    struct neg { constexpr dual operator()(dual a) const { return {-a.val, -a.d}; } };
    struct exp_op { dual operator()(dual a) const { const double e = std::exp(a.val); return {e, e * a.d}; } };
    struct log_op { dual operator()(dual a) const { return {std::log(a.val), a.d / a.val}; } };
    struct sqrt_op { dual operator()(dual a) const { const double s = std::sqrt(a.val); return {s, a.d / (2 * s)}; } };
    struct erf_op { dual operator()(dual a) const { return {std::erf(a.val), 1.1283791670955126 * std::exp(-a.val * a.val) * a.d}; } };

    template <typename Op, typename A, typename B>
    struct binary {
        using lazy_node = void;
        A a;
        B b;
        dual value() const { return Op{}(value_of(a), value_of(b)); }
    };
    template <typename Op, typename A>
    struct unary {
        using lazy_node = void;
        A a;
        dual value() const { return Op{}(value_of(a)); }
    };

    template <typename Op, typename A, typename B>
    constexpr auto make(A&& a, B&& b) { return binary<Op, hold<A>, hold<B>>{std::forward<A>(a), std::forward<B>(b)}; }
    template <typename Op, typename A>
    constexpr auto make(A&& a) { return unary<Op, hold<A>>{std::forward<A>(a)}; }

#define LAZY_BINARY(symbol, op)                                                                                       \
    template <operand A, operand B>                                                                                   \
        requires(node<A> || node<B>)                                                                                  \
    constexpr auto operator symbol(A&& a, B&& b) { return make<op>(std::forward<A>(a), std::forward<B>(b)); }
    LAZY_BINARY(+, add)
    LAZY_BINARY(-, sub)
    LAZY_BINARY(*, mul)
    LAZY_BINARY(/, div)
#undef LAZY_BINARY

    template <node A>
    constexpr auto operator-(A&& a) { return make<neg>(std::forward<A>(a)); }
    template <node A>
    auto exp(A&& a) { return make<exp_op>(std::forward<A>(a)); }
    template <node A>
    auto log(A&& a) { return make<log_op>(std::forward<A>(a)); }
    template <node A>
    auto sqrt(A&& a) { return make<sqrt_op>(std::forward<A>(a)); }
    template <node A>
    auto erf(A&& a) { return make<erf_op>(std::forward<A>(a)); }

    // autodiff's eval: a node becomes a dual, a dual is itself.
    template <node A>
    constexpr dual eval(A&& a) { return value_of(a); }

} // namespace lazy

#endif // snicholls_core_tests_math_support_lazy_dual_hpp
