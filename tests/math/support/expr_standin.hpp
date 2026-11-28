//
//  expr_standin.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Test-only: a symbolic expression type of an expression library's shape, so that every tier A formula of core is
//  instantiated on a value that is not a closed scalar, without that library in core's build. Its shape:
//
//  - every term is an empty type and every operation makes a new type: sym<'x'>, cst<V>, add<A, B>, mul<A, B>,
//    fn<Tag, A>, cond<Rel, A, B>, piecewise<C, A, B>;
//  - operators exist only between two stand-ins (2.0 * x does not compile; a constant is cst<V>);
//  - there are no relational operators: a comparison is a cond<...> made through scalar_traits;
//  - the logarithm is ln (log is mapped to it by the traits), a power is a ^ b, the other functions are free
//    functions found by ADL;
//  - eval(e, env) evaluates a term to a double.
//
//  scalar_traits is specialised for every stand-in type at once, as the adapter of the real library does.
//

#ifndef snicholls_core_tests_math_support_expr_standin_hpp
#define snicholls_core_tests_math_support_expr_standin_hpp

#include <snicholls/core/math/scalar.hpp>

#include <array>
#include <cmath>
#include <type_traits>

namespace standin {

    template <typename T>
    struct is_expr : std::false_type {};
    template <typename T>
    concept expr = is_expr<std::remove_cvref_t<T>>::value;

    template <char C> struct sym {};
    template <double V> struct cst {};
    template <typename A, typename B> struct add {};
    template <typename A, typename B> struct sub {};
    template <typename A, typename B> struct mul {};
    template <typename A, typename B> struct quo {};
    template <typename A, typename B> struct power {};
    template <typename A> struct neg {};
    template <typename Tag, typename A> struct fn {};
    template <typename Rel, typename A, typename B> struct cond {};
    template <typename C, typename A, typename B> struct piecewise {};

    template <char C> struct is_expr<sym<C>> : std::true_type {};
    template <double V> struct is_expr<cst<V>> : std::true_type {};
    template <typename A, typename B> struct is_expr<add<A, B>> : std::true_type {};
    template <typename A, typename B> struct is_expr<sub<A, B>> : std::true_type {};
    template <typename A, typename B> struct is_expr<mul<A, B>> : std::true_type {};
    template <typename A, typename B> struct is_expr<quo<A, B>> : std::true_type {};
    template <typename A, typename B> struct is_expr<power<A, B>> : std::true_type {};
    template <typename A> struct is_expr<neg<A>> : std::true_type {};
    template <typename Tag, typename A> struct is_expr<fn<Tag, A>> : std::true_type {};
    template <typename Rel, typename A, typename B> struct is_expr<cond<Rel, A, B>> : std::true_type {};
    template <typename C, typename A, typename B> struct is_expr<piecewise<C, A, B>> : std::true_type {};

    template <expr A, expr B> constexpr add<A, B> operator+(A, B) { return {}; }
    template <expr A, expr B> constexpr sub<A, B> operator-(A, B) { return {}; }
    template <expr A, expr B> constexpr mul<A, B> operator*(A, B) { return {}; }
    template <expr A, expr B> constexpr quo<A, B> operator/(A, B) { return {}; }
    template <expr A, expr B> constexpr power<A, B> operator^(A, B) { return {}; }
    template <expr A> constexpr neg<A> operator-(A) { return {}; }

    // The functions, each a tag with its double evaluation
    struct ln_t { static double f(double x) { return std::log(x); } };
    struct exp_t { static double f(double x) { return std::exp(x); } };
    struct sqrt_t { static double f(double x) { return std::sqrt(x); } };
    struct erf_t { static double f(double x) { return std::erf(x); } };
    struct erfc_t { static double f(double x) { return std::erfc(x); } };
    struct abs_t { static double f(double x) { return std::fabs(x); } };
    struct sin_t { static double f(double x) { return std::sin(x); } };
    struct cos_t { static double f(double x) { return std::cos(x); } };
    template <expr A> constexpr fn<ln_t, A> ln(A) { return {}; }
    template <expr A> constexpr fn<exp_t, A> exp(A) { return {}; }
    template <expr A> constexpr fn<sqrt_t, A> sqrt(A) { return {}; }
    template <expr A> constexpr fn<erf_t, A> erf(A) { return {}; }
    template <expr A> constexpr fn<erfc_t, A> erfc(A) { return {}; }
    template <expr A> constexpr fn<abs_t, A> abs(A) { return {}; }
    template <expr A> constexpr fn<sin_t, A> sin(A) { return {}; }
    template <expr A> constexpr fn<cos_t, A> cos(A) { return {}; }

    // The relations and connectives of a condition
    struct lt {}; struct le {}; struct gt {}; struct ge {}; struct eq {}; struct both_t {}; struct either_t {}; struct not_t {};

    // The values of the symbols, by name
    struct env {
        std::array<double, 128> values{};
        double& operator[](char c) { return values[static_cast<unsigned char>(c)]; }
        double operator[](char c) const { return values[static_cast<unsigned char>(c)]; }
    };

    template <char C> double eval(sym<C>, const env& e) { return e[C]; }
    template <double V> double eval(cst<V>, const env&) { return V; }
    template <typename A, typename B> double eval(add<A, B>, const env& e) { return eval(A{}, e) + eval(B{}, e); }
    template <typename A, typename B> double eval(sub<A, B>, const env& e) { return eval(A{}, e) - eval(B{}, e); }
    template <typename A, typename B> double eval(mul<A, B>, const env& e) { return eval(A{}, e) * eval(B{}, e); }
    template <typename A, typename B> double eval(quo<A, B>, const env& e) { return eval(A{}, e) / eval(B{}, e); }
    template <typename A, typename B> double eval(power<A, B>, const env& e) { return std::pow(eval(A{}, e), eval(B{}, e)); }
    template <typename A> double eval(neg<A>, const env& e) { return -eval(A{}, e); }
    template <typename Tag, typename A> double eval(fn<Tag, A>, const env& e) { return Tag::f(eval(A{}, e)); }

    template <typename A, typename B> bool holds(cond<lt, A, B>, const env& e) { return eval(A{}, e) < eval(B{}, e); }
    template <typename A, typename B> bool holds(cond<le, A, B>, const env& e) { return eval(A{}, e) <= eval(B{}, e); }
    template <typename A, typename B> bool holds(cond<gt, A, B>, const env& e) { return eval(A{}, e) > eval(B{}, e); }
    template <typename A, typename B> bool holds(cond<ge, A, B>, const env& e) { return eval(A{}, e) >= eval(B{}, e); }
    template <typename A, typename B> bool holds(cond<eq, A, B>, const env& e) { return eval(A{}, e) == eval(B{}, e); }
    template <typename A, typename B> bool holds(cond<both_t, A, B>, const env& e) { return holds(A{}, e) && holds(B{}, e); }
    template <typename A, typename B> bool holds(cond<either_t, A, B>, const env& e) { return holds(A{}, e) || holds(B{}, e); }
    template <typename A> bool holds(cond<not_t, A, A>, const env& e) { return !holds(A{}, e); }
    template <typename C, typename A, typename B> double eval(piecewise<C, A, B>, const env& e) { return holds(C{}, e) ? eval(A{}, e) : eval(B{}, e); }

    inline constexpr double inv_sqrt2 = 0.70710678118654752440, inv_sqrt_2pi = 0.39894228040143267794;

} // namespace standin

// The adapter: what the real library's adapter does, for every stand-in type at once
template <standin::expr T>
struct snicholls::math::scalar_traits<T> {
    static constexpr bool symbolic = true;
    template <standin::expr A> static constexpr auto log(A a) { return standin::ln(a); }
    template <standin::expr A, standin::expr B> static constexpr auto pow(A a, B b) { return a ^ b; }
    template <standin::expr A> static constexpr auto normal_cdf(A a) { return standin::cst<0.5>{} * standin::erfc(-a * standin::cst<standin::inv_sqrt2>{}); }
    template <standin::expr A> static constexpr auto normal_pdf(A a) { return standin::exp(-(a * a) * standin::cst<0.5>{}) * standin::cst<standin::inv_sqrt_2pi>{}; }
    template <standin::expr A, standin::expr B> static constexpr standin::cond<standin::lt, A, B> less(A, B) { return {}; }
    template <standin::expr A, standin::expr B> static constexpr standin::cond<standin::le, A, B> less_equal(A, B) { return {}; }
    template <standin::expr A, standin::expr B> static constexpr standin::cond<standin::gt, A, B> greater(A, B) { return {}; }
    template <standin::expr A, standin::expr B> static constexpr standin::cond<standin::ge, A, B> greater_equal(A, B) { return {}; }
    template <standin::expr A, standin::expr B> static constexpr standin::cond<standin::eq, A, B> equal(A, B) { return {}; }
    template <standin::expr A, standin::expr B> static constexpr standin::cond<standin::both_t, A, B> both(A, B) { return {}; }
    template <standin::expr A, standin::expr B> static constexpr standin::cond<standin::either_t, A, B> either(A, B) { return {}; }
    template <standin::expr A> static constexpr standin::cond<standin::not_t, A, A> negate(A) { return {}; }
    template <standin::expr C, standin::expr A, standin::expr B> static constexpr standin::piecewise<C, A, B> select(C, A, B) { return {}; }
    template <double V> static constexpr standin::cst<V> lit() { return {}; }
    static constexpr standin::cst<3.14159265358979323846> pi() { return {}; }
    static constexpr standin::cst<1.41421356237309504880> sqrt2() { return {}; }
    static constexpr standin::cst<standin::inv_sqrt2> inv_sqrt2() { return {}; }
    static constexpr standin::cst<2.50662827463100050242> sqrt_2pi() { return {}; }
    static constexpr standin::cst<0.56418958354775628695> inv_sqrt_pi() { return {}; }
};

#endif // snicholls_core_tests_math_support_expr_standin_hpp
