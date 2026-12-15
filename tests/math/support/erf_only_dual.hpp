//
//  erf_only_dual.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Test-only: a forward-mode dual number of autodiff's shape, so that the derived erfc, normal_cdf and normal_pdf
//  of math/scalar.hpp are tested without autodiff in core's build. Its shape:
//
//  - a class type with a value and one derivative, and arithmetic with itself and with double;
//  - exp, log, sqrt and erf as free functions found by ADL, and nothing else: no erfc, no normal_cdf, no
//    normal_pdf, no scalar_traits;
//  - not constructible from a double implicitly, as autodiff's expressions are not.
//

#ifndef snicholls_core_tests_math_support_erf_only_dual_hpp
#define snicholls_core_tests_math_support_erf_only_dual_hpp

#include <cmath>

namespace erf_only {

    struct dual {
        double val = 0, d = 0;
    };

    constexpr dual operator+(dual a, dual b) { return {a.val + b.val, a.d + b.d}; }
    constexpr dual operator-(dual a, dual b) { return {a.val - b.val, a.d - b.d}; }
    constexpr dual operator*(dual a, dual b) { return {a.val * b.val, a.d * b.val + a.val * b.d}; }
    constexpr dual operator/(dual a, dual b) { return {a.val / b.val, (a.d * b.val - a.val * b.d) / (b.val * b.val)}; }
    constexpr dual operator-(dual a) { return {-a.val, -a.d}; }
    constexpr dual operator+(dual a, double b) { return {a.val + b, a.d}; }
    constexpr dual operator+(double a, dual b) { return {a + b.val, b.d}; }
    constexpr dual operator-(dual a, double b) { return {a.val - b, a.d}; }
    constexpr dual operator-(double a, dual b) { return {a - b.val, -b.d}; }
    constexpr dual operator*(dual a, double b) { return {a.val * b, a.d * b}; }
    constexpr dual operator*(double a, dual b) { return {a * b.val, a * b.d}; }
    constexpr dual operator/(dual a, double b) { return {a.val / b, a.d / b}; }

    inline dual exp(dual a) { const double e = std::exp(a.val); return {e, e * a.d}; }
    inline dual log(dual a) { return {std::log(a.val), a.d / a.val}; }
    inline dual sqrt(dual a) { const double s = std::sqrt(a.val); return {s, a.d / (2 * s)}; }
    inline dual erf(dual a) { return {std::erf(a.val), 1.1283791670955126 * std::exp(-a.val * a.val) * a.d}; }

} // namespace erf_only

#endif // snicholls_core_tests_math_support_erf_only_dual_hpp
