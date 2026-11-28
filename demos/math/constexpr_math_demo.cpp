//
//  constexpr_math_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/math/constexpr_math.hpp>: a discount curve and a table of normal
//  quantiles built at compile time, in double, in float for a GPU table, and in long double. Exits
//  non-zero if a value is not the one documented.
//

#include <snicholls/core/math/constexpr_math.hpp>

#include <array>
#include <cstdio>
#include <limits>

int main()
{
    std::printf("snicholls-core constexpr_math demo\n");
    namespace math = snicholls::math;
    bool ok = true;

    //! [math]
    // Discount factors for 1 to 5 years at 4% continuously compounded, computed by the compiler.
    constexpr auto discount = [] {
        std::array<double, 5> out{};
        for (int y = 1; y <= 5; ++y)
            out[static_cast<std::size_t>(y - 1)] = math::exp(-0.04 * y);
        return out;
    }();

    // The quantiles a VaR report needs, as constants.
    constexpr double z95 = math::normal_quantile(0.95);
    constexpr double z99 = math::normal_quantile(0.99);
    static_assert(math::near(z99, 2.3263478740408408, 1e-14));
    // Decibels and the Kaiser window's Bessel function, for tables of filters.
    constexpr double db = 20 * math::log10(0.5);   // -6.02 dB
    constexpr double i0 = math::bessel_i0(5.0);
    //! [math]

    //! [math_types]
    // The same functions in the argument's type: float for a table a GPU kernel reads, long double where
    // its extra digits matter. Each type's limits are a math_limits specialisation, as numeric_limits are.
    constexpr std::array<float, 3> z_gpu{math::normal_quantile(0.90f), math::normal_quantile(0.95f), math::normal_quantile(0.99f)};
    constexpr long double e_wide = math::exp(1.0L);
    static_assert(z_gpu[2] == static_cast<float>(math::normal_quantile(static_cast<double>(0.99f))));   // in double, rounded once
    static_assert(math::near<long double>(e_wide, 2.718281828459045235360287471352662498L, 4 * std::numeric_limits<long double>::epsilon()));
    //! [math_types]

    std::printf("  5-year discount %.6f, z95 %.6f, z99 %.6f, 20 log10(1/2) %.4f dB, I0(5) %.6f\n", discount[4], z95, z99, db, i0);
    ok &= math::near(db, -6.020599913279624, 1e-13) && math::near(i0, 27.239871823604442, 1e-13);
    ok &= math::near(discount[4], 0.8187307530779818, 1e-14) && math::near(z95, 1.6448536269514722, 1e-14);
    std::printf("  float z90 %.6f, long double e %.18Lf (%d bits)\n", static_cast<double>(z_gpu[0]), e_wide, std::numeric_limits<long double>::digits);
    ok &= math::near<float>(z_gpu[0], 1.2815516f, 1e-6f);

    // expm1 and log1p keep the digits of a small rate that exp(r) - 1 and log(1 + r) lose: one basis point a day.
    constexpr double daily = math::expm1(0.0001), back = math::log1p(daily);
    std::printf("  expm1(1e-4) %.17g, log1p of it %.17g\n", daily, back);
    ok &= math::near(back, 0.0001, 1e-19) && math::near(daily, 1.00005000166670834e-4, 1e-19);

    //! [chi_square]
    // A tracker's gates, fixed when the program is compiled: a correct 2-D position measurement falls outside
    // the first with probability 1%, a 3-D bearing-elevation-range one outside the second with probability 0.1%.
    constexpr double gate_2d = math::chi_square_quantile(0.99, 2);
    constexpr double gate_3d = math::chi_square_quantile(0.999, 3);
    static_assert(math::near(gate_2d, 9.210340371976182, 1e-12));   // -2 log 0.01, the closed form for k = 2
    //! [chi_square]
    std::printf("  chi-square gates: 99%% in 2-D %.6f, 99.9%% in 3-D %.6f; back through the CDF %.12f\n", gate_2d, gate_3d, math::chi_square_cdf(gate_3d, 3));
    ok &= math::near(gate_3d, 16.26623619623813, 1e-11) && math::near(math::chi_square_cdf(gate_3d, 3), 0.999, 1e-13);

    //! [in_range]
    // lodash's inRange: the half-open band, its bounds in either order.
    static_assert(math::in_range(1.0849, 1.0840, 1.0850) && math::in_range(1.0849, 1.0850, 1.0840));
    static_assert(!math::in_range(1.0850, 1.0840, 1.0850));   // the upper bound is excluded
    //! [in_range]
    ok &= math::in_range(3, 10) && !math::in_range(10, 10);
    std::printf("  in_range: 3 is in [0, 10), 10 is not\n");

    std::printf(ok ? "constexpr_math demo: ok\n" : "constexpr_math demo: FAILED\n");
    return ok ? 0 : 1;
}
