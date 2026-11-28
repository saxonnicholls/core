//
//  compounding_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/finance/compounding.hpp>: one rate as discount factors in the three conventions, back to
//  rates, converted between conventions, and a forward rate. Exits non-zero if any figure is not the one documented.
//

#include <snicholls/core/finance/compounding.hpp>

#include <cstdio>

int main()
{
    std::printf("snicholls-core compounding demo\n");
    namespace finance = snicholls::finance;
    namespace math = snicholls::math;
    using finance::compounding;
    bool ok = true;

    //! [compounding]
    // 4% over three years: simple, semiannual and continuous discount factors, by the compiler
    constexpr double simple = finance::discount_factor<compounding::simple>(0.04, 3.0);
    constexpr double semi = finance::discount_factor<compounding::periodic>(0.04, 3.0, 2);
    constexpr double cont = finance::discount_factor<compounding::continuous>(0.04, 3.0);
    static_assert(simple > semi && semi > cont);
    static_assert(math::near(finance::zero_rate<compounding::periodic>(semi, 3.0, 2), 0.04, 1e-15));
    // The convention as data, the semiannual rate that discounts like 4% continuous, and the 3y-4y forward
    constexpr double same = finance::convert_rate(0.04, 3.0, compounding::continuous, 1, compounding::periodic, 2);
    constexpr double forward = finance::forward_rate(cont, finance::discount_factor(0.04, 4.0, compounding::continuous), 1.0);
    //! [compounding]
    std::printf("  df simple %.6f semiannual %.6f continuous %.6f; semiannual equivalent of 4%% continuous %.6f%%; forward %.6f%%\n", simple, semi, cont,
                100 * same, 100 * forward);
    ok &= math::near(same, 2 * (math::exp(0.02) - 1), 1e-15) && math::near(forward, math::exp(0.04) - 1, 1e-14);
    ok &= math::near(finance::zero_rate(cont, 3.0, compounding::continuous), 0.04, 1e-15) && math::near(finance::zero_rate<compounding::simple>(simple, 3.0), 0.04, 1e-15);
    ok &= math::near(finance::zero_rate<compounding::continuous>(cont, 3.0), 0.04, 1e-15);
    std::printf(ok ? "compounding demo: ok\n" : "compounding demo: FAILED\n");
    return ok ? 0 : 1;
}
