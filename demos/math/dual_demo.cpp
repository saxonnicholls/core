//
//  dual_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/math/dual.hpp>: two seeded inputs carried through arithmetic and op:: functions, a
//  derivative, a nested dual for a second derivative, and the derivatives of a root through the implicit-function
//  theorem. Exits non-zero if any figure is not the one documented.
//

#include <snicholls/core/math/dual.hpp>

#include <snicholls/core/math/roots.hpp>

#include <cstdio>

int main()
{
    std::printf("snicholls-core dual demo\n");
    namespace math = snicholls::math;
    namespace op = math::op;
    bool ok = true;

    //! [dual]
    // Two inputs seeded, one constant: every result carries both partial derivatives, exactly, by the compiler
    constexpr auto x = math::variable<0, 2>(3.0), y = math::variable<1, 2>(0.5);
    constexpr auto c = math::constant<2>(4.0);
    constexpr auto z = x * x * op::exp(y) + c / x;
    static_assert(math::near(z.d[0], 2 * 3.0 * math::exp(0.5) - 4.0 / 9.0) && math::near(z.d[1], 9.0 * math::exp(0.5)));
    constexpr double slope = math::derivative([](const auto& t) { return t * op::log(t); }, 2.0);
    static_assert(math::near(slope, math::log(2.0) + 1, 1e-15));
    //! [dual]
    std::printf("  z = %.6f, dz/dx %.6f, dz/dy %.6f; d(t log t)/dt at 2 = %.6f; value_of(z) %.6f\n", z.v, z.d[0], z.d[1], slope, math::value_of(z));
    ok &= math::value_of(z) == z.v && math::value_of(2.0) == 2.0;

    // Second order by nesting: d2/dt2 of t^3 at 2 is 12
    using inner = math::dual<double, 1>;
    const math::dual<inner, 1> t(inner(2.0, {1.0}), {inner(1.0)});
    const auto cube = op::pow(t, 3);
    std::printf("  t^3 at 2: %g, first %g, second %g\n", cube.v.v, cube.d[0].v, cube.d[0].d[0]);
    ok &= cube.d[0].v == 12 && cube.d[0].d[0] == 12;

    //! [solve_tangent]
    // The root of x^3 + a x - b, found in double; its sensitivities to a and b exactly, by one Newton step in dual
    const auto cubic = [](const auto& r, const auto& a, const auto& b) { return r * r * r + a * r - b; };
    const auto root = math::brent([&](double r) { return cubic(r, 2.0, 5.0); }, 0.0, 3.0);
    const auto sensitive = math::solve_tangent<2>(cubic, root.x, math::variable<0, 2>(2.0), math::variable<1, 2>(5.0));
    //! [solve_tangent]
    const double fx = 3 * root.x * root.x + 2;
    std::printf("  root %.12f, d/da %.9f (-x / f_x %.9f), d/db %.9f (1 / f_x %.9f)\n", sensitive.v, sensitive.d[0], -root.x / fx, sensitive.d[1], 1 / fx);
    ok &= math::near(sensitive.d[0], -root.x / fx, 1e-14) && math::near(sensitive.d[1], 1 / fx, 1e-14);

    std::printf(ok ? "dual demo: ok\n" : "dual demo: FAILED\n");
    return ok ? 0 : 1;
}
