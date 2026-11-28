//
//  autodiff_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/math/autodiff.hpp>: a gradient and a Hessian of one generic function at compile time, the
//  Jacobian of a measurement model with its value (linearise) checked against central differences, and seeding by
//  hand. Exits non-zero if any figure is not the one documented.
//

#include <snicholls/core/math/autodiff.hpp>

#include <snicholls/core/linalg/fixed.hpp>

#include <cstdio>

int main()
{
    std::printf("snicholls-core autodiff demo\n");
    namespace math = snicholls::math;
    namespace op = math::op;
    namespace linalg = snicholls::linalg;
    bool ok = true;

    //! [gradient]
    // One generic function; its gradient and Hessian by the compiler, exact, in one pass each
    constexpr auto f = [](const auto& x) { return op::exp(x[0]) * op::sin(x[1]) + x[0] * x[1] * x[1]; };
    constexpr linalg::fixed_vector<double, 2> at{{0.5, 1.0}};
    constexpr auto g = math::gradient(f, at);
    constexpr auto h = math::hessian(f, at);
    static_assert(g[0] == math::exp(0.5) * math::sin(1.0) + 1.0);
    static_assert(math::near(h(0, 1), math::exp(0.5) * math::cos(1.0) + 2.0) && h(0, 1) == h(1, 0));

    // A measurement model: range and bearing of a point; its value and Jacobian together
    const auto range_bearing = [](const auto& p) { return linalg::make_vector(op::hypot(p[0], p[1]), op::atan2(p[1], p[0])); };
    const linalg::fixed_vector<double, 2> target{{300.0, 400.0}};
    const auto lin = math::linearise(range_bearing, target);
    const auto fd = math::jacobian_fd(range_bearing, target, 1e-4);   // to check a hand-written Jacobian
    //! [gradient]
    std::printf("  gradient (%.6f, %.6f), hessian [[%.4f, %.4f], [%.4f, %.4f]]\n", g[0], g[1], h(0, 0), h(0, 1), h(1, 0), h(1, 1));
    std::printf("  range %.1f bearing %.6f; d range / dx %.3f (fd %.3f), d bearing / dx %.6f\n", lin.value[0], lin.value[1], lin.jacobian(0, 0), fd(0, 0),
                lin.jacobian(1, 0));
    ok &= lin.value[0] == 500.0 && math::near(lin.jacobian(0, 0), 0.6, 1e-15) && math::near(lin.jacobian(1, 0), -400.0 / 250000.0, 1e-15);
    ok &= math::near(fd(1, 1), lin.jacobian(1, 1), 1e-9) && math::jacobian(range_bearing, target) == lin.jacobian;
    ok &= math::near(math::gradient_fd(f, at, 1e-6)[1], g[1], 1e-8);

    // Seeding by hand: what gradient does
    const auto seeded = math::seed(at);
    std::printf("  seed: element 1 has tangents (%g, %g)\n", seeded[1].d[0], seeded[1].d[1]);
    ok &= seeded[1].d[1] == 1 && seeded[1].d[0] == 0;

    std::printf(ok ? "autodiff demo: ok\n" : "autodiff demo: FAILED\n");
    return ok ? 0 : 1;
}
