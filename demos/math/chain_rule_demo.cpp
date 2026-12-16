//
//  chain_rule_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/math/chain_rule.hpp>: a platform's motion, a translation into a sensor frame and a
//  range-bearing measurement composed by the chain rule (chain), two sensors of one state (fanout), two independent
//  states side by side (parallel), a directional derivative (jvp) and the inverse Jacobian (linearise_inverse).
//  Exits non-zero if any figure is not the one documented.
//

#include <snicholls/core/math/chain_rule.hpp>

#include <snicholls/core/functional/combinators.hpp>
#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/tracking/measurement.hpp>
#include <snicholls/core/tracking/transition.hpp>

#include <array>
#include <cstddef>
#include <cstdio>

int main()
{
    std::printf("snicholls-core chain_rule demo\n");
    namespace math = snicholls::math;
    namespace op = math::op;
    namespace linalg = snicholls::linalg;
    namespace tracking = snicholls::tracking;
    namespace fn = snicholls::fn;
    bool ok = true;

    //! [chain]
    // Three maps from three places: a motion model, a translation, a formula written once as a template
    const tracking::constant_velocity<double> motion{};                                   // (x, vx) -> 2 s later
    const auto to_sensor = math::affine(linalg::fixed_matrix<double, 1, 2>{{1, 0}},      // keep the position,
                                        linalg::fixed_vector<double, 1>{{-100.0}});       // sensor at x = 100
    const auto square = math::by_duals([](const auto& p) { return linalg::make_vector(p[0] * p[0]); });

    // The chain rule, right to left: each Jacobian evaluated at the previous link's value, shapes checked
    const auto h = math::chain(square, to_sensor, math::linearised(motion, 2.0));
    const linalg::fixed_vector<double, 2> x{{130.0, 5.0}};
    const auto l = h(x);                       // value (x + 2 vx - 100)^2 = 1600; d/dx = 80, d/dvx = 160
    //! [chain]
    std::printf("  chain: value %.1f, jacobian (%.1f, %.1f)\n", l.value[0], l.jacobian(0, 0), l.jacobian(0, 1));
    ok &= l.value[0] == 1600.0 && l.jacobian(0, 0) == 80.0 && l.jacobian(0, 1) == 160.0;

    //! [fanout]
    // Two radars measuring one 4-state target: values and Jacobians stacked, 4 x 4
    using radar = tracking::bearing_range<double, 4, std::array<std::size_t, 2>{0, 2}>;
    const radar a{{{1e-4, 0, 0, 4}}, {{0.0, 0.0}}}, b{{{1e-4, 0, 0, 4}}, {{600.0, 0.0}}};
    const linalg::fixed_vector<double, 4> target{{300.0, 0.0, 400.0, 0.0}};
    const auto both = math::fanout(math::linearised(a), math::linearised(b))(target);
    //! [fanout]
    std::printf("  fanout: ranges %.1f and %.1f, d range_a / dx %.2f, d range_b / dx %.2f\n", both.value[1], both.value[3], both.jacobian(1, 0),
                both.jacobian(3, 0));
    ok &= both.value[1] == 500.0 && both.value[3] == 500.0 && math::near(both.jacobian(1, 0), 0.6, 1e-15) && math::near(both.jacobian(3, 0), -0.6, 1e-15);

    //! [parallel]
    // Two independent maps of the halves of one state: block-diagonal Jacobian
    const auto polar = [](const auto& v) { return linalg::make_vector(v[0] * op::cos(v[1]), v[0] * op::sin(v[1])); };
    const auto pair = math::parallel<2>(math::by_duals(polar), math::linear(linalg::fixed_matrix<double, 1, 1>{{3}}));
    const auto p = pair(linalg::fixed_vector<double, 3>{{2.0, 0.0, 1.0}});
    //! [parallel]
    std::printf("  parallel: value (%.1f, %.1f, %.1f), J(0,1) %.1f, J(2,2) %.1f, J(0,2) %.1f\n", p.value[0], p.value[1], p.value[2], p.jacobian(1, 1),
                p.jacobian(2, 2), p.jacobian(0, 2));
    ok &= p.value[0] == 2.0 && p.value[2] == 3.0 && p.jacobian(1, 1) == 2.0 && p.jacobian(2, 2) == 3.0 && p.jacobian(0, 2) == 0.0;

    //! [jvp]
    // J v without forming J: one tangent; fn::compose fuses template lambdas before differentiation
    const auto rb = [](const auto& c) { return linalg::make_vector(op::hypot(c[0], c[1]), op::atan2(c[1], c[0])); };
    const auto d = math::jvp(fn::compose(rb, polar), linalg::fixed_vector<double, 2>{{5.0, 0.3}}, linalg::fixed_vector<double, 2>{{1.0, 0.0}});
    //! [jvp]
    std::printf("  jvp: range %.3f, d range along r %.3f, d bearing along r %.3f\n", d.value[0], d.tangent[0], d.tangent[1]);
    ok &= math::near(d.value[0], 5.0, 1e-15) && math::near(d.tangent[0], 1.0, 1e-15) && math::near(d.tangent[1], 0.0, 1e-15);

    //! [inverse]
    // The Jacobian of Cartesian -> polar at f(x), from polar -> Cartesian at x; singular at the origin
    const auto inv = math::linearise_inverse(math::by_duals(polar), linalg::fixed_vector<double, 2>{{2.0, 0.0}});
    const auto bad = math::linearise_inverse(math::by_duals(polar), linalg::fixed_vector<double, 2>{{0.0, 0.0}});
    //! [inverse]
    std::printf("  inverse: d r / dx %.2f, d theta / dy %.2f; at the origin: %s\n", inv->jacobian(0, 0), inv->jacobian(1, 1), bad.is_ok() ? "ok" : "singular");
    ok &= inv.is_ok() && inv->jacobian(0, 0) == 1.0 && inv->jacobian(1, 1) == 0.5 && !bad.is_ok();

    std::printf(ok ? "chain_rule demo: ok\n" : "chain_rule demo: FAILED\n");
    return ok ? 0 : 1;
}
