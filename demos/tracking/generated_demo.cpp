//
//  generated_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/tracking/generated.hpp>: a constant-turn target and a range-bearing radar filtered with
//  Jacobians generated from the models' formulae, against the same filter with the hand-written Jacobians; the free
//  measurement_jacobian and transition_jacobian; and a model of the caller's with no Jacobian at all. Exits non-zero
//  if any figure is not the one documented.
//

#include <snicholls/core/tracking/generated.hpp>

#include <snicholls/core/geometry/angle.hpp>
#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/math/scalar.hpp>
#include <snicholls/core/tracking/gaussian.hpp>
#include <snicholls/core/tracking/kalman.hpp>
#include <snicholls/core/tracking/measurement.hpp>
#include <snicholls/core/tracking/transition.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>

namespace {

namespace tr = snicholls::tracking;
namespace la = snicholls::linalg;

template <std::size_t R, std::size_t C>
double max_abs(const la::fixed_matrix<double, R, C>& a)
{
    double m = 0;
    for (double e : a.elements) m = std::fabs(e) > m ? std::fabs(e) : m;
    return m;
}

// A caller's sensor: range only, its formula and nothing else
struct range_only {
    using value_type = double;
    static constexpr std::size_t state_dim = 5;
    static constexpr std::size_t measurement_dim = 1;
    static constexpr snicholls::geometry::angle_kinds<1> kinds{};
    template <la::scalar U>
    [[nodiscard]] constexpr la::fixed_vector<U, 1> h(const la::fixed_vector<U, 5>& x) const
    {
        return {{snicholls::math::op::sqrt(x[0] * x[0] + x[2] * x[2])}};
    }
    [[nodiscard]] constexpr la::fixed_vector<double, 1> measure(const la::fixed_vector<double, 5>& x) const { return h(x); }
    [[nodiscard]] constexpr la::fixed_matrix<double, 1, 1> covariance() const noexcept { return {{25.0}}; }
};

} // namespace

int main()
{
    std::printf("snicholls-core tracking generated demo\n");
    bool ok = true;

    //! [generated]
    // A turning target (x, vx, y, vy, ω) and a range-bearing radar at the origin
    const tr::constant_turn<double> motion{0.5, 0.5, 1e-4};
    const tr::bearing_range<double, 5, std::array<std::size_t, 2>{0, 2}> radar{{{1e-4, 0, 0, 4}}};
    // The same models, their Jacobians generated from f and h by dual numbers: a drop-in for the EKF
    const auto auto_motion = tr::generate_jacobians(motion);
    const auto auto_radar = tr::generate_jacobians(radar);

    tr::gaussian<double, 5> prior{{{1000.0, -10.0, 500.0, 20.0, 0.01}}, la::fixed_matrix<double, 5, 5>::identity() * 25.0};
    prior.covariance(4, 4) = 1e-4;
    auto by_hand = prior, generated = prior;
    for (int k = 0; k < 20; ++k) {
        const auto z = radar.measure(motion.apply(by_hand.mean, 1.0));
        by_hand = tr::update(tr::predict(by_hand, motion, 1.0), z, radar)->posterior;
        generated = tr::update(tr::predict(generated, auto_motion, 1.0), z, auto_radar)->posterior;
    }
    //! [generated]
    const double gap = max_abs(by_hand.mean - generated.mean) / max_abs(by_hand.mean);
    std::printf("  after 20 steps: position (%.3f, %.3f), turn rate %.5f; generated vs hand-written, relative %.1e\n", generated.mean[0], generated.mean[2],
                generated.mean[4], gap);
    ok &= gap < 1e-12 && max_abs(by_hand.covariance - generated.covariance) <= 1e-12 * max_abs(by_hand.covariance);

    // The free functions, without wrapping
    const auto jm = tr::measurement_jacobian(radar, prior.mean);
    const auto jt = tr::transition_jacobian(motion, prior.mean, 1.0);
    std::printf("  d range / dx %.6f (hand-written %.6f); d x / d omega %.4f (hand-written %.4f)\n", jm(1, 0), radar.jacobian(prior.mean)(1, 0), jt(0, 4),
                motion.jacobian(prior.mean, 1.0)(0, 4));
    ok &= max_abs(jm - radar.jacobian(prior.mean)) < 1e-15 && max_abs(jt - motion.jacobian(prior.mean, 1.0)) < 1e-12;
    ok &= auto_radar.jacobian(prior.mean) == jm && auto_motion.jacobian(prior.mean, 1.0) == jt;

    // A model with no hand-written Jacobian is a measurement_model once generated
    static_assert(tr::measurement_model<tr::generated<range_only>> && !tr::measurement_model<range_only>);
    const auto ranged = tr::update(prior, la::fixed_vector<double, 1>{{1130.0}}, tr::generated<range_only>{});
    ok &= ranged.is_ok() && ranged->posterior.mean[0] > prior.mean[0];
    std::printf("  range-only update moves x from %.1f to %.3f\n", prior.mean[0], ranged->posterior.mean[0]);

    std::printf(ok ? "tracking generated demo: ok\n" : "tracking generated demo: FAILED\n");
    return ok ? 0 : 1;
}
