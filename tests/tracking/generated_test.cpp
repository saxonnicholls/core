//
//  generated_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/tracking/generated.hpp>: every model's Jacobian generated from its generic formula
//  (h or f) by dual numbers, against the hand-written Jacobian as the oracle, at random states (wyrand, fixed seed),
//  near zero range, on the poles and across the constant-turn model's series switch; the generic formulae equal to
//  measure and apply to the bit; an EKF step (predict and update) with generated models agreeing with the hand-written
//  one; bearing_range's Jacobian at compile time; and a caller's model with no hand-written Jacobian through update.
//

#include <snicholls/core/tracking/generated.hpp>

#include <snicholls/core/geometry/angle.hpp>
#include <snicholls/core/geometry/coordinates.hpp>
#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/math/autodiff.hpp>
#include <snicholls/core/stats/random.hpp>
#include <snicholls/core/tracking/gaussian.hpp>
#include <snicholls/core/tracking/kalman.hpp>
#include <snicholls/core/tracking/measurement.hpp>
#include <snicholls/core/tracking/transition.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>

namespace {

namespace tr = snicholls::tracking;
namespace la = snicholls::linalg;
namespace st = snicholls::stats;

constexpr std::array<std::size_t, 2> pos2{0, 2};
constexpr std::array<std::size_t, 2> vel2{1, 3};
constexpr std::array<std::size_t, 3> pos3{0, 2, 4};
constexpr std::array<std::size_t, 3> vel3{1, 3, 5};
using lin = tr::linear_gaussian<double, 4, pos2>;
using brg = tr::bearing<double, 4, pos2>;
using br = tr::bearing_range<double, 4, pos2>;
using eb = tr::elevation_bearing<double, 6, pos3>;
using ebr = tr::elevation_bearing_range<double, 6, pos3>;
using brr2 = tr::bearing_range_rate<double, 4, pos2, vel2>;
using brr3 = tr::bearing_range_rate<double, 6, pos3, vel3>;
using ebrr = tr::elevation_bearing_range_rate<double, 6, pos3, vel3>;
using cv = tr::constant_velocity<double>;
using v4 = la::fixed_vector<double, 4>;
using v6 = la::fixed_vector<double, 6>;

// The concepts: every core model is generic, and generated<> keeps the model concepts
static_assert(tr::generic_measurement_model<lin> && tr::generic_measurement_model<brg> && tr::generic_measurement_model<br> && tr::generic_measurement_model<eb> &&
              tr::generic_measurement_model<ebr> && tr::generic_measurement_model<brr2> && tr::generic_measurement_model<brr3> &&
              tr::generic_measurement_model<ebrr>);
static_assert(tr::generic_transition_model<cv> && tr::generic_transition_model<tr::constant_acceleration<double>> && tr::generic_transition_model<tr::singer<double>> &&
              tr::generic_transition_model<tr::singer_approximate<double>> && tr::generic_transition_model<tr::known_turn_rate<double>> &&
              tr::generic_transition_model<tr::constant_turn<double>> && tr::generic_transition_model<tr::combined<cv, cv>>);
static_assert(tr::measurement_model<tr::generated<br>> && tr::reversible_measurement_model<tr::generated<br>> && tr::transition_model<tr::generated<tr::constant_turn<double>>>);
static_assert(tr::linear_measurement_model<tr::generated<lin>> && tr::linear_transition<tr::generated<cv>>);

// bearing_range's Jacobian, generated, at compile time
constexpr br radar_c{{{1e-4, 0, 0, 1}}, {{10.0, -5.0}}};
constexpr v4 state_c{{110.0, 1.0, 95.0, -2.0}};
constexpr auto jac_c = tr::measurement_jacobian(radar_c, state_c);
static_assert(jac_c(1, 0) > 0.7071 && jac_c(1, 0) < 0.70711 && jac_c(1, 0) == jac_c(1, 2));
static_assert(jac_c(0, 1) == 0.0 && jac_c(1, 3) == 0.0);

template <std::size_t R, std::size_t C>
double max_abs(const la::fixed_matrix<double, R, C>& a)
{
    double m = 0;
    for (double e : a.elements) m = std::fabs(e) > m ? std::fabs(e) : m;
    return m;
}

template <typename M, typename X>
void expect_same_jacobian(const M& model, const X& x, double tol)
{
    const auto hand = model.jacobian(x), gen = tr::measurement_jacobian(model, x);
    EXPECT_LE(max_abs(hand - gen), tol * (1 + max_abs(hand)));
    EXPECT_EQ(model.measure(x), model.h(x));   // the generic formula is the measurement, to the bit
}

template <typename M, typename X>
void expect_same_transition(const M& model, const X& x, double dt, double tol)
{
    const auto hand = model.jacobian(x, dt), gen = tr::transition_jacobian(model, x, dt);
    EXPECT_LE(max_abs(hand - gen), tol * (1 + max_abs(hand)));
    EXPECT_EQ(model.apply(x, dt), model.f(x, dt));
}

TEST(TrackingGeneratedMeasurement, EqualsTheHandWrittenJacobianAtRandomStates)
{
    st::wyrand rng(2029);
    const auto u = [&](double lo, double hi) { return lo + (hi - lo) * st::uniform_real(rng); };
    const auto rot = snicholls::geometry::sensor_rotation(0.05, -0.1, 0.7);
    for (int k = 0; k < 300; ++k) {
        const v4 x4{{u(-500, 500), u(-20, 20), u(-500, 500), u(-20, 20)}};
        const v6 x6{{u(-500, 500), u(-20, 20), u(-500, 500), u(-20, 20), u(-500, 500), u(-20, 20)}};
        expect_same_jacobian(lin{}, x4, 0.0);
        expect_same_jacobian(brg{{}, {{3.0, -4.0}}, rot}, x4, 1e-14);
        expect_same_jacobian(br{{}, {{3.0, -4.0}}, rot}, x4, 1e-14);
        expect_same_jacobian(eb{{}, {{1.0, 2.0, -3.0}}, rot}, x6, 1e-14);
        expect_same_jacobian(ebr{{}, {{1.0, 2.0, -3.0}}, rot}, x6, 1e-14);
        expect_same_jacobian(brr2{{}, {{3.0, -4.0}}, rot, {{0.5, 0.25}}}, x4, 1e-13);
        expect_same_jacobian(brr3{{}, {{1.0, 2.0, -3.0}}, rot, {{0.5, 0.25, -1.0}}}, x6, 1e-13);
        expect_same_jacobian(ebrr{{}, {{1.0, 2.0, -3.0}}, rot, {{0.5, 0.25, -1.0}}}, x6, 1e-13);
    }
}

TEST(TrackingGeneratedMeasurement, NearZeroRangeAndOnThePoles)
{
    // a metre from the sensor, and a millimetre
    expect_same_jacobian(br{}, v4{{1.0, 0.0, 1e-3, 0.0}}, 1e-14);
    expect_same_jacobian(br{}, v4{{-1e-3, 0.0, 1e-3, 0.0}}, 1e-14);
    expect_same_jacobian(ebr{}, v6{{1e-3, 0.0, -2e-3, 0.0, 1e-3, 0.0}}, 1e-14);
    // near the pole (straight up) the generated elevation row loses digits: asin' = 1 / √(1 - (z/r)²) cancels, where
    // the hand-written h / r² does not; still 1e-10 relative a micrometre off the axis at 10 m
    expect_same_jacobian(ebr{}, v6{{1e-6, 0.0, 1e-6, 0.0, 10.0, 0.0}}, 1e-9);
    // exactly on the pole and at the origin both give zero rows (the formula's zero branch)
    const v6 pole{{0.0, 0.0, 0.0, 0.0, 10.0, 0.0}};
    const auto gen = tr::measurement_jacobian(ebr{}, pole), hand = ebr{}.jacobian(pole);
    EXPECT_EQ(gen(1, 0), 0.0);
    EXPECT_EQ(hand(1, 0), 0.0);
    EXPECT_EQ(gen(2, 4), 1.0);
    EXPECT_EQ(tr::measurement_jacobian(br{}, v4{}), (la::fixed_matrix<double, 2, 4>{}));
}

TEST(TrackingGeneratedTransition, EqualsTheHandWrittenJacobian)
{
    st::wyrand rng(7);
    const auto u = [&](double lo, double hi) { return lo + (hi - lo) * st::uniform_real(rng); };
    for (int k = 0; k < 200; ++k) {
        const double dt = u(0.01, 5.0);
        expect_same_transition(cv{0.1}, la::fixed_vector<double, 2>{{u(-10, 10), u(-3, 3)}}, dt, 0.0);
        expect_same_transition(tr::constant_acceleration<double>{0.1}, la::fixed_vector<double, 3>{{u(-10, 10), u(-3, 3), u(-1, 1)}}, dt, 0.0);
        expect_same_transition(tr::singer<double>{0.1, 0.5}, la::fixed_vector<double, 3>{{u(-10, 10), u(-3, 3), u(-1, 1)}}, dt, 0.0);
        expect_same_transition(tr::singer_approximate<double>{0.1, 0.5}, la::fixed_vector<double, 3>{{u(-10, 10), u(-3, 3), u(-1, 1)}}, dt, 0.0);
        expect_same_transition(tr::known_turn_rate<double>{0.1, 0.1, 0.2}, v4{{u(-10, 10), u(-3, 3), u(-10, 10), u(-3, 3)}}, dt, 0.0);
        // constant turn: on both sides of the series switch at |ω dt| = 0.5
        const la::fixed_vector<double, 5> s{{u(-10, 10), u(-30, 30), u(-10, 10), u(-30, 30), u(-0.6, 0.6)}};
        expect_same_transition(tr::constant_turn<double>{0.1, 0.1, 0.01}, s, dt, 1e-13);
        expect_same_transition(tr::combine(cv{0.1}, tr::singer<double>{0.2, 0.3}), la::fixed_vector<double, 5>{{1.0, 2.0, 3.0, 4.0, 5.0}}, dt, 0.0);
    }
    // a zero turn rate, where the closed form divides by zero and the series does not
    expect_same_transition(tr::constant_turn<double>{}, la::fixed_vector<double, 5>{{0.0, 100.0, 0.0, 50.0, 0.0}}, 1.0, 1e-15);
}

TEST(TrackingGeneratedFilter, AnEkfStepAgreesWithTheHandWrittenOne)
{
    // a constant-turn target seen by a range-bearing radar: predict, then update, with each kind of Jacobian
    const tr::constant_turn<double> motion{0.5, 0.5, 1e-4};
    const tr::bearing_range<double, 5, std::array<std::size_t, 2>{0, 2}> radar{{{1e-4, 0, 0, 4}}, {{-100.0, 50.0}}};
    tr::gaussian<double, 5> prior{{{800.0, -20.0, 600.0, 15.0, 0.02}}, la::fixed_matrix<double, 5, 5>::identity() * 10.0};
    prior.covariance(4, 4) = 1e-4;
    const auto gen_motion = tr::generate_jacobians(motion);
    const auto gen_radar = tr::generate_jacobians(radar);
    auto hand = prior, gen = prior;
    for (int step = 0; step < 10; ++step) {
        hand = tr::predict(hand, motion, 1.0);
        gen = tr::predict(gen, gen_motion, 1.0);
        EXPECT_LE(max_abs(hand.covariance - gen.covariance), 1e-12 * max_abs(hand.covariance));
        const la::fixed_vector<double, 2> z = radar.measure(hand.mean) + la::fixed_vector<double, 2>{{1e-3 * (step % 3 - 1), 0.5}};
        const auto uh = tr::update(hand, z, radar);
        const auto ug = tr::update(gen, z, gen_radar);
        ASSERT_TRUE(uh && ug);
        EXPECT_LE(max_abs(uh->posterior.mean - ug->posterior.mean), 1e-12 * max_abs(uh->posterior.mean));
        EXPECT_LE(max_abs(uh->gain - ug->gain), 1e-12 * max_abs(uh->gain));
        // the Joseph form reads the Jacobian again
        const auto jh = tr::update(hand, z, radar, tr::covariance_form::joseph), jg = tr::update(gen, z, gen_radar, tr::covariance_form::joseph);
        ASSERT_TRUE(jh && jg);
        EXPECT_LE(max_abs(jh->posterior.covariance - jg->posterior.covariance), 1e-12 * max_abs(jh->posterior.covariance));
        hand = uh->posterior;
        gen = ug->posterior;
    }
    EXPECT_LE(max_abs(hand.mean - gen.mean), 1e-11 * max_abs(hand.mean));
    EXPECT_LE(max_abs(hand.covariance - gen.covariance), 1e-11 * max_abs(hand.covariance));
}

// A caller's model with no hand-written Jacobian: range from a sensor, the formula alone
struct range_only {
    using value_type = double;
    static constexpr std::size_t state_dim = 4;
    static constexpr std::size_t measurement_dim = 1;
    static constexpr snicholls::geometry::angle_kinds<1> kinds{};
    la::fixed_vector<double, 2> sensor{};
    template <la::scalar U>
    [[nodiscard]] constexpr la::fixed_vector<U, 1> h(const la::fixed_vector<U, 4>& x) const
    {
        const U dx = x[0] - U(sensor[0]), dy = x[2] - U(sensor[1]);
        return {{snicholls::math::op::sqrt(dx * dx + dy * dy)}};
    }
    [[nodiscard]] constexpr la::fixed_vector<double, 1> measure(const la::fixed_vector<double, 4>& x) const { return h(x); }
    [[nodiscard]] constexpr la::fixed_matrix<double, 1, 1> covariance() const noexcept { return {{1.0}}; }
};
static_assert(!tr::measurement_model<range_only> && tr::measurement_model<tr::generated<range_only>>);

TEST(TrackingGeneratedCaller, AModelWithoutAJacobianUpdates)
{
    const tr::generated<range_only> sensor{range_only{{{0.0, 0.0}}}};
    const tr::gaussian<double, 4> prior{{{30.0, 0.0, 40.0, 0.0}}, la::fixed_matrix<double, 4, 4>::identity() * 4.0};
    const auto u = tr::update(prior, la::fixed_vector<double, 1>{{51.0}}, sensor);
    ASSERT_TRUE(u);
    // the range grows by about 1 along the line of sight (0.6, 0.8), shrunk by the gain 4 / (4 + 1)
    EXPECT_NEAR(u->posterior.mean[0], 30.0 + 0.8 * 0.6, 1e-9);
    EXPECT_NEAR(u->posterior.mean[2], 40.0 + 0.8 * 0.8, 1e-9);
    const auto j = sensor.jacobian(prior.mean);
    EXPECT_DOUBLE_EQ(j(0, 0), 0.6);
    EXPECT_DOUBLE_EQ(j(0, 2), 0.8);
}

} // namespace
