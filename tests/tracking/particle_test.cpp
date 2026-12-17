//
//  particle_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/tracking/particle.hpp>: the update's log weights, log marginal likelihood and the weighted
//  mean and covariance against Stone Soup 1.9.1's ParticleUpdater and ParticleState (a linear sensor, and a
//  bearing-range sensor whose bearing residual wraps), the prediction's draw order and its noise covariance, a zero
//  and a singular process noise, a sensor noise that is not positive definite, a measurement nothing explains, the
//  effective sample size, systematic resampling, and a Cox-process filter (log intensity a mean-reverting level, counts
//  through a Poisson likelihood) that tracks its rate.
//

#include <snicholls/core/tracking/particle.hpp>

#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/stats/multivariate_normal.hpp>
#include <snicholls/core/stats/normal.hpp>
#include <snicholls/core/stats/poisson.hpp>
#include <snicholls/core/stats/random.hpp>
#include <snicholls/core/tracking/measurement.hpp>
#include <snicholls/core/tracking/transition.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>
#include <vector>

namespace {

namespace tr = snicholls::tracking;
namespace la = snicholls::linalg;
namespace st = snicholls::stats;

constexpr std::array<std::size_t, 2> pos2{0, 2};
using v4 = la::fixed_vector<double, 4>;
using v1 = la::fixed_vector<double, 1>;
using cv = tr::constant_velocity<double>;
using cv2 = tr::combined<cv, cv>;
using position = tr::linear_gaussian<double, 4, pos2>;
using radar = tr::bearing_range<double, 4, pos2>;

// Stone Soup's five particles (x, vx, y, vy) and prior weights 0.1, 0.3, 0.2, 0.25, 0.15
std::vector<v4> five()
{
    return {v4{{0.0, 1.0, 0.0, 0.5}}, v4{{1.0, 0.8, -0.5, 0.4}}, v4{{-0.7, 1.2, 0.3, 0.6}}, v4{{2.0, 0.9, 1.0, 0.3}}, v4{{0.4, 1.1, -1.2, 0.7}}};
}
std::vector<double> five_log_weights() { return {std::log(0.1), std::log(0.3), std::log(0.2), std::log(0.25), std::log(0.15)}; }

void expect_all_near(std::span<const double> got, std::span<const double> want, double tol)
{
    ASSERT_EQ(got.size(), want.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
        EXPECT_NEAR(got[i], want[i], tol) << i;
    }
}

template <std::size_t N>
void expect_gaussian(const tr::gaussian<double, N>& g, const std::array<double, N>& mean, const std::array<double, N * N>& cov, double tol)
{
    for (std::size_t i = 0; i < N; ++i) {
        EXPECT_NEAR(g.mean[i], mean[i], tol) << i;
        for (std::size_t j = 0; j < N; ++j) {
            EXPECT_NEAR(g.covariance(i, j), cov[i * N + j], tol) << i << ", " << j;
        }
    }
}

} // namespace

TEST(TrackingParticleUpdate, LinearSensorMatchesStoneSoup)
{
    const auto x = five();
    auto lw = five_log_weights();
    const position sensor{la::fixed_matrix<double, 2, 2>{{0.5, 0.1, 0.1, 0.4}}};
    const auto ev = tr::particle_update(std::span<const v4>(x), std::span<double>(lw), la::fixed_vector<double, 2>{{0.8, 0.1}}, sensor);
    ASSERT_TRUE(ev.is_ok());
    EXPECT_NEAR(*ev, -2.2550113482345826, 1e-14);
    expect_all_near(lw, std::vector<double>{-1.6998220498632461, -0.535420287510926, -2.9408853956190906, -2.1519523706206694, -2.768041152281398}, 1e-14);
    const auto e = tr::particle_estimate(std::span<const v4>(x), std::span<const double>(lw));
    expect_gaussian<4>(e, {0.8060777996359773, 0.8881319410965159, -0.2359507985298927, 0.43604515719517356},
                       {0.4366164718733808, -0.05504492869900112, 0.08876830741232923, -0.05216706036442527, -0.05504492869900112, 0.014805641084486626,
                        0.016156217569039715, 0.009191175167877689, 0.08876830741232923, 0.016156217569039715, 0.3021038962925427, -0.02255422910467297,
                        -0.05216706036442526, 0.009191175167877689, -0.02255422910467297, 0.00945387261931762},
                       1e-14);
}

TEST(TrackingParticleUpdate, BearingResidualWrapsAsStoneSoups)
{
    // Targets just either side of the negative x axis: bearings near +π and -π; the measurement at -π + 0.01
    auto x = five();
    const std::array<double, 5> xs{-3.0, -2.8, -3.2, -2.9, -3.1}, ys{0.05, -0.05, 0.1, -0.1, 0.0};
    for (std::size_t i = 0; i < 5; ++i) {
        x[i][0] = xs[i];
        x[i][2] = ys[i];
    }
    auto lw = five_log_weights();
    const radar sensor{la::fixed_matrix<double, 2, 2>{{0.01, 0, 0, 0.04}}};
    const auto ev = tr::particle_update(std::span<const v4>(x), std::span<double>(lw), la::fixed_vector<double, 2>{{-std::numbers::pi + 0.01, 3.0}}, sensor);
    ASSERT_TRUE(ev.is_ok());
    EXPECT_NEAR(*ev, 1.7670851104402832, 1e-13);
    expect_all_near(lw, std::vector<double>{-2.031077875387047, -1.397767745450844, -1.8952543731915714, -1.2298984495239509, -1.7200591563073637}, 1e-13);
    const auto e = tr::particle_estimate(std::span<const v4>(x), std::span<const double>(lw));
    expect_gaussian<4>(e, {-2.969299740763335, 0.9692997407633349, -0.020001916463178813, 0.4676598644358077},
                       {0.019668398210097984, -0.019668398210097963, -0.007786241114676779, -0.01638326877264622, -0.019668398210097963, 0.019668398210097946,
                        0.007786241114676771, 0.01638326877264621, -0.007786241114676779, 0.007786241114676771, 0.004971802183915953, 0.007938121802277182,
                        -0.01638326877264622, 0.016383268772646207, 0.007938121802277182, 0.021783509799932783},
                       1e-14);
}

TEST(TrackingParticleUpdate, SensorNoiseNotPositiveDefiniteChangesNothing)
{
    const auto x = five();
    auto lw = five_log_weights();
    const auto before = lw;
    const position bad{la::fixed_matrix<double, 2, 2>{{1, 2, 2, 1}}};
    const auto ev = tr::particle_update(std::span<const v4>(x), std::span<double>(lw), la::fixed_vector<double, 2>{{0, 0}}, bad);
    ASSERT_TRUE(ev.is_err());
    EXPECT_EQ(ev.unwrap_err(), la::error::not_positive_definite);
    EXPECT_EQ(lw, before);
}

TEST(TrackingParticleUpdate, AnyLikelihoodAndAMeasurementNothingExplains)
{
    const std::array<double, 3> x{1.0, 2.0, 3.0};
    std::array<double, 3> lw{std::log(0.5), std::log(0.25), std::log(0.25)};
    // Likelihoods 0.2, 0.4, 0.8: evidence 0.1 + 0.1 + 0.2 = 0.4, posterior 0.25, 0.25, 0.5
    const double ev = tr::particle_update(std::span<const double>(x), std::span<double>(lw), [](double v) { return std::log(0.1 * std::exp2(v)); });
    EXPECT_NEAR(ev, std::log(0.4), 1e-15);
    EXPECT_NEAR(lw[0], std::log(0.25), 1e-15);
    EXPECT_NEAR(lw[1], std::log(0.25), 1e-15);
    EXPECT_NEAR(lw[2], std::log(0.5), 1e-15);

    const double none = tr::particle_update(std::span<const double>(x), std::span<double>(lw), [](double) { return -std::numeric_limits<double>::infinity(); });
    EXPECT_EQ(none, -std::numeric_limits<double>::infinity());
}

TEST(TrackingParticlePredict, DrawsTheNoiseParticleByParticleInStateOrder)
{
    const cv2 model = tr::combine(cv{0.3}, cv{0.2});
    auto x = five();
    st::wyrand g(5), h(5);
    const auto copy = x;
    ASSERT_TRUE(tr::particle_predict(std::span<v4>(x), model, 0.5, st::normal_inverse_cdf{}, g).is_ok());
    const auto l = la::cholesky(model.covariance(0.5));
    ASSERT_TRUE(l.is_ok());
    for (std::size_t i = 0; i < copy.size(); ++i) {
        const auto want = st::multivariate_normal_factored(st::normal_inverse_cdf{}, h, model.apply(copy[i], 0.5), *l);
        for (std::size_t j = 0; j < 4; ++j) {
            EXPECT_EQ(x[i][j], want[j]) << i << ", " << j;
        }
    }
    EXPECT_EQ(g, h);
}

TEST(TrackingParticlePredict, NoiseHasTheModelsCovariance)
{
    const tr::mean_reverting<double> model{2.0, 1.0, 0.5};
    std::vector<v1> x(200000, v1{{3.0}});
    st::wyrand g(8);
    ASSERT_TRUE(tr::particle_predict(std::span<v1>(x), model, 0.4, st::normal_inverse_cdf{}, g).is_ok());
    double m1 = 0, m2 = 0;
    for (const auto& p : x) {
        m1 += p[0];
        m2 += p[0] * p[0];
    }
    const double n = static_cast<double>(x.size()), mean = m1 / n, var = m2 / n - mean * mean;
    const double q = model.covariance(0.4)(0, 0);
    EXPECT_NEAR(mean, 1.0 + 2.0 * std::exp(-0.8), 5 * std::sqrt(q / n));
    EXPECT_NEAR(var / q, 1.0, 5 * std::sqrt(2 / n));
}

TEST(TrackingParticlePredict, ZeroNoiseMovesOnlyAndSingularNoiseIsAnError)
{
    auto x = five();
    const auto copy = x;
    st::wyrand g(1);
    const st::wyrand before = g;
    ASSERT_TRUE(tr::particle_predict(std::span<v4>(x), cv2{}, 2.0, st::normal_inverse_cdf{}, g).is_ok());  // q = 0
    EXPECT_EQ(g, before);
    for (std::size_t i = 0; i < x.size(); ++i) {
        EXPECT_EQ(x[i], cv2{}.apply(copy[i], 2.0)) << i;
    }
    // One axis noisy, the other not: Q is singular, not zero
    const auto half = tr::combine(cv{0.5}, cv{0.0});
    auto y = five();
    const auto r = tr::particle_predict(std::span<v4>(y), half, 1.0, st::normal_inverse_cdf{}, g);
    ASSERT_TRUE(r.is_err());
    EXPECT_EQ(r.unwrap_err(), la::error::not_positive_definite);
    EXPECT_EQ(y, five());
    // ... which the factored form takes, with the caller's square root
    la::fixed_matrix<double, 4, 4> l{};
    const auto l2 = la::cholesky(cv{0.5}.covariance(1.0));
    ASSERT_TRUE(l2.is_ok());
    la::set_block<0, 0>(l, *l2);
    tr::particle_predict_factored(std::span<v4>(y), half, 1.0, l, st::normal_inverse_cdf{}, g);
    for (std::size_t i = 0; i < y.size(); ++i) {
        EXPECT_EQ(y[i][2], copy[i][2] + copy[i][3]) << i;  // the noiseless axis moved exactly
        EXPECT_EQ(y[i][3], copy[i][3]) << i;
    }
}

TEST(TrackingParticleResample, EffectiveSampleSizeAndSystematicResampling)
{
    std::vector<double> lw{std::log(0.5), std::log(0.25), std::log(0.25), -std::numeric_limits<double>::infinity()};
    EXPECT_NEAR(tr::particle_effective_sample_size(std::span<const double>(lw)), 1.0 / (0.25 + 0.0625 + 0.0625), 1e-14);
    // Unnormalised log weights give the same
    std::vector<double> shifted = lw;
    for (double& v : shifted)
        v += 700;
    EXPECT_NEAR(tr::particle_effective_sample_size(std::span<const double>(shifted)), 1.0 / (0.25 + 0.0625 + 0.0625), 1e-12);

    std::vector<double> x{10, 20, 30, 40}, scratch(4);
    std::vector<std::size_t> idx(4);
    st::wyrand g(3), h(3);
    ASSERT_TRUE(tr::particle_resample(std::span<double>(x), std::span<double>(lw), std::span<std::size_t>(idx), std::span<double>(scratch), g));
    std::vector<std::size_t> want(4);
    const std::vector<double> w{0.5, 0.25, 0.25, 0.0};
    ASSERT_TRUE(st::systematic_resample(std::span<const double>(w), std::span<std::size_t>(want), h));
    EXPECT_EQ(idx, want);
    EXPECT_EQ(g, h);
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(x[i], 10.0 * static_cast<double>(want[i] + 1)) << i;
        EXPECT_DOUBLE_EQ(lw[i], -std::log(4.0)) << i;
    }
    // The particle of zero weight is never drawn; the two of weight 1/4 once each, the heavy one twice
    EXPECT_EQ(want, (std::vector<std::size_t>{0, 0, 1, 2}));
}

TEST(TrackingParticleResample, NoUsableWeightChangesNothing)
{
    constexpr double inf = std::numeric_limits<double>::infinity();
    std::vector<double> x{1, 2}, scratch(2);
    std::vector<std::size_t> idx(2);
    st::wyrand g(1);
    for (const auto& bad : {std::vector<double>{-inf, -inf}, std::vector<double>{0.0, std::numeric_limits<double>::quiet_NaN()}}) {
        auto lw = bad;
        EXPECT_FALSE(tr::particle_resample(std::span<double>(x), std::span<double>(lw), std::span<std::size_t>(idx), std::span<double>(scratch), g));
        EXPECT_EQ(x, (std::vector<double>{1, 2}));
    }
    const std::vector<double> none{-inf, -inf};
    EXPECT_EQ(tr::particle_effective_sample_size(std::span<const double>(none)), 0.0);
}

TEST(TrackingParticleFilter, CoxProcessIntensityIsTracked)
{
    // log λ is a mean-reverting level around log 30; counts each minute are Poisson(λ). A bootstrap filter of 2000
    // particles over log λ, resampled when the effective sample size halves, tracks it.
    const tr::mean_reverting<double> model{0.1, std::log(30.0), 0.15};
    st::wyrand truth(11), filt(12);
    double log_lambda = std::log(30.0);
    constexpr std::size_t n = 2000;
    std::vector<v1> x(n);
    for (auto& p : x)
        p[0] = std::log(30.0) + 0.5 * st::normal_inverse_cdf{}(filt);
    std::vector<double> lw(n, -std::log(static_cast<double>(n)));
    std::vector<v1> scratch(n);
    std::vector<std::size_t> idx(n);
    double sq = 0, sq_level = 0;
    constexpr int steps = 400;
    for (int t = 0; t < steps; ++t) {
        log_lambda = model.process().step(log_lambda, 1.0, st::normal_inverse_cdf{}(truth));
        const auto k = st::poisson(truth, std::exp(log_lambda));
        ASSERT_TRUE(tr::particle_predict(std::span<v1>(x), model, 1.0, st::normal_inverse_cdf{}, filt).is_ok());
        tr::particle_update(std::span<const v1>(x), std::span<double>(lw), [&](const v1& p) {
            return static_cast<double>(k) * p[0] - std::exp(p[0]);  // log Poisson(k; e^p) up to a constant
        });
        if (tr::particle_effective_sample_size(std::span<const double>(lw)) < 0.5 * n) {
            ASSERT_TRUE(tr::particle_resample(std::span<v1>(x), std::span<double>(lw), std::span<std::size_t>(idx), std::span<v1>(scratch), filt));
        }
        const auto e = tr::particle_estimate(std::span<const v1>(x), std::span<const double>(lw));
        if (t >= 50) {
            sq += (e.mean[0] - log_lambda) * (e.mean[0] - log_lambda);
            sq_level += (std::log(30.0) - log_lambda) * (std::log(30.0) - log_lambda);
        }
    }
    // The filter's root-mean-square error of log λ is well below that of the long-run level itself (which errs by the
    // level's own spread, 0.15 / sqrt(0.2) = 0.34)
    EXPECT_LT(std::sqrt(sq / sq_level), 0.6) << std::sqrt(sq / (steps - 50)) << " against " << std::sqrt(sq_level / (steps - 50));
}
