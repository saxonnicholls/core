//
//  particle_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/tracking/particle.hpp>: a bootstrap particle filter of a buyer arrival rate seen only
//  through counts (a Cox process: log λ a mean-reverting level, counts Poisson), resampled when the effective sample
//  size halves; then one step of a 2-D constant-velocity target with a position sensor, its estimate beside the Kalman
//  filter's, and the factored predict. Exits non-zero if a result is not what it documents.
//

#include <snicholls/core/tracking/particle.hpp>

#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/stats/normal.hpp>
#include <snicholls/core/stats/poisson.hpp>
#include <snicholls/core/stats/random.hpp>
#include <snicholls/core/tracking/kalman.hpp>
#include <snicholls/core/tracking/measurement.hpp>
#include <snicholls/core/tracking/transition.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

int main()
{
    std::printf("snicholls-core particle demo\n");
    namespace tr = snicholls::tracking;
    namespace la = snicholls::linalg;
    namespace st = snicholls::stats;
    bool ok = true;

    //! [particle]
    // Buyers a minute: log λ reverts to log 30 at 0.05 a minute; only the counts are seen.
    using v1 = la::fixed_vector<double, 1>;
    const tr::mean_reverting<double> log_rate{0.05, std::log(30.0), 0.1};
    constexpr std::size_t n = 1000;
    st::wyrand g(2026);
    std::vector<v1> x(n), scratch(n);
    for (auto& p : x)
        p[0] = std::log(30.0) + 0.3 * st::normal_inverse_cdf{}(g);   // the prior
    std::vector<double> lw(n, -std::log(double(n)));
    std::vector<std::size_t> idx(n);

    const auto minute = [&](std::uint64_t buyers) {
        (void)tr::particle_predict(std::span<v1>(x), log_rate, 1.0, st::normal_inverse_cdf{}, g);
        tr::particle_update(std::span<const v1>(x), std::span<double>(lw),
                            [&](const v1& p) { return double(buyers) * p[0] - std::exp(p[0]); });  // log Poisson(k; e^p) + c
        if (tr::particle_effective_sample_size(std::span<const double>(lw)) < 0.5 * n)
            tr::particle_resample(std::span<v1>(x), std::span<double>(lw), std::span<std::size_t>(idx), std::span<v1>(scratch), g);
        return tr::particle_estimate(std::span<const v1>(x), std::span<const double>(lw));
    };
    //! [particle]

    // Simulate an hour at a true rate that drifts, and filter it
    st::wyrand world(7);
    double truth = std::log(30.0), sq = 0, sq_level = 0;
    for (int t = 0; t < 240; ++t) {
        truth = log_rate.process().step(truth, 1.0, st::normal_inverse_cdf{}(world));
        const auto e = minute(st::poisson(world, std::exp(truth)));
        if (t >= 40) {
            sq += (e.mean[0] - truth) * (e.mean[0] - truth);
            sq_level += (std::log(30.0) - truth) * (std::log(30.0) - truth);   // guessing the long-run level
        }
        if (t % 60 == 59)
            std::printf("  minute %3d: true rate %.3f, filtered %.3f (sd of log rate %.3f)\n", t + 1, std::exp(truth), std::exp(e.mean[0]),
                        std::sqrt(e.covariance(0, 0)));
    }
    const double rmse = std::sqrt(sq / 200), level = std::sqrt(sq_level / 200);
    std::printf("  RMS error of log rate over the last 200 minutes: %.3f (the long-run level's %.3f)\n", rmse, level);
    ok &= rmse < 0.6 * level;

    // A 2-D constant-velocity target, one step, against the Kalman filter
    using v4 = la::fixed_vector<double, 4>;
    constexpr std::array<std::size_t, 2> pos{0, 2};
    const auto model = tr::combine(tr::constant_velocity<double>{0.1}, tr::constant_velocity<double>{0.1});
    const tr::linear_gaussian<double, 4, pos> sensor{la::fixed_matrix<double, 2, 2>{{0.25, 0, 0, 0.25}}};
    const tr::gaussian<double, 4> prior{v4{{0, 1, 0, 0.5}}, la::fixed_matrix<double, 4, 4>::identity() * 0.5};
    constexpr std::size_t m = 20000;
    std::vector<v4> y(m), y_scratch(m);
    for (auto& p : y)
        p = *st::multivariate_normal(st::normal_inverse_cdf{}, g, prior.mean, prior.covariance);
    std::vector<double> yw(m, -std::log(double(m)));
    const auto l = la::cholesky(model.covariance(1.0));
    tr::particle_predict_factored(std::span<v4>(y), model, 1.0, *l, st::normal_inverse_cdf{}, g);   // Q's factor formed once
    const la::fixed_vector<double, 2> z{{1.2, 0.3}};
    const auto evidence = tr::particle_update(std::span<const v4>(y), std::span<double>(yw), z, sensor);
    const auto pf = tr::particle_estimate(std::span<const v4>(y), std::span<const double>(yw));
    const auto kf = tr::update(tr::predict(prior, model, 1.0), z, sensor);
    std::printf("  CV target: particles x %.3f y %.3f, Kalman x %.3f y %.3f; log likelihood %.3f (Kalman %.3f)\n", pf.mean[0], pf.mean[2],
                kf->posterior.mean[0], kf->posterior.mean[2], *evidence, kf->log_likelihood);
    ok &= evidence.is_ok() && std::abs(pf.mean[0] - kf->posterior.mean[0]) < 0.03 && std::abs(pf.mean[2] - kf->posterior.mean[2]) < 0.03;
    ok &= std::abs(*evidence - kf->log_likelihood) < 0.03;

    std::printf(ok ? "particle demo: ok\n" : "particle demo: FAILED\n");
    return ok ? 0 : 1;
}
