//
//  poisson_gamma_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/tracking/poisson_gamma.hpp>: the posterior's mean and variance, the discount keeping the
//  mean and dividing the variance, the conjugate update, the negative-binomial predictive against SciPy's
//  nbinom.pmf and logpmf (including a far tail and a tiny shape), the predictive summing to one, zero exposure, the
//  filter recovering a constant rate and following a rate that jumps, float, and constant expressions.
//

#include <snicholls/core/tracking/poisson_gamma.hpp>

#include <snicholls/core/stats/poisson.hpp>
#include <snicholls/core/stats/random.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace {

namespace tr = snicholls::tracking;
namespace st = snicholls::stats;
using gi = tr::gamma_intensity<double>;

constexpr bool near(double a, double b, double tol) { return (a > b ? a - b : b - a) <= tol; }

} // namespace

static_assert(std::is_aggregate_v<gi> && std::is_trivially_copyable_v<gi> && sizeof(gi) == 2 * sizeof(double));
static_assert(noexcept(tr::intensity_predict(gi{}, 0.9)) && noexcept(tr::intensity_update(gi{}, 3, 1.0)) && noexcept(tr::intensity_log_predictive(gi{}, 3, 1.0)));
static_assert(gi{} == gi{1, 1});
// In constant expressions: predict, update and the predictive
static_assert(tr::intensity_update(tr::intensity_predict(gi{2, 1}, 0.5), 3, 1.5) == gi{4, 2});
static_assert(near(tr::intensity_predictive(gi{4.8, 2.4}, 2, 1.0), 0.2262541529873454, 1e-13));

TEST(TrackingPoissonGamma, MeanAndVarianceAreAlphaOverBetaAndAlphaOverBetaSquared)
{
    const gi s{6, 4};
    EXPECT_DOUBLE_EQ(s.mean(), 1.5);
    EXPECT_DOUBLE_EQ(s.variance(), 6.0 / 16);
}

TEST(TrackingPoissonGamma, DiscountKeepsTheMeanAndDividesTheVariance)
{
    const gi s{6, 4};
    const auto p = tr::intensity_predict(s, 0.8);
    EXPECT_DOUBLE_EQ(p.mean(), s.mean());
    EXPECT_DOUBLE_EQ(p.variance(), s.variance() / 0.8);
    EXPECT_EQ(tr::intensity_predict(s, 1.0), s);
}

TEST(TrackingPoissonGamma, UpdateAddsTheCountAndTheExposure)
{
    const auto u = tr::intensity_update(gi{1.8, 0.9}, 3, 1.5);
    EXPECT_DOUBLE_EQ(u.alpha, 4.8);
    EXPECT_DOUBLE_EQ(u.beta, 2.4);
    EXPECT_EQ(tr::intensity_update(gi{2, 3}, 0, 0.0), (gi{2, 3}));
}

TEST(TrackingPoissonGamma, PredictiveIsSciPysNegativeBinomial)
{
    // scipy.stats.nbinom.pmf(k, α, β / (β + e)) and logpmf, for α = 4.8, β = 2.4, e = 1
    const gi s{4.8, 2.4};
    struct row {
        std::uint64_t k;
        double p, logp;
    };
    constexpr row rows[] = {
        {0, 0.1878949718774218, -1.6718721324874353},     {1, 0.26526348970930164, -1.3270316461957063},
        {2, 0.2262541529873454, -1.4860963408253935},     {5, 0.044781098791958976, -3.1059691305520727},
        {20, 3.3272947307397365e-08, -17.21852116330141},
    };
    for (const auto& r : rows) {
        EXPECT_NEAR(tr::intensity_predictive(s, r.k, 1.0), r.p, 1e-13 * r.p) << r.k;
        EXPECT_NEAR(tr::intensity_log_predictive(s, r.k, 1.0), r.logp, 1e-13 * std::abs(r.logp)) << r.k;
    }
    // A far tail and a tiny shape: finite and accurate in logarithms
    EXPECT_NEAR(tr::intensity_log_predictive(gi{50.5, 2.0}, 400, 3.0), -97.54262675540018, 1e-11);
    EXPECT_NEAR(tr::intensity_log_predictive(gi{1e-3, 0.5}, 3, 10.0), -8.154283207221532, 1e-11);
}

TEST(TrackingPoissonGamma, PredictiveSumsToOneAndHasTheNegativeBinomialMean)
{
    const gi s{3.3, 1.7};
    double total = 0, mean = 0;
    for (std::uint64_t k = 0; k < 400; ++k) {
        const double p = tr::intensity_predictive(s, k, 2.5);
        total += p;
        mean += static_cast<double>(k) * p;
    }
    EXPECT_NEAR(total, 1.0, 1e-12);
    EXPECT_NEAR(mean, s.mean() * 2.5, 1e-10);
}

TEST(TrackingPoissonGamma, ZeroExposureSeesNothing)
{
    EXPECT_EQ(tr::intensity_log_predictive(gi{2, 1}, 0, 0.0), 0.0);
    EXPECT_EQ(tr::intensity_predictive(gi{2, 1}, 3, 0.0), 0.0);
    EXPECT_TRUE(std::isinf(tr::intensity_log_predictive(gi{2, 1}, 3, 0.0)));
}

TEST(TrackingPoissonGamma, FilterRecoversAConstantRateAndFollowsAJump)
{
    // Counts each minute from a Poisson process at 3 a minute, then 8 from minute 300
    st::wyrand g(99);
    gi constant{1, 1}, discounted{1, 1};
    for (int t = 0; t < 300; ++t) {
        const auto k = st::poisson(g, 3.0);
        constant = tr::intensity_update(tr::intensity_predict(constant, 1.0), k, 1.0);
        discounted = tr::intensity_update(tr::intensity_predict(discounted, 0.95), k, 1.0);
    }
    EXPECT_NEAR(constant.mean(), 3.0, 4 * std::sqrt(constant.variance()));
    EXPECT_NEAR(discounted.mean(), 3.0, 4 * std::sqrt(discounted.variance()));
    for (int t = 0; t < 60; ++t) {
        const auto k = st::poisson(g, 8.0);
        constant = tr::intensity_update(tr::intensity_predict(constant, 1.0), k, 1.0);
        discounted = tr::intensity_update(tr::intensity_predict(discounted, 0.95), k, 1.0);
    }
    // The discounted filter has followed the jump; the constant-rate one is still near the average of the two
    EXPECT_NEAR(discounted.mean(), 8.0, 1.0);
    EXPECT_LT(constant.mean(), 4.5);
}

TEST(TrackingPoissonGamma, FloatComputesInFloat)
{
    const tr::gamma_intensity<float> s{4.8f, 2.4f};
    static_assert(std::is_same_v<decltype(tr::intensity_predictive(s, 2, 1.0f)), float>);
    EXPECT_NEAR(tr::intensity_predictive(s, 2, 1.0f), 0.2262541529873454f, 1e-6f);
    EXPECT_FLOAT_EQ(tr::intensity_predict(s, 0.5f).alpha, 2.4f);
}
