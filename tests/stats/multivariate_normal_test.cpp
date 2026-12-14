//
//  multivariate_normal_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/stats/multivariate_normal.hpp>: the draw as documented to the bit (the normals in index
//  order, mean plus the lower triangle times them), dimension one, the factored and unfactored forms agreeing, an
//  indefinite covariance refused without drawing, Box-Muller's spare carried through the reference, the sample
//  covariance, and a draw in a constant expression.
//

#include <snicholls/core/stats/multivariate_normal.hpp>

#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/linalg/types.hpp>
#include <snicholls/core/stats/normal.hpp>
#include <snicholls/core/stats/random.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <utility>

namespace {

namespace st = snicholls::stats;
namespace la = snicholls::linalg;

using vec3 = la::fixed_vector<double, 3>;
using mat3 = la::fixed_matrix<double, 3, 3>;

constexpr vec3 mean3{{1, -2, 0.5}};
constexpr mat3 cov3{{4, 2, 0.4, 2, 5, -1, 0.4, -1, 3}};

constexpr double compile_time_first()
{
    st::wyrand g(9);
    return (*st::multivariate_normal(st::normal_inverse_cdf{}, g, mean3, cov3))[2];
}

} // namespace

static_assert(noexcept(st::multivariate_normal(st::normal_inverse_cdf{}, std::declval<st::wyrand&>(), mean3, cov3)));
static_assert(compile_time_first() > -100 && compile_time_first() < 100);

TEST(StatsMultivariateNormal, IsMeanPlusLowerTriangleTimesNormalsInIndexOrder)
{
    const auto l = la::cholesky(cov3);
    ASSERT_TRUE(l);
    st::wyrand g(17), h(17);
    const vec3 x = *st::multivariate_normal(st::normal_inverse_cdf{}, g, mean3, cov3);
    double z[3];
    for (double& zi : z)
        zi = st::normal_inverse_cdf{}(h);
    for (std::size_t i = 0; i < 3; ++i) {
        double e = mean3[i];
        for (std::size_t j = 0; j <= i; ++j)
            e += (*l)(i, j) * z[j];
        EXPECT_EQ(x[i], e) << i;
    }
    EXPECT_EQ(g, h);
}

TEST(StatsMultivariateNormal, DimensionOneIsMeanPlusSigmaZ)
{
    st::wyrand g(3), h(3);
    const auto x = *st::multivariate_normal(st::normal_inverse_cdf{}, g, la::fixed_vector<double, 1>{{10}}, la::fixed_matrix<double, 1, 1>{{9}});
    EXPECT_EQ(x[0], 10 + 3 * st::normal_inverse_cdf{}(h));
}

TEST(StatsMultivariateNormal, FactoredFormIsTheSameDraw)
{
    st::wyrand g(4), h(4);
    const auto a = *st::multivariate_normal(st::normal_inverse_cdf{}, g, mean3, cov3);
    const auto b = st::multivariate_normal_factored(st::normal_inverse_cdf{}, h, mean3, *la::cholesky(cov3));
    EXPECT_EQ(a, b);
}

TEST(StatsMultivariateNormal, IndefiniteCovarianceIsRefusedWithoutDrawing)
{
    st::wyrand g(5);
    const st::wyrand before = g;
    const mat3 bad{{1, 2, 0, 2, 1, 0, 0, 0, 1}};
    const auto r = st::multivariate_normal(st::normal_inverse_cdf{}, g, mean3, bad);
    ASSERT_FALSE(r);
    EXPECT_EQ(r.unwrap_err(), la::error::not_positive_definite);
    EXPECT_EQ(g, before);
}

TEST(StatsMultivariateNormal, BoxMullerSpareCarriesThroughTheReference)
{
    st::normal_box_muller s;
    st::wyrand g(6);
    (void)st::multivariate_normal_factored(s, g, mean3, mat3::identity());   // three normals: one spare left
    st::normal_box_muller t;
    st::wyrand h(6);
    for (int i = 0; i < 4; ++i)
        (void)t(h);
    EXPECT_EQ(g, h);   // the fourth normal came from the spare: no further generator calls
}

TEST(StatsMultivariateNormal, SampleCovarianceIsTheCovariance)
{
    constexpr int n = 200000;
    st::wyrand g(8);
    const auto l = *la::cholesky(cov3);
    double m[3]{}, c[3][3]{};
    for (int k = 0; k < n; ++k) {
        const vec3 x = st::multivariate_normal_factored(st::normal_inverse_cdf{}, g, mean3, l);
        for (std::size_t i = 0; i < 3; ++i) {
            m[i] += x[i];
            for (std::size_t j = 0; j < 3; ++j)
                c[i][j] += (x[i] - mean3[i]) * (x[j] - mean3[j]);
        }
    }
    for (std::size_t i = 0; i < 3; ++i) {
        EXPECT_NEAR(m[i] / n, mean3[i], 0.02);
        for (std::size_t j = 0; j < 3; ++j)
            EXPECT_NEAR(c[i][j] / n, cov3(i, j), 0.06) << i << ", " << j;
    }
}

TEST(StatsMultivariateNormal, ACompileTimeDrawIsTheRunTimeDraw)
{
    constexpr double ct = compile_time_first();
    st::wyrand g(9);
    EXPECT_NEAR((*st::multivariate_normal(st::normal_inverse_cdf{}, g, mean3, cov3))[2], ct, 1e-12);
}
