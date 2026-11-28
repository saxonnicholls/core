//
//  inner_product_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/linalg/inner_product.hpp>: every metric tensor at compile time, linalg::dot and
//  metric::dot as the Euclidean case bit for bit, the Mahalanobis form against the tensor form and against
//  tracking::whitened_squared_norm, the Minkowski interval and its invariance under a boost, a metric field, angles,
//  projections and Gram-Schmidt, and gradients by dual numbers against closed forms and central differences.
//

#include <snicholls/core/linalg/inner_product.hpp>

#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/math/autodiff.hpp>
#include <snicholls/core/metric/angular.hpp>
#include <snicholls/core/tracking/gaussian.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <type_traits>

namespace {

namespace la = snicholls::linalg;
namespace m = snicholls::math;
namespace op = m::op;
using v2 = la::fixed_vector<double, 2>;
using v3 = la::fixed_vector<double, 3>;
using v4 = la::fixed_vector<double, 4>;
using m3 = la::fixed_matrix<double, 3, 3>;
constexpr double pi = 3.14159265358979323846;

// ---- At compile time -------------------------------------------------------------------------------------------------
constexpr v3 a{{1.0, 2.0, -0.5}}, b{{0.25, -1.0, 3.0}};
static_assert(la::inner(la::euclidean{}, a, b) == la::dot(a, b));
static_assert(la::squared_norm(la::euclidean{}, a) == la::dot(a, a));
static_assert(la::inner(la::make_weighted(v3{{1.0, 4.0, 2.0}}), a, b) == 0.25 - 8.0 - 3.0);
constexpr m3 g{{2.0, 0.5, 0.0, 0.5, 1.0, 0.25, 0.0, 0.25, 3.0}};
static_assert(la::inner(la::make_spd(g), a, b) == la::dot(a, g * b));
static_assert(la::inner(la::make_spd(g), a, b) == la::inner(la::make_spd(g), b, a));
static_assert(la::squared_distance(la::euclidean{}, a, b) == la::squared_norm(a - b));
static_assert(la::distance(la::euclidean{}, v2{{0.0, 0.0}}, v2{{3.0, 4.0}}) == 5.0);
static_assert(la::definite_inner_product<la::spd<m3>> && !la::definite_inner_product<la::minkowski_eta<>> && la::inner_product_space<la::tensor<m3>>);
static_assert(!la::inner_product_space<la::metric_field<int>>);

// Minkowski: time first, mostly plus by default
constexpr v4 at_rest{{1.0, 0.0, 0.0, 0.0}}, light{{1.0, 1.0, 0.0, 0.0}}, rod{{0.0, 2.0, 0.0, 0.0}};
static_assert(la::squared_norm(la::minkowski_eta<>{}, at_rest) == -1.0 && la::squared_norm(la::minkowski_eta<>{}, light) == 0.0);
static_assert(la::squared_norm(la::minkowski_eta<3, la::signature::mostly_minus>{}, at_rest) == 1.0);
static_assert(la::squared_norm(la::minkowski_eta<>{}, rod) == 4.0 && la::minkowski_eta<1>::dimension == 2);
static_assert(la::minkowski_eta<>::component(0) == -1 && la::minkowski_eta<>::component(3) == 1);

// noexcept exactly when the arithmetic is
static_assert(noexcept(la::inner(la::euclidean{}, a, b)) && noexcept(la::distance(la::make_spd(g), a, b)));
static_assert(std::is_trivially_copyable_v<la::spd<m3>> && sizeof(la::spd<m3>) == sizeof(m3));

TEST(LinalgInnerProductEuclidean, IsLinalgDotAndMetricDotBitForBit)
{
    const la::fixed_vector<double, 5> x{{0.1, 0.7, -1.3, 2.9, 1e-3}}, y{{3.3, -0.2, 0.6, 1.1, 7.0}};
    EXPECT_EQ(la::inner(la::euclidean{}, x, y), la::dot(x, y));
    EXPECT_EQ(la::inner(la::euclidean{}, x, y), snicholls::metric::dot(x, y));
    EXPECT_EQ(la::norm(la::euclidean{}, x), la::norm(x));
    EXPECT_EQ(la::norm(la::euclidean{}, x), snicholls::metric::norm(x));
}

TEST(LinalgInnerProductSpd, MahalanobisFormIsTheInverseOfTheCovariance)
{
    const m3 s{{4.0, 1.0, 0.5, 1.0, 3.0, -0.2, 0.5, -0.2, 2.0}};
    const auto maha = la::spd_from_covariance(s);
    ASSERT_TRUE(maha);
    const auto inv = la::spd_inverse(s);
    ASSERT_TRUE(inv);
    const auto tensor_form = la::make_spd(*inv);
    EXPECT_NEAR(la::inner(*maha, a, b), la::inner(tensor_form, a, b), 1e-14);
    EXPECT_NEAR(la::squared_norm(*maha, a), la::squared_norm(tensor_form, a), 1e-14);
    // the squared norm is tracking's whitened norm, to the bit
    EXPECT_EQ(la::squared_norm(*maha, a), snicholls::tracking::whitened_squared_norm(a, maha->matrix));
    EXPECT_EQ(la::inner(*maha, a, a), la::squared_norm(*maha, a));
}

TEST(LinalgInnerProductSpd, AnIndefiniteCovarianceIsAnError)
{
    const m3 bad{{1.0, 2.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 1.0}};
    const auto r = la::spd_from_covariance(bad);
    ASSERT_FALSE(r);
    EXPECT_EQ(r.unwrap_err_unchecked(), la::error::not_positive_definite);
}

TEST(LinalgInnerProductMinkowski, TheIntervalIsInvariantUnderABoost)
{
    const double beta = 0.6, gamma = 1.0 / std::sqrt(1.0 - beta * beta);
    la::fixed_matrix<double, 4, 4> boost = la::fixed_matrix<double, 4, 4>::identity();
    boost(0, 0) = gamma; boost(0, 1) = -gamma * beta; boost(1, 0) = -gamma * beta; boost(1, 1) = gamma;
    const v4 event{{2.0, 0.5, -1.0, 0.3}}, other{{-1.0, 0.2, 0.4, 1.5}};
    const la::minkowski_eta<> eta{};
    EXPECT_NEAR(la::squared_norm(eta, boost * event), la::squared_norm(eta, event), 1e-14);
    EXPECT_NEAR(la::inner(eta, boost * event, boost * other), la::inner(eta, event, other), 1e-14);
    EXPECT_NEAR(la::squared_distance(eta, boost * event, boost * other), la::squared_distance(eta, event, other), 1e-14);
    // the general tensor with η as its matrix agrees
    la::fixed_matrix<double, 4, 4> eta_m = la::fixed_matrix<double, 4, 4>::identity();
    eta_m(0, 0) = -1.0;
    EXPECT_EQ(la::inner(la::tensor<la::fixed_matrix<double, 4, 4>>{eta_m}, event, other), la::inner(eta, event, other));
}

TEST(LinalgInnerProductField, PolarMetricMeasuresArcLength)
{
    // the Euclidean plane in polar coordinates (r, θ): g = diag(1, r²)
    const auto polar = la::make_metric_field([](const auto& x) {
        using U = std::remove_cvref_t<decltype(x[0])>;
        return la::fixed_matrix<U, 2, 2>{{U(1), U(0), U(0), x[0] * x[0]}};
    });
    const v2 at{{2.0, 0.3}}, along_theta{{0.0, 1.0}}, along_r{{1.0, 0.0}};
    EXPECT_EQ(la::norm(polar, at, along_theta), 2.0);
    EXPECT_EQ(la::inner(polar, at, along_r, along_theta), 0.0);
    EXPECT_EQ(la::squared_norm(polar, at, along_theta), 4.0);
    // a short arc at r = 2: length r dθ, to the midpoint rule's accuracy
    EXPECT_NEAR(la::distance(polar, v2{{2.0, 0.3}}, v2{{2.0, 0.31}}), 0.02, 1e-15);
    // a constant field is its tensor
    const auto constant = la::make_metric_field([](const auto& x) { return la::element_cast<std::remove_cvref_t<decltype(x[0])>>(g); });
    EXPECT_EQ(la::distance(constant, a, b), la::distance(la::make_spd(g), a, b));
    // an indefinite field gives a tensor, with no norm
    const auto lorentz = la::make_metric_field<false>([](const auto&) { return la::fixed_matrix<double, 2, 2>{{-1.0, 0.0, 0.0, 1.0}}; });
    EXPECT_EQ(la::squared_norm(lorentz, v2{{0.0, 0.0}}, v2{{1.0, 0.0}}), -1.0);
}

TEST(LinalgInnerProductAngle, IsMeasuredUnderTheMetric)
{
    const v2 x{{1.0, 0.0}}, y{{0.0, 1.0}}, diagonal{{1.0, 1.0}};
    EXPECT_DOUBLE_EQ(la::angle(la::euclidean{}, x, y), pi / 2);
    EXPECT_DOUBLE_EQ(la::angle(la::euclidean{}, x, diagonal), pi / 4);
    EXPECT_EQ(la::angle(la::euclidean{}, x, x), 0.0);
    EXPECT_DOUBLE_EQ(la::angle(la::euclidean{}, x, -x), pi);
    EXPECT_EQ(la::angle(la::euclidean{}, x, v2{}), 0.0);
    // under diag(1, 3) the diagonal is at 60 degrees to x
    EXPECT_NEAR(la::angle(la::make_weighted(v2{{1.0, 3.0}}), x, diagonal), pi / 3, 1e-15);
    // orthogonal under G, not under the identity
    const la::fixed_matrix<double, 2, 2> gg{{2.0, 1.0, 1.0, 2.0}};
    const v2 u{{1.0, -2.0}};
    EXPECT_NEAR(la::angle(la::make_spd(gg), v2{{1.0, 0.0}}, u), pi / 2, 1e-15);
}

TEST(LinalgInnerProductProject, LeavesAnOrthogonalRemainder)
{
    const auto gm = la::make_spd(g);
    const auto p = la::project(gm, a, b);
    EXPECT_NEAR(la::inner(gm, a - p, b), 0.0, 1e-14);
    EXPECT_EQ(la::project(gm, a, v3{}), v3{});
    // under an indefinite metric, a null direction has no projection
    EXPECT_EQ(la::project(la::minkowski_eta<>{}, v4{{1.0, 2.0, 3.0, 4.0}}, light), v4{});
    EXPECT_EQ(la::project(la::minkowski_eta<>{}, v4{{3.0, 2.0, 3.0, 4.0}}, at_rest), (v4{{3.0, 0.0, 0.0, 0.0}}));
}

TEST(LinalgInnerProductGramSchmidt, ColumnsBecomeOrthonormalUnderG)
{
    const la::fixed_matrix<double, 3, 3> cols{{1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0}};
    const auto gm = la::make_spd(g);
    const auto q = la::gram_schmidt(gm, cols);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j) {
            v3 qi{}, qj{};
            for (std::size_t k = 0; k < 3; ++k) {
                qi[k] = q(k, i);
                qj[k] = q(k, j);
            }
            EXPECT_NEAR(la::inner(gm, qi, qj), i == j ? 1.0 : 0.0, 1e-14) << i << ", " << j;
        }
    // a dependent column becomes zero; the Euclidean case is ordinary Gram-Schmidt
    const la::fixed_matrix<double, 2, 3> dep{{1.0, 2.0, 0.0, 0.0, 0.0, 3.0}};
    const auto qd = la::gram_schmidt(la::euclidean{}, dep);
    EXPECT_EQ(qd(0, 0), 1.0);
    EXPECT_EQ(qd(0, 1), 0.0);
    EXPECT_EQ(qd(1, 1), 0.0);
    EXPECT_EQ(qd(1, 2), 1.0);
}

TEST(LinalgInnerProductGradient, DualAgreesWithTheClosedFormAndDifferences)
{
    const v3 y{{0.5, -0.25, 1.0}}, x{{1.5, 0.75, -1.0}};
    const auto gm = la::make_spd(g);
    // d/dx ‖x - y‖²_G = 2 G (x - y)
    const auto sq = [&](const auto& p) { return la::squared_distance(gm, p, la::element_cast<std::remove_cvref_t<decltype(p[0])>>(y)); };
    const auto grad = m::gradient(sq, x);
    const v3 closed = g * (x - y) * 2.0;
    const auto fd = m::gradient_fd(sq, x, 1e-6);
    for (std::size_t i = 0; i < 3; ++i) {
        EXPECT_NEAR(grad[i], closed[i], 1e-14);
        EXPECT_NEAR(fd[i], closed[i], 1e-8);
    }
    // d/dx ‖x - y‖_G = G (x - y) / ‖x - y‖_G, for the Mahalanobis form too
    const auto maha = *la::spd_from_covariance(g);
    const auto dist = [&](const auto& p) { return la::distance(maha, p, la::element_cast<std::remove_cvref_t<decltype(p[0])>>(y)); };
    const auto gd = m::gradient(dist, x);
    const v3 sinv_d = la::cholesky_solve(maha.matrix, x - y);
    const double d = la::distance(maha, x, y);
    for (std::size_t i = 0; i < 3; ++i)
        EXPECT_NEAR(gd[i], sinv_d[i] / d, 1e-14);
    // under Minkowski: the gradient of the interval is 2 η x
    const auto interval = [](const auto& p) { return la::squared_norm(la::minkowski_eta<>{}, p); };
    const auto gi = m::gradient(interval, v4{{2.0, 1.0, 0.5, -1.0}});
    EXPECT_EQ(gi, (v4{{-4.0, 2.0, 1.0, -2.0}}));
    // and in float
    const la::fixed_vector<float, 2> fx{{3.0F, 4.0F}};
    EXPECT_EQ(la::norm(la::euclidean{}, fx), 5.0F);
}

} // namespace
