//
//  inner_product_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/linalg/inner_product.hpp>: one pair of vectors under every metric tensor (Euclidean,
//  weighted, SPD, Mahalanobis, Minkowski, a general tensor and a metric field), angles, a projection, Gram-Schmidt
//  under G, and the gradient of a Mahalanobis distance by dual numbers. Exits non-zero if any figure is not the one
//  documented.
//

#include <snicholls/core/linalg/inner_product.hpp>

#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/math/autodiff.hpp>

#include <cmath>
#include <cstdio>
#include <type_traits>

int main()
{
    std::printf("snicholls-core inner_product demo\n");
    namespace la = snicholls::linalg;
    namespace math = snicholls::math;
    bool ok = true;
    const auto near = [](double x, double y) { return std::fabs(x - y) <= 1e-12 * (1 + std::fabs(y)); };

    //! [inner_product]
    using v2 = la::fixed_vector<double, 2>;
    const v2 a{{3.0, 4.0}}, b{{1.0, -1.0}};

    // the metric is a type: identity, diagonal, a full SPD tensor, or a covariance's inverse (Mahalanobis)
    const auto w = la::make_weighted(v2{{1.0, 4.0}});
    const auto g = la::make_spd(la::fixed_matrix<double, 2, 2>{{2.0, 1.0, 1.0, 2.0}});
    const auto maha = *la::spd_from_covariance(la::fixed_matrix<double, 2, 2>{{4.0, 0.0, 0.0, 1.0}});
    const double e_ab = la::inner(la::euclidean{}, a, b), w_ab = la::inner(w, a, b), g_ab = la::inner(g, a, b);
    const double d_maha = la::distance(maha, a, b);   // √((2/2)² + (5/1)²)

    // spacetime: the interval of an event, time first, η = diag(-1, 1, 1, 1)
    const la::fixed_vector<double, 4> event{{2.0, 1.0, 1.0, 1.0}};
    const double interval = la::squared_norm(la::minkowski_eta<>{}, event);   // -4 + 3: timelike

    // a metric that depends on the position: the plane in polar coordinates, g = diag(1, r²)
    const auto polar = la::make_metric_field([](const auto& x) {
        using U = std::remove_cvref_t<decltype(x[0])>;
        return la::fixed_matrix<U, 2, 2>{{U(1), U(0), U(0), x[0] * x[0]}};
    });
    const double arc = la::norm(polar, v2{{2.0, 0.0}}, v2{{0.0, 1.0}});   // r dθ per radian at r = 2

    // differentiate a distance: d‖x - b‖_S⁻¹ / dx, by one dual pass
    const auto grad = math::gradient([&](const auto& x) { return la::distance(maha, x, la::element_cast<std::remove_cvref_t<decltype(x[0])>>(b)); }, a);
    //! [inner_product]
    std::printf("  <a, b>: euclidean %g, weighted %g, spd %g; mahalanobis distance %.6f\n", e_ab, w_ab, g_ab, d_maha);
    std::printf("  interval %g; polar arc length %g; gradient (%.6f, %.6f)\n", interval, arc, grad[0], grad[1]);
    ok &= e_ab == -1.0 && w_ab == 3.0 - 16.0 && g_ab == 6.0 - 3.0 + 4.0 - 8.0 && near(d_maha, std::sqrt(26.0));
    ok &= interval == -1.0 && arc == 2.0;
    ok &= near(grad[0], 0.5 / std::sqrt(26.0)) && near(grad[1], 5.0 / std::sqrt(26.0));

    // squared forms: smooth everywhere, the ones to optimise
    ok &= la::squared_distance(la::euclidean{}, a, b) == 29.0 && la::squared_norm(w, a) == 9.0 + 64.0;
    ok &= la::norm(g, a) == std::sqrt(18.0 + 24.0 + 32.0);
    // the general tensor and the signature conventions
    la::fixed_matrix<double, 2, 2> eta2{{-1.0, 0.0, 0.0, 1.0}};
    ok &= la::inner(la::tensor<la::fixed_matrix<double, 2, 2>>{eta2}, a, b) == la::inner(la::minkowski_eta<1>{}, a, b);
    ok &= la::squared_norm(la::minkowski_eta<3, la::signature::mostly_minus>{}, event) == 1.0 && la::minkowski_eta<>::component(0) == -1;
    ok &= la::inner(polar, v2{{2.0, 0.0}}, a, b) == 3.0 - 16.0 && la::squared_norm(polar, v2{{1.0, 0.0}}, a) == 25.0;
    ok &= near(la::distance(polar, v2{{2.0, 0.0}}, v2{{2.0, 0.01}}), 0.02);

    // angles, projection and an orthonormal basis under G
    const double right = la::angle(la::euclidean{}, v2{{1.0, 0.0}}, v2{{0.0, 1.0}});
    const v2 p = la::project(g, a, b);
    const auto q = la::gram_schmidt(g, la::fixed_matrix<double, 2, 2>{{1.0, 0.0, 0.0, 1.0}});
    std::printf("  right angle %.6f; projection (%g, %g); G-orthonormal basis [[%.4f, %.4f], [%.4f, %.4f]]\n", right, p[0], p[1], q(0, 0), q(0, 1), q(1, 0),
                q(1, 1));
    ok &= near(right, 2.0 * std::atan(1.0)) && near(la::inner(g, a - p, b), 0.0);
    const v2 q0{{q(0, 0), q(1, 0)}}, q1{{q(0, 1), q(1, 1)}};
    ok &= near(la::inner(g, q0, q0), 1.0) && near(la::inner(g, q1, q1), 1.0) && near(la::inner(g, q0, q1) + 1.0, 1.0);
    ok &= !la::spd_from_covariance(la::fixed_matrix<double, 2, 2>{{1.0, 2.0, 2.0, 1.0}});

    std::printf(ok ? "inner_product demo: ok\n" : "inner_product demo: FAILED\n");
    return ok ? 0 : 1;
}
