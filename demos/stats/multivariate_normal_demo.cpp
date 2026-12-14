//
//  multivariate_normal_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/stats/multivariate_normal.hpp>: process noise for a constant-velocity target, drawn from
//  the covariance and from its factor, the sample covariance against it, and a covariance that is refused. Exits
//  non-zero if a result is not what it documents.
//

#include <snicholls/core/stats/multivariate_normal.hpp>

#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/linalg/types.hpp>
#include <snicholls/core/stats/normal.hpp>
#include <snicholls/core/stats/random.hpp>

#include <cmath>
#include <cstddef>
#include <cstdio>

int main()
{
    std::printf("snicholls-core multivariate_normal demo\n");
    namespace st = snicholls::stats;
    namespace la = snicholls::linalg;
    bool ok = true;

    //! [multivariate_normal]
    // Process noise of a constant-velocity target, (x, vx), one second, q = 0.5: Q = q [[1/3, 1/2], [1/2, 1]]
    constexpr la::fixed_matrix<double, 2, 2> q{{0.5 / 3, 0.25, 0.25, 0.5}};
    const la::fixed_vector<double, 2> zero{};
    st::wyrand g(7);
    st::normal_inverse_cdf normal;

    // One draw: Cholesky's factor, then the normals z[0], z[1] in that order
    const auto w = st::multivariate_normal(normal, g, zero, q);   // result<fixed_vector, linalg::error>

    // Many draws with one covariance: factor once
    const auto l = *la::cholesky(q);
    const la::fixed_vector<double, 2> w2 = st::multivariate_normal_factored(normal, g, zero, l);
    //! [multivariate_normal]
    std::printf("  noise (%+.4f, %+.4f), then (%+.4f, %+.4f)\n", (*w)[0], (*w)[1], w2[0], w2[1]);
    ok &= w.is_ok();

    constexpr int n = 100000;
    double c00 = 0, c01 = 0, c11 = 0;
    for (int i = 0; i < n; ++i) {
        const auto x = st::multivariate_normal_factored(normal, g, zero, l);
        c00 += x[0] * x[0];
        c01 += x[0] * x[1];
        c11 += x[1] * x[1];
    }
    std::printf("  sample covariance [[%.4f, %.4f], [., %.4f]] against [[%.4f, %.4f], [., %.4f]]\n", c00 / n, c01 / n, c11 / n, q(0, 0), q(0, 1),
                q(1, 1));
    ok &= std::abs(c00 / n - q(0, 0)) < 0.01 && std::abs(c01 / n - q(0, 1)) < 0.01 && std::abs(c11 / n - q(1, 1)) < 0.01;

    // A covariance with a negative eigenvalue is refused, and no normals are drawn
    const st::wyrand before = g;
    const auto refused = st::multivariate_normal(normal, g, zero, la::fixed_matrix<double, 2, 2>{{1, 2, 2, 1}});
    std::printf("  [[1, 2], [2, 1]]: %s\n", refused ? "drawn" : "not positive definite");
    ok &= !refused && refused.unwrap_err() == la::error::not_positive_definite && g == before;

    std::printf(ok ? "multivariate_normal demo: ok\n" : "multivariate_normal demo: FAILED\n");
    return ok ? 0 : 1;
}
