//
//  greeks_three_ways.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Test support: an option model's closed-form greeks checked against the same model differentiated by dual
//  numbers (math::gradient and math::hessian) and by central differences of its price. The model is a generic
//  callable price(underlying, vol, t, r); the closed form reads the discount factor as e^{-r t}, so
//  delta = dV/dS, gamma = d2V/dS2, vega = dV/dvol, vanna = d2V/dS dvol, volga = d2V/dvol2, theta = -dV/dt, rho = dV/dr.
//

#ifndef snicholls_core_tests_support_greeks_three_ways_hpp
#define snicholls_core_tests_support_greeks_three_ways_hpp

#include <snicholls/core/finance/attribution.hpp>
#include <snicholls/core/math/autodiff.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

namespace snicholls::test {

// dual_tol: relative tolerance of closed form against dual; fd_tol: against central differences.
template <typename Price>
void expect_greeks_three_ways(Price price, double s, double vol, double t, double r, const finance::greeks<double>& g, const std::string& where,
                              double dual_tol = 1e-12, double fd_tol = 1e-5)
{
    const linalg::fixed_vector<double, 4> x{{s, vol, t, r}};
    const auto v = [&](const auto& p) { return price(p[0], p[1], p[2], p[3]); };
    const auto grad = math::gradient(v, x);
    const auto hess = math::hessian(v, x);
    const auto near = [&](double a, double b, double tol, const char* what) {
        EXPECT_NEAR(a, b, tol * std::max(1.0, std::fabs(b))) << where << ": " << what;
    };
    near(g.delta, grad[0], dual_tol, "delta, dual");
    near(g.gamma, hess(0, 0), dual_tol, "gamma, dual");
    near(g.vega, grad[1], dual_tol, "vega, dual");
    near(g.vanna, hess(0, 1), dual_tol, "vanna, dual");
    near(g.vanna, hess(1, 0), dual_tol, "vanna, dual, symmetric");
    near(g.volga, hess(1, 1), dual_tol, "volga, dual");
    near(g.theta, -grad[2], dual_tol, "theta, dual");
    near(g.rho, grad[3], dual_tol, "rho, dual");

    // Central differences in coordinates scaled to each input's size
    const std::array<double, 4> scale{std::max(std::fabs(s), 1e-2), std::max(vol, 1e-3), t, 1e-2};
    const auto at = [&](std::array<double, 4> u) {
        return static_cast<double>(price(s + scale[0] * u[0], vol + scale[1] * u[1], t + scale[2] * u[2], r + scale[3] * u[3]));
    };
    const double h = 1e-4, v0 = at({});
    const auto first = [&](int i) {
        std::array<double, 4> up{}, down{};
        up[i] = h;
        down[i] = -h;
        return (at(up) - at(down)) / (2 * h * scale[i]);
    };
    const auto second = [&](int i, int j) {
        std::array<double, 4> pp{}, pm{}, mp{}, mm{};
        pp[i] += h; pp[j] += h; pm[i] += h; pm[j] -= h; mp[i] -= h; mp[j] += h; mm[i] -= h; mm[j] -= h;
        if (i == j) {
            std::array<double, 4> up{}, down{};
            up[i] = h;
            down[i] = -h;
            return (at(up) - 2 * v0 + at(down)) / (h * h * scale[i] * scale[i]);
        }
        return (at(pp) - at(pm) - at(mp) + at(mm)) / (4 * h * h * scale[i] * scale[j]);
    };
    const auto close = [&](double a, double b, const char* what) {
        // relative to the greek's natural size: the price over the input's scale
        EXPECT_NEAR(a, b, fd_tol * std::max({std::fabs(b), std::fabs(v0), 1e-6})) << where << ": " << what;
    };
    close(g.delta, first(0), "delta, central differences");
    close(g.vega, first(1), "vega, central differences");
    close(g.theta, -first(2), "theta, central differences");
    close(g.rho, first(3), "rho, central differences");
    close(g.gamma * scale[0] * scale[0], second(0, 0) * scale[0] * scale[0], "gamma, central differences");
    close(g.vanna * scale[0] * scale[1], second(0, 1) * scale[0] * scale[1], "vanna, central differences");
    close(g.volga * scale[1] * scale[1], second(1, 1) * scale[1] * scale[1], "volga, central differences");
}

} // namespace snicholls::test

#endif // snicholls_core_tests_support_greeks_three_ways_hpp
