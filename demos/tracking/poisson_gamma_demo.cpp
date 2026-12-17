//
//  poisson_gamma_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/tracking/poisson_gamma.hpp>: a buyer arrival rate filtered from fills a minute with a
//  discount, its mean and spread, the chance of no fill in the next minute and of three or more, and the filter
//  following a rate that doubles. Exits non-zero if a result is not what it documents.
//

#include <snicholls/core/tracking/poisson_gamma.hpp>

#include <snicholls/core/stats/poisson.hpp>
#include <snicholls/core/stats/random.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>

int main()
{
    std::printf("snicholls-core poisson_gamma demo\n");
    namespace tr = snicholls::tracking;
    namespace st = snicholls::stats;
    bool ok = true;

    //! [poisson_gamma]
    // A prior of about 2 buyers a minute, worth 2 minutes of evidence; each minute keeps 95% of the past's weight.
    tr::gamma_intensity<double> rate{4.0, 2.0};
    const std::uint64_t fills[] = {3, 1, 2, 4, 2, 3};
    for (const std::uint64_t k : fills)
        rate = tr::intensity_update(tr::intensity_predict(rate, 0.95), k, 1.0);   // k fills over one minute

    const double none = tr::intensity_predictive(tr::intensity_predict(rate, 0.95), 0, 1.0);  // no fill next minute
    double three_or_more = 1;
    for (std::uint64_t k = 0; k < 3; ++k)
        three_or_more -= tr::intensity_predictive(tr::intensity_predict(rate, 0.95), k, 1.0);
    //! [poisson_gamma]
    std::printf("  after six minutes: rate %.3f +- %.3f a minute; P(no fill next minute) %.4f, P(3 or more) %.4f\n", rate.mean(),
                std::sqrt(rate.variance()), none, three_or_more);
    // The posterior by hand: α and β discounted then incremented, six times
    double a = 4, b = 2;
    for (const std::uint64_t k : fills) {
        a = 0.95 * a + static_cast<double>(k);
        b = 0.95 * b + 1;
    }
    ok &= std::abs(rate.alpha - a) < 1e-12 && std::abs(rate.beta - b) < 1e-12;
    // Negative binomial at zero: (β / (β + 1))^α after the discount (which keeps the ratio and scales α)
    ok &= std::abs(none - std::pow(0.95 * b / (0.95 * b + 1), 0.95 * a)) < 1e-12;
    ok &= three_or_more > 0 && three_or_more < 1;

    // A rate of 2 that doubles to 4 at minute 200: the discounted filter follows
    st::wyrand g(2026);
    tr::gamma_intensity<double> s{1, 1};
    for (int t = 0; t < 260; ++t)
        s = tr::intensity_update(tr::intensity_predict(s, 0.95), st::poisson(g, t < 200 ? 2.0 : 4.0), 1.0);
    std::printf("  rate 2 then 4 from minute 200: filtered %.3f +- %.3f at minute 260\n", s.mean(), std::sqrt(s.variance()));
    ok &= std::abs(s.mean() - 4.0) < 1.0;

    std::printf(ok ? "poisson_gamma demo: ok\n" : "poisson_gamma demo: FAILED\n");
    return ok ? 0 : 1;
}
