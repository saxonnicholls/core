//
//  ruzicka_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/metric/ruzicka.hpp>: the weighted Jaccard (Ruzicka) similarity and distance of two
//  histograms, identical and disjoint vectors, two all-zero vectors, integer weights, and the closest stored
//  distribution by weighted_jaccard. Exits non-zero if a result is not what it documents.
//

#include <snicholls/core/metric/ruzicka.hpp>

#include <array>
#include <cstddef>
#include <cstdio>

namespace mt = snicholls::metric;

int main()
{
    int failures = 0;
    const auto check = [&](bool ok, const char* what, double value) {
        std::printf("  %-56s %10.6f  %s\n", what, value, ok ? "ok" : "FAILED");
        failures += ok ? 0 : 1;
    };

    //! [ruzicka]
    // Two discrete distributions over three outcomes: overlap (0.1+0.2+0.1) over cover (0.7+0.3+0.6) = 0.25
    using dist = std::array<double, 3>;
    const dist a{0.7, 0.2, 0.1}, b{0.1, 0.3, 0.6};
    std::puts("Distributions (0.7, 0.2, 0.1) and (0.1, 0.3, 0.6)");
    check(mt::ruzicka_similarity(a, b) == 0.25, "ruzicka_similarity = 0.4 / 1.6 = 0.25", mt::ruzicka_similarity(a, b));
    check(mt::weighted_jaccard{}(a, b) == 0.75, "weighted_jaccard = 1 - 0.25", mt::weighted_jaccard{}(a, b));

    // The closest stored distribution to a by weighted Jaccard distance
    const std::array<dist, 3> stored{dist{0.0, 0.0, 1.0}, dist{0.6, 0.3, 0.1}, dist{0.2, 0.4, 0.4}};
    std::size_t best = 0;
    for (std::size_t i = 1; i < stored.size(); ++i)
        if (mt::weighted_jaccard{}(a, stored[i]) < mt::weighted_jaccard{}(a, stored[best]))
            best = i;
    check(best == 1, "closest to a: (0.6, 0.3, 0.1)", double(best));
    //! [ruzicka]

    std::puts("Closed forms");
    check(mt::ruzicka_similarity(a, a) == 1.0, "identical vectors: similarity 1", mt::ruzicka_similarity(a, a));
    check(mt::ruzicka_similarity(dist{1, 0, 0}, dist{0, 2, 3}) == 0.0, "disjoint supports: similarity 0", 0.0);
    check(mt::ruzicka_similarity(dist{}, dist{}) == 1.0 && mt::weighted_jaccard{}(dist{}, dist{}) == 0.0,
          "two all-zero vectors: similarity 1, distance 0", mt::weighted_jaccard{}(dist{}, dist{}));
    // Integer counts are compared in double: (1+0+1+0) / (3+2+1+2)
    const std::array<int, 4> c{3, 0, 1, 2}, d{1, 2, 1, 0};
    check(mt::ruzicka_similarity(c, d) == 0.25, "integer counts: 2 / 8", mt::ruzicka_similarity(c, d));

    std::printf("%s\n", failures == 0 ? "ruzicka_demo: all ok" : "ruzicka_demo: FAILED");
    return failures == 0 ? 0 : 1;
}
