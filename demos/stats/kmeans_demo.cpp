//
//  kmeans_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/stats/kmeans.hpp>: one radar scan of two extended targets, clustered as SciPy's
//  scipy.cluster.vq.kmeans would: kmeans from random starts (random_points), lloyd from starts of the caller's,
//  assign for each detection's cluster, a start replayed from a recorded set, a centroid dropped for want of
//  points, and the errors. Exits non-zero if a result is not what it documents.
//

#include <snicholls/core/stats/kmeans.hpp>

#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/stats/random.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <span>
#include <vector>

namespace {

namespace st = snicholls::stats;
using v2 = snicholls::linalg::fixed_vector<double, 2>;

int failures = 0;
void expect(bool ok, const char* what)
{
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAILED");
    if (!ok)
        ++failures;
}

} // namespace

int main()
{
    std::printf("kmeans: clustering as scipy.cluster.vq.kmeans does it\n");

    // One scan: 12 detections off a ship centred at (100, 40), 12 off a barge at (160, 90), a metre or two of spread
    st::wyrand noise(7);
    std::vector<v2> scan;
    for (const v2 centre : {v2{{100.0, 40.0}}, v2{{160.0, 90.0}}})
        for (int i = 0; i < 12; ++i)
            scan.push_back(v2{{centre[0] + 4 * (st::uniform_real(noise) - 0.5), centre[1] + 4 * (st::uniform_real(noise) - 0.5)}});

    //! [kmeans]
    // Two clusters, the best of 10 random starts; the caller owns every buffer, nothing is allocated
    st::wyrand g(2026);
    std::array<v2, 2> centroids{}, trial{};
    std::vector<std::size_t> labels(scan.size());
    std::array<std::size_t, 2> counts{};
    const auto found = st::kmeans(scan, 2, st::random_points(g), 10, centroids, trial, labels, counts);
    // found->k centroids (a cluster left empty is dropped), found->distortion the mean distance to them,
    // labels[i] the cluster of detection i
    //! [kmeans]
    std::printf("  k %zu, distortion %.4f, centroids (%.2f, %.2f) (%.2f, %.2f)\n", found->k, found->distortion, centroids[0][0], centroids[0][1],
                centroids[1][0], centroids[1][1]);
    const bool ship_first = centroids[0][0] < 130;
    const v2& ship = centroids[ship_first ? 0 : 1];
    expect(found && found->k == 2, "kmeans finds both targets");
    expect(std::hypot(ship[0] - 100, ship[1] - 40) < 1.0, "one centroid within a metre of the ship's centre");
    bool split = true;
    for (std::size_t i = 0; i < scan.size(); ++i)
        split = split && (labels[i] == (ship_first ? 0u : 1u)) == (i < 12);
    expect(split, "each detection is labelled with its own target");
    expect(found->distortion < 2.0 && found->iterations >= 2, "the distortion is the spread, after at least two passes");

    //! [lloyd]
    // Lloyd's algorithm from starts of the caller's (here the first detection of each target); then assign
    // labels any points against the result
    std::array<v2, 2> from{scan[0], scan[12]};
    const auto run = st::lloyd(scan, from, labels, counts);
    std::array<std::size_t, 1> label{};
    const double distance = st::assign(std::array<v2, 1>{v2{{101.0, 41.0}}}, std::span<const v2>(from).first(run->k), label);
    //! [lloyd]
    expect(run && std::fabs(run->distortion - found->distortion) < 1e-12, "lloyd from good starts reaches the same clustering");
    expect(label[0] == 0 && distance < 2.0, "assign puts a new detection with the ship");

    //! [replay]
    // A start recorded elsewhere (SciPy's rng.choice, say) is replayed by a pick that copies it
    auto replay = [](std::span<std::size_t> out, std::size_t) { out[0] = 3; out[1] = 20; };
    const auto again = st::kmeans(scan, 2, replay, 1, centroids, trial, labels, counts);
    //! [replay]
    expect(again && std::fabs(again->distortion - found->distortion) < 1e-12, "a replayed start gives the same answer");

    // A start far from every point gets no points: its centroid is dropped and k falls
    std::array<v2, 3> with_stray{scan[0], v2{{1e6, 1e6}}, scan[12]};
    std::array<std::size_t, 3> counts3{};
    const auto dropped = st::lloyd(scan, with_stray, labels, counts3);
    expect(dropped && dropped->k == 2 && with_stray[1][0] > 130, "an empty cluster is dropped, the survivors keep their order");

    const auto too_many = st::kmeans(std::span(scan).first(1), 2, st::random_points(g), 1, centroids, trial, labels, counts);
    expect(!too_many && too_many.unwrap_err() == st::kmeans_error::too_many_clusters, "more clusters than points is an error");
    const auto none = st::lloyd(std::span<const v2>{}, from, labels, counts);
    expect(!none && none.unwrap_err() == st::kmeans_error::no_points, "no points is an error");

    std::printf(failures == 0 ? "kmeans demo: ok\n" : "kmeans demo: %d FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
