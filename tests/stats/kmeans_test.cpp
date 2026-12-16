//
//  kmeans_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/stats/kmeans.hpp>: SciPy 1.18.1 parity (its docstring example, a dropped empty
//  cluster, and two clusterings replayed from SciPy's own recorded starts, written by
//  scripts/generate_kmeans_reference.py), two blobs in closed form, invariance to point order, the assignment rule,
//  random_points, every error, and the constexpr and noexcept claims.
//

#include <snicholls/core/stats/kmeans.hpp>

#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/stats/random.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace {

namespace st = snicholls::stats;
using pt2 = snicholls::linalg::fixed_vector<double, 2>;
using pt3 = snicholls::linalg::fixed_vector<double, 3>;

// ---- reference data: scripts/generate_kmeans_reference.py, SciPy 1.18.1, NumPy 2.5.5
constexpr std::array<pt2, 30> blobs2{{
    pt2{{-0.45005180990778787, 0.3687823119605129}},
    pt2{{-1.3507125578399704, -0.18393813444890297}},
    pt2{{0.16213501245655237, -0.08201142968042777}},
    pt2{{0.4213099819964391, 0.47689979956328854}},
    pt2{{-0.46515561692093166, 0.6246286744366045}},
    pt2{{-0.09656941979216037, 0.03102531037603988}},
    pt2{{-0.8212130473125298, 0.4834565727807342}},
    pt2{{0.9648445336013045, -0.6135534435048526}},
    pt2{{0.9369228236877498, -1.4723819001389982}},
    pt2{{0.586130103828655, 0.6914232168942979}},
    pt2{{4.883998799333678, 0.09623232049159103}},
    pt2{{3.266564954202519, 0.5123740030596203}},
    pt2{{4.058625040217025, 2.8757444209321816}},
    pt2{{4.603584946237342, 1.2736198557748064}},
    pt2{{4.31098161154637, 0.9799782888271336}},
    pt2{{3.7687453643479096, 0.6387668910387334}},
    pt2{{4.1490928396850375, 1.4885758199030965}},
    pt2{{3.7779855692703053, 1.542521639979189}},
    pt2{{3.7322655805799263, 0.8608658807808008}},
    pt2{{4.540127566825139, 0.1743354401340157}},
    pt2{{0.24684894732742413, 4.6094630745268}},
    pt2{{0.3746225147333423, 4.977525058600279}},
    pt2{{1.6430691560811503, 5.510144037385385}},
    pt2{{1.9511524429866252, 5.563682876841994}},
    pt2{{0.3294084016627449, 4.328372989223746}},
    pt2{{0.9267177964710906, 5.05100052338979}},
    pt2{{0.7540906892469041, 4.755935851385568}},
    pt2{{0.49945152333190446, 4.650103715990909}},
    pt2{{1.080241281911624, 5.59786101959561}},
    pt2{{2.7888547553396528, 4.043261488253752}},
}};
constexpr std::array<pt3, 24> blobs3{{
    pt3{{-0.19523820702519798, 0.3741851893295153, -1.4457379509687973}},
    pt3{{-1.097347542096129, -0.8219048486289012, 0.3879267699448894}},
    pt3{{-0.05670181634761179, 0.7958980803727685, -1.350616768239978}},
    pt3{{-0.3783733293327957, -0.9762084712776965, -0.3581761071106063}},
    pt3{{0.15497843148126667, 1.2811925950000898, -0.7300441618204493}},
    pt3{{-1.1933599049466144, -0.5148426217426304, -0.504213647058966}},
    pt3{{0.7082696707216878, -0.893273943884276, -0.702634762897699}},
    pt3{{1.4820072314469044, 0.27739927799257597, 0.006322945316365672}},
    pt3{{3.424417958278731, 2.1464983898694565, -0.8623406798552593}},
    pt3{{2.8946224292165286, 2.7830825627698252, -0.8273413371643088}},
    pt3{{2.8644972976832324, 3.2170267102785366, 1.3085241691941645}},
    pt3{{3.8021830783625226, 3.0737071909820783, 0.585853429915152}},
    pt3{{2.3046817263489143, 2.712274969468683, 0.8612667595877608}},
    pt3{{4.5483292640938515, 3.1597350333504575, -0.2646380545229554}},
    pt3{{1.706522148406374, 3.056267818726723, 0.621114743144997}},
    pt3{{3.0762786321780844, 3.0615131160502047, -0.3431587412562793}},
    pt3{{0.1822021021171357, 3.5244622449296394, 3.169667295577368}},
    pt3{{-0.24479147440796267, 2.5800895803749846, 3.1787846728095173}},
    pt3{{-0.42686956549614274, 2.780469355478378, 2.931604204826236}},
    pt3{{0.007723635806238806, 3.297256239027615, 2.5877404443982215}},
    pt3{{-1.1992555497233945, 3.1169141569519807, 3.467147439355124}},
    pt3{{-1.0232779844718765, 4.556703480327637, 2.075896810976525}},
    pt3{{0.6828947837412257, 3.0832794640509715, 1.9124041793959619}},
    pt3{{0.3226988343453775, 2.9147045290550357, 2.138400184772785}},
}};
// scipy2: scipy.cluster.vq.kmeans(obs, 3, iter=6, rng=7)
constexpr std::array<std::array<std::size_t, 3>, 6> scipy2_starts{{
    {26, 18, 20},
    {24, 6, 21},
    {25, 27, 7},
    {3, 23, 22},
    {10, 8, 22},
    {7, 13, 28},
}};
constexpr double scipy2_distortion = 0.8105299118378753;
constexpr std::size_t scipy2_k = 3;
constexpr std::array<pt2, 3> scipy2_centroids{{
    pt2{{1.0594457509092463, 4.908735063519384}},
    pt2{{4.109197227224525, 1.044301456092117}},
    pt2{{-0.011235999620267934, 0.032433097823829624}},
}};
// scipy3: scipy.cluster.vq.kmeans(obs, 4, iter=5, rng=11)
constexpr std::array<std::array<std::size_t, 4>, 5> scipy3_starts{{
    {2, 11, 21, 18},
    {3, 0, 10, 9},
    {11, 17, 2, 22},
    {3, 7, 10, 11},
    {3, 18, 7, 17},
}};
constexpr double scipy3_distortion = 0.9604152648914165;
constexpr std::size_t scipy3_k = 4;
constexpr std::array<pt3, 4> scipy3_centroids{{
    pt3{{-0.4902027764134628, -0.801557471383376, -0.2942744367805955}},
    pt3{{0.34626140988884035, 0.6821687856737374, -0.8800189839282148}},
    pt3{{-0.21233440226117484, 3.23173488127453, 2.6827056540139673}},
    pt3{{3.07769156682103, 2.9012632239369958, 0.13491003613040894}},
}};

// A pick that replays recorded starts, one per call
template <std::size_t K, std::size_t R>
struct replay {
    const std::array<std::array<std::size_t, K>, R>* starts;
    std::size_t next = 0;
    constexpr void operator()(std::span<std::size_t> out, std::size_t) noexcept
    {
        std::copy_n((*starts)[next++].begin(), K, out.begin());
    }
};

template <std::size_t D, std::size_t N, std::size_t K>
void expect_centroids(std::span<const snicholls::linalg::fixed_vector<double, D>> got, const std::array<snicholls::linalg::fixed_vector<double, D>, N>& want,
                      double tolerance)
{
    static_cast<void>(K);
    ASSERT_EQ(got.size(), want.size());
    for (std::size_t c = 0; c < want.size(); ++c)
        for (std::size_t f = 0; f < D; ++f)
            EXPECT_NEAR(got[c][f], want[c][f], tolerance) << "centroid " << c << " feature " << f;
}

// ---- compile time

constexpr std::array<pt2, 4> square{{pt2{{0.0, 0.0}}, pt2{{0.0, 1.0}}, pt2{{8.0, 0.0}}, pt2{{8.0, 1.0}}}};

constexpr auto lloyd_square()
{
    std::array<pt2, 2> c{{pt2{{0.0, 0.0}}, pt2{{8.0, 0.0}}}};
    std::array<std::size_t, 4> labels{};
    std::array<std::size_t, 2> counts{};
    const auto r = st::lloyd(square, c, labels, counts).unwrap();
    return std::pair{r, c};
}
static_assert(lloyd_square().first.k == 2 && lloyd_square().first.distortion == 0.5 && lloyd_square().first.iterations == 2);
static_assert(lloyd_square().second[0] == pt2{{0.0, 0.5}} && lloyd_square().second[1] == pt2{{8.0, 0.5}});
static_assert(st::point_range<std::vector<pt2>> && st::point_range<const std::array<pt3, 2>&> && !st::point_range<std::vector<double>>);
static_assert(!st::point_range<std::vector<snicholls::linalg::fixed_matrix<double, 2, 2>>>);

constexpr bool picks_distinct()
{
    st::wyrand g{42};
    auto pick = st::random_points(g);
    for (std::size_t n = 1; n <= 12; ++n)
        for (std::size_t k = 1; k <= n; ++k) {
            std::array<std::size_t, 12> out{};
            pick(std::span(out).first(k), n);
            for (std::size_t i = 0; i < k; ++i) {
                if (out[i] >= n)
                    return false;
                for (std::size_t j = 0; j < i; ++j)
                    if (out[i] == out[j])
                        return false;
            }
        }
    return true;
}
static_assert(picks_distinct());

// noexcept: everything but a throwing pick
struct throwing_pick {
    void operator()(std::span<std::size_t>, std::size_t) {}
};
static_assert(noexcept(st::lloyd(square, std::declval<std::array<pt2, 2>&>(), std::span<std::size_t>{}, std::span<std::size_t>{})));
static_assert(noexcept(st::assign(square, square, std::span<std::size_t>{})));
static_assert(!noexcept(st::kmeans(square, 2, throwing_pick{}, 1, std::declval<std::array<pt2, 2>&>(), std::declval<std::array<pt2, 2>&>(),
                                   std::span<std::size_t>{}, std::span<std::size_t>{})));

// ---- SciPy parity

TEST(StatsKmeansScipy, MatchesTheDocstringExample)
{
    // scipy.cluster.vq._kmeans's own example: [[1.7, 2.4], [0.73333333, 1.13333333]], 0.40563916697728591
    const std::array<pt2, 5> f{{pt2{{1.9, 2.3}}, pt2{{1.5, 2.5}}, pt2{{0.8, 0.6}}, pt2{{0.4, 1.8}}, pt2{{1.0, 1.0}}}};
    std::array<pt2, 2> c{{f[0], f[2]}};
    std::array<std::size_t, 5> labels{};
    std::array<std::size_t, 2> counts{};
    const auto r = st::lloyd(f, c, labels, counts).unwrap();
    EXPECT_EQ(r.k, 2u);
    EXPECT_NEAR(r.distortion, 0.4056391669772859, 1e-15);
    EXPECT_NEAR(c[0][0], 1.7, 1e-15);
    EXPECT_NEAR(c[0][1], 2.4, 1e-15);
    EXPECT_NEAR(c[1][0], 0.7333333333333334, 1e-15);
    EXPECT_NEAR(c[1][1], 1.1333333333333333, 1e-15);
    EXPECT_EQ(labels, (std::array<std::size_t, 5>{0, 0, 1, 1, 1}));
}

TEST(StatsKmeansScipy, DropsACentroidThatGetsNoPointsAndKeepsTheOrder)
{
    const std::array<pt2, 5> f{{pt2{{1.9, 2.3}}, pt2{{1.5, 2.5}}, pt2{{0.8, 0.6}}, pt2{{0.4, 1.8}}, pt2{{1.0, 1.0}}}};
    std::array<pt2, 3> c{{pt2{{100.0, 100.0}}, f[0], f[2]}};   // the far one first: the survivors move up, in order
    std::array<std::size_t, 5> labels{};
    std::array<std::size_t, 3> counts{};
    const auto r = st::lloyd(f, c, labels, counts).unwrap();
    EXPECT_EQ(r.k, 2u);
    EXPECT_NEAR(r.distortion, 0.4056391669772859, 1e-15);
    EXPECT_NEAR(c[0][0], 1.7, 1e-15);
    EXPECT_NEAR(c[1][1], 1.1333333333333333, 1e-15);
    EXPECT_EQ(labels, (std::array<std::size_t, 5>{0, 0, 1, 1, 1}));   // labels index the kept centroids
}

TEST(StatsKmeansScipy, ReplaysScipysRestartsInTwoDimensions)
{
    replay<3, 6> pick{&scipy2_starts};
    std::array<pt2, 3> best{};
    std::array<pt2, 3> trial{};
    std::vector<std::size_t> labels(blobs2.size());
    std::array<std::size_t, 3> counts{};
    const auto r = st::kmeans(blobs2, 3, pick, 6, best, trial, labels, counts).unwrap();
    EXPECT_EQ(pick.next, 6u);
    EXPECT_EQ(r.k, scipy2_k);
    EXPECT_NEAR(r.distortion, scipy2_distortion, 1e-12);
    expect_centroids<2, scipy2_centroids.size(), 3>(std::span<const pt2>(best).first(r.k), scipy2_centroids, 1e-12);
}

TEST(StatsKmeansScipy, ReplaysScipysRestartsInThreeDimensions)
{
    replay<4, 5> pick{&scipy3_starts};
    std::array<pt3, 4> best{};
    std::array<pt3, 4> trial{};
    std::vector<std::size_t> labels(blobs3.size());
    std::array<std::size_t, 4> counts{};
    const auto r = st::kmeans(blobs3, 4, pick, 5, best, trial, labels, counts).unwrap();
    EXPECT_EQ(r.k, scipy3_k);
    EXPECT_NEAR(r.distortion, scipy3_distortion, 1e-12);
    expect_centroids<3, scipy3_centroids.size(), 4>(std::span<const pt3>(best).first(r.k), scipy3_centroids, 1e-12);
    // the labels are the best run's, against its centroids
    std::vector<std::size_t> again(blobs3.size());
    EXPECT_NEAR(st::assign(blobs3, std::span<const pt3>(best).first(r.k), again), r.distortion, 0.0);
    EXPECT_EQ(again, labels);
}

// ---- behaviour

TEST(StatsKmeansLloyd, FindsTwoBlobsInClosedForm)
{
    // two squares of side 2 about (0, 0) and (10, 10): each centroid is its square's centre, every distance sqrt(2)
    std::vector<pt2> p;
    for (const double cx : {0.0, 10.0})
        for (const double dx : {-1.0, 1.0})
            for (const double dy : {-1.0, 1.0})
                p.push_back(pt2{{cx + dx, cx + dy}});
    std::array<pt2, 2> c{{p[0], p[7]}};
    std::vector<std::size_t> labels(p.size());
    std::array<std::size_t, 2> counts{};
    const auto r = st::lloyd(p, c, labels, counts).unwrap();
    EXPECT_EQ(r.k, 2u);
    EXPECT_EQ(c[0], (pt2{{0.0, 0.0}}));
    EXPECT_EQ(c[1], (pt2{{10.0, 10.0}}));
    EXPECT_DOUBLE_EQ(r.distortion, std::sqrt(2.0));
    EXPECT_EQ(r.iterations, 3u);   // moves, settles, confirms
}

TEST(StatsKmeansLloyd, DoesNotDependOnThePointOrder)
{
    std::vector<pt2> p(blobs2.begin(), blobs2.end());
    const std::array<pt2, 3> start{{p[0], p[10], p[20]}};
    std::array<pt2, 3> a = start;
    std::array<pt2, 3> b = start;
    std::vector<std::size_t> labels(p.size());
    std::array<std::size_t, 3> counts{};
    const auto ra = st::lloyd(p, a, labels, counts).unwrap();
    std::reverse(p.begin(), p.end());
    const auto rb = st::lloyd(p, b, labels, counts).unwrap();
    EXPECT_EQ(ra.k, rb.k);
    EXPECT_EQ(ra.iterations, rb.iterations);
    EXPECT_NEAR(ra.distortion, rb.distortion, 1e-14);
    for (std::size_t c = 0; c < 3; ++c)
        for (std::size_t f = 0; f < 2; ++f)
            EXPECT_NEAR(a[c][f], b[c][f], 1e-14);
}

TEST(StatsKmeansAssign, TiesGoToTheLowerIndex)
{
    const std::array<pt2, 1> p{{pt2{{0.0, 0.0}}}};
    const std::array<pt2, 3> c{{pt2{{2.0, 0.0}}, pt2{{0.0, 1.0}}, pt2{{-1.0, 0.0}}}};
    std::array<std::size_t, 1> labels{};
    EXPECT_EQ(st::assign(p, c, labels), 1.0);
    EXPECT_EQ(labels[0], 1u);
    EXPECT_EQ(st::assign(std::span<const pt2>{}, c, labels), 0.0);
}

TEST(StatsKmeans, IsReproducibleForASeedAndNoWorseThanAnyOneRun)
{
    std::array<pt2, 3> best{};
    std::array<pt2, 3> again{};
    std::array<pt2, 3> trial{};
    std::vector<std::size_t> labels(blobs2.size());
    std::array<std::size_t, 3> counts{};
    st::wyrand g1{5};
    st::wyrand g2{5};
    const auto r1 = st::kmeans(blobs2, 3, st::random_points(g1), 8, best, trial, labels, counts).unwrap();
    const auto r2 = st::kmeans(blobs2, 3, st::random_points(g2), 8, again, trial, labels, counts).unwrap();
    EXPECT_EQ(r1.distortion, r2.distortion);
    EXPECT_EQ(best, again);
    st::wyrand g3{5};
    const auto one = st::kmeans(blobs2, 3, st::random_points(g3), 1, again, trial, labels, counts).unwrap();
    EXPECT_LE(r1.distortion, one.distortion);
    EXPECT_LE(r1.distortion, scipy2_distortion + 1e-12);   // the blobs are clear: every good run finds them
    // restarts = 0 is one run
    st::wyrand g4{5};
    EXPECT_EQ(st::kmeans(blobs2, 3, st::random_points(g4), 0, again, trial, labels, counts).unwrap().distortion, one.distortion);
}

TEST(StatsKmeans, WorksInSinglePrecision)
{
    using pf = snicholls::linalg::fixed_vector<float, 2>;
    const std::array<pf, 4> p{{pf{{0.0f, 0.0f}}, pf{{0.0f, 1.0f}}, pf{{8.0f, 0.0f}}, pf{{8.0f, 1.0f}}}};
    std::array<pf, 2> c{{p[0], p[2]}};
    std::array<std::size_t, 4> labels{};
    std::array<std::size_t, 2> counts{};
    const auto r = st::lloyd(p, c, labels, counts).unwrap();
    EXPECT_EQ(r.distortion, 0.5f);
}

// ---- errors

TEST(StatsKmeansErrors, AreReportedBeforeAnyWork)
{
    std::array<pt2, 2> c{};
    std::array<pt2, 2> t{};
    std::array<std::size_t, 4> labels{};
    std::array<std::size_t, 2> counts{};
    st::wyrand g{1};
    const std::span<const pt2> none{};
    EXPECT_EQ(st::lloyd(none, c, labels, counts).unwrap_err(), st::kmeans_error::no_points);
    EXPECT_EQ(st::lloyd(square, std::span<pt2>{}, labels, counts).unwrap_err(), st::kmeans_error::no_clusters);
    EXPECT_EQ(st::lloyd(square, c, std::span(labels).first(3), counts).unwrap_err(), st::kmeans_error::short_buffer);
    EXPECT_EQ(st::lloyd(square, c, labels, std::span(counts).first(1)).unwrap_err(), st::kmeans_error::short_buffer);
    EXPECT_EQ(st::kmeans(none, 2, st::random_points(g), 1, c, t, labels, counts).unwrap_err(), st::kmeans_error::no_points);
    EXPECT_EQ(st::kmeans(square, 0, st::random_points(g), 1, c, t, labels, counts).unwrap_err(), st::kmeans_error::no_clusters);
    EXPECT_EQ(st::kmeans(square, 5, st::random_points(g), 1, c, t, labels, counts).unwrap_err(), st::kmeans_error::too_many_clusters);
    EXPECT_EQ(st::kmeans(square, 3, st::random_points(g), 1, c, t, labels, counts).unwrap_err(), st::kmeans_error::short_buffer);
}

} // namespace
