//
//  directional_steering_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/ml/directional_steering.hpp>: the projection at full, partial and negative strength,
//  the per-layer view, the backward pass against central differences, ds4's fade (dir-steering/README.md, dd23541:
//  "a strength of 0.6 and a fade of 3 give 0.6, 0.4, 0.2, then zero"), the mean-difference direction with and without
//  the control mean removed, and compile-time use.
//

#include <snicholls/core/ml/directional_steering.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace {

namespace ml = snicholls::ml;

double dot(std::span<const double> a, std::span<const double> b)
{
    double s = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        s += a[i] * b[i];
    return s;
}

TEST(MlDirectionalSteering, FullStrengthProjectsTheDirectionOut)
{
    const std::array<double, 3> d{0.6, 0.8, 0.0};
    std::array<double, 6> rows{1, 2, 3, -4, 0.5, 7};
    ml::apply_directional_steering<double>(d, 1.0, std::span<double>(rows));
    EXPECT_NEAR(dot(d, std::span<const double>(rows).first(3)), 0.0, 1e-15);
    EXPECT_NEAR(dot(d, std::span<const double>(rows).last(3)), 0.0, 1e-15);
    EXPECT_EQ(rows[2], 3.0);   // orthogonal parts untouched
    EXPECT_EQ(rows[5], 7.0);
}

TEST(MlDirectionalSteering, PartialAndNegativeStrengthsScaleTheComponent)
{
    const std::array<double, 2> d{1.0, 0.0};
    std::array<double, 2> half{4, 3}, twice{4, 3}, none{4, 3};
    ml::apply_directional_steering<double>(d, 0.5, std::span<double>(half));
    ml::apply_directional_steering<double>(d, -1.0, std::span<double>(twice));
    ml::apply_directional_steering<double>(d, 0.0, std::span<double>(none));
    EXPECT_EQ(half, (std::array<double, 2>{2, 3}));
    EXPECT_EQ(twice, (std::array<double, 2>{8, 3}));
    EXPECT_EQ(none, (std::array<double, 2>{4, 3}));
    ml::apply_directional_steering<double>(std::span<const double>{}, 1.0, std::span<double>(none));   // no direction
    EXPECT_EQ(none, (std::array<double, 2>{4, 3}));
}

TEST(MlDirectionalSteering, TheViewHoldsOneDirectionPerLayerFromLayerZero)
{
    const std::array<float, 6> data{1, 0, 0, 1, 0.6f, 0.8f};
    const ml::directional_steering_view<float> v{data, 2};
    EXPECT_EQ(v.direction(0)[0], 1.0f);
    EXPECT_EQ(v.direction(2)[1], 0.8f);
    EXPECT_TRUE(v.direction(3).empty());
    EXPECT_TRUE(v.direction(-1).empty());
    EXPECT_TRUE((ml::directional_steering_view<float>{data, 0}.direction(0).empty()));
}

TEST(MlDirectionalSteering, BackwardMatchesCentralDifferences)
{
    // L = Σ w · y', y' = y - s d (d · y), over two rows of width 3
    const std::array<double, 3> d0{0.3, -0.5, 0.8};
    const std::array<double, 6> y{0.7, -1.1, 0.4, 2.0, 0.3, -0.6};
    const std::array<double, 6> w{0.9, 0.2, -1.3, 0.5, -0.4, 1.1};
    const double s = 0.65;
    const auto loss = [&](std::span<const double> d, std::span<const double> rows) {
        std::vector<double> r(rows.begin(), rows.end());
        ml::apply_directional_steering<double>(d, s, std::span<double>(r));
        return dot(w, r);
    };
    std::array<double, 6> drows = w;
    std::array<double, 3> dd{};
    ml::directional_steering_backward<double>(d0, s, y, std::span<double>(drows), std::span<double>(dd));
    const double h = 1e-6;
    for (std::size_t i = 0; i < y.size(); ++i) {
        auto up = y, down = y;
        up[i] += h;
        down[i] -= h;
        EXPECT_NEAR(drows[i], (loss(d0, up) - loss(d0, down)) / (2 * h), 1e-8) << "row value " << i;
    }
    for (std::size_t i = 0; i < d0.size(); ++i) {
        auto up = d0, down = d0;
        up[i] += h;
        down[i] -= h;
        EXPECT_NEAR(dd[i], (loss(up, y) - loss(down, y)) / (2 * h), 1e-8) << "direction " << i;
    }
    std::array<double, 6> only = w;   // without the direction's gradient
    ml::directional_steering_backward<double>(d0, s, {}, std::span<double>(only), {});
    EXPECT_EQ(only, drows);
}

TEST(MlDirectionalSteering, FadeFallsLinearlyToZeroAsDs4Documents)
{
    EXPECT_DOUBLE_EQ(ml::steering_fade(0.6, 3, 0), 0.6);
    EXPECT_DOUBLE_EQ(ml::steering_fade(0.6, 3, 1), 0.6 * 2 / 3);
    EXPECT_DOUBLE_EQ(ml::steering_fade(0.6, 3, 2), 0.6 / 3);
    EXPECT_EQ(ml::steering_fade(0.6, 3, 3), 0.0);
    EXPECT_EQ(ml::steering_fade(0.6, 3, 50), 0.0);
    EXPECT_EQ(ml::steering_fade(0.6, 0, 50), 0.6);    // no fade: constant
    EXPECT_EQ(ml::steering_fade(0.6, -1, 50), 0.6);
    EXPECT_EQ(ml::steering_fade(-0.5f, 2, 1), -0.25f);   // amplifying fades too
}

TEST(MlDirectionalSteering, MeanDifferenceIsAUnitVectorAndCanIgnoreTheControlMean)
{
    const std::array<double, 2> target{2, 2}, control{1, 0};
    std::array<double, 2> plain{}, orth{};
    ml::mean_difference_direction<double>(target, control, std::span<double>(plain), false);
    ml::mean_difference_direction<double>(target, control, std::span<double>(orth));
    EXPECT_NEAR(plain[0], 1 / std::sqrt(5.0), 1e-15);
    EXPECT_NEAR(plain[1], 2 / std::sqrt(5.0), 1e-15);
    EXPECT_NEAR(orth[0], 0.0, 1e-15);   // the part along (1, 0) removed
    EXPECT_NEAR(orth[1], 1.0, 1e-15);
    std::array<double, 2> same{9, 9}, zero_control{9, 9};
    ml::mean_difference_direction<double>(target, target, std::span<double>(same));
    EXPECT_EQ(same, (std::array<double, 2>{0, 0}));   // equal means: no direction
    ml::mean_difference_direction<double>(target, std::array<double, 2>{0, 0}, std::span<double>(zero_control));
    EXPECT_NEAR(zero_control[0], 1 / std::sqrt(2.0), 1e-15);   // nothing to remove
}

constexpr bool compile_time()
{
    std::array<double, 2> d{};
    ml::mean_difference_direction<double>(std::array<double, 2>{3, 0}, std::array<double, 2>{0, 0}, std::span<double>(d));
    std::array<double, 2> row{5, 2};
    ml::apply_directional_steering<double>(d, ml::steering_fade(1.0, 4, 2), std::span<double>(row));
    const auto near = [](double a, double b) { return a - b < 1e-12 && b - a < 1e-12; };
    return near(d[0], 1) && d[1] == 0 && near(row[0], 2.5) && row[1] == 2;
}
static_assert(compile_time());
static_assert(noexcept(ml::steering_fade(1.0, 1, 0)));

} // namespace
