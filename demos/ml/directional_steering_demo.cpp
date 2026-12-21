//
//  directional_steering_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/ml/directional_steering.hpp>: a direction built from the mean activations of target and
//  control prompts, removed from the residual rows after a block at a strength that fades over a reply's first tokens
//  (ds4's --dir-steering-ffn 0.65 --dir-steering-fade 12), and the gradient through the edit. Exits non-zero if a
//  result is not what it documents.
//

#include <snicholls/core/ml/directional_steering.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <span>

int main()
{
    std::printf("snicholls-core directional_steering demo\n");
    namespace ml = snicholls::ml;
    bool ok = true;

    //! [directional_steering]
    // Mean activations at one layer over target prompts (say, verbose answers) and matched control prompts (terse ones)
    const std::array<float, 3> target_mean{2.0f, 1.0f, 0.5f}, control_mean{0.0f, 1.0f, 0.5f};
    std::array<float, 3> direction{};
    ml::mean_difference_direction<float>(target_mean, control_mean, std::span<float>(direction));

    // One direction per layer, from layer 0 (ds4's file); here only layer 1 has one
    std::array<float, 6> per_layer{};
    for (std::size_t c = 0; c < 3; ++c)
        per_layer[3 + c] = direction[c];
    const ml::directional_steering_view<float> steering{per_layer, 3};

    // After block 1's MLP, for the 4th generated token of a reply: strength 0.65 fading over 12 tokens
    std::array<float, 6> residual{3.0f, 0.0f, 1.0f, -1.0f, 2.0f, 0.0f};   // two tokens
    const float strength = ml::steering_fade(0.65f, 12, 4);
    ml::apply_directional_steering<float>(steering.direction(1), strength, std::span<float>(residual));

    // Backward: gradients through the edit (the same projection), and the direction's own gradient
    std::array<float, 6> grads{1, 0, 0, 0, 1, 0};
    ml::directional_steering_backward<float>(steering.direction(1), strength, {}, std::span<float>(grads), {});
    //! [directional_steering]

    std::printf("  direction [%.2f %.2f %.2f], strength %.4f, residual [%.4f %.1f %.1f | %.4f %.1f %.1f]\n",
                double(direction[0]), double(direction[1]), double(direction[2]), double(strength), double(residual[0]),
                double(residual[1]), double(residual[2]), double(residual[3]), double(residual[4]), double(residual[5]));
    ok &= direction[0] == 1.0f && direction[1] == 0.0f && direction[2] == 0.0f;
    ok &= std::fabs(strength - 0.65f * 8 / 12) < 1e-6f;
    ok &= std::fabs(residual[0] - 3.0f * (1 - strength)) < 1e-6f && residual[1] == 0.0f && residual[4] == 2.0f;
    ok &= std::fabs(grads[0] - (1 - strength)) < 1e-6f && grads[4] == 1.0f;
    ok &= steering.direction(0)[0] == 0.0f && steering.direction(2).empty();

    std::printf(ok ? "directional_steering demo: ok\n" : "directional_steering demo: FAILED\n");
    return ok ? 0 : 1;
}
