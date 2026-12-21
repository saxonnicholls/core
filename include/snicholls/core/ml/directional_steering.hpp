//
//  directional_steering.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::ml` directional steering: a unit direction per layer projected out of the residual rows, `y -= s · d (d · y)`, with ds4's fade over the first tokens of a reply, its backward pass, and the mean-difference direction it is built from.
/// \ingroup core
///
/// **Overview.** Where a control vector (`ml/control_vector.hpp`) adds a direction to the residual stream, directional
/// steering removes one: each row loses `s` times its component along a unit direction `d`, so `s = 1` projects the
/// direction out entirely ("ablation"), `0 < s < 1` weakens it, and `s < 0` amplifies it. It is ds4's
/// `--dir-steering-ffn` (antirez/ds4 dd23541, `dir-steering/README.md`), applied after a block's MLP output (or its
/// attention output), and the refusal-direction ablation of Arditi et al. (2024).
///
/// - `directional_steering_view<T>{data, width}`: one direction of `width` values per layer, from layer 0 (ds4's flat
///   `f32` file); `direction(il)` gives layer `il`'s, or an empty span past the buffer.
/// - `apply_directional_steering(d, s, rows)`: `y -= s · d (d · y)` for every row.
/// - `directional_steering_backward(d, s, rows, drows, dd)`: the gradients through the edit, in place, and the
///   direction's gradient (training a direction rather than measuring one).
/// - `steering_fade(s, fade, generated)`: ds4's `--dir-steering-fade N`, the strength for a reply's `generated`-th
///   token, falling linearly from `s` to zero over `N` tokens; the prompt (`generated` 0) has the full strength.
/// - `mean_difference_direction(target, control, out)`: `normalise(target - control)`, by default with the part along
///   the control mean removed and normalised again (ds4's `build_direction.py`). The means are the caller's: the
///   activations of a set of target prompts and of matched control prompts at one layer.
///
/// \snippet ml/directional_steering_demo.cpp directional_steering
///
/// **Relationships.** Beside `ml/control_vector.hpp` (which adds). Applied between `block_forward` calls
/// (`ml/transformer_block.hpp`). Group: \ref core.
///
/// **Implementations.** One.
///
/// **Guarantees.** `constexpr`, no allocation, linear in the rows. `s = 0`, a zero direction or a layer past the buffer
/// changes nothing. The edit is `(I - s d dᵀ)`, symmetric, so the backward pass applies the same edit to the gradients.
/// `apply` assumes `d` is a unit vector (it is not renormalised on the hot path); `mean_difference_direction` makes one.
///
/// **Errors.** Preconditions, asserted: `width > 0`; the rows a multiple of the direction's size; `out`, `target` and
/// `control` the same size.
///
/// **Performance.** Not benchmarked: two passes over each row.
///
/// **Tests and demos.** `tests/ml/directional_steering_test.cpp`, `demos/ml/directional_steering_demo.cpp`.
///
/// **Dependencies.** `<cassert>`, `<cstddef>`, `<cstdint>`, `<span>`, `<type_traits>`,
/// `snicholls/core/math/constexpr_math.hpp`.
///
/// **Known issues.** ds4 applies the fade only while generating: tokens supplied as the opening of a reply (its
/// `--inject`) are prefill and keep the full strength. That is the caller's bookkeeping, which `generated` counts.
///
/// **Status.** Experimental, new in 0.50.0.

#ifndef snicholls_core_ml_directional_steering_hpp
#define snicholls_core_ml_directional_steering_hpp

#include <snicholls/core/math/constexpr_math.hpp>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace snicholls::ml
{

/// \brief Directional steering over the caller's buffer: one unit direction of `width` values per layer, from layer 0.
/// \ingroup core
/// \tparam T The number type.
template <math::math_number T>
struct directional_steering_view
{
    std::span<const T> data{};   ///< Layer `il`'s direction at `width · il`.
    std::size_t width = 0;       ///< The residual stream's width (`n_embd`).

    /// \brief Layer `il`'s direction.
    /// \param il The layer.
    /// \return `width` values, or an empty span for a negative layer or one past the buffer.
    [[nodiscard]] constexpr std::span<const T> direction(std::int32_t il) const noexcept
    {
        if (il < 0 || width == 0)
            return {};
        const std::size_t at = width * std::size_t(il);
        return at + width <= data.size() ? data.subspan(at, width) : std::span<const T>{};
    }
};

namespace detail::steering
{
    template <typename T>
    constexpr T dot(std::span<const T> a, const T* b) noexcept
    {
        T s{};
        for (std::size_t c = 0; c < a.size(); ++c)
            s += a[c] * b[c];
        return s;
    }
} // namespace detail::steering

/// \brief Removes `scale` times each row's component along `direction`: `y -= scale · d (d · y)`.
/// \tparam T A `math::math_number`.
/// \param direction A unit vector, the rows' width; empty to do nothing.
/// \param scale The strength: 1 removes the component, negative amplifies it.
/// \param rows The residual rows: updated.
template <math::math_number T>
constexpr void apply_directional_steering(std::span<const T> direction, std::type_identity_t<T> scale, std::span<T> rows)
{
    const std::size_t w = direction.size();
    if (w == 0 || scale == T(0))
        return;
    assert(rows.size() % w == 0);
    for (std::size_t r = 0; r < rows.size(); r += w) {
        const T k = scale * detail::steering::dot(direction, rows.data() + r);
        for (std::size_t c = 0; c < w; ++c)
            rows[r + c] -= k * direction[c];
    }
}

/// \brief The backward pass of `apply_directional_steering`: `dy = (I - s d dᵀ) dy'` in place, and the direction's
/// gradient `-s Σ ((d · g) y + (d · y) g)` over the rows.
/// \tparam T A `math::math_number`.
/// \param direction The direction of the forward pass.
/// \param scale The strength of the forward pass.
/// \param rows The rows before the edit (the forward pass's input); may be empty when `ddirection` is.
/// \param drows The gradients after the edit, replaced by those before it.
/// \param ddirection Added into: the direction's gradient, its size, or empty to skip it.
template <math::math_number T>
constexpr void directional_steering_backward(std::span<const T> direction, std::type_identity_t<T> scale,
                                             std::type_identity_t<std::span<const T>> rows, std::span<T> drows,
                                             std::span<T> ddirection)
{
    const std::size_t w = direction.size();
    if (w == 0 || scale == T(0))
        return;
    assert(drows.size() % w == 0);
    assert(ddirection.empty() || (ddirection.size() == w && rows.size() == drows.size()));
    for (std::size_t r = 0; r < drows.size(); r += w) {
        const T dg = detail::steering::dot(direction, drows.data() + r);
        if (!ddirection.empty()) {
            const T dy = detail::steering::dot(direction, rows.data() + r);
            for (std::size_t c = 0; c < w; ++c)
                ddirection[c] -= scale * (dg * rows[r + c] + dy * drows[r + c]);
        }
        for (std::size_t c = 0; c < w; ++c)
            drows[r + c] -= scale * dg * direction[c];
    }
}

/// \brief ds4's fade: the strength for a reply's `generated`-th token, `scale · (fade - generated) / fade` until it
/// reaches zero at `fade`; with `fade` 0 or less the strength is constant.
/// \tparam T A `math::math_number`.
/// \param scale The full strength.
/// \param fade The number of generated tokens over which it falls to zero.
/// \param generated The tokens generated so far in this reply (0 for the prompt and the first token).
/// \return The strength to apply.
template <math::math_number T>
[[nodiscard]] constexpr T steering_fade(T scale, std::int64_t fade, std::int64_t generated) noexcept
{
    if (fade <= 0)
        return scale;
    if (generated >= fade)
        return T(0);
    return scale * T(fade - (generated < 0 ? 0 : generated)) / T(fade);
}

/// \brief The steering direction between two mean activations: `normalise(target - control)`, then, if asked, with
/// its part along the control mean removed and normalised again.
/// \tparam T A `math::math_number`.
/// \param target The mean activation over the prompts showing the behaviour.
/// \param control The mean activation over matched prompts that do not.
/// \param out The unit direction, their size (all zero if the means are equal).
/// \param orthogonalise_to_control Remove the component along the control mean (ds4's default), so steering does not
/// also shrink what every prompt shares.
template <math::math_number T>
constexpr void mean_difference_direction(std::type_identity_t<std::span<const T>> target,
                                         std::type_identity_t<std::span<const T>> control, std::span<T> out,
                                         bool orthogonalise_to_control = true)
{
    assert(target.size() == out.size() && control.size() == out.size());
    const auto normalise = [](std::span<T> v) {
        T n2{};
        for (const T x : v)
            n2 += x * x;
        if (n2 > T(0)) {
            const T inv = T(1) / math::sqrt(n2);
            for (T& x : v)
                x *= inv;
        }
    };
    for (std::size_t c = 0; c < out.size(); ++c)
        out[c] = target[c] - control[c];
    normalise(out);
    if (!orthogonalise_to_control)
        return;
    T b2{}, db{};
    for (std::size_t c = 0; c < out.size(); ++c) {
        b2 += control[c] * control[c];
        db += out[c] * control[c];
    }
    if (b2 <= T(0))
        return;
    const T k = db / b2;   // (d · b̂) b̂ = (d · b / |b|²) b
    for (std::size_t c = 0; c < out.size(); ++c)
        out[c] -= k * control[c];
    normalise(out);
}

} // namespace snicholls::ml

#endif // snicholls_core_ml_directional_steering_hpp
