//
//  generated.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::tracking::generated<Model>`: a measurement or transition model whose Jacobian is generated from its formula by dual numbers, for the EKF in place of the hand-written one.
/// \ingroup core
///
/// **Overview.** Every model in `tracking/measurement.hpp` and `tracking/transition.hpp` writes its formula once, as
/// a member generic in the number: `h(x)` for a measurement, `f(x, dt)` for a transition; `measure` and `apply` call
/// it with the model's own type. `generated<Model>` is the model with `jacobian` replaced by `math::jacobian` of that
/// formula: one pass in `math::dual<T, N>`, exact to rounding, no derivative typed in. It satisfies the same concepts,
/// so `predict`, `predict_measurement` and `update` (`tracking/kalman.hpp`) take it unchanged:
///
/// - `generated<Model>`, an aggregate deriving from Model (`generated<M>{model}`), or `generate_jacobians(model)`;
/// - `generic_measurement_model<M>` and `generic_transition_model<M>`: the model has the generic member;
/// - `measurement_jacobian(model, x)` and `transition_jacobian(model, x, dt)`: the generated Jacobian of any such
///   model, without wrapping it.
///
/// A model of the caller's (a Stone Soup port) needs only `h` (or `f`), `covariance` and the dimensions: wrapped in
/// `generated`, it is a `measurement_model` (or `transition_model`) with no hand-written Jacobian. Core's own models
/// keep their hand-written Jacobians, the faster path, which the tests check against the generated ones.
///
/// \snippet tracking/generated_demo.cpp generated
///
/// **Relationships.** `math/autodiff.hpp` (`jacobian`), `tracking/measurement.hpp`, `tracking/transition.hpp`,
/// `tracking/kalman.hpp` (the filter that takes them). Group: \ref core.
///
/// **Implementations.** `jacobian(x)` seeds the state, calls `h` in `dual<T, N>` and reads the tangents; the
/// transition's `dt` stays a constant. The rotation, translation and noise of a model are its own `T`, converted
/// to constants inside the formula.
///
/// **Guarantees.** `constexpr` (a Jacobian can be computed in a `static_assert`), allocation-free, recursion-free.
/// Not declared `noexcept`: the dual arithmetic is not marked so. Agrees with the hand-written Jacobians to a few
/// units in the last place; at the origin of a polar or spherical model, where the formula has no derivative, the
/// hand-written ones return zero rows and the generated ones whatever the chain rule gives (the formula's zero
/// branch: zero).
///
/// **Errors.** None.
///
/// **Performance.** About N + 1 evaluations of the formula's arithmetic for an N-state model:
/// `benchmarks/tracking/generated_benchmark.cpp` times the Jacobians of a 6-state elevation-bearing-range sensor and a
/// constant-turn model, generated against hand-written, after checking they agree (Intel Xeon W-3245, macOS 26, Apple clang 17, Release, 2026-11-29): the 3 x 6 sensor
/// Jacobian 5.5 million a second generated, 27.7 million hand-written; the 5 x 5 constant-turn Jacobian 1.4 million
/// generated (its 12-term series runs in duals), 18.9 million hand-written. Generated Jacobians are for models without
/// a hand-written one and for checking those that have one; core's filters keep the hand-written fast path.
///
/// **Tests and demos.** `tests/tracking/generated_test.cpp` (every generic model's generated Jacobian equal to its
/// hand-written one at random states, near zero range and on the poles; a filter step with each agreeing to 1e-12;
/// `bearing_range`'s Jacobian in a `static_assert`; a model with no hand-written Jacobian through `update`),
/// `demos/tracking/generated_demo.cpp`.
///
/// **Dependencies.** `<concepts>`, `<cstddef>`, `linalg/fixed.hpp`, `math/autodiff.hpp`, `math/dual.hpp`,
/// `tracking/measurement.hpp`, `tracking/transition.hpp`.
///
/// **Known issues.** Near the poles of a spherical model the generated elevation row loses digits (the derivative
/// of `asin(z / r)` is `1 / √(1 - (z / r)²)`, which cancels), where the hand-written `h / r²` does not: about 1e-10
/// relative a micrometre off the axis at 10 m. A second-order EKF needs the Hessian of each output: take it from `math::hessian` of one
/// component of `h`. There is no iterated EKF in core yet; when there is, it re-linearises with these.
///
/// **Status.** New in 0.29.0, experimental.

#ifndef snicholls_core_tracking_generated_hpp
#define snicholls_core_tracking_generated_hpp

#include <snicholls/core/linalg/fixed.hpp>
#include <snicholls/core/math/autodiff.hpp>
#include <snicholls/core/math/dual.hpp>
#include <snicholls/core/tracking/measurement.hpp>
#include <snicholls/core/tracking/transition.hpp>

#include <concepts>
#include <cstddef>

namespace snicholls::tracking {

    /// \brief A measurement model with its formula generic in the number: `m.h(x)` for a state of `math::dual`.
    /// \ingroup core
    /// \tparam M The model.
    template <typename M>
    concept generic_measurement_model = requires(const M& m, const linalg::fixed_vector<math::dual<typename M::value_type, M::state_dim>, M::state_dim>& x) {
        { m.h(x) } -> std::same_as<linalg::fixed_vector<math::dual<typename M::value_type, M::state_dim>, M::measurement_dim>>;
        { m.covariance() } -> std::same_as<linalg::fixed_matrix<typename M::value_type, M::measurement_dim, M::measurement_dim>>;
    };

    /// \brief A transition model with its formula generic in the number: `m.f(x, dt)` for a state of `math::dual`.
    /// \ingroup core
    /// \tparam M The model.
    template <typename M>
    concept generic_transition_model = requires(const M& m, const linalg::fixed_vector<math::dual<typename M::value_type, M::dim>, M::dim>& x, typename M::value_type dt) {
        { m.f(x, dt) } -> std::same_as<linalg::fixed_vector<math::dual<typename M::value_type, M::dim>, M::dim>>;
        { m.covariance(dt) } -> std::same_as<linalg::fixed_matrix<typename M::value_type, M::dim, M::dim>>;
    };

    /// \brief `∂h/∂x` of a measurement model, generated from its `h` in one dual pass.
    /// \ingroup core
    /// \tparam M The model.
    /// \param model The model. \param x The state.
    /// \return The `measurement_dim x state_dim` Jacobian.
    template <generic_measurement_model M>
    [[nodiscard]] constexpr linalg::fixed_matrix<typename M::value_type, M::measurement_dim, M::state_dim> measurement_jacobian(
        const M& model, const linalg::fixed_vector<typename M::value_type, M::state_dim>& x)
    {
        return math::jacobian([&](const auto& s) { return model.h(s); }, x);
    }

    /// \brief `∂f/∂x` of a transition model over `dt`, generated from its `f` in one dual pass.
    /// \ingroup core
    /// \tparam M The model.
    /// \param model The model. \param x The state. \param dt The step.
    /// \return The `dim x dim` Jacobian.
    template <generic_transition_model M>
    [[nodiscard]] constexpr linalg::fixed_matrix<typename M::value_type, M::dim, M::dim> transition_jacobian(
        const M& model, const linalg::fixed_vector<typename M::value_type, M::dim>& x, typename M::value_type dt)
    {
        return math::jacobian([&](const auto& s) { return model.f(s, dt); }, x);
    }

    /// \brief The model with its Jacobian generated from its formula: a drop-in for the EKF.
    /// \ingroup core
    /// \tparam Model A `generic_measurement_model` or a `generic_transition_model`.
    template <typename Model>
    struct generated;

    /// \brief A measurement model with `jacobian(x)` generated from `h`.
    /// \ingroup core
    /// \tparam Model The model.
    template <generic_measurement_model Model>
    struct generated<Model> : Model {
        /// \brief `∂h/∂x`, generated. \param x The state. \return The Jacobian.
        [[nodiscard]] constexpr linalg::fixed_matrix<typename Model::value_type, Model::measurement_dim, Model::state_dim> jacobian(
            const linalg::fixed_vector<typename Model::value_type, Model::state_dim>& x) const
        {
            return measurement_jacobian(static_cast<const Model&>(*this), x);
        }
    };

    /// \brief A transition model with `jacobian(x, dt)` generated from `f`.
    /// \ingroup core
    /// \tparam Model The model.
    template <generic_transition_model Model>
        requires(!generic_measurement_model<Model>)
    struct generated<Model> : Model {
        /// \brief `∂f/∂x`, generated. \param x The state. \param dt The step. \return The Jacobian.
        [[nodiscard]] constexpr linalg::fixed_matrix<typename Model::value_type, Model::dim, Model::dim> jacobian(const linalg::fixed_vector<typename Model::value_type, Model::dim>& x,
                                                                                                                typename Model::value_type dt) const
        {
            return transition_jacobian(static_cast<const Model&>(*this), x, dt);
        }
    };

    /// \brief A model wrapped so that its Jacobian is generated. \tparam Model The model.
    /// \ingroup core
    /// \param model The model. \return `generated<Model>{model}`.
    template <typename Model>
        requires(generic_measurement_model<Model> || generic_transition_model<Model>)
    [[nodiscard]] constexpr generated<Model> generate_jacobians(const Model& model)
    {
        return generated<Model>{model};
    }

} // namespace snicholls::tracking

#endif // snicholls_core_tracking_generated_hpp
