//
//  guards.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::fsm`'s guard algebra on its own: `g1 && g2`, `g1 || g2`, `!g` and `wrap(f)` over callables,
/// as sml writes them, for the state machine and for anything else that takes a guard (`waterfall.hpp`'s `when`).
/// \ingroup core
///
/// \overview
/// A guard is a callable that says yes or no. Written as sml writes them, guards combine with the ordinary operators:
/// `open && within_hours`, `cash || credit`, `!weekend`. Each operator builds a small value (`detail::and_`,
/// `detail::or_`, `detail::not_`) holding its operands, so the combination costs nothing to make, holds no more than
/// its operands do (empty lambdas take no space), and is evaluated by whoever owns it: the state machine (with its
/// dependency injection), a waterfall (with a reason for every refusal), or `holds(g, args...)` here (every leaf
/// called with the same arguments). `&&` and `||` short-circuit in every evaluator.
///
/// This header is the algebra alone, so a caller that wants guards does not compile a state machine. The state
/// machine (`fsm/state_machine.hpp`) includes it and adds its own operands (action sequences with `,`, `eval`,
/// `defer`, `process`); the names are those it always had.
///
/// Use it for any yes/no precondition built from smaller ones. Do not use it for actions (those are the state
/// machine's `,` sequences) or for a choice over types (`first_match`).
///
/// \relations
/// `fsm/state_machine.hpp` (rows' `[guard]`), `waterfall.hpp` (`tier(...).when(guard)`). Group: \ref core.
///
/// \impls
/// One: three operator templates and `wrap`, over `guard_or_action`, a concept that the state machine widens with its
/// own DSL types by specialising the internal `is_combinator_v` / `is_dsl_v`.
///
/// \contracts
/// `constexpr`; combining copies the operands and never calls them. `holds` is `constexpr` when the guards are, calls
/// each leaf at most once and in the order written, and short-circuits. An operand is a class with an `operator()`
/// (a lambda, a function object, a combination), a function pointer through `wrap`, or a member function pointer
/// (which the state machine evaluates; `holds` does not). Thread safety: values; as safe as the callables.
///
/// \errors
/// None. A guard that throws propagates through `holds`.
///
/// \examples
/// \snippet fsm/guards_demo.cpp algebra
///
/// \perf
/// Not benchmarked here: combining is aggregate construction, and `holds` is the hand-written `a(x) && b(x)`. The
/// state machine's benchmark measures guards inside transitions.
///
/// \testing
/// `tests/fsm/guards_test.cpp`, `demos/fsm/guards_demo.cpp`; the state machine's tests use every operator.
///
/// \deps
/// `<type_traits>`, `<utility>` only.
///
/// \gotchas
/// - The operators live in `namespace snicholls::fsm` and are found with `using namespace snicholls::fsm;` (or
///   `snicholls::wf`, which brings them in). Two function pointers cannot be combined by an operator (the language
///   needs a class operand): `wrap` the first, as in sml.
/// - MSVC ignores the standard `[[no_unique_address]]`; this header spells `[[msvc::no_unique_address]]` there.
///
/// \status
/// Experimental. Split out of `fsm/state_machine.hpp` in 0.29.0, names unchanged; `holds` is new.

#ifndef snicholls_core_fsm_guards_hpp
#define snicholls_core_fsm_guards_hpp

#include <type_traits>
#include <utility>

/// \brief `[[no_unique_address]]` for the guard combinators' members, spelled so MSVC honours it too.
/// \ingroup core
#if defined(_MSC_VER) && !defined(__clang__)
#define SNICHOLLS_FSM_NO_UNIQUE_ADDRESS [[msvc::no_unique_address]]
#else
#define SNICHOLLS_FSM_NO_UNIQUE_ADDRESS [[no_unique_address]]
#endif

namespace snicholls::fsm {

    namespace detail {
        template <class S>
        concept complete = requires { sizeof(S); };

        // Something with an operator(), template or not: &T::operator() is ambiguous in a class that adds one.
        struct call_probe {
            void operator()();
        };
        template <class T>
        struct call_probe_derived : T, call_probe {};
        template <class T>
        concept has_call_operator = std::is_class_v<T> && !std::is_final_v<T> && complete<T> &&
            !requires { &call_probe_derived<T>::operator(); };

        template <class G>
        struct not_ {
            SNICHOLLS_FSM_NO_UNIQUE_ADDRESS G g;
        };
        template <class A, class B>
        struct and_ {
            SNICHOLLS_FSM_NO_UNIQUE_ADDRESS A a;
            SNICHOLLS_FSM_NO_UNIQUE_ADDRESS B b;
        };
        template <class A, class B>
        struct or_ {
            SNICHOLLS_FSM_NO_UNIQUE_ADDRESS A a;
            SNICHOLLS_FSM_NO_UNIQUE_ADDRESS B b;
        };
        template <class F>
        struct wrapped {
            F f;
        };

        // The combinators; the state machine adds its action sequences, eval, defer and process.
        template <class T>
        inline constexpr bool is_combinator_v = false;
        template <class G>
        inline constexpr bool is_combinator_v<not_<G>> = true;
        template <class A, class B>
        inline constexpr bool is_combinator_v<and_<A, B>> = true;
        template <class A, class B>
        inline constexpr bool is_combinator_v<or_<A, B>> = true;
        template <class F>
        inline constexpr bool is_combinator_v<wrapped<F>> = true;

        // The state machine's DSL values (states, events), which have an operator() of their own but are not operands.
        template <class T>
        inline constexpr bool is_dsl_v = false;

        template <class T>
        concept callable_object = has_call_operator<T> && !is_dsl_v<T>;

        // An operand of the guard algebra and of action sequences.
        template <class T>
        concept operand = callable_object<T> || is_combinator_v<T> || std::is_member_function_pointer_v<T> ||
            (std::is_pointer_v<T> && std::is_function_v<std::remove_pointer_t<T>>);

        struct evaluate {
            template <class G, class... A>
                requires std::is_invocable_v<const G&, A&...>
            static constexpr bool holds(const G& g, A&... a)
            {
                return static_cast<bool>(g(a...));
            }
            template <class F, class... A>
                requires(std::is_pointer_v<F> && std::is_invocable_v<F, A&...>)
            static constexpr bool holds(const wrapped<F>& w, A&... a)
            {
                return static_cast<bool>(w.f(a...));
            }
            template <class G, class... A>
            static constexpr bool holds(const not_<G>& g, A&... a)
            {
                return !holds(g.g, a...);
            }
            template <class L, class R, class... A>
            static constexpr bool holds(const and_<L, R>& g, A&... a)
            {
                return holds(g.a, a...) && holds(g.b, a...);
            }
            template <class L, class R, class... A>
            static constexpr bool holds(const or_<L, R>& g, A&... a)
            {
                return holds(g.a, a...) || holds(g.b, a...);
            }
        };
    } // namespace detail

    /// \brief The guard or action of a row: a callable that takes the event and/or dependencies, or a combination.
    /// \ingroup core
    template <class T>
    concept guard_or_action = detail::operand<T>;

    /// \brief `wrap(f)`: a function or member function pointer as an operand of `&&`, `||`, `!` or `,`.
    /// \ingroup core
    /// \tparam F The pointer's type.
    /// \param f the function.
    /// \return the wrapped function.
    template <class F>
        requires std::is_member_function_pointer_v<F> || (std::is_pointer_v<F> && std::is_function_v<std::remove_pointer_t<F>>)
    [[nodiscard]] constexpr detail::wrapped<F> wrap(F f) noexcept
    {
        return {f};
    }

    /// \brief `g1 && g2`.
    /// \ingroup core
    /// \tparam A The first guard's type.
    /// \tparam B The second guard's type.
    /// \param a the first guard.
    /// \param b the second guard, called only if the first holds.
    /// \return the conjunction.
    template <guard_or_action A, guard_or_action B>
        requires(std::is_class_v<A> || std::is_class_v<B>)
    constexpr detail::and_<A, B> operator&&(A a, B b)
    {
        return {a, b};
    }

    /// \brief `g1 || g2`.
    /// \ingroup core
    /// \tparam A The first guard's type.
    /// \tparam B The second guard's type.
    /// \param a the first guard.
    /// \param b the second guard, called only if the first refuses.
    /// \return the disjunction.
    template <guard_or_action A, guard_or_action B>
        requires(std::is_class_v<A> || std::is_class_v<B>)
    constexpr detail::or_<A, B> operator||(A a, B b)
    {
        return {a, b};
    }

    /// \brief `!g`.
    /// \ingroup core
    /// \tparam G The guard's type.
    /// \param g the guard.
    /// \return the negation.
    template <guard_or_action G>
        requires std::is_class_v<G>
    constexpr detail::not_<G> operator!(G g)
    {
        return {g};
    }

    /// \brief Evaluates a guard, or a combination of guards, with every leaf called on the same arguments.
    /// \ingroup core
    ///
    /// `&&` and `||` short-circuit; a leaf's result is converted to `bool`. For guards that take the state machine's
    /// injected dependencies, the machine evaluates them itself.
    /// \tparam G The guard.
    /// \tparam A The arguments' types.
    /// \param g The guard.
    /// \param a The arguments, passed to each leaf as lvalues.
    /// \return Whether it holds.
    template <class G, class... A>
    [[nodiscard]] constexpr bool holds(const G& g, A&&... a)
    {
        return detail::evaluate::holds(g, a...);
    }

} // namespace snicholls::fsm

#endif // snicholls_core_fsm_guards_hpp
