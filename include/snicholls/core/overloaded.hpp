//
//  overloaded.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The run-time std::any dispatch those variants had is snicholls/core/invoke_with.hpp.
//

/// \file
/// \brief `snicholls::overloaded` and `snicholls::first_match`: several callables as one, resolved at compile time.
/// \ingroup core
///
/// **Overview.** Two ways to make one callable out of several. They differ only in which
/// callable a call picks:
///
/// - `overloaded{f, g, h}` is an overload set. A call is resolved by ordinary overload
///   resolution: the best match wins and an ambiguity is a compile error. It is the usual
///   companion to `std::visit`, one handler per alternative:
///
///   \snippet overloaded_demo.cpp visit
///
/// - `first_match{f, g, h}` is an `if constexpr` chain without the `if constexpr`. A call
///   goes to the first callable, in the order written, that accepts the arguments; the rest
///   are not considered, so overlapping conditions are settled by order and nothing is ever
///   ambiguous. With concept-constrained lambdas every callable states its condition and the
///   chain reads top to bottom, like the chain it replaces:
///
///   \snippet overloaded_demo.cpp first_match
///
/// Which one: `overloaded` when every argument type has exactly one handler (a variant's
/// alternatives, a type registry's types); `first_match` when the handlers are conditions
/// that can overlap (integral, enumeration, range, streamable, anything) and the order is the
/// rule. A `first_match` can be an element of an `overloaded` and the other way round.
///
/// Both accept lambdas, function objects and function pointers; a pointer is wrapped in
/// `snicholls::fn_ptr`, which calls it with its exact signature. Both are resolved at compile
/// time and cost nothing at run time. For a dispatch decided at run time, over `std::any`
/// arguments, see `snicholls::invoke_any` in `snicholls/core/invoke_with.hpp`.
///
/// **Relationships.** `std::visit`; base-encode-decode's type registry `dispatch`;
/// `snicholls::invoke_any`, the run-time counterpart; `snicholls::function_ref` refers to
/// either. Group: \ref core.
///
/// **Guarantees.** Both are aggregates that derive from each callable: no storage beyond the
/// callables, no indirection, and `std::is_empty_v` when every callable is empty. Copyable and
/// movable exactly when every callable is. `constexpr` whenever the chosen callable is. A
/// `first_match` call is `noexcept` exactly when the chosen callable's call is, and is
/// SFINAE-friendly: `std::is_invocable_v` is false, not an error, when no callable accepts the
/// arguments. A `first_match` considers a callable through the same constness as itself, so a
/// `mutable` lambda is skipped when the `first_match` is const.
///
/// **Errors.** None of their own. An ambiguous or missing `overloaded` overload, or a
/// `first_match` that no callable accepts, is a compile error at the call site.
///
/// **Performance.** No run-time footprint: a call is the chosen callable's call, inlined.
/// Not benchmarked. `benchmarks/invoke_with_benchmark.cpp` measures the run-time path
/// against a direct call through an `overloaded`.
///
/// **Tests and demos.** `tests/overloaded_test.cpp`, `demos/overloaded_demo.cpp`.
///
/// **Dependencies.** `snicholls/core/first_match.hpp` (`first_match` and `fn_ptr`, includable on its own) and
/// `snicholls/core/meta/concepts.hpp`.
///
/// **Known issues.**
/// - `first_match` asks "does this callable accept these arguments?" (`std::is_invocable`), and
///   implicit conversions count: `[](bool)` accepts an `int`, `[](double)` accepts an `int`,
///   `[](const std::string&)` accepts a string literal. Put the exact cases first, or constrain
///   them: `[](std::same_as<bool> auto)`.
/// - `overloaded` has the opposite trap: an exactly matching generic lambda beats a converting
///   concrete one, so `overloaded{[](int) {...}, [](const auto&) {...}}` called with a `short`
///   takes the generic lambda. `first_match` takes the `int` one.
/// - To decide whether a generic lambda accepts the arguments, the compiler instantiates its
///   body (the return type is deduced from it), for every callable, whichever one is chosen. So
///   each body must be well-formed for everything its constraint admits: a
///   `[](std::integral auto n) { std::from_chars(..., n); }` fails to compile when called with a
///   `bool`, even behind a `[](std::same_as<bool> auto)` that would take it, because `bool` is
///   integral and `std::from_chars` has no `bool` overload. Constrain each branch to what its
///   body can take, or state the return type (`-> std::string`) so the body is not needed.
/// - A callable must be a class type or a function pointer. A C-variadic function pointer and a
///   `final` class cannot be bases: wrap them in a lambda. Two callables of the same type (the
///   same function pointer type twice) cannot both be bases either.
///
/// **Status.** `overloaded` stable. `first_match` and `fn_ptr` new in 0.5.0.

#ifndef snicholls_core_overloaded_hpp
#define snicholls_core_overloaded_hpp

#include <snicholls/core/first_match.hpp>
#include <snicholls/core/meta/concepts.hpp>

namespace snicholls {

    /// \brief An overload set built from several callables: `overloaded{[](int) {...}, [](double) {...}}`.
    /// \ingroup core
    ///
    /// A call is resolved by overload resolution over every callable's `operator()`: the best
    /// match wins, an ambiguity or no match is a compile error. See the file description for when
    /// to prefer `snicholls::first_match`.
    /// \tparam Fs The callable types; each becomes a base. A function pointer is wrapped in `snicholls::fn_ptr`
    ///            by the deduction guide.
    template <typename... Fs>
    struct SNICHOLLS_EMPTY_BASES overloaded : Fs... {
        using Fs::operator()...;
    };

    /// \brief Deduction guide: `overloaded{f, g}` deduces `overloaded<F, G>`, wrapping function pointers.
    /// \tparam Fs The callable types as written.
    template <typename... Fs>
    overloaded(Fs...) -> overloaded<detail::set_element_t<Fs>...>;
}

#endif /* snicholls_core_overloaded_hpp */
