//
//  first_match.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::first_match`: an ordered set of callables, the `if constexpr` chain without the chain.
/// \ingroup core
///
/// **Overview.** A call goes to the first callable, in the order written, that accepts the arguments. This header holds
/// `first_match` and `snicholls::fn_ptr` alone, for a header that dispatches on a type and should not take the weight of
/// `snicholls/core/overloaded.hpp` (which includes this one, and the concepts that usually supply the conditions).
/// `overloaded.hpp` documents the two side by side, with the traps of each.
///
///   \snippet first_match_demo.cpp dispatch
///
/// **Relationships.** `snicholls/core/overloaded.hpp`; `snicholls/core/meta/concepts.hpp`. Group: \ref core.
///
/// **Guarantees.** No storage beyond the callables, no indirection; `constexpr` and `noexcept` as the chosen callable is.
///
/// **Errors.** A call that no callable accepts is a compile error.
///
/// **Performance.** No run-time footprint. Not benchmarked.
///
/// **Tests and demos.** `tests/first_match_test.cpp`, `demos/first_match_demo.cpp`; `tests/overloaded_test.cpp`.
///
/// **Dependencies.** `<cstddef>`, `<type_traits>`, `<utility>` and `snicholls/core/meta/type_list.hpp`.
///
/// **Known issues.** Those of `first_match` in `snicholls/core/overloaded.hpp`.
///
/// **Status.** `first_match` and `fn_ptr` since 0.5.0; this header since 0.29.1.

#ifndef snicholls_core_first_match_hpp
#define snicholls_core_first_match_hpp

#include <snicholls/core/meta/type_list.hpp>

#include <cstddef>
#include <type_traits>
#include <utility>

/// \brief Makes every empty base cost nothing on MSVC too (`__declspec(empty_bases)`); empty elsewhere.
/// \ingroup core
///
/// MSVC applies the empty-base optimisation to the first empty base only, so without this an
/// `overloaded` of a function pointer and an empty lambda would be padded past the pointer.
#if defined(_MSC_VER) && !defined(__clang__)
#define SNICHOLLS_EMPTY_BASES __declspec(empty_bases)
#else
#define SNICHOLLS_EMPTY_BASES
#endif

namespace snicholls {

    /// \brief A function pointer as a callable class, so that it can be an element of an overload set.
    /// \ingroup core
    ///
    /// `overloaded{&f, g}` and `first_match{&f, g}` wrap a pointer in this through their deduction
    /// guides; it is rarely named directly. The call has the pointer's exact signature, so it takes
    /// part in overload resolution exactly as the function would, and `snicholls::invoke_any` can
    /// read its parameter types. Defined for `R(*)(Args...)` and `R(*)(Args...) noexcept`; a
    /// C-variadic pointer is rejected with a message (wrap it in a lambda).
    /// \tparam P The function pointer type.
    template <typename P>
    struct fn_ptr {
        static_assert(!std::is_same_v<P, P>,   // dependent false, so this header needs no concepts
                      "snicholls::fn_ptr: only a non-variadic function pointer can be an element of an overload set; "
                      "wrap anything else in a lambda");
    };

    /// \brief `snicholls::fn_ptr` for `R(*)(Args...)`.
    /// \tparam R    The result type.
    /// \tparam Args The parameter types.
    template <typename R, typename... Args>
    struct fn_ptr<R (*)(Args...)> {
        /// \brief The pointer type.
        using pointer = R (*)(Args...);

        /// \brief The function called.
        pointer target;

        /// \brief Wrap `p`. Implicit, so that `overloaded{&f, g}` initialises this base from `&f`.
        /// \param p The function; not null.
        constexpr fn_ptr(pointer p) noexcept : target(p) {}   // NOLINT(google-explicit-constructor)

        /// \brief Call the function.
        /// \param args The arguments, forwarded.
        /// \return Its result.
        /// \throws Whatever the function throws.
        constexpr R operator()(Args... args) const { return target(std::forward<Args>(args)...); }
    };

    /// \brief `snicholls::fn_ptr` for `R(*)(Args...) noexcept`.
    /// \tparam R    The result type.
    /// \tparam Args The parameter types.
    template <typename R, typename... Args>
    struct fn_ptr<R (*)(Args...) noexcept> {
        /// \brief The pointer type.
        using pointer = R (*)(Args...) noexcept;

        /// \brief The function called.
        pointer target;

        /// \brief Wrap `p`. Implicit, so that `overloaded{&f, g}` initialises this base from `&f`.
        /// \param p The function; not null.
        constexpr fn_ptr(pointer p) noexcept : target(p) {}   // NOLINT(google-explicit-constructor)

        /// \brief Call the function.
        /// \param args The arguments, forwarded.
        /// \return Its result.
        constexpr R operator()(Args... args) const noexcept { return target(std::forward<Args>(args)...); }
    };

    namespace detail {

        template <typename F>
        inline constexpr bool is_function_pointer_v = std::is_pointer_v<F> && std::is_function_v<std::remove_pointer_t<F>>;

        // What an element passed to overloaded{...} / first_match{...} becomes: a function pointer is
        // wrapped, everything else is itself.
        template <typename F>
        using set_element_t = std::conditional_t<is_function_pointer_v<F>, fn_ptr<F>, F>;

        // The index of the first true flag, or sizeof...(Bs) when none is. A loop, not a chain.
        template <bool... Bs>
        constexpr std::size_t first_true() noexcept
        {
            constexpr bool flags[]{Bs..., false};   // the trailing false keeps the array non-empty
            std::size_t i = 0;
            while (i < sizeof...(Bs) && !flags[i])
                ++i;
            return i;
        }

        // The first of Fs (each already `F&` or `const F&`) invocable with Args. Only instantiated when
        // one is: first_match's call operators are constrained on exactly that.
        template <typename List, typename... Args>
        struct first_accepting;

        template <typename... Fs, typename... Args>
        struct first_accepting<meta::type_list<Fs...>, Args...> {
            static constexpr std::size_t index = first_true<std::is_invocable_v<Fs, Args...>...>();
            using type = meta::at_t<meta::type_list<Fs...>, index>;
        };

        template <typename List, typename... Args>
        using first_accepting_t = typename first_accepting<List, Args...>::type;

    } // namespace detail

    /// \brief An ordered set of callables: a call goes to the first one, in the order written, that accepts the arguments.
    /// \ingroup core
    ///
    /// The compile-time replacement for an `if constexpr` / `else if constexpr` chain over a
    /// type. Each callable's parameter list is its condition, usually a concept-constrained
    /// `auto` parameter (`[](std::integral auto n) {...}`), and a plain `[](const auto&) {...}`
    /// last is the `else`. "Accepts" is `std::is_invocable`, implicit conversions included.
    /// \tparam Fs The callable types; each becomes a base. A function pointer is wrapped in `snicholls::fn_ptr`
    ///            by the deduction guide.
    template <typename... Fs>
    struct SNICHOLLS_EMPTY_BASES first_match : Fs... {
        /// \brief Call the first callable that accepts the arguments.
        /// \tparam Args The argument types.
        /// \param args The arguments, forwarded to the chosen callable.
        /// \return Whatever the chosen callable returns, as it returns it.
        /// \throws Whatever the chosen callable throws; `noexcept` exactly when its call is.
        template <typename... Args>
            requires(std::is_invocable_v<Fs&, Args...> || ...)
        constexpr decltype(auto) operator()(Args&&... args) noexcept(
            std::is_nothrow_invocable_v<detail::first_accepting_t<meta::type_list<Fs&...>, Args...>, Args...>)
        {
            using chosen = detail::first_accepting_t<meta::type_list<Fs&...>, Args...>;
            return static_cast<chosen>(*this)(std::forward<Args>(args)...);
        }

        /// \brief Call the first callable that accepts the arguments through a const `first_match`.
        /// \tparam Args The argument types.
        /// \param args The arguments, forwarded to the chosen callable.
        /// \return Whatever the chosen callable returns, as it returns it.
        /// \throws Whatever the chosen callable throws; `noexcept` exactly when its call is.
        template <typename... Args>
            requires(std::is_invocable_v<const Fs&, Args...> || ...)
        constexpr decltype(auto) operator()(Args&&... args) const noexcept(
            std::is_nothrow_invocable_v<detail::first_accepting_t<meta::type_list<const Fs&...>, Args...>, Args...>)
        {
            using chosen = detail::first_accepting_t<meta::type_list<const Fs&...>, Args...>;
            return static_cast<chosen>(*this)(std::forward<Args>(args)...);
        }
    };

    /// \brief Deduction guide: `first_match{f, g}` deduces `first_match<F, G>`, wrapping function pointers.
    /// \tparam Fs The callable types as written.
    template <typename... Fs>
    first_match(Fs...) -> first_match<detail::set_element_t<Fs>...>;

} // namespace snicholls

#endif /* snicholls_core_first_match_hpp */
