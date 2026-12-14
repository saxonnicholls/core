//
//  twin_selection.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `twin_select` and `twin_explain`: choose the best bound implementation of an interface for a request, from
///        what each implementation says about itself; at compile time a type, at run time a key.
/// \ingroup core
///
/// **Overview.** A developer can always name the implementation they want. When they do not, or when a new one is
/// bound later, the choice is made from what each implementation declares: a `twin_selection` saying which of the
/// interface's capabilities it provides, whether it is available in this build, which run-time facts it needs, and its
/// preference among those that qualify. A request says which capabilities the caller needs and, at run time, the facts
/// only known then (`twin_facts`: feature bits the interface documents, a size). The meta-algorithm is fixed and
/// deterministic:
///
/// 1. keep the implementations that are available, have every feature they need, and provide every capability asked;
/// 2. take the highest preference (its `score` for the facts when it has one, else its `rank`);
/// 3. break a tie by the higher `rank`, then by the name, so the same bindings and request always choose the same one.
///
/// `twin_selected_t<Bindings, request>` makes the choice at compile time and is a type, at no run-time cost;
/// `twin_select<Bindings>(request)` makes it at run time and gives the key that `make` takes; `twin_explain` gives every
/// candidate and why it was taken or refused, for a log or an audit.
///
/// \snippet twin/twin_selection_demo.cpp selection
///
/// **Claims are checked, not trusted.** A capability an implementation declares is a claim its kit checks: the JSON
/// kit (`check_json_twins`) reads 1024 levels from a model that claims `deep_nesting`. A test per interface should
/// record what is chosen for a set of standard requests, so that binding a new implementation that changes the choice
/// shows up as a reviewed difference.
///
/// **Where a description lives.** In the implementation, as `static constexpr twin_selection<Cap> selection`; or, for a
/// type that cannot be edited (an adapter over a third-party model), in a specialisation of
/// `twin_selection_traits<Impl>` with a `static constexpr value`. With neither, an implementation provides no
/// capabilities, is always available and has rank 0. `Cap` is the interface's `capability` enumeration
/// (`json_value_interface::capability` is `json_capability`); an interface without one has none.
///
/// **Relationships.** `twin/twin_bindings.hpp` (the bindings chosen among, and `make`), `twin/twin_key.hpp`,
/// `interfaces/json_twin.hpp` (the first user). Group: \ref core.
///
/// **Guarantees.** Everything here is `constexpr` and allocates nothing. Capabilities are bits: an interface has at most
/// 64.
///
/// **Errors.** `twin_select` returns `twin_errc::no_candidate` when nothing qualifies; `twin_selected_t` for such a
/// request is a compile error.
///
/// **Performance.** `benchmarks/twin/twin_bindings_benchmark.cpp`, a run-time `twin_select` over four described
/// implementations (Apple Clang 17, Release, Intel Xeon macOS, 2026-12-15, a loaded machine): 21 ns, against 4 ns for the
/// same choice written by hand for those four. It explains every candidate to choose one; choose at compile time
/// (`twin_selected_t`), or once at start-up, where it matters.
///
/// **Tests and demos.** `tests/twin/twin_selection_test.cpp`, `demos/twin/twin_selection_demo.cpp`.
///
/// **Dependencies.** `result.hpp`, `twin/twin_key.hpp`; `<array>`, `<concepts>`, `<cstddef>`, `<cstdint>`,
/// `<initializer_list>`, `<string_view>`, `<type_traits>`.
///
/// **Known issues.** A `score` must be a `constexpr` function for a compile-time choice to use it.
///
/// **Status.** New in 0.36.0.

#ifndef snicholls_core_twin_twin_selection_hpp
#define snicholls_core_twin_twin_selection_hpp

#include <snicholls/core/result.hpp>
#include <snicholls/core/twin/twin_key.hpp>

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string_view>
#include <type_traits>

namespace snicholls {

    /// \brief A set of an interface's capabilities: one bit per enumerator, at most 64.
    /// \ingroup core
    /// \tparam Cap The interface's capability enumeration.
    template <typename Cap>
        requires std::is_enum_v<Cap>
    struct capability_set {
        std::uint64_t bits = 0;   ///< One bit per capability; public, so a set can be a template argument.

        /// \brief The empty set.
        constexpr capability_set() noexcept = default;
        /// \brief The set of the capabilities listed.
        /// \param caps The capabilities.
        constexpr capability_set(std::initializer_list<Cap> caps) noexcept   // NOLINT(google-explicit-constructor)
        {
            for (const Cap c : caps)
                bits |= bit(c);
        }
        /// \brief The bit of one capability.
        /// \param c The capability; its value is below 64.
        /// \return Its bit.
        [[nodiscard]] static constexpr std::uint64_t bit(Cap c) noexcept { return std::uint64_t{1} << static_cast<unsigned>(c); }

        /// \brief Whether `c` is in the set.
        /// \param c The capability.
        /// \return Whether it is.
        [[nodiscard]] constexpr bool contains(Cap c) const noexcept { return (bits & bit(c)) != 0; }
        /// \brief Whether every capability of `other` is in this set.
        /// \param other The capabilities.
        /// \return Whether they all are.
        [[nodiscard]] constexpr bool contains_all(capability_set other) const noexcept { return (other.bits & ~bits) == 0; }
        /// \brief The capabilities of `needs` that this set lacks.
        /// \param needs The capabilities needed.
        /// \return Those missing.
        [[nodiscard]] constexpr capability_set missing(capability_set needs) const noexcept
        {
            capability_set m;
            m.bits = needs.bits & ~bits;
            return m;
        }
        /// \brief Whether the set is empty.
        /// \return Whether it is.
        [[nodiscard]] constexpr bool empty() const noexcept { return bits == 0; }
        /// \brief Sets are equal when they hold the same capabilities.
        /// \return Whether they are.
        [[nodiscard]] friend constexpr bool operator==(const capability_set&, const capability_set&) noexcept = default;
    };

    /// \brief The capability enumeration of an interface that declares none.
    /// \ingroup core
    enum class twin_no_capability : std::uint8_t {};

    /// \brief An interface's capability enumeration: `I::capability`, or `twin_no_capability`.
    /// \ingroup core
    /// \tparam I The interface.
    template <typename I>
    struct twin_capability {
        /// \brief The enumeration.
        using type = twin_no_capability;
    };
    /// \brief An interface's capability enumeration: `I::capability`.
    /// \ingroup core
    /// \tparam I The interface.
    template <typename I>
        requires requires { typename I::capability; }
    struct twin_capability<I> {
        /// \brief The enumeration.
        using type = typename I::capability;
    };
    /// \brief `twin_capability<I>::type`.
    /// \ingroup core
    /// \tparam I The interface.
    template <typename I>
    using twin_capability_t = typename twin_capability<I>::type;

    /// \brief What only the running program knows, supplied by the caller: core does not probe the machine.
    /// \ingroup core
    struct twin_facts {
        std::uint64_t features = 0;   ///< Feature bits (a CPU's, a configuration's); the interface documents their meaning.
        std::size_t size = 0;         ///< The size of the work, for a cost model; 0 when unknown.
        /// \brief Facts are equal when both parts are.
        /// \return Whether they are.
        [[nodiscard]] friend constexpr bool operator==(const twin_facts&, const twin_facts&) noexcept = default;
    };

    /// \brief What a caller asks of an implementation.
    /// \ingroup core
    /// \tparam Cap The interface's capability enumeration.
    template <typename Cap>
    struct twin_request {
        capability_set<Cap> needs{};   ///< Capabilities it must provide.
        twin_facts facts{};            ///< What the running program knows.
    };

    /// \brief What an implementation says about when it should be chosen.
    /// \ingroup core
    /// \tparam Cap The interface's capability enumeration.
    template <typename Cap>
    struct twin_selection {
        capability_set<Cap> provides{};               ///< The capabilities it has (each one checked by the kit).
        bool available = true;                        ///< Whether this build can use it (a compile-time predicate).
        std::uint64_t needs_features = 0;             ///< Feature bits `twin_facts::features` must have.
        int rank = 0;                                 ///< Its preference; higher is preferred.
        int (*score)(const twin_facts&) = nullptr;    ///< A cost model: its preference for these facts, in place of `rank`.

        /// \brief Its preference for these facts.
        /// \param facts The facts.
        /// \return `score(facts)` when it has a score, else `rank`.
        [[nodiscard]] constexpr int preference(const twin_facts& facts) const { return score != nullptr ? score(facts) : rank; }
    };

    /// \brief Where an implementation that cannot carry a `selection` member has its description: specialise with
    ///        `static constexpr twin_selection<Cap> value`.
    /// \ingroup core
    /// \tparam Impl The implementation.
    template <typename Impl>
    struct twin_selection_traits {};

    /// \brief An implementation's description: its `selection` member, else `twin_selection_traits<Impl>::value`, else
    ///        nothing provided, available, rank 0.
    /// \ingroup core
    /// \tparam Impl The implementation.
    /// \tparam Cap  The interface's capability enumeration.
    /// \return The description.
    template <typename Impl, typename Cap>
    [[nodiscard]] consteval twin_selection<Cap> twin_selection_of()
    {
        if constexpr (requires { { Impl::selection } -> std::convertible_to<twin_selection<Cap>>; })
            return Impl::selection;
        else if constexpr (requires { { twin_selection_traits<Impl>::value } -> std::convertible_to<twin_selection<Cap>>; })
            return twin_selection_traits<Impl>::value;
        else
            return twin_selection<Cap>{};
    }

    /// \brief Why a candidate was or was not chosen.
    /// \ingroup core
    enum class twin_verdict : std::uint8_t {
        chosen,                 ///< It was chosen.
        unavailable,            ///< This build cannot use it.
        missing_features,       ///< The facts lack a feature it needs.
        missing_capabilities,   ///< It lacks a capability the request needs.
        outranked,              ///< It qualified, but another was preferred.
    };

    /// \brief One candidate in an explanation.
    /// \ingroup core
    /// \tparam Cap The interface's capability enumeration.
    template <typename Cap>
    struct twin_candidate {
        std::string_view name;                    ///< The implementation's name.
        twin_verdict verdict = twin_verdict::outranked;   ///< Why.
        int preference = 0;                       ///< Its preference for the request's facts.
        capability_set<Cap> missing{};            ///< The capabilities it lacks, for `missing_capabilities`.
    };

    /// \brief Every bound implementation, in the order bound, and why each was or was not chosen.
    /// \ingroup core
    /// \tparam Bindings The bindings (`twin_bindings<...>`).
    /// \param request The request.
    /// \return One candidate per binding; at most one is `chosen`, none when nothing qualifies.
    template <typename Bindings>
    [[nodiscard]] constexpr std::array<twin_candidate<twin_capability_t<typename Bindings::interface_type>>, Bindings::count>
    twin_explain(const twin_request<twin_capability_t<typename Bindings::interface_type>>& request)
    {
        using cap = twin_capability_t<typename Bindings::interface_type>;
        std::array<twin_candidate<cap>, Bindings::count> out{};
        std::array<int, Bindings::count> rank{};
        std::size_t i = 0, best = Bindings::count;
        Bindings::for_each([&]<typename Impl>(std::type_identity<Impl>, std::string_view name) {
            constexpr twin_selection<cap> s = twin_selection_of<Impl, cap>();
            twin_candidate<cap>& c = out[i];
            c.name = name;
            c.preference = s.preference(request.facts);
            c.missing = s.provides.missing(request.needs);
            rank[i] = s.rank;
            if (!s.available)
                c.verdict = twin_verdict::unavailable;
            else if ((s.needs_features & ~request.facts.features) != 0)
                c.verdict = twin_verdict::missing_features;
            else if (!c.missing.empty())
                c.verdict = twin_verdict::missing_capabilities;
            else if (best == Bindings::count || c.preference > out[best].preference ||
                     (c.preference == out[best].preference && (rank[i] > rank[best] || (rank[i] == rank[best] && name < out[best].name))))
                best = i;
            ++i;
        });
        if (best != Bindings::count)
            out[best].verdict = twin_verdict::chosen;
        return out;
    }

    /// \brief Chooses the best bound implementation for a request, at run time (or at compile time).
    /// \ingroup core
    /// \tparam Bindings The bindings.
    /// \param request The request.
    /// \return Its key, ready for `make`; `twin_errc::no_candidate` when nothing qualifies.
    template <typename Bindings>
    [[nodiscard]] constexpr result<twin_key, twin_error>
    twin_select(const twin_request<twin_capability_t<typename Bindings::interface_type>>& request)
    {
        for (const auto& c : twin_explain<Bindings>(request))
            if (c.verdict == twin_verdict::chosen)
                return ok(twin_key{Bindings::interface_name, c.name});
        return err(twin_error{twin_errc::no_candidate});
    }

    namespace detail {
        template <typename Bindings, auto Request>
        consteval std::size_t twin_chosen_index()
        {
            const auto candidates = twin_explain<Bindings>(Request);
            for (std::size_t i = 0; i < candidates.size(); ++i)
                if (candidates[i].verdict == twin_verdict::chosen)
                    return i;
            throw "snicholls::twin_selected_t: no bound implementation meets the request";
        }
    } // namespace detail

    /// \brief The implementation chosen for a request known at compile time: a type, at no run-time cost.
    /// \ingroup core
    /// \tparam Bindings The bindings.
    /// \tparam Request  A `twin_request` of the interface's capabilities (its facts as the build knows them).
    template <typename Bindings, auto Request>
    using twin_selected_t = typename Bindings::template implementation_at_t<detail::twin_chosen_index<Bindings, Request>()>;

} // namespace snicholls

#endif // snicholls_core_twin_twin_selection_hpp
