//
//  type_vectors.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  A heterogeneous container over a closed list of types: one contiguous array per type.
//

/// \file
/// \brief `containers::type_vectors<Ts...>` and `inplace_type_vectors<N, Ts...>`: one array per type, chosen at compile time.
/// \ingroup core
///
/// **Overview.** A collection of mixed things (trades, quotes and cancels; bonds, swaps and options) whose kinds
/// are known when the program is written. `type_vectors<Ts...>` keeps one contiguous array per type: adding a
/// `T` appends to `T`'s array, `of<T>()` is that array, and a pass over the collection is one tight loop per type.
/// Which array a call reaches is decided by the compiler: no hashing, no RTTI, no `void*`, no per-element tag.
///
/// \snippet containers/type_vectors_demo.cpp type_vectors
///
/// Use it when the same work is done to many elements of a few kinds, and above all for batching to a GPU:
/// `for_each_span` hands over each kind as one `std::span` of plain data, one kernel launch per kind.
/// `inplace_type_vectors<N, Ts...>` is the fixed-capacity form: no allocation, `constexpr`, and trivially
/// copyable when every `T` is, so the whole batch is copied to a device in one transfer.
///
/// Do not use it when the order *between* kinds matters (an event stream replayed in arrival order): there a
/// `std::vector<std::variant<Ts...>>` keeps the order, and costs a tag and a branch per element. Do not use it
/// for a set of kinds open at run time: that is ts-moveables' `synchronized_heterogeneous`.
///
/// **Relationships.** `meta/type_list.hpp` (`meta::rename_t<L, type_vectors>` makes one from a `type_list`);
/// `containers/inplace_vector.hpp` (the fixed-capacity storage); `overloaded.hpp` and `first_match.hpp` (the
/// per-type callables `for_each` takes). Group: \ref core.
///
/// **Guarantees.** Each type appears once in `Ts...`; naming a type not in the list is a compile error, as is
/// a list with repeats. `sizeof` is the sum of the arrays' sizes (no tuple, no padding of its own);
/// `inplace_type_vectors` is trivially copyable when every `T` is. Within a type, elements keep the order they
/// were added in. Every operation is `constexpr` (the `std::vector` form where the standard library's vector is).
/// `for_each` and `for_each_span` visit the types in the order of `Ts...`.
///
/// **Errors.** As the storage's: `std::bad_alloc` from `std::vector`, `std::length_error` past capacity
/// from `inplace_vector`. Exception safety is the storage's (strong for one `push_back`).
///
/// **Performance.** `benchmarks/containers/type_vectors_benchmark.cpp`: three kinds of event, 4,096 of each, one
/// pass summing a different expression per kind; against three vectors written by hand, a
/// `std::vector<std::variant<...>>` visited, and a `type_index`-keyed map of vectors. Release, Homebrew clang 23.1.3,
/// Xeon W-3245, median of 5, 2026-12-12: one pass 12.3 us (by hand 12.4, variant 27.3, map 12.7); filling 12,288
/// events 25.9 us (by hand 27.0, variant 84.7, map 277).
///
/// **Tests and demos.** `tests/containers/type_vectors_test.cpp`, `demos/containers/type_vectors_demo.cpp`.
///
/// **Dependencies.** `<algorithm>`, `<cstddef>`, `<functional>`, `<span>`, `<type_traits>`, `<utility>`, `<vector>`;
/// `meta/concepts.hpp`, `meta/type_list.hpp`, `containers/inplace_vector.hpp`.
///
/// **Known issues.** MSVC cannot expand a parameter pack inside a `requires`-expression in a fold, so every
/// constraint over all the types is a fold of a named concept. `inplace_type_vectors` needs default-constructible `T`s, as `inplace_vector` does. In the
/// `std::vector` form a `bool` is stored in `std::vector<bool>`, which has no `data()`, so `for_each_span` does not
/// compile with it: hold a `std::uint8_t` or a struct instead.
///
/// **Status.** Experimental, new in 0.31.0.

#ifndef snicholls_core_containers_type_vectors_hpp
#define snicholls_core_containers_type_vectors_hpp

#include <snicholls/core/containers/inplace_vector.hpp>
#include <snicholls/core/meta/concepts.hpp>
#include <snicholls/core/meta/type_list.hpp>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace snicholls::containers {

    namespace detail {
        // One array, as a base class: the container is these bases and nothing else, so it is trivially
        // copyable exactly when they are (a std::tuple would not be).
        template <typename T, typename Array>
        struct type_slot {
            Array items{};
            friend constexpr bool operator==(const type_slot&, const type_slot&) = default;
        };

        template <typename T>
        using std_vector_of = std::vector<T>;
    } // namespace detail

    /// \brief Storage for `inplace_type_vectors`: `inplace_vector<T, N>` for each `T`.
    /// \tparam N The capacity of each type's array.
    template <std::size_t N>
    struct inplace_storage {
        /// \brief The array for `T`.
        template <typename T>
        using type = inplace_vector<T, N>;
    };

    /// \brief One array per type in `Ts...`, the array type given by `Array<T>`.
    /// \ingroup core
    /// \tparam Array The array for each type: `std::vector`, or `inplace_storage<N>::type`.
    /// \tparam Ts The types, each once, unqualified object types.
    template <template <typename> class Array, typename... Ts>
    class basic_type_vectors : private detail::type_slot<Ts, Array<Ts>>... {
        static_assert(sizeof...(Ts) > 0, "snicholls::containers::type_vectors: give at least one type");
        static_assert(std::is_same_v<meta::type_list<Ts...>, meta::unique_t<meta::type_list<Ts...>>>,
                      "snicholls::containers::type_vectors: a type appears more than once");
        static_assert((std::is_object_v<Ts> && ...) && (std::is_same_v<Ts, std::remove_cv_t<Ts>> && ...),
                      "snicholls::containers::type_vectors: the types must be unqualified object types");

        template <typename T>
        using slot = detail::type_slot<T, Array<T>>;

    public:
        /// \brief The types, as a `type_list`.
        using types = meta::type_list<Ts...>;

        /// \brief Whether `T` is one of the types.
        template <typename T>
        static constexpr bool holds = meta::contains_v<types, std::remove_cvref_t<T>>;

        /// \brief The array of `T`s.
        /// \tparam T One of the types.
        /// \return It, to read, iterate or pass on (`data()`, `size()`).
        template <typename T>
            requires holds<T>
        [[nodiscard]] constexpr Array<T>& of() noexcept { return static_cast<slot<T>&>(*this).items; }

        /// \brief The array of `T`s.
        /// \tparam T One of the types.
        /// \return It.
        template <typename T>
            requires holds<T>
        [[nodiscard]] constexpr const Array<T>& of() const noexcept { return static_cast<const slot<T>&>(*this).items; }

        /// \brief Appends `value` to its type's array.
        /// \param value One of the types (the type is deduced).
        /// \return The element added.
        /// \throws What the array's `push_back` throws.
        template <typename U>
            requires holds<U>
        constexpr std::remove_cvref_t<U>& push_back(U&& value)
        {
            auto& a = of<std::remove_cvref_t<U>>();
            a.push_back(std::forward<U>(value));
            return a.back();
        }

        /// \brief Constructs a `T` at the end of `T`'s array.
        /// \tparam T One of the types.
        /// \param args Its constructor's arguments.
        /// \return The element added.
        /// \throws What the array's `emplace_back` throws.
        template <typename T, typename... Args>
            requires holds<T>
        constexpr T& emplace_back(Args&&... args)
        {
            return of<T>().emplace_back(std::forward<Args>(args)...);
        }

        /// \brief The number of elements, of every type.
        /// \return It.
        [[nodiscard]] constexpr std::size_t size() const noexcept { return (std::size_t{0} + ... + of<Ts>().size()); }

        /// \brief Whether there are no elements of any type.
        /// \return It.
        [[nodiscard]] constexpr bool empty() const noexcept { return (of<Ts>().empty() && ...); }

        /// \brief Removes every element.
        constexpr void clear() noexcept((noexcept(std::declval<Array<Ts>&>().clear()) && ...)) { (of<Ts>().clear(), ...); }

        /// \brief Reserves room for `n` elements of each type (the `std::vector` form).
        /// \param n Per type.
        constexpr void reserve(std::size_t n)
            requires(reservable<Array<Ts>> && ...)   // a named concept: MSVC cannot expand a pack inside a requires-expression
        {
            (of<Ts>().reserve(n), ...);
        }

        /// \brief Calls `f(element)` on every element, type by type in the order of `Ts...`.
        /// \param f One callable for all types, or `overloaded{...}` / `first_match{...}` with one per type.
        template <typename F>
        constexpr void for_each(F&& f)
        {
            (each(of<Ts>(), f), ...);   // f by reference: a stateful f keeps its state
        }

        /// \brief Calls `f(element)` on every element, type by type in the order of `Ts...`.
        /// \param f As above, taking each element by `const&`.
        template <typename F>
        constexpr void for_each(F&& f) const
        {
            (each(of<Ts>(), f), ...);
        }

        /// \brief Calls `f(std::span<T>)` once per type: the batch of a kind, as plain contiguous data.
        /// \param f One callable for all types, or one per type. Called for empty types too.
        template <typename F>
        constexpr void for_each_span(F&& f)
        {
            (f(std::span<Ts>(of<Ts>().data(), of<Ts>().size())), ...);
        }

        /// \brief Calls `f(std::span<const T>)` once per type.
        /// \param f As above.
        template <typename F>
        constexpr void for_each_span(F&& f) const
        {
            (f(std::span<const Ts>(of<Ts>().data(), of<Ts>().size())), ...);
        }

        /// \brief Removes every element for which `pred(element)` is true, keeping the order of the rest.
        /// \param pred One predicate for all types, or one per type.
        /// \return The number removed.
        template <typename Pred>
        constexpr std::size_t erase_if(Pred&& pred)
        {
            return (std::size_t{0} + ... + erase_from(of<Ts>(), pred));
        }

        /// \brief Equal when every type's array is.
        friend constexpr bool operator==(const basic_type_vectors&, const basic_type_vectors&) = default;

    private:
        template <typename A, typename F>
        static constexpr void each(A& a, F& f)
        {
            for (auto& e : a)
                f(e);
        }

        template <typename A, typename Pred>
        static constexpr std::size_t erase_from(A& a, Pred& pred)
        {
            const auto kept = static_cast<std::size_t>(std::remove_if(a.begin(), a.end(), std::ref(pred)) - a.begin());
            const std::size_t removed = a.size() - kept;
            while (a.size() > kept)
                a.pop_back();
            return removed;
        }
    };

    /// \brief One `std::vector` per type.
    /// \ingroup core
    /// \tparam Ts The types, each once. From a `meta::type_list` L: `meta::rename_t<L, type_vectors>`.
    template <typename... Ts>
    using type_vectors = basic_type_vectors<detail::std_vector_of, Ts...>;

    /// \brief One `inplace_vector<T, N>` per type: no allocation, trivially copyable when every `T` is.
    /// \ingroup core
    /// \tparam N The capacity of each type's array.
    /// \tparam Ts The types, each once.
    template <std::size_t N, typename... Ts>
    using inplace_type_vectors = basic_type_vectors<inplace_storage<N>::template type, Ts...>;

} // namespace snicholls::containers

#endif
