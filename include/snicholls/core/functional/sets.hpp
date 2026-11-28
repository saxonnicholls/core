//
//  sets.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief Set operations over lists, stable and order-preserving: `difference`, `intersection`, `union_of`,
///        `symmetric_difference`, each also by an equality (`_by`) and by a key (`_on`). All `constexpr`.
/// \ingroup core
///
/// **Overview.** Haskell's list difference, `intersect` and `union` and lodash's `difference`, `intersection`, `union` and `xor`
/// over `std::array`s, the lists whose length the compiler knows (`functional/list.hpp`). The result's length depends
/// on the values, so it is a `containers::inplace_vector<T, N>` whose capacity is the most it can hold: `N` for
/// `difference` and `intersection`, `N + M` for `union_of` and `symmetric_difference`. Nothing allocates, and the
/// order is always the order of the inputs, first `xs` then `ys`:
///
/// | operation                        | keeps                                                        | lodash         | capacity |
/// | -------------------------------- | ------------------------------------------------------------ | -------------- | -------- |
/// | `difference(xs, ys)`             | every element of `xs` not in `ys`, repeats in `xs` kept       | `difference`   | `N`      |
/// | `intersection(xs, ys)`           | each distinct element of `xs` that is in `ys`                 | `intersection` | `N`      |
/// | `union_of(xs, ys)`               | each distinct element of `xs` then of `ys`                    | `union`        | `N + M`  |
/// | `symmetric_difference(xs, ys)`   | each distinct element in exactly one of them                  | `xor`          | `N + M`  |
///
/// `difference_by(eq, xs, ys)` and the other `_by` forms compare with `eq(x, y)` (lodash's `With`); `difference_on(key,
/// xs, ys)` and the other `_on` forms compare `key(x) == key(y)` (lodash's `By`), as `fn::nub_by` and `fn::nub_on` do.
/// `difference` and `intersection` take any range with `begin()` and `end()` members as `ys`, so a run-time `std::vector` can be subtracted from a
/// fixed list; `union_of` and `symmetric_difference` take two arrays of one element type, since the capacity is the
/// sum of the lengths.
///
/// \snippet functional/sets_demo.cpp sets
///
/// **Relationships.** `functional/list.hpp` (`nub`, `nub_by`, `nub_on`, `filter`, `elem`), `containers::inplace_vector`.
/// For sets kept sorted, `std::ranges::set_difference` and its siblings are linear; for a large set queried often, a
/// hash set or `containers::bloom_filter` in front of one. Group: \ref core.
///
/// **Implementations / variants.** One each, with the `_by` and `_on` forms.
///
/// **Guarantees.** `constexpr`, allocation-free, stable: the elements come out in the order they went in, and the first
/// of equal elements is the one kept. The inputs are never modified. `noexcept` is not declared: the predicates and
/// the element copies are the caller's. The element type must be default-constructible (`inplace_vector`).
///
/// **Errors.** None. A call whose element types differ (`union_of`) or whose predicate does not accept them does not
/// compile.
///
/// **Examples.** \snippet functional/sets_demo.cpp by_key
///
/// **Performance.** Quadratic: every element is compared with the others, with no hashing and no ordering needed, as
/// Haskell's are, suited to the short lists that are built at compile time and to a few dozen elements at run time.
/// `benchmarks/functional/sets_benchmark.cpp`: `difference` of 64 integers against the same loop written by hand.
///
/// **Tests and demos.** `tests/functional/sets_test.cpp`, `demos/functional/sets_demo.cpp`.
///
/// **Dependencies.** `<array>`, `<cstddef>`, `<functional>` (`std::invoke`, so a key may be a member pointer),
/// `<type_traits>`, `<utility>`, `containers/inplace_vector.hpp` (which brings `<algorithm>`): about 45,000
/// preprocessed lines with libc++, nearly all of them `inplace_vector`'s and `<functional>`'s.
///
/// **Known issues and gotchas.** `intersection` and `union_of` remove repeats, `difference` keeps them, as lodash does.
/// `std::set_difference` and friends need sorted input and keep repeats by count; these do neither.
///
/// **Status.** Experimental, new in 0.29.0.

#ifndef snicholls_core_functional_sets_hpp
#define snicholls_core_functional_sets_hpp

#include <snicholls/core/containers/inplace_vector.hpp>

#include <array>
#include <cstddef>
#include <functional>
#include <type_traits>
#include <utility>

namespace snicholls::fn {

    namespace detail::sets {

        template <class A>
        concept array = requires { std::tuple_size<std::remove_cvref_t<A>>::value; } &&
                        std::is_same_v<std::remove_cvref_t<A>,
                                       std::array<typename std::remove_cvref_t<A>::value_type,
                                                  std::tuple_size_v<std::remove_cvref_t<A>>>>;

        // Anything a range-for walks with member begin() and end(): std::vector, std::array, std::span, inplace_vector.
        template <class R>
        concept walkable = requires(const R& r) {
            r.begin();
            r.end();
        };

        template <class A>
        using elem_t = typename std::remove_cvref_t<A>::value_type;

        template <class A>
        inline constexpr std::size_t size_v = std::tuple_size_v<std::remove_cvref_t<A>>;

        template <class T, std::size_t N>
        using vec = containers::inplace_vector<T, N>;

        template <class Eq, class X, class R>
        constexpr bool contains(const Eq& eq, const X& x, const R& ys)
        {
            for (const auto& y : ys)
                if (std::invoke(eq, x, y)) return true;
            return false;
        }

        // Append x unless out holds an equal element: the distinct elements, first kept.
        template <class Eq, class V, class X>
        constexpr void add_new(const Eq& eq, V& out, const X& x)
        {
            if (!contains(eq, x, out)) out.push_back(x);
        }

        template <class Key>
        struct on_key {
            Key key;
            template <class A, class B>
            constexpr bool operator()(const A& a, const B& b) const
            {
                return std::invoke(key, a) == std::invoke(key, b);
            }
        };

        struct difference_by_fn {
            template <class Eq, array A, walkable R>
            constexpr vec<elem_t<A>, size_v<A>> operator()(Eq&& eq, const A& xs, const R& ys) const
            {
                vec<elem_t<A>, size_v<A>> out;
                for (const auto& x : xs)
                    if (!contains(eq, x, ys)) out.push_back(x);
                return out;
            }
        };

        struct intersection_by_fn {
            template <class Eq, array A, walkable R>
            constexpr vec<elem_t<A>, size_v<A>> operator()(Eq&& eq, const A& xs, const R& ys) const
            {
                vec<elem_t<A>, size_v<A>> out;
                for (const auto& x : xs)
                    if (contains(eq, x, ys)) add_new(eq, out, x);
                return out;
            }
        };

        struct union_by_fn {
            template <class Eq, array A, array B>
                requires std::is_same_v<elem_t<A>, elem_t<B>>
            constexpr vec<elem_t<A>, size_v<A> + size_v<B>> operator()(Eq&& eq, const A& xs, const B& ys) const
            {
                vec<elem_t<A>, size_v<A> + size_v<B>> out;
                for (const auto& x : xs) add_new(eq, out, x);
                for (const auto& y : ys) add_new(eq, out, y);
                return out;
            }
        };

        struct symmetric_difference_by_fn {
            template <class Eq, array A, array B>
                requires std::is_same_v<elem_t<A>, elem_t<B>>
            constexpr vec<elem_t<A>, size_v<A> + size_v<B>> operator()(Eq&& eq, const A& xs, const B& ys) const
            {
                vec<elem_t<A>, size_v<A> + size_v<B>> out;
                for (const auto& x : xs)
                    if (!contains(eq, x, ys)) add_new(eq, out, x);
                for (const auto& y : ys)
                    if (!contains(eq, y, xs)) add_new(eq, out, y);
                return out;
            }
        };

        // The three forms of one operation: by ==, by an equality, by a key.
        template <class By>
        struct plain_fn {
            template <class A, class R>
            constexpr auto operator()(const A& xs, const R& ys) const -> decltype(By{}(std::equal_to<>{}, xs, ys))
            {
                return By{}(std::equal_to<>{}, xs, ys);
            }
        };

        template <class By>
        struct on_fn {
            template <class Key, class A, class R>
            constexpr auto operator()(Key&& key, const A& xs, const R& ys) const
                -> decltype(By{}(on_key<std::decay_t<Key>>{key}, xs, ys))
            {
                return By{}(on_key<std::decay_t<Key>>{std::forward<Key>(key)}, xs, ys);
            }
        };

    } // namespace detail::sets

    /// \brief `difference(xs, ys)`: every element of the array `xs` not equal to one of `ys` (any range), in order,
    /// repeats in `xs` kept (Haskell's list difference, lodash's `difference`; `without` with the values as `ys`).
    /// \ingroup core
    inline constexpr detail::sets::plain_fn<detail::sets::difference_by_fn> difference{};
    /// \brief `difference_by(eq, xs, ys)`: `difference` with `eq(x, y)` as the equality (lodash's `differenceWith`).
    /// \ingroup core
    inline constexpr detail::sets::difference_by_fn difference_by{};
    /// \brief `difference_on(key, xs, ys)`: `difference` comparing `key(x) == key(y)` (lodash's `differenceBy`).
    /// \ingroup core
    inline constexpr detail::sets::on_fn<detail::sets::difference_by_fn> difference_on{};

    /// \brief `intersection(xs, ys)`: each distinct element of the array `xs` that is equal to one of `ys` (any
    /// range), first occurrences, in order (lodash's `intersection`).
    /// \ingroup core
    inline constexpr detail::sets::plain_fn<detail::sets::intersection_by_fn> intersection{};
    /// \brief `intersection_by(eq, xs, ys)`: `intersection` with `eq(x, y)` as the equality (lodash's `intersectionWith`).
    /// \ingroup core
    inline constexpr detail::sets::intersection_by_fn intersection_by{};
    /// \brief `intersection_on(key, xs, ys)`: `intersection` comparing `key(x) == key(y)` (lodash's `intersectionBy`).
    /// \ingroup core
    inline constexpr detail::sets::on_fn<detail::sets::intersection_by_fn> intersection_on{};

    /// \brief `union_of(xs, ys)`: each distinct element of the arrays `xs` then `ys`, first occurrences, in order, in an
    /// `inplace_vector<T, N + M>` (lodash's `union`).
    /// \ingroup core
    inline constexpr detail::sets::plain_fn<detail::sets::union_by_fn> union_of{};
    /// \brief `union_by(eq, xs, ys)`: `union_of` with `eq(x, y)` as the equality (lodash's `unionWith`).
    /// \ingroup core
    inline constexpr detail::sets::union_by_fn union_by{};
    /// \brief `union_on(key, xs, ys)`: `union_of` comparing `key(x) == key(y)` (lodash's `unionBy`).
    /// \ingroup core
    inline constexpr detail::sets::on_fn<detail::sets::union_by_fn> union_on{};

    /// \brief `symmetric_difference(xs, ys)`: each distinct element in exactly one of the arrays, those of `xs` first,
    /// in order (lodash's `xor`).
    /// \ingroup core
    inline constexpr detail::sets::plain_fn<detail::sets::symmetric_difference_by_fn> symmetric_difference{};
    /// \brief `symmetric_difference_by(eq, xs, ys)`: `symmetric_difference` with `eq(x, y)` as the equality (lodash's `xorWith`).
    /// \ingroup core
    inline constexpr detail::sets::symmetric_difference_by_fn symmetric_difference_by{};
    /// \brief `symmetric_difference_on(key, xs, ys)`: `symmetric_difference` comparing `key(x) == key(y)` (lodash's `xorBy`).
    /// \ingroup core
    inline constexpr detail::sets::on_fn<detail::sets::symmetric_difference_by_fn> symmetric_difference_on{};

} // namespace snicholls::fn

#endif /* snicholls_core_functional_sets_hpp */
