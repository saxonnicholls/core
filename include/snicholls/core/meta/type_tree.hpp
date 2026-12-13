//
//  type_tree.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief A tree whose shape is a list of types: `tree_schema`, `tree_of`, `tree_chain`, `tree_shape` and `node_id`.
/// \ingroup core
///
/// **Overview.** Many things a program holds are trees whose levels are different types: a portfolio, its
/// currencies, the securities in each, the options on each security; a vehicle, its stages, their boards, their
/// sensors. This header is the shape of such a tree and nothing else. Each kind of node is named once, with the
/// kind it hangs from, and everything that follows from that is a type or a constant: what a kind's parent is, how
/// deep it is, which kinds hang from it, which are leaves, the line from a kind to its root.
///
/// The shape is written three ways that mean the same:
///
/// \snippet meta/type_tree_demo.cpp shape
///
/// A kind that is its own parent is a root, so every kind has a parent. `tree_shape<Schema>` then answers, at
/// compile time:
///
/// \snippet meta/type_tree_demo.cpp facts
///
/// There is no storage here and no node: a container that holds such a tree (ts-moveables' `concurrent_tree`) keeps
/// its nodes as it likes and names one by a `node_id<Kind>`, a number that carries its kind in its type.
///
/// **Relationships.** `meta/type_list.hpp` (the lists this returns, and their algorithms);
/// `finance/instruments.hpp` (a schema of financial instruments). Group: \ref core.
///
/// **Guarantees.** Types and constants only: no code runs. A schema that names a kind twice, or a parent that is
/// not one of its kinds, does not compile. `node_id` is four bytes, trivially copyable, and of a different type for
/// each kind.
///
/// **Errors.** None at run time.
///
/// **Performance.** No run-time footprint. The facts are found by pack expansion and by recursion on the depth of
/// the tree, not on the number of kinds.
///
/// **Tests and demos.** `tests/meta/type_tree_test.cpp`, `demos/meta/type_tree_demo.cpp`.
///
/// **Dependencies.** `meta/type_list.hpp`; `<algorithm>`, `<cstddef>`, `<cstdint>`, `<tuple>`, `<type_traits>`.
///
/// **Known issues.** A kind has one parent kind: a schema is a tree (or several), not a graph.
///
/// **Status.** New in 0.31.0.

#ifndef snicholls_core_meta_type_tree_hpp
#define snicholls_core_meta_type_tree_hpp

#include <snicholls/core/meta/type_list.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>

namespace snicholls::meta {

    /// \brief One relation of a schema: nodes of kind `Child` hang from nodes of kind `Parent`.
    /// \ingroup core
    /// \tparam Child  The kind that hangs.
    /// \tparam Parent The kind it hangs from. `child_of<T, T>` makes `T` a root.
    template <typename Child, typename Parent>
    struct child_of {};

    /// \brief The shape of a tree, relation by relation: `tree_schema<child_of<Child, Parent>...>`.
    /// \ingroup core
    /// \tparam Relations Each a `child_of`, one for every kind.
    template <typename... Relations>
    struct tree_schema {};

    /// \brief A kind with the kinds that hang from it, for `tree_of`: `node<stock, option, warrant>`.
    /// \ingroup core
    /// \tparam Kind     The kind.
    /// \tparam Children Each a kind, or a `node` of a kind and its own children.
    template <typename Kind, typename... Children>
    struct node {};

    namespace detail {

        template <typename... Schemas>
        struct tree_join;
        template <typename... R>
        struct tree_join<tree_schema<R...>> : std::type_identity<tree_schema<R...>> {};
        template <typename... A, typename... B, typename... Rest>
        struct tree_join<tree_schema<A...>, tree_schema<B...>, Rest...> : tree_join<tree_schema<A..., B...>, Rest...> {};

        template <typename Parent, typename Child>
        struct tree_under : std::type_identity<tree_schema<child_of<Child, Parent>>> {};
        template <typename Parent, typename Kind, typename... Children>
        struct tree_under<Parent, node<Kind, Children...>>
            : tree_join<tree_schema<child_of<Kind, Parent>>, typename tree_under<Kind, Children>::type...> {};

        template <typename... Kinds>
        struct tree_line;
        template <typename Root>
        struct tree_line<Root> : std::type_identity<node<Root>> {};
        template <typename First, typename... Rest>
            requires(sizeof...(Rest) != 0)
        struct tree_line<First, Rest...> : std::type_identity<node<First, typename tree_line<Rest...>::type>> {};

        template <typename Nested>
        struct tree_rooted;
        template <typename Root, typename... Children>
        struct tree_rooted<node<Root, Children...>>
            : tree_join<tree_schema<child_of<Root, Root>>, typename tree_under<Root, Children>::type...> {};

        template <typename... Relations>
        struct tree_relations : Relations... {};
        template <typename Child, typename Parent>
        std::type_identity<Parent> tree_parent_probe(const child_of<Child, Parent>&);

    } // namespace detail

    /// \brief A schema written as the tree is drawn: `tree_of<Root, node<Kind, Children...>, Leaf, ...>`.
    /// \ingroup core
    /// \tparam Root     The root kind.
    /// \tparam Children What hangs from the root: each a kind, or a `node` of a kind and its children.
    template <typename Root, typename... Children>
    using tree_of = typename detail::tree_rooted<node<Root, Children...>>::type;

    /// \brief A schema that is one line of descent: `tree_chain<grandparent, parent, child>`.
    /// \ingroup core
    /// \tparam Kinds The kinds, the root first; at least one.
    template <typename... Kinds>
    using tree_chain = typename detail::tree_rooted<typename detail::tree_line<Kinds...>::type>::type;

    /// \brief A node of a tree of types: a number, with the node's kind in its type.
    /// \ingroup core
    /// \tparam Kind The node's kind. A `node_id<stock>` cannot be passed where a `node_id<option>` is wanted.
    template <typename Kind>
    struct node_id {
        /// \brief The number no node has: a default `node_id` names nothing.
        static constexpr std::uint32_t none = 0xffffffffu;

        std::uint32_t slot = none;   ///< Which node of its kind: what the container that made it says it is.

        /// \brief Whether this names a node.
        /// \return `false` for a default-constructed id.
        [[nodiscard]] constexpr explicit operator bool() const noexcept { return slot != none; }

        /// \brief Two ids of one kind are equal when they name the same node.
        /// \return Whether the two slots are equal.
        [[nodiscard]] friend constexpr bool operator==(node_id, node_id) noexcept = default;
    };

    /// \brief Everything that follows from a schema, as types and constants. Only the specialisation for a
    ///        `tree_schema` is defined.
    /// \ingroup core
    /// \tparam Schema A `tree_schema`, or what `tree_of` or `tree_chain` give.
    template <typename Schema>
    struct tree_shape;

    /// \brief The facts of one schema.
    /// \ingroup core
    /// \tparam Kinds   The kinds, in the order the schema names them.
    /// \tparam Parents The parent of each.
    template <typename... Kinds, typename... Parents>
    struct tree_shape<tree_schema<child_of<Kinds, Parents>...>> {
    private:
        using relations = detail::tree_relations<child_of<Kinds, Parents>...>;

        template <typename Kind>
        using above = typename decltype(detail::tree_parent_probe<Kind>(std::declval<relations>()))::type;

        template <typename Kind>
        static constexpr std::size_t depth_of() noexcept
        {
            if constexpr (std::is_same_v<above<Kind>, Kind>)
                return 0;
            else
                return 1 + depth_of<above<Kind>>();
        }
        template <typename Kind, typename Ancestor>
        static constexpr bool descends() noexcept
        {
            if constexpr (std::is_same_v<Kind, Ancestor>)
                return true;
            else if constexpr (std::is_same_v<above<Kind>, Kind>)
                return false;
            else
                return descends<above<Kind>, Ancestor>();
        }
        template <typename Kind, typename = void>
        struct path_of {
            using type = push_back_t<typename path_of<above<Kind>>::type, Kind>;
        };
        template <typename Kind>
        struct path_of<Kind, std::enable_if_t<std::is_same_v<above<Kind>, Kind>>> {
            using type = type_list<Kind>;
        };

    public:
        /// \brief The schema itself.
        using schema = tree_schema<child_of<Kinds, Parents>...>;
        /// \brief Every kind, in the order the schema names them.
        using kinds = type_list<Kinds...>;
        /// \brief How many kinds.
        static constexpr std::size_t kind_count = sizeof...(Kinds);

        /// \brief Whether `Kind` is one of the schema's kinds.
        /// \tparam Kind Any type.
        template <typename Kind>
        static constexpr bool has_kind = (std::is_same_v<Kind, Kinds> || ...);

        /// \brief The kind that `Kind` hangs from; itself for a root.
        /// \tparam Kind A kind of the schema.
        template <typename Kind>
        using parent_t = above<Kind>;

        /// \brief Whether `Kind` is a root: its own parent.
        /// \tparam Kind A kind of the schema.
        template <typename Kind>
        static constexpr bool is_root = std::is_same_v<above<Kind>, Kind>;

        /// \brief Whether nodes of kind `Child` hang from nodes of kind `Parent`. A root is not its own child.
        /// \tparam Child  A kind of the schema.
        /// \tparam Parent A kind of the schema.
        template <typename Child, typename Parent>
        static constexpr bool is_child_kind = !std::is_same_v<Child, Parent> && std::is_same_v<above<Child>, Parent>;

        /// \brief A kind's place in the schema, from 0.
        /// \tparam Kind A kind of the schema.
        template <typename Kind>
        static constexpr std::size_t index_of = index_of_v<kinds, Kind>;

        /// \brief How far a kind is from its root: 0 for a root.
        /// \tparam Kind A kind of the schema.
        template <typename Kind>
        static constexpr std::size_t depth = depth_of<Kind>();

        /// \brief The longest line of descent, in relations: 0 for a schema of roots only.
        static constexpr std::size_t height = std::max({depth_of<Kinds>()...});

        /// \brief How many kinds hang from `Kind`.
        /// \tparam Kind A kind of the schema.
        template <typename Kind>
        static constexpr std::size_t child_kind_count = (std::size_t{0} + ... + (is_child_kind<Kinds, Kind> ? 1 : 0));

        /// \brief Whether no kind hangs from `Kind`.
        /// \tparam Kind A kind of the schema.
        template <typename Kind>
        static constexpr bool is_leaf_kind = child_kind_count<Kind> == 0;

        /// \brief How many kinds are roots.
        static constexpr std::size_t root_kind_count = (std::size_t{0} + ... + (is_root<Kinds> ? 1 : 0));
        /// \brief How many kinds have no kind hanging from them.
        static constexpr std::size_t leaf_kind_count = (std::size_t{0} + ... + (is_leaf_kind<Kinds> ? 1 : 0));

        /// \brief Whether `Kind` is `Ancestor`, or hangs from it at any depth.
        /// \tparam Kind     A kind of the schema.
        /// \tparam Ancestor A kind of the schema.
        template <typename Kind, typename Ancestor>
        static constexpr bool descends_from = descends<Kind, Ancestor>();

        /// \brief A predicate for `type_list`'s algorithms: the kinds that hang from `Kind`.
        /// \tparam Kind A kind of the schema.
        template <typename Kind>
        struct hangs_from {
            /// \brief True for a kind that hangs from `Kind`.
            /// \tparam Child A kind of the schema.
            template <typename Child>
            struct test : std::bool_constant<is_child_kind<Child, Kind>> {};
        };
        /// \brief A predicate for `type_list`'s algorithms: true for a kind nothing hangs from.
        /// \tparam Kind A kind of the schema.
        template <typename Kind>
        struct leaf_test : std::bool_constant<is_leaf_kind<Kind>> {};
        /// \brief A predicate for `type_list`'s algorithms: true for a root.
        /// \tparam Kind A kind of the schema.
        template <typename Kind>
        struct root_test : std::bool_constant<is_root<Kind>> {};

        /// \brief The kinds that hang from `Kind`, as a `type_list`, in the schema's order.
        /// \tparam Kind A kind of the schema.
        template <typename Kind>
        using children_t = filter_t<kinds, hangs_from<Kind>::template test>;
        /// \brief The kinds nothing hangs from, as a `type_list`.
        using leaf_kinds = filter_t<kinds, leaf_test>;
        /// \brief The roots, as a `type_list`.
        using root_kinds = filter_t<kinds, root_test>;

        /// \brief A kind with what it hangs from, the root first, as a `type_list`.
        /// \tparam Kind A kind of the schema.
        template <typename Kind>
        using path_t = typename path_of<Kind>::type;
        /// \brief The same from the kind to its root.
        /// \tparam Kind A kind of the schema.
        template <typename Kind>
        using trace_t = reverse_t<path_t<Kind>>;
        /// \brief `path_t` as a `std::tuple` of the kinds: a row for each level, the root's first.
        /// \tparam Kind A kind of the schema.
        template <typename Kind>
        using path_tuple_t = rename_t<path_t<Kind>, std::tuple>;
        /// \brief `trace_t` as a `std::tuple` of the kinds.
        /// \tparam Kind A kind of the schema.
        template <typename Kind>
        using trace_tuple_t = rename_t<trace_t<Kind>, std::tuple>;

        /// \brief Calls `f(std::type_identity<Kind>{})` for every kind, in the schema's order.
        /// \tparam F A callable taking a `std::type_identity` of any kind (a generic lambda).
        /// \param f The callable.
        template <typename F>
        static constexpr void for_each_kind(F&& f)
        {
            (f(std::type_identity<Kinds>{}), ...);
        }

        static_assert((has_kind<Parents> && ...), "snicholls::meta::tree_shape: a parent is not a kind of this schema");
    };

} // namespace snicholls::meta

#endif // snicholls_core_meta_type_tree_hpp
