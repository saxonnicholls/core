//
//  type_tree_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/meta/type_tree.hpp>: the three ways to write a schema give one schema; every fact of a
//  shape, for a chain, a branching tree, a single kind and two roots; node_id.
//

#include <snicholls/core/meta/type_tree.hpp>

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>

namespace {

using namespace snicholls::meta;

struct book {};
struct index {};
struct currency {};
struct stock {};
struct option {};
struct warrant {};

// ---- one schema, three ways -----------------------------------------------------------------------------------------
using by_relation = tree_schema<child_of<book, book>, child_of<currency, book>, child_of<stock, currency>, child_of<option, stock>>;
static_assert(std::is_same_v<tree_chain<book, currency, stock, option>, by_relation>);
static_assert(std::is_same_v<tree_of<book, node<currency, node<stock, option>>>, by_relation>);
static_assert(std::is_same_v<tree_chain<book>, tree_schema<child_of<book, book>>>);
static_assert(std::is_same_v<tree_of<book>, tree_chain<book>>);

// A branching tree: the children of a node in the order they are written, each before its own children
using branching_schema = tree_of<book, index, node<currency, node<stock, option, warrant>>>;
static_assert(std::is_same_v<branching_schema, tree_schema<child_of<book, book>, child_of<index, book>, child_of<currency, book>,
                                                           child_of<stock, currency>, child_of<option, stock>, child_of<warrant, stock>>>);

// ---- the facts ------------------------------------------------------------------------------------------------------
using shape = tree_shape<branching_schema>;
static_assert(std::is_same_v<shape::schema, branching_schema>);
static_assert(std::is_same_v<shape::kinds, type_list<book, index, currency, stock, option, warrant>>);
static_assert(shape::kind_count == 6 && shape::root_kind_count == 1 && shape::leaf_kind_count == 3 && shape::height == 3);
static_assert(shape::has_kind<stock> && !shape::has_kind<int>);

static_assert(std::is_same_v<shape::parent_t<book>, book> && std::is_same_v<shape::parent_t<option>, stock>);
static_assert(std::is_same_v<shape::parent_t<index>, book> && std::is_same_v<shape::parent_t<stock>, currency>);
static_assert(shape::is_root<book> && !shape::is_root<currency>);
static_assert(shape::is_child_kind<stock, currency> && !shape::is_child_kind<stock, book> && !shape::is_child_kind<book, book>);

static_assert(shape::index_of<book> == 0 && shape::index_of<currency> == 2 && shape::index_of<warrant> == 5);
static_assert(shape::depth<book> == 0 && shape::depth<index> == 1 && shape::depth<stock> == 2 && shape::depth<warrant> == 3);
static_assert(shape::child_kind_count<book> == 2 && shape::child_kind_count<stock> == 2 && shape::child_kind_count<option> == 0);
static_assert(shape::is_leaf_kind<index> && shape::is_leaf_kind<option> && !shape::is_leaf_kind<stock>);

static_assert(shape::descends_from<option, option> && shape::descends_from<option, currency> && shape::descends_from<option, book>);
static_assert(!shape::descends_from<currency, option> && !shape::descends_from<index, currency> && !shape::descends_from<option, index>);

static_assert(std::is_same_v<shape::children_t<book>, type_list<index, currency>>);
static_assert(std::is_same_v<shape::children_t<stock>, type_list<option, warrant>>);
static_assert(std::is_same_v<shape::children_t<option>, type_list<>>);
static_assert(std::is_same_v<shape::leaf_kinds, type_list<index, option, warrant>>);
static_assert(std::is_same_v<shape::root_kinds, type_list<book>>);

static_assert(std::is_same_v<shape::path_t<book>, type_list<book>>);
static_assert(std::is_same_v<shape::path_t<warrant>, type_list<book, currency, stock, warrant>>);
static_assert(std::is_same_v<shape::trace_t<warrant>, type_list<warrant, stock, currency, book>>);
static_assert(std::is_same_v<shape::path_tuple_t<stock>, std::tuple<book, currency, stock>>);
static_assert(std::is_same_v<shape::trace_tuple_t<stock>, std::tuple<stock, currency, book>>);

// for_each_kind, at compile time: the depths, in the schema's order
static_assert([] {
    std::size_t sum = 0, n = 0;
    shape::for_each_kind([&]<typename Kind>(std::type_identity<Kind>) {
        sum += shape::depth<Kind>;
        ++n;
    });
    return sum == 0 + 1 + 1 + 2 + 3 + 3 && n == 6;
}());

// One kind; and two roots in one schema (a forest)
using lone = tree_shape<tree_chain<book>>;
static_assert(lone::kind_count == 1 && lone::height == 0 && lone::is_root<book> && lone::is_leaf_kind<book> && lone::leaf_kind_count == 1);
using forest = tree_shape<tree_schema<child_of<book, book>, child_of<stock, book>, child_of<index, index>>>;
static_assert(forest::root_kind_count == 2 && std::is_same_v<forest::root_kinds, type_list<book, index>>);
static_assert(forest::height == 1 && !forest::descends_from<stock, index> && forest::is_leaf_kind<index>);

// ---- node_id --------------------------------------------------------------------------------------------------------
static_assert(sizeof(node_id<stock>) == 4 && std::is_trivially_copyable_v<node_id<stock>>);
static_assert(!std::is_same_v<node_id<stock>, node_id<option>> && !std::is_convertible_v<node_id<stock>, node_id<option>>);
static_assert(!node_id<stock>{} && node_id<stock>{0} && node_id<stock>{7} == node_id<stock>{7} && node_id<stock>{7} != node_id<stock>{8});
static_assert(node_id<stock>{}.slot == node_id<stock>::none && !std::is_convertible_v<node_id<stock>, bool>);

TEST(MetaTypeTree, ForEachKindVisitsEveryKindInOrder)
{
    std::size_t at = 0;
    bool in_order = true;
    shape::for_each_kind([&]<typename Kind>(std::type_identity<Kind>) { in_order = in_order && shape::index_of<Kind> == at++; });
    EXPECT_TRUE(in_order);
    EXPECT_EQ(at, shape::kind_count);
}

TEST(MetaTypeTree, ANodeIdNamesANodeOrNothing)
{
    node_id<stock> none;
    EXPECT_FALSE(none);
    const node_id<stock> third{2};
    EXPECT_TRUE(third);
    EXPECT_EQ(third.slot, std::uint32_t{2});
    none = third;
    EXPECT_EQ(none, third);
}

} // namespace
