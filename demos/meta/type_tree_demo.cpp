//
//  type_tree_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/meta/type_tree.hpp>: a portfolio's shape written three ways, and what the compiler then
//  knows about it. Exits non-zero if any figure is not the one documented.
//

#include <snicholls/core/meta/type_tree.hpp>

#include <snicholls/core/meta/type_name.hpp>

#include <cstddef>
#include <cstdio>
#include <string>
#include <string_view>
#include <type_traits>

namespace {

using namespace snicholls::meta;

struct portfolio {};
struct currency {};
struct stock {};
struct option {};
struct warrant {};
struct cash {};

//! [shape]
// As it is drawn: a kind with children is node<Kind, Children...>
using drawn = tree_of<portfolio, node<currency, cash, node<stock, option, warrant>>>;

// Relation by relation: a root is its own parent
using listed = tree_schema<child_of<portfolio, portfolio>, child_of<currency, portfolio>, child_of<cash, currency>,
                           child_of<stock, currency>, child_of<option, stock>, child_of<warrant, stock>>;
static_assert(std::is_same_v<drawn, listed>);

// A single line of descent
static_assert(std::is_same_v<tree_chain<portfolio, currency, stock>, tree_of<portfolio, node<currency, stock>>>);
//! [shape]

//! [facts]
using shape = tree_shape<drawn>;

static_assert(std::is_same_v<shape::parent_t<option>, stock>);                  // what a kind hangs from
static_assert(shape::is_root<portfolio> && shape::depth<warrant> == 3 && shape::height == 3);
static_assert(std::is_same_v<shape::children_t<stock>, type_list<option, warrant>>);
static_assert(std::is_same_v<shape::leaf_kinds, type_list<cash, option, warrant>>);
static_assert(shape::descends_from<option, currency> && !shape::descends_from<cash, stock>);
static_assert(std::is_same_v<shape::path_t<option>, type_list<portfolio, currency, stock, option>>);

// A container of such a tree names a node by its kind and a number: a stock is not an option
constexpr node_id<stock> third_stock{2};
static_assert(third_stock && !node_id<option>{} && !std::is_convertible_v<node_id<stock>, node_id<option>>);
//! [facts]

std::string short_name(std::string_view full)
{
    const std::size_t at = full.rfind(':');
    return std::string(at == std::string_view::npos ? full : full.substr(at + 1));
}

} // namespace

int main()
{
    std::printf("snicholls-core type tree demo\n");
    std::size_t kinds = 0, depths = 0;
    shape::for_each_kind([&]<typename Kind>(std::type_identity<Kind>) {
        std::printf("  %*s%s%s\n", int(shape::depth<Kind> * 2), "", short_name(snicholls::type_name<Kind>()).c_str(),
                    shape::is_leaf_kind<Kind> ? "" : ":");
        ++kinds;
        depths += shape::depth<Kind>;
    });
    std::printf("  %zu kinds, %zu of them leaves, %zu levels\n", shape::kind_count, shape::leaf_kind_count, shape::height + 1);
    const bool ok = kinds == 6 && depths == 0 + 1 + 2 + 2 + 3 + 3 && shape::leaf_kind_count == 3 && third_stock.slot == 2;
    std::printf(ok ? "type tree demo: ok\n" : "type tree demo: FAILED\n");
    return ok ? 0 : 1;
}
