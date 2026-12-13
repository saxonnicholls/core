//
//  json_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/interfaces/json.hpp>: the adapter forwards, children are copies, values of two models meet,
//

//  any_json_value is a model and passes the kit.

#include <snicholls/core/interfaces/json.hpp>

#include <snicholls/core/interfaces/json_conformance.hpp>

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <type_traits>

namespace {

using namespace snicholls;

static_assert(std::is_abstract_v<json_value_interface> && std::has_virtual_destructor_v<json_value_interface>);
static_assert(std::is_base_of_v<json_value_interface, json_value_adapter<basic_json_value>>);
static_assert(json_value<any_json_value> && std::is_nothrow_move_constructible_v<any_json_value>);

// A second model, to show two models meeting: the reference under another name
struct other_model : basic_json_value {
    using basic_json_value::basic_json_value;
    other_model() = default;
    other_model(basic_json_value v) : basic_json_value(std::move(v)) {}   // NOLINT(google-explicit-constructor)
    static other_model parse(const std::string& text) { return other_model(basic_json_value::parse(text)); }
    static other_model object() { return other_model(basic_json_value::object()); }
    static other_model array() { return other_model(basic_json_value::array()); }
};
static_assert(json_value<other_model>);

TEST(InterfacesJson, TheAdapterForwardsToItsModel)
{
    const std::unique_ptr<json_value_interface> j =
        std::make_unique<json_value_adapter<basic_json_value>>(basic_json_value::parse(R"({"n":-3,"u":7,"f":2.5,"s":"x","b":true,"list":[1,2]})"));
    EXPECT_EQ(j->kind(), json_kind::object);
    EXPECT_EQ(j->size(), std::size_t{6});
    EXPECT_TRUE(j->contains("n"));
    EXPECT_FALSE(j->contains("z"));
    EXPECT_EQ(j->member("n")->as_integer(), -3);
    EXPECT_EQ(j->member("u")->as_unsigned(), std::uint64_t{7});
    EXPECT_EQ(j->member("f")->as_floating(), 2.5);
    EXPECT_EQ(j->member("s")->as_string(), "x");
    EXPECT_TRUE(j->member("b")->as_boolean());
    EXPECT_EQ(j->member("list")->element(1)->as_unsigned(), std::uint64_t{2});
    EXPECT_EQ(j->member("list")->kind(), json_kind::array);
    EXPECT_EQ(j->dump(), R"({"n":-3,"u":7,"f":2.5,"s":"x","b":true,"list":[1,2]})");
    EXPECT_THROW((void)j->member("z"), std::exception);
    EXPECT_THROW((void)j->member("list")->element(9), std::exception);
    EXPECT_THROW((void)j->member("s")->as_integer(), std::exception);
}

TEST(InterfacesJson, AChildIsACopyAndACloneIsItsOwn)
{
    json_value_adapter<basic_json_value> j(basic_json_value::parse(R"({"list":[1]})"));
    const auto list = j.member("list");
    list->append(json_value_adapter<basic_json_value>(basic_json_value(2)));
    EXPECT_EQ(list->dump(), "[1,2]");
    EXPECT_EQ(j.dump(), R"({"list":[1]})");                                          // the parent did not change
    const auto copy = j.clone();
    copy->set("more", *list);
    EXPECT_EQ(copy->dump(), R"({"list":[1],"more":[1,2]})");
    EXPECT_EQ(j.dump(), R"({"list":[1]})");
    EXPECT_EQ(j.value().at("list").size(), std::size_t{1});
}

TEST(InterfacesJson, ValuesOfTwoModelsMeetThroughTheirText)
{
    json_value_adapter<other_model> mine(other_model::object());
    const json_value_adapter<basic_json_value> theirs(basic_json_value::parse(R"({"k":[1.5,null,"s"]})"));
    mine.set("from the other", theirs);
    EXPECT_EQ(mine.dump(), R"({"from the other":{"k":[1.5,null,"s"]}})");
    EXPECT_EQ(mine.value().at("from the other").at("k").at(0).get<double>(), 1.5);
}

TEST(InterfacesJson, AnyJsonValueHoldsAnyModelAndIsOne)
{
    any_json_value j = any_json_value::of(other_model::parse(R"({"k":[1,2]})"));
    j["mine"] = any_json_value::parse("[true]");
    j["n"] = 5;
    EXPECT_EQ(j.dump(), R"({"k":[1,2],"mine":[true],"n":5})");
    EXPECT_EQ(j.at("k").at(1).get<std::uint64_t>(), std::uint64_t{2});
    EXPECT_TRUE(dynamic_cast<const json_value_adapter<other_model>*>(&j.get()) != nullptr);

    any_json_value copy = j;                                                          // a deep copy
    copy["n"] = 6;
    EXPECT_EQ(j.at("n").get<std::uint64_t>(), std::uint64_t{5});
    EXPECT_NE(copy, j);
    EXPECT_EQ(any_json_value::parse("[1,2]"), any_json_value::of(other_model::parse(" [1, 2] ")));     // across models

    any_json_value empty;
    EXPECT_TRUE(empty.is_null());
    any_json_value moved = std::move(j);
    EXPECT_TRUE(moved.is_object());
    std::size_t n = 0;
    for (const any_json_value element : moved.at("k"))
        n += element.get<std::uint64_t>();
    EXPECT_EQ(n, std::size_t{3});
}

TEST(InterfacesJson, AnyJsonValuePassesTheKit)
{
    for (const std::string& failure : check_json_value<any_json_value>())
        ADD_FAILURE() << failure;
}

} // namespace
