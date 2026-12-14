//
//  json_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/interfaces/json.hpp>: the adapter forwards, children are copies, values of two models meet,
//  any_json_value is a model and passes the kit; behind the interface only core's errors cross and every read is
//  checked, whatever the model does through the concept.

#include <snicholls/core/interfaces/json.hpp>

#include <snicholls/core/interfaces/json_conformance.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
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

// A model that behaves as nlohmann does where the contract leaves it free: reads convert without complaint, and its
// own exceptions are not core's. Behind the interface it must behave as core does.
struct lenient : basic_json_value {
    using basic_json_value::basic_json_value;
    lenient() = default;
    lenient(basic_json_value v) : basic_json_value(std::move(v)) {}   // NOLINT(google-explicit-constructor)
    static lenient object() { return lenient(basic_json_value::object()); }
    static lenient array() { return lenient(basic_json_value::array()); }
    static lenient parse(const std::string& text)
    {
        try {
            return lenient(basic_json_value::parse(text));
        } catch (const json_parse_error&) {
            throw std::logic_error("lenient: parse error");   // not core's type
        }
    }
    template <typename T>
    T get() const
    {
        if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, bool>) {
            if (!(std::is_same_v<T, bool> ? is_boolean() : is_string()))
                throw std::domain_error("lenient: type error");   // not core's type
            return basic_json_value::get<T>();
        } else {   // any number to any number, silently, as nlohmann does
            if (is_number_unsigned())
                return static_cast<T>(basic_json_value::get<std::uint64_t>());
            if (is_number_integer())
                return static_cast<T>(basic_json_value::get<std::int64_t>());
            if (is_number_float())
                return static_cast<T>(basic_json_value::get<double>());
            throw std::domain_error("lenient: type error");
        }
    }
};
static_assert(json_value<lenient>);

TEST(InterfacesJson, TheModelItselfConvertsSilentlyThroughTheConcept)
{
    EXPECT_EQ(lenient::parse("18446744073709551615").get<std::int64_t>(), -1);   // by design: the concept leaves it free
    EXPECT_EQ(lenient::parse("2.7").get<std::int64_t>(), 2);
    EXPECT_THROW((void)lenient::parse("[1,"), std::logic_error);
}

TEST(InterfacesJson, BehindTheInterfaceOnlyCoresErrorsAndCheckedReads)
{
    const json_value_adapter<lenient> big(lenient::parse("18446744073709551615"));
    EXPECT_THROW((void)big.as_integer(), json_access_error);
    EXPECT_EQ(big.as_unsigned(), 18446744073709551615ull);
    EXPECT_THROW((void)json_value_adapter<lenient>(lenient::parse("2.7")).as_integer(), json_access_error);
    EXPECT_THROW((void)json_value_adapter<lenient>(lenient::parse("-1")).as_unsigned(), json_access_error);
    EXPECT_EQ(json_value_adapter<lenient>(lenient(std::int64_t{5})).as_unsigned(), std::uint64_t{5});   // a signed 5 fits
    EXPECT_THROW((void)json_value_adapter<lenient>(lenient::parse("1")).as_string(), json_access_error);
    EXPECT_THROW((void)json_value_adapter<lenient>(lenient::parse(R"("s")")).as_floating(), json_access_error);
    EXPECT_THROW((void)big.parse_same("[1,"), json_parse_error);
    EXPECT_THROW((void)big.member("a"), json_access_error);
    json_value_adapter<lenient> number(lenient::parse("1"));
    EXPECT_THROW(number.set("a", big), json_access_error);
    EXPECT_THROW(number.append(big), json_access_error);
    for (const std::string& failure : check_json_interface(any_json_value::of(lenient{})))   // the strict kit, through the interface
        ADD_FAILURE() << failure;
}

TEST(InterfacesJson, AValueTooDeepForAModelIsAConversionError)
{
    json_value_adapter<basic_json_value> core_value(basic_json_value::array());
    const auto foreign = std::make_unique<json_value_adapter<other_model>>(other_model::array());
    for (int i = 0; i < 300; ++i) {   // build 300 levels by hand: core will not read them
        auto wrapper = std::make_unique<json_value_adapter<other_model>>(other_model::array());
        wrapper->append(*foreign);
        foreign->value() = wrapper->value();
    }
    EXPECT_THROW(core_value.append(*foreign), json_conversion_error);
}

TEST(InterfacesJson, AModelReadsTextOfItsOwnKind)
{
    const any_json_value mine = any_json_value::of(other_model{});
    const any_json_value read = mine.parse_like(R"({"a":[1]})");
    EXPECT_NE(dynamic_cast<const json_value_adapter<other_model>*>(&read.get()), nullptr);
    EXPECT_EQ(read.dump(), R"({"a":[1]})");
    EXPECT_THROW((void)mine.parse_like("{"), json_parse_error);
}

TEST(InterfacesJson, TheTwinIsNamed)
{
    static_assert(json_value_interface::twin_name() == "json_value");
    static_assert(std::is_same_v<json_value_interface::capability, json_capability>);
    static_assert(std::is_same_v<json_value_adapter<lenient>::model_type, lenient>);
}

} // namespace
