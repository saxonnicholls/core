//
//  json_twin_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/interfaces/json_twin.hpp>: core's bindings, the kit over every bound model, a false claim
//  caught and named, and the choices recorded for the standard requests.
//

#include <snicholls/core/interfaces/json_twin.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

using namespace snicholls;

// A second model, the reference under another name, claiming what it does not do
struct boastful : basic_json_value {
    using basic_json_value::basic_json_value;
    boastful() = default;
    boastful(basic_json_value v) : basic_json_value(std::move(v)) {}   // NOLINT(google-explicit-constructor)
    static boastful object() { return boastful(basic_json_value::object()); }
    static boastful array() { return boastful(basic_json_value::array()); }
    static boastful parse(const std::string& text) { return boastful(basic_json_value::parse(text)); }
};
} // namespace

template <>
struct snicholls::json_model_selection<boastful> {
    static constexpr twin_selection<json_capability> value{.provides = {json_capability::keeps_member_order, json_capability::deep_nesting}, .rank = 1};
};

namespace {

using with_boastful = twin_bindings<json_value_interface, named<"core", json_value_adapter<basic_json_value>>, named<"boastful", json_value_adapter<boastful>>>;

static_assert(core_json_bindings::interface_name == "json_value" && core_json_bindings::default_name == "core" && core_json_bindings::count == 1);
static_assert(twin_selection_of<json_value_adapter<basic_json_value>, json_capability>().provides.contains(json_capability::compile_time_parse));

// The choices for the standard requests, recorded: binding a model that changes one is a reviewed difference
static_assert(std::is_same_v<twin_selected_t<core_json_bindings, twin_request<json_capability>{}>, json_value_adapter<basic_json_value>>);
static_assert(std::is_same_v<twin_selected_t<core_json_bindings, twin_request<json_capability>{.needs = {json_capability::keeps_member_order}}>,
                             json_value_adapter<basic_json_value>>);
static_assert(twin_select<core_json_bindings>({.needs = {json_capability::deep_nesting}}).is_err());
static_assert(twin_select<core_json_bindings>({.needs = {json_capability::sorts_members}}).is_err());

TEST(InterfacesJsonTwin, EveryCoreModelConforms)
{
    for (const std::string& failure : check_json_twins<core_json_bindings>())
        ADD_FAILURE() << failure;
}

TEST(InterfacesJsonTwin, AFalseClaimIsCaughtAndNamed)
{
    const auto fail = check_json_twins<with_boastful>();
    ASSERT_FALSE(fail.empty());
    for (const std::string& line : fail)
        EXPECT_EQ(line.rfind("boastful: ", 0), 0u) << line;   // only the boastful model fails
    EXPECT_TRUE(std::any_of(fail.begin(), fail.end(), [](const std::string& f) { return f == "boastful: model: claims deep_nesting, which does not hold"; }));
    EXPECT_TRUE(std::any_of(fail.begin(), fail.end(), [](const std::string& f) { return f == "boastful: interface: claims deep_nesting, which does not hold"; }));
}

TEST(InterfacesJsonTwin, AModelIsMadeByNameAndMakesItsOwnValues)
{
    using table = twin_table<with_boastful>;
    auto made = table::make<"json_value">("boastful");
    ASSERT_TRUE(made.is_ok());
    const any_json_value prototype(std::move(made).unwrap_unchecked());
    EXPECT_TRUE(prototype.is_null());
    const any_json_value value = prototype.parse_like(R"({"b":1,"a":[true]})");
    EXPECT_NE(dynamic_cast<const json_value_adapter<boastful>*>(&value.get()), nullptr);
    EXPECT_EQ(value.dump(), R"({"b":1,"a":[true]})");
    EXPECT_EQ(twin_select<with_boastful>({.needs = {json_capability::deep_nesting}}).unwrap_unchecked().second, "boastful");   // the claim, as declared
}

} // namespace
