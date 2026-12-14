//
//  json_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/concepts/json.hpp>, at compile time: what models the concept and what does not, the kinds,
//

//  and try_parse over a model with a try_parse of its own and one without.

#include <snicholls/core/concepts/json.hpp>

#include <snicholls/core/interfaces/json.hpp>
#include <snicholls/core/json/json_value.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {

using namespace snicholls;

static_assert(json_value<basic_json_value> && json_value<any_json_value>);
static_assert(!json_value<int> && !json_value<std::string> && !json_value<json_kind>);

// A model with one operation missing, and one with a wrong signature, are not models
struct no_dump : basic_json_value {
    using basic_json_value::basic_json_value;
    void dump() const = delete;
};
struct wrong_size : basic_json_value {
    using basic_json_value::basic_json_value;
    void size() const {}
};
static_assert(!json_value<no_dump> && !json_value<wrong_size>);

// A model whose parse throws and that has no try_parse of its own
struct throwing : basic_json_value {
    using basic_json_value::basic_json_value;
    throwing() = default;
    throwing(basic_json_value v) : basic_json_value(std::move(v)) {}   // NOLINT(google-explicit-constructor)
    static throwing parse(const std::string& text) { return throwing(basic_json_value::parse(text)); }
    static throwing object() { return throwing(basic_json_value::object()); }
    static throwing array() { return throwing(basic_json_value::array()); }
    static void try_parse(int) = delete;
};
static_assert(json_value<throwing>);

TEST(ConceptsJson, TheKindOfAnyModel)
{
    EXPECT_EQ(json_kind_of(basic_json_value()), json_kind::null);
    EXPECT_EQ(json_kind_of(basic_json_value(true)), json_kind::boolean);
    EXPECT_EQ(json_kind_of(basic_json_value(-1)), json_kind::integer);
    EXPECT_EQ(json_kind_of(basic_json_value(1u)), json_kind::unsigned_integer);
    EXPECT_EQ(json_kind_of(basic_json_value(1.5)), json_kind::floating);
    EXPECT_EQ(json_kind_of(basic_json_value("s")), json_kind::string);
    EXPECT_EQ(json_kind_of(basic_json_value::array()), json_kind::array);
    EXPECT_EQ(json_kind_of(any_json_value::object()), json_kind::object);
}

// A model holding a kind of its own, as nlohmann's binary: none of JSON's predicates holds for an object
struct own_kind : basic_json_value {
    using basic_json_value::basic_json_value;
    own_kind() = default;
    own_kind(basic_json_value v) : basic_json_value(std::move(v)) {}   // NOLINT(google-explicit-constructor)
    static own_kind object() { return own_kind(basic_json_value::object()); }
    static own_kind array() { return own_kind(basic_json_value::array()); }
    static own_kind parse(const std::string& text) { return own_kind(basic_json_value::parse(text)); }
    bool is_object() const { return false; }
};

TEST(ConceptsJson, AKindThatIsNotJsonIsRefused)
{
    EXPECT_THROW((void)json_kind_of(own_kind::object()), json_access_error);
    EXPECT_EQ(json_kind_of(own_kind::array()), json_kind::array);
}

TEST(ConceptsJson, TheContractsErrorsAreStandardExceptions)
{
    static_assert(std::is_base_of_v<std::runtime_error, json_parse_error> && std::is_base_of_v<std::out_of_range, json_access_error> &&
                  std::is_base_of_v<std::runtime_error, json_conversion_error>);
    const json_parse_error parse_error(json_error{json_errc::trailing_characters, 3});
    EXPECT_EQ(parse_error.error.offset, std::size_t{3});
    EXPECT_STREQ(json_conversion_error(std::string("too deep")).what(), "too deep");
    EXPECT_STREQ(json_access_error("missing").what(), "missing");
    static_assert(static_cast<int>(json_capability::compile_time_parse) < 64);
}

TEST(ConceptsJson, TryParseUsesTheModelsOwnOrCatchesWhatParseThrows)
{
    const auto own = try_parse<basic_json_value>("[1,]");
    ASSERT_TRUE(own.is_err());
    EXPECT_EQ(own.unwrap_err_unchecked(), (json_error{json_errc::unexpected_character, 3}));       // where and why
    EXPECT_EQ(try_parse<basic_json_value>("[1,2]").unwrap_unchecked().size(), std::size_t{2});

    const auto caught = try_parse<throwing>("[1,]");
    ASSERT_TRUE(caught.is_err());
    EXPECT_EQ(caught.unwrap_err_unchecked(), (json_error{json_errc::rejected, 0}));                // refused, no more known
    EXPECT_EQ(try_parse<throwing>("[1,2]").unwrap_unchecked().size(), std::size_t{2});
}

// A function written once, for any model
template <json_value J>
std::uint64_t total(const J& list)
{
    std::uint64_t sum = 0;
    for (auto it = list.begin(); it != list.end(); ++it)
        sum += J(*it).template get<std::uint64_t>();
    return sum;
}

TEST(ConceptsJson, OneFunctionTakesEveryModel)
{
    EXPECT_EQ(total(basic_json_value::parse("[1,2,3]")), std::uint64_t{6});
    EXPECT_EQ(total(any_json_value::parse("[1,2,3]")), std::uint64_t{6});
}

} // namespace
