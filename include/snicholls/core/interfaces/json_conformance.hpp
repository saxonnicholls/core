//
//  json_conformance.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The conformance kit of the JSON value contract: plain functions that drive any model and say what failed.
//

/// \file
/// \brief `check_json_value<J>()` and `check_json_interface(prototype)`: drive any model through the contract, directly
///        or behind the virtual interface, and list what failed; `check_json_claims` checks a model's capabilities.
/// \ingroup core
///
/// **Overview.** One function, no test framework. It reads and writes a fixed set of documents with the model and
/// checks each promise of `concepts/json.hpp`. An empty result is a model that conforms; otherwise each string names
/// one check that failed. One body runs both ways: `check_json_value<J>()` with the model's own static functions, and
/// `check_json_interface(prototype)` behind the virtual interface with whichever model `prototype` holds (a model
/// chosen at run time, made by name), where it is strict: only core's errors, and every read checked. The same kit
/// runs on core's `basic_json_value` and `any_json_value`, and from core-adapters 0.2.0 on `nlohmann::json` and
/// `nlohmann::ordered_json` (`check_json_twins`, `interfaces/json_twin.hpp`), so the models are held to one standard.
///
/// \snippet interfaces/json_conformance_demo.cpp kit
///
/// **What it checks.**
///
/// - text that is JSON is read, and written back byte for byte (documents whose members are already in sorted
///   order, so a model that sorts and one that keeps the order written agree);
/// - text that is not JSON is refused with an exception derived from `std::exception`: a trailing comma, a leading
///   zero, a bare word, a control character in a string, bytes that are not UTF-8, a lone surrogate, something
///   after the value, an empty text;
/// - the three kinds of number are kept apart, and the limits of 64 bits are read exactly;
/// - doubles are written in the shortest form that reads back, with `1.0` for one and `1e+20` beyond fixed notation;
/// - every escape is read, and `\u` pairs become one character;
/// - a name written twice keeps its last value;
/// - nesting 64 deep is read;
/// - `size`, `contains`, `at`, `get<T>` on a matching kind, and that `at` throws for what is not there;
/// - building: from scalars, `object()`, `array()`, `j[key] = v`, `push_back`, and that a built value equals the
///   same value read from text;
/// - `try_parse` gives the value or an error and does not throw;
/// - strict (`json_kit_options::core_errors`, always behind the interface): text that is not JSON is refused with
///   `json_parse_error`, a missing member or element with `json_access_error`, and so are reads of the wrong kind or out
///   of range (`uint64` max as `int64`, `-1` as unsigned, `2.7` as an integer), a member added to a number and an
///   element appended to an object.
///
/// `check_json_claims` checks each `json_capability` a model claims: the order an object's members are written in,
/// reading 1024 levels, parsing during constant evaluation.
///
/// **Relationships.** `concepts/json.hpp`, `interfaces/json.hpp`, `json/json_value.hpp`. Group: \ref core.
///
/// **Guarantees.** Returns; an exception thrown by the model where none is allowed is caught and reported.
///
/// **Errors.** None of its own.
///
/// **Performance.** Not applicable.
///
/// **Tests and demos.** `tests/interfaces/json_conformance_test.cpp`, `demos/interfaces/json_conformance_demo.cpp`.
///
/// **Dependencies.** `concepts/json.hpp`, `interfaces/json.hpp`, `json/json_value.hpp`, `result.hpp`,
/// `twin/twin_selection.hpp`; `<cstddef>`, `<cstdint>`, `<exception>`, `<string>`, `<string_view>`, `<type_traits>`,
/// `<utility>`, `<vector>`.
///
/// **Known issues.** A curated set, not the whole of JSONTestSuite: from core-adapters 0.2.0 its tests run that
/// against both models. Through the interface a value made from a C++ number takes the kind its text reads as.
///
/// **Status.** New in 0.32.0. One body for both paths, the strict mode, `check_json_interface` and the claims in 0.36.0.

#ifndef snicholls_core_interfaces_json_conformance_hpp
#define snicholls_core_interfaces_json_conformance_hpp

#include <snicholls/core/concepts/json.hpp>
#include <snicholls/core/interfaces/json.hpp>
#include <snicholls/core/json/json_value.hpp>
#include <snicholls/core/result.hpp>
#include <snicholls/core/twin/twin_selection.hpp>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace snicholls {

    /// \brief How strict the kit is.
    /// \ingroup core
    struct json_kit_options {
        /// \brief Require core's exact errors (`json_parse_error`, `json_access_error`) and checked reads: what the
        ///        virtual interface promises, and what core's own model does.
        bool core_errors = false;
    };

    /// \brief Makes values of one model for the kit, from the model's static functions and constructors.
    /// \ingroup core
    /// \tparam J The model.
    template <json_value J>
    struct json_model_maker {
        /// \brief Reads text.
        /// \param text The text.
        /// \return The value.
        [[nodiscard]] J parse(std::string_view text) const { return J::parse(std::string(text)); }
        /// \brief Reads text without throwing for bad text.
        /// \param text The text.
        /// \return The value, or the error.
        [[nodiscard]] result<J, json_error> try_parse(std::string_view text) const { return snicholls::try_parse<J>(text); }
        /// \brief An empty object.
        /// \return `{}`.
        [[nodiscard]] J object() const { return J::object(); }
        /// \brief An empty array.
        /// \return `[]`.
        [[nodiscard]] J array() const { return J::array(); }
        /// \brief A value made from a C++ value.
        /// \tparam T `std::nullptr_t`, `bool`, `std::int64_t`, `std::uint64_t`, `double` or `std::string`.
        /// \param v The value.
        /// \return It, as the model.
        template <typename T>
        [[nodiscard]] J value(T v) const
        {
            return J(std::move(v));
        }
    };

    /// \brief Makes values of whichever model a prototype holds, through the virtual interface: how the kit runs on a
    ///        model chosen at run time.
    /// \ingroup core
    ///
    /// A value made from a C++ value is made through its text, so it takes the kind its text reads as (an `int64` that
    /// is not negative reads as unsigned).
    struct json_interface_maker {
        any_json_value prototype;   ///< A value of the model (null, as made by name).

        /// \brief Reads text with the prototype's model.
        /// \param text The text.
        /// \return The value.
        [[nodiscard]] any_json_value parse(std::string_view text) const { return prototype.parse_like(text); }
        /// \brief Reads text without throwing for bad text.
        /// \param text The text.
        /// \return The value, or the error the model gave.
        [[nodiscard]] result<any_json_value, json_error> try_parse(std::string_view text) const
        {
            try {
                return ok(prototype.parse_like(text));
            } catch (const json_parse_error& e) {
                return err(e.error);
            }
        }
        /// \brief An empty object.
        /// \return `{}`.
        [[nodiscard]] any_json_value object() const { return parse("{}"); }
        /// \brief An empty array.
        /// \return `[]`.
        [[nodiscard]] any_json_value array() const { return parse("[]"); }
        /// \brief A value made from a C++ value, through its text.
        /// \tparam T `std::nullptr_t`, `bool`, `std::int64_t`, `std::uint64_t`, `double` or `std::string`.
        /// \param v The value.
        /// \return It, as the prototype's model.
        template <typename T>
        [[nodiscard]] any_json_value value(T v) const
        {
            return parse(basic_json_value(std::move(v)).dump());
        }
    };

    /// \brief Drives values that a maker makes through the contract.
    /// \ingroup core
    /// \tparam J    The value type: the model, or `any_json_value` for the interface.
    /// \tparam Make `json_model_maker<J>`, `json_interface_maker`, or another with the same members.
    /// \param make    The maker.
    /// \param options How strict to be.
    /// \return What failed, one line each; empty when the values conform.
    template <json_value J, typename Make>
    [[nodiscard]] std::vector<std::string> check_json_value_with(const Make& make, json_kit_options options = {})
    {
        std::vector<std::string> fail;
        const auto expect = [&](bool ok, std::string_view what) {
            if (!ok)
                fail.emplace_back(what);
        };
        // f() must not throw; what it returns must be true
        const auto holds = [&](std::string_view what, auto&& f) {
            try {
                if (!f())
                    fail.emplace_back(what);
            } catch (const std::exception& e) {
                fail.push_back(std::string(what) + " (threw: " + e.what() + ")");
            }
        };
        const auto parse = [&](std::string_view text) -> J { return make.parse(text); };

        // ---- read, and written back byte for byte ----
        for (const std::string_view text : {
                 std::string_view("null"), std::string_view("true"), std::string_view("false"), std::string_view("0"),
                 std::string_view("-1"), std::string_view("18446744073709551615"), std::string_view("-9223372036854775808"),
                 std::string_view("1.0"), std::string_view("-0.0"), std::string_view("0.1"), std::string_view("1.5e-07"),
                 std::string_view("1e+20"), std::string_view("123456789012345.0"), std::string_view("5e-324"),
                 std::string_view("1.7976931348623157e+308"), std::string_view(R"("")"), std::string_view(R"("a b")"),
                 std::string_view(R"("\"\\\b\f\n\r\t")"), std::string_view(R"("\u0000\u001f")"),
                 std::string_view("\"\xc3\xa9\xe2\x82\xac\xf0\x9f\x98\x80\""), std::string_view("[]"), std::string_view("{}"),
                 std::string_view("[1,2,3]"), std::string_view(R"({"a":1})"), std::string_view(R"({"a":[],"b":{},"c":null})"),
                 std::string_view(R"([{"a":[1,{"b":[true,false,null]}]},"x",-2.5])")})
            holds(std::string("round trip: ") + std::string(text), [&] { return parse(text).dump() == text; });

        // ---- white space, escapes, pairs ----
        holds("white space around every token", [&] { return parse(" [ 1 ,\t{ \"a\" :\n[ ] } ]\r\n").dump() == R"([1,{"a":[]}])"; });
        holds("\\/ is read as /", [&] { return parse(R"("a\/b")").template get<std::string>() == "a/b"; });
        holds("a \\u escape is read as UTF-8", [&] { return parse(R"("\u00e9\u20AC")").template get<std::string>() == "\xc3\xa9\xe2\x82\xac"; });
        holds("a surrogate pair is one character", [&] { return parse(R"("\ud83d\ude00")").template get<std::string>() == "\xf0\x9f\x98\x80"; });

        // ---- not JSON: refused, by an exception derived from std::exception ----
        for (const std::string_view text : {
                 std::string_view(""), std::string_view(" "), std::string_view("["), std::string_view("{"), std::string_view("[1,]"),
                 std::string_view("[,1]"), std::string_view(R"({"a":1,})"), std::string_view(R"({"a"})"), std::string_view("{a:1}"),
                 std::string_view("01"), std::string_view("-"), std::string_view("+1"), std::string_view("1."), std::string_view(".5"),
                 std::string_view("1e"), std::string_view("0x1"), std::string_view("tru"), std::string_view("True"), std::string_view("NaN"),
                 std::string_view("'a'"), std::string_view("\"a"), std::string_view(R"("\x")"), std::string_view(R"("\u12")"),
                 std::string_view(R"("\ud800")"), std::string_view(R"("\udc00")"), std::string_view("\"\t\""), std::string_view("\"\xff\""),
                 std::string_view("\"\xc0\x80\""), std::string_view("\"\xed\xa0\x80\""), std::string_view("[1] 2"), std::string_view("1 2"),
                 std::string_view("[1 2]"), std::string_view("// c\n1"), std::string_view("1e400")}) {
            bool refused = false;
            try {
                (void)parse(text);
            } catch (const json_parse_error&) {
                refused = true;
            } catch (const std::exception& e) {
                refused = true;
                if (options.core_errors)
                    fail.push_back("refusing [" + std::string(text) + "] threw " + e.what() + ", not json_parse_error");
            } catch (...) {
                fail.push_back("refusing [" + std::string(text) + "] threw something not derived from std::exception");
                refused = true;
            }
            expect(refused, "not JSON, but read: [" + std::string(text) + "]");
        }

        // ---- kinds of number ----
        holds("an integer without a sign is unsigned", [&] {
            const J j = parse("7");
            return j.is_number_integer() && j.is_number_unsigned() && !j.is_number_float() && j.template get<std::uint64_t>() == 7;
        });
        holds("a negative integer is signed", [&] {
            const J j = parse("-7");
            return j.is_number_integer() && !j.is_number_unsigned() && !j.is_number_float() && j.template get<std::int64_t>() == -7;
        });
        holds("a fraction or an exponent makes a double", [&] {
            return parse("7.0").is_number_float() && parse("7e0").is_number_float() && !parse("7.0").is_number_integer() &&
                   parse("7.5").template get<double>() == 7.5;
        });
        holds("the limits of 64 bits are read exactly", [&] {
            return parse("18446744073709551615").template get<std::uint64_t>() == 18446744073709551615ull &&
                   parse("-9223372036854775808").template get<std::int64_t>() == (-9223372036854775807ll - 1);
        });
        holds("an integer too large for 64 bits is a double", [&] { return parse("18446744073709551616").is_number_float(); });
        holds("a double is read from any number", [&] { return parse("3").template get<double>() == 3.0 && parse("-3").template get<double>() == -3.0; });
        holds("a number made from a C++ type keeps its kind", [&] {
            return make.value(std::int64_t{-1}).is_number_integer() && !make.value(std::int64_t{-1}).is_number_unsigned() && make.value(std::uint64_t{1}).is_number_unsigned() &&
                   make.value(1.0).is_number_float() && make.value(true).is_boolean() && make.value(nullptr).is_null() && make.value(std::string("s")).is_string();
        });
        holds("a double made from a C++ type is written as nlohmann writes it", [&] {
            return make.value(1.0).dump() == "1.0" && make.value(0.1).dump() == "0.1" && make.value(1e20).dump() == "1e+20" && make.value(-2.5e-7).dump() == "-2.5e-07";
        });

        // ---- objects and arrays ----
        holds("a name written twice keeps its last value", [&] {
            const J j = parse(R"({"a":1,"a":2})");
            return j.size() == 1 && j.at(std::string("a")).template get<std::uint64_t>() == 2;
        });
        holds("nesting 64 deep is read", [&] { return parse(std::string(64, '[') + std::string(64, ']')).size() == 1; });
        holds("size: 0 for null, 1 for a scalar, the count otherwise", [&] {
            return make.value(nullptr).size() == 0 && parse("5").size() == 1 && parse("[1,2,3]").size() == 3 && parse(R"({"a":1,"b":2})").size() == 2 && parse("[]").size() == 0;
        });
        holds("contains and at(key)", [&] {
            const J j = parse(R"({"a":{"b":[10,20]}})");
            return j.contains(std::string("a")) && !j.contains(std::string("z")) && !parse("[1]").contains(std::string("a")) &&
                   j.at(std::string("a")).at(std::string("b")).at(std::size_t{1}).template get<std::uint64_t>() == 20;
        });
        holds("an array's elements are iterated in order", [&] {
            const J j = parse("[1,2,3]");
            std::uint64_t sum = 0, n = 0;
            for (auto it = j.begin(); it != j.end(); ++it)
                sum = sum * 10 + J(*it).template get<std::uint64_t>(), ++n;
            return sum == 123 && n == 3;
        });
        // f() must throw: json_access_error when strict, else anything derived from std::exception
        const auto refuses = [&](std::string_view what, auto&& f) {
            try {
                (void)f();
            } catch (const json_access_error&) {
                return;
            } catch (const std::exception& e) {
                if (options.core_errors)
                    fail.push_back(std::string(what) + " threw " + e.what() + ", not json_access_error");
                return;
            } catch (...) {
            }
            fail.push_back(std::string(what) + " did not throw an exception derived from std::exception");
        };
        refuses("at(key) for a member that is not there", [&] { return parse(R"({"a":1})").at(std::string("z")); });
        refuses("at(index) past the end", [&] { return parse("[1]").at(std::size_t{5}); });
        refuses("at(key) on an array", [&] { return parse("[1]").at(std::string("a")); });
        if (options.core_errors) {
            // checked reads: what nlohmann converts silently, the interface refuses
            refuses("uint64 max read as int64", [&] { return parse("18446744073709551615").template get<std::int64_t>(); });
            refuses("-1 read as uint64", [&] { return parse("-1").template get<std::uint64_t>(); });
            refuses("2.7 read as an integer", [&] { return parse("2.7").template get<std::int64_t>(); });
            refuses("a string read as a double", [&] { return parse(R"("1")").template get<double>(); });
            refuses("a number read as a string", [&] { return parse("1").template get<std::string>(); });
            refuses("a number read as a boolean", [&] { return parse("1").template get<bool>(); });
            refuses("a member added to a number", [&] {
                J j = parse("1");
                j[std::string("a")] = make.value(true);
                return j;
            });
            refuses("an element appended to an object", [&] {
                J j = parse("{}");
                j.push_back(make.value(true));
                return j;
            });
        }

        // ---- building ----
        holds("a value is built as it is read", [&] {
            J j = make.object();
            j[std::string("name")] = make.value(std::string("x"));
            j[std::string("n")] = make.value(std::uint64_t{3});
            J list = make.array();
            list.push_back(make.value(1.5));
            list.push_back(make.value(nullptr));
            list.push_back(make.value(false));
            j[std::string("list")] = list;
            j[std::string("n")] = make.value(std::int64_t{-4});                       // replaced where it stands
            // (compared with text in the order built: a model may hold that two objects in different orders differ)
            return j == parse(R"({"name":"x","n":-4,"list":[1.5,null,false]})") && j.size() == 3 && j.at(std::string("list")).size() == 3;
        });
        holds("a copy is its own value", [&] {
            J a = parse(R"({"a":[1]})");
            J b = a;
            b[std::string("a")] = make.value(std::uint64_t{2});
            return a.dump() == R"({"a":[1]})" && b.dump() == R"({"a":2})" && !(a == b);
        });
        holds("equality is by value", [&] { return parse("[1,2]") == parse(" [ 1 , 2 ] ") && !(parse("[1,2]") == parse("[2,1]")) && make.value(nullptr) == parse("null"); });

        // ---- try_parse ----
        holds("try_parse gives the value", [&] {
            const auto r = make.try_parse("[1,2]");
            return r.is_ok() && r.unwrap_unchecked().size() == 2;
        });
        holds("try_parse gives an error and does not throw", [&] { return make.try_parse("[1,").is_err() && make.try_parse("").is_err(); });

        return fail;
    }

    /// \brief Drives a model of `json_value` through the contract, by its own static functions and constructors.
    /// \ingroup core
    /// \tparam J The model.
    /// \param options How strict to be: through the concept a model's own exceptions are allowed.
    /// \return What failed, one line each; empty when the model conforms.
    template <json_value J>
    [[nodiscard]] std::vector<std::string> check_json_value(json_kit_options options = {})
    {
        return check_json_value_with<J>(json_model_maker<J>{}, options);
    }

    /// \brief Drives whichever model `prototype` holds through the contract behind the virtual interface, strictly:
    ///        core's errors only, and checked reads.
    /// \ingroup core
    /// \param prototype A value of the model (as made by name: null).
    /// \return What failed, one line each; empty when the model conforms through the interface.
    [[nodiscard]] inline std::vector<std::string> check_json_interface(any_json_value prototype)
    {
        return check_json_value_with<any_json_value>(json_interface_maker{std::move(prototype)}, json_kit_options{true});
    }

    namespace detail {
        template <typename J>
        concept json_parses_at_compile_time = requires { typename std::integral_constant<std::size_t, J::parse(std::string_view("[1,{}]")).size()>; };
    } // namespace detail

    /// \brief Checks the capabilities a model claims, with values a maker makes.
    /// \ingroup core
    /// \tparam J    The value type.
    /// \tparam Make The maker.
    /// \param make    The maker.
    /// \param claimed The capabilities claimed (`compile_time_parse` is checked by `check_json_claims<J>` only).
    /// \return Each claim that does not hold.
    template <json_value J, typename Make>
    [[nodiscard]] std::vector<std::string> check_json_claims_with(const Make& make, capability_set<json_capability> claimed)
    {
        std::vector<std::string> fail;
        const auto holds = [&](json_capability c, std::string_view what, auto&& f) {
            if (!claimed.contains(c))
                return;
            try {
                if (f())
                    return;
            } catch (const std::exception&) {
            }
            fail.push_back("claims " + std::string(what) + ", which does not hold");
        };
        holds(json_capability::keeps_member_order, "keeps_member_order", [&] {
            J built = make.object();
            built[std::string("b")] = make.value(std::uint64_t{1});
            built[std::string("a")] = make.value(std::uint64_t{2});
            return make.parse(R"({"b":1,"a":2})").dump() == R"({"b":1,"a":2})" && built.dump() == R"({"b":1,"a":2})";
        });
        holds(json_capability::sorts_members, "sorts_members", [&] {
            J built = make.object();
            built[std::string("b")] = make.value(std::uint64_t{1});
            built[std::string("a")] = make.value(std::uint64_t{2});
            return make.parse(R"({"b":1,"a":2})").dump() == R"({"a":2,"b":1})" && built.dump() == R"({"a":2,"b":1})";
        });
        holds(json_capability::deep_nesting, "deep_nesting", [&] { return make.parse(std::string(1024, '[') + std::string(1024, ']')).size() == 1; });
        return fail;
    }

    /// \brief Checks the capabilities a model claims, `compile_time_parse` included.
    /// \ingroup core
    /// \tparam J The model.
    /// \param claimed The capabilities claimed.
    /// \return Each claim that does not hold.
    template <json_value J>
    [[nodiscard]] std::vector<std::string> check_json_claims(capability_set<json_capability> claimed)
    {
        auto fail = check_json_claims_with<J>(json_model_maker<J>{}, claimed);
        if (claimed.contains(json_capability::compile_time_parse) && !detail::json_parses_at_compile_time<J>)
            fail.emplace_back("claims compile_time_parse, which does not hold");
        return fail;
    }

} // namespace snicholls

#endif // snicholls_core_interfaces_json_conformance_hpp
