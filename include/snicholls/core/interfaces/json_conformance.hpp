//
//  json_conformance.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The conformance kit of the JSON value contract: plain functions that drive any model and say what failed.
//

/// \file
/// \brief `check_json_value<J>()`: drives any model of `json_value` through the contract and lists what failed.
/// \ingroup core
///
/// **Overview.** One function, no test framework. It reads and writes a fixed set of documents with the model and
/// checks each promise of `concepts/json.hpp`. An empty result is a model that conforms; otherwise each string names
/// one check that failed. The same kit runs on core's `basic_json_value`, on `any_json_value`, and, in
/// core-adapters, on `nlohmann::json` and `nlohmann::ordered_json`, so the models are held to one standard.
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
/// - `try_parse` gives the value or an error and does not throw.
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
/// **Dependencies.** `concepts/json.hpp`; `<cstdint>`, `<exception>`, `<string>`, `<string_view>`, `<vector>`.
///
/// **Known issues.** A curated set, not the whole of JSONTestSuite: core-adapters runs that against both models.
///
/// **Status.** New in 0.32.0.

#ifndef snicholls_core_interfaces_json_conformance_hpp
#define snicholls_core_interfaces_json_conformance_hpp

#include <snicholls/core/concepts/json.hpp>

#include <cstdint>
#include <exception>
#include <string>
#include <string_view>
#include <vector>

namespace snicholls {

    /// \brief Drives a model of `json_value` through the contract.
    /// \ingroup core
    /// \tparam J The model.
    /// \return What failed, one line each; empty when the model conforms.
    template <json_value J>
    [[nodiscard]] std::vector<std::string> check_json_value()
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
        const auto parse = [](std::string_view text) { return J::parse(std::string(text)); };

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
            } catch (const std::exception&) {
                refused = true;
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
            return J(std::int64_t{-1}).is_number_integer() && !J(std::int64_t{-1}).is_number_unsigned() && J(std::uint64_t{1}).is_number_unsigned() &&
                   J(1.0).is_number_float() && J(true).is_boolean() && J(nullptr).is_null() && J(std::string("s")).is_string();
        });
        holds("a double made from a C++ type is written as nlohmann writes it", [&] {
            return J(1.0).dump() == "1.0" && J(0.1).dump() == "0.1" && J(1e20).dump() == "1e+20" && J(-2.5e-7).dump() == "-2.5e-07";
        });

        // ---- objects and arrays ----
        holds("a name written twice keeps its last value", [&] {
            const J j = parse(R"({"a":1,"a":2})");
            return j.size() == 1 && j.at(std::string("a")).template get<std::uint64_t>() == 2;
        });
        holds("nesting 64 deep is read", [&] { return parse(std::string(64, '[') + std::string(64, ']')).size() == 1; });
        holds("size: 0 for null, 1 for a scalar, the count otherwise", [&] {
            return J().size() == 0 && parse("5").size() == 1 && parse("[1,2,3]").size() == 3 && parse(R"({"a":1,"b":2})").size() == 2 && parse("[]").size() == 0;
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
        for (const auto& [what, access] : std::vector<std::pair<std::string_view, bool (*)()>>{
                 {"at(key) for a member that is not there", [] { (void)J::parse(std::string(R"({"a":1})")).at(std::string("z")); return true; }},
                 {"at(index) past the end", [] { (void)J::parse(std::string("[1]")).at(std::size_t{5}); return true; }},
                 {"at(key) on an array", [] { (void)J::parse(std::string("[1]")).at(std::string("a")); return true; }}}) {
            bool threw = false;
            try {
                (void)access();
            } catch (const std::exception&) {
                threw = true;
            } catch (...) {
            }
            expect(threw, std::string(what) + " did not throw an exception derived from std::exception");
        }

        // ---- building ----
        holds("a value is built as it is read", [&] {
            J j = J::object();
            j[std::string("name")] = J(std::string("x"));
            j[std::string("n")] = J(std::uint64_t{3});
            J list = J::array();
            list.push_back(J(1.5));
            list.push_back(J(nullptr));
            list.push_back(J(false));
            j[std::string("list")] = list;
            j[std::string("n")] = J(std::int64_t{-4});                       // replaced where it stands
            // (compared with text in the order built: a model may hold that two objects in different orders differ)
            return j == parse(R"({"name":"x","n":-4,"list":[1.5,null,false]})") && j.size() == 3 && j.at(std::string("list")).size() == 3;
        });
        holds("a copy is its own value", [&] {
            J a = parse(R"({"a":[1]})");
            J b = a;
            b[std::string("a")] = J(std::uint64_t{2});
            return a.dump() == R"({"a":[1]})" && b.dump() == R"({"a":2})" && !(a == b);
        });
        holds("equality is by value", [&] { return parse("[1,2]") == parse(" [ 1 , 2 ] ") && !(parse("[1,2]") == parse("[2,1]")) && J() == parse("null"); });

        // ---- try_parse ----
        holds("try_parse gives the value", [&] {
            const auto r = try_parse<J>("[1,2]");
            return r.is_ok() && r.unwrap_unchecked().size() == 2;
        });
        holds("try_parse gives an error and does not throw", [&] { return try_parse<J>("[1,").is_err() && try_parse<J>("").is_err(); });

        return fail;
    }

} // namespace snicholls

#endif // snicholls_core_interfaces_json_conformance_hpp
