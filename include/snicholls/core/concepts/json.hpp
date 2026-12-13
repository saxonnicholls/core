//
//  json.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `json_value<J>`: what a JSON value is, as a concept that `nlohmann::json` models unchanged.
/// \ingroup core
///
/// **Overview.** The family reads and writes JSON in many places, and each had its own. This is the one contract:
/// the part of `nlohmann::json`'s interface that code really uses, written as a concept. `nlohmann::json` and
/// `nlohmann::ordered_json` satisfy it as they are; so does core's own `basic_json_value`
/// (`json/json_value.hpp`), which needs no third-party header and parses at compile time. A function written
/// against the concept takes any of them.
///
/// \snippet concepts/json_demo.cpp concept
///
/// **The contract** (`interfaces/json_conformance.hpp` checks it):
///
/// - kinds: `is_null()`, `is_boolean()`, `is_number_integer()` (a signed or an unsigned integer),
///   `is_number_unsigned()`, `is_number_float()`, `is_string()`, `is_array()`, `is_object()`. A number written
///   without a fraction or an exponent is an integer, unsigned when it is not negative; the three kinds of number
///   are kept apart;
/// - reading: `size()`, `contains(key)`, `at(key)`, `at(index)`, `get<T>()` for `bool`, `std::int64_t`,
///   `std::uint64_t`, `double` and `std::string`; `begin()` / `end()` over an array's elements;
/// - building: a default value is null; a value is made from `nullptr`, a `bool`, an integer, a `double` or a
///   string; `J::object()`, `J::array()`; `j[key] = value` adds or replaces a member; `push_back(value)` appends;
/// - text: `J::parse(text)` reads strict RFC 8259 and throws for anything else; `dump()` writes it with no white
///   space.
///
/// `get<T>()` is specified only where the kind matches the type (a `double` from any number). What a model does
/// otherwise is its own business: nlohmann converts a floating-point number to an integer without complaint, the
/// reference throws.
///
/// **Relationships.** The virtual twin `interfaces/json.hpp`; the reference `json/json_value.hpp`; the kit
/// `interfaces/json_conformance.hpp`; the streaming writer `json/json_writer.hpp`. Group: \ref core.
///
/// **Implementations.** `basic_json_value` (core). Above core: `nlohmann::json` and `nlohmann::ordered_json`, in
/// core-adapters, unchanged.
///
/// **Guarantees.** A concept and two small types: no code. `try_parse` never throws for bad text.
///
/// **Errors.** `J::parse` throws (an exception derived from `std::exception`); `try_parse<J>` returns a
/// `json_error` in a `result`.
///
/// **Performance.** Not applicable: the cost is the model's.
///
/// **Tests and demos.** `tests/concepts/json_test.cpp`, `demos/concepts/json_demo.cpp`.
///
/// **Dependencies.** `result.hpp`; `<concepts>`, `<cstddef>`, `<cstdint>`, `<exception>`, `<string>`,
/// `<string_view>`, `<type_traits>`.
///
/// **Known issues.** Iterating an object, and `items()`, are not in the concept: nlohmann and the reference agree on
/// them, but a third model need not have them. Member order is the model's: `nlohmann::json` sorts its keys,
/// `ordered_json` and the reference keep the order written.
///
/// **Status.** New in 0.32.0. Experimental until core-adapters passes the kit on nlohmann.

#ifndef snicholls_core_concepts_json_hpp
#define snicholls_core_concepts_json_hpp

#include <snicholls/core/result.hpp>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>
#include <string_view>
#include <type_traits>

namespace snicholls {

    /// \brief What a JSON value is.
    /// \ingroup core
    enum class json_kind : std::uint8_t {
        null,               ///< `null`.
        boolean,            ///< `true` or `false`.
        integer,            ///< A negative integer, or one made from a signed type.
        unsigned_integer,   ///< An integer that is not negative.
        floating,           ///< A number with a fraction or an exponent.
        string,             ///< Text.
        array,              ///< A list of values.
        object,             ///< Named values.
    };

    /// \brief Why text is not JSON.
    /// \ingroup core
    enum class json_errc : std::uint8_t {
        unexpected_end,         ///< The text stopped inside a value.
        unexpected_character,   ///< A character that cannot be there.
        invalid_number,         ///< Not written as RFC 8259 writes a number (a leading zero, a bare sign), or too large.
        invalid_string,         ///< A control character inside a string.
        invalid_escape,         ///< A backslash followed by something that is not an escape.
        invalid_unicode,        ///< A `\u` escape that is not four hex digits, or a surrogate without its pair.
        invalid_utf8,           ///< Bytes that are not UTF-8.
        depth_exceeded,         ///< Arrays and objects nested deeper than the model reads.
        trailing_characters,    ///< Something after the value.
        needs_run_time,         ///< A number that cannot be converted exactly during compilation.
        rejected,               ///< The model refused the text and did not say why.
    };

    /// \brief Where and why text is not JSON.
    /// \ingroup core
    struct json_error {
        json_errc code = json_errc::rejected;   ///< Why.
        std::size_t offset = 0;                 ///< The byte where it was noticed; 0 when the model does not say.
        /// \brief Errors are equal when both parts are.
        /// \return Whether they are.
        [[nodiscard]] friend constexpr bool operator==(const json_error&, const json_error&) noexcept = default;
    };

    /// \brief A JSON value: the part of `nlohmann::json`'s interface that code uses. See the file description.
    /// \ingroup core
    /// \tparam J The value type.
    template <typename J>
    concept json_value = std::default_initializable<J> && std::copyable<J> && std::equality_comparable<J> &&
        std::constructible_from<J, std::nullptr_t> && std::constructible_from<J, bool> &&
        std::constructible_from<J, std::int64_t> && std::constructible_from<J, std::uint64_t> &&
        std::constructible_from<J, double> && std::constructible_from<J, std::string> &&
        requires(const J& j, J& m, const std::string& key, std::size_t index, J element) {
            { j.is_null() } -> std::convertible_to<bool>;
            { j.is_boolean() } -> std::convertible_to<bool>;
            { j.is_number_integer() } -> std::convertible_to<bool>;
            { j.is_number_unsigned() } -> std::convertible_to<bool>;
            { j.is_number_float() } -> std::convertible_to<bool>;
            { j.is_string() } -> std::convertible_to<bool>;
            { j.is_array() } -> std::convertible_to<bool>;
            { j.is_object() } -> std::convertible_to<bool>;
            { j.size() } -> std::convertible_to<std::size_t>;
            { j.contains(key) } -> std::convertible_to<bool>;
            { j.at(key) } -> std::convertible_to<const J&>;
            { j.at(index) } -> std::convertible_to<const J&>;
            { j.template get<bool>() } -> std::same_as<bool>;
            { j.template get<std::int64_t>() } -> std::same_as<std::int64_t>;
            { j.template get<std::uint64_t>() } -> std::same_as<std::uint64_t>;
            { j.template get<double>() } -> std::same_as<double>;
            { j.template get<std::string>() } -> std::same_as<std::string>;
            { j.begin() != j.end() } -> std::convertible_to<bool>;
            { J::object() } -> std::convertible_to<J>;
            { J::array() } -> std::convertible_to<J>;
            { m[key] = element };
            { m.push_back(element) };
            { J::parse(key) } -> std::convertible_to<J>;
            { j.dump() } -> std::convertible_to<std::string>;
        };

    /// \brief `json_value<J>` as a trait.
    /// \ingroup core
    /// \tparam J The type.
    template <typename J>
    inline constexpr bool is_json_value_v = json_value<J>;

    /// \brief The kind of any model's value.
    /// \ingroup core
    /// \tparam J A model of `json_value`.
    /// \param j The value.
    /// \return Its kind: an integer that `is_number_unsigned()` is `unsigned_integer`.
    template <json_value J>
    [[nodiscard]] constexpr json_kind json_kind_of(const J& j)
    {
        return j.is_null()              ? json_kind::null
               : j.is_boolean()         ? json_kind::boolean
               : j.is_number_unsigned() ? json_kind::unsigned_integer
               : j.is_number_integer()  ? json_kind::integer
               : j.is_number_float()    ? json_kind::floating
               : j.is_string()          ? json_kind::string
               : j.is_array()           ? json_kind::array
                                        : json_kind::object;
    }

    /// \brief Parses text into any model, without throwing for bad text.
    /// \ingroup core
    /// \tparam J A model of `json_value`. Where the model has a static `try_parse` of its own (the reference has),
    ///           that is used and the error says where and why; otherwise `J::parse` is called and what it throws
    ///           becomes `json_errc::rejected`.
    /// \param text The text.
    /// \return The value, or the error.
    template <json_value J>
    [[nodiscard]] constexpr result<J, json_error> try_parse(std::string_view text)
    {
        if constexpr (requires { { J::try_parse(text) } -> std::same_as<result<J, json_error>>; }) {
            return J::try_parse(text);
        } else {
            try {
                return ok(J::parse(std::string(text)));
            } catch (const std::exception&) {
                return err(json_error{json_errc::rejected, 0});
            }
        }
    }

} // namespace snicholls

#endif // snicholls_core_concepts_json_hpp
