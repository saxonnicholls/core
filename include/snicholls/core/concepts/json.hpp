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
/// reference throws. Behind the virtual interface (`interfaces/json.hpp`) it is specified: the adapter checks the kind
/// and the range first and throws `json_access_error`.
///
/// **The errors of the contract** are here too, so that every model and every adapter throws the same three types
/// behind the virtual interface: `json_parse_error` (text that is not JSON), `json_access_error` (a member or an element
/// that is not there, a value read as the wrong kind or out of range) and `json_conversion_error` (a value that cannot
/// cross between models or types: deeper than a model reads, not valid UTF-8, not a C++ type's form).
///
/// **Capabilities.** `json_capability` lists what models differ in (member order, nesting depth, parsing during
/// compilation). A model declares the ones it has where it is bound (`interfaces/json_twin.hpp`), the kit checks each
/// claim, and `twin/twin_selection.hpp` chooses a model by them.
///
/// **Relationships.** The virtual twin `interfaces/json.hpp`; the reference `json/json_value.hpp`; the kit
/// `interfaces/json_conformance.hpp`; the streaming writer `json/json_writer.hpp`. Group: \ref core.
///
/// **Implementations.** `basic_json_value` (core). Above core: `nlohmann::json` and `nlohmann::ordered_json`, in
/// core-adapters, unchanged. From core-adapters 0.2.0, its tests run the kit on both, directly and through the
/// interface (`check_json_twins`).
///
/// **Guarantees.** A concept and two small types: no code. `try_parse` never throws for bad text.
///
/// **Errors.** `J::parse` throws (through the concept, the model's own exception, derived from `std::exception`);
/// `try_parse<J>` returns a `json_error` in a `result`. `json_kind_of` throws `json_access_error` for a value that is
/// none of JSON's kinds (nlohmann's `binary` and `discarded`): such values are outside the contract.
///
/// **Performance.** Not applicable: the cost is the model's.
///
/// **Tests and demos.** `tests/concepts/json_test.cpp`, `demos/concepts/json_demo.cpp`.
///
/// **Dependencies.** `result.hpp`; `<concepts>`, `<cstddef>`, `<cstdint>`, `<exception>`, `<stdexcept>`, `<string>`,
/// `<string_view>`, `<type_traits>`.
///
/// **Known issues.** Iterating an object, and `items()`, are not in the concept: nlohmann and the reference agree on
/// them, but a third model need not have them. Member order is the model's: `nlohmann::json` sorts its keys,
/// `ordered_json` and the reference keep the order written.
///
/// **Status.** New in 0.32.0. The errors (`json_conversion_error` joining the other two here), `json_capability` and
/// the checked `json_kind_of` in 0.36.0. Experimental until core-adapters 0.2.0 passes the kit on nlohmann.

#ifndef snicholls_core_concepts_json_hpp
#define snicholls_core_concepts_json_hpp

#include <snicholls/core/result.hpp>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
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

    /// \brief Thrown for text that is not JSON: by `basic_json_value::parse`, and by every model behind the virtual
    ///        interface.
    /// \ingroup core
    class json_parse_error : public std::runtime_error {
    public:
        /// \brief An error for `error`.
        /// \param e Where and why.
        explicit json_parse_error(json_error e) : std::runtime_error("snicholls: the text is not JSON"), error(e) {}
        json_error error;   ///< Where and why.
    };

    /// \brief Thrown for a member or an element that is not there, and for a value read as the wrong kind or out of
    ///        range: by `basic_json_value`, and by every model behind the virtual interface.
    /// \ingroup core
    class json_access_error : public std::out_of_range {
    public:
        /// \brief An error with a message.
        /// \param what What was asked for.
        explicit json_access_error(const char* what) : std::out_of_range(what) {}
    };

    /// \brief Thrown for a value that cannot cross between models or types: deeper than the model reads, text that is
    ///        not valid UTF-8, a JSON value that is not a C++ type's form (core-adapters' conversions).
    /// \ingroup core
    class json_conversion_error : public std::runtime_error {
    public:
        /// \brief An error with a message.
        /// \param what What could not be converted, and why.
        explicit json_conversion_error(const std::string& what) : std::runtime_error(what) {}
        /// \brief An error with a message.
        /// \param what What could not be converted, and why.
        explicit json_conversion_error(const char* what) : std::runtime_error(what) {}
    };

    /// \brief What JSON models differ in, beyond the contract: a model declares the ones it has, and the kit checks
    ///        each claim.
    /// \ingroup core
    enum class json_capability : std::uint8_t {
        keeps_member_order,   ///< An object's members are written in the order they were read or added.
        sorts_members,        ///< An object's members are written in sorted order.
        deep_nesting,         ///< Arrays and objects nested 1024 deep are read.
        compile_time_parse,   ///< Text is read, and written, during constant evaluation.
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
    /// \throws json_access_error for a value that is none of JSON's kinds (nlohmann's `binary` and `discarded`).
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
               : j.is_object()          ? json_kind::object
                                        : throw json_access_error("snicholls::json_kind_of: not a JSON value (a model's own kind)");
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
