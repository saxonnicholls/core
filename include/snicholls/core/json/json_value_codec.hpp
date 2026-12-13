//
//  json_value_codec.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `json_value_codec`: a value codec that writes a plain struct, a number, a string or a list of them as JSON
///        and reads it back, with no third-party header.
/// \ingroup core
///
/// **Overview.** `concepts/value_codec.hpp` is how a value becomes bytes for a transport or a store. This is the
/// codec whose bytes are JSON, for the values programs really send: a plain struct of numbers, strings and other
/// plain structs. It writes with `json_writer` (no tree is built) and reads through `basic_json_value`.
///
/// \snippet json/json_value_codec_demo.cpp codec
///
/// A struct is written as an object when its members have names, and as an array when they do not. C++ cannot
/// yet tell a program the names of a struct's members, so they are given once, beside the struct:
///
///     template <> inline constexpr std::array<std::string_view, 3> snicholls::json_member_names<quote> = {"symbol", "bid", "ask"};
///
/// **What it writes.**
///
/// | C++ | JSON |
/// |---|---|
/// | `bool` | `true`, `false` |
/// | an integer, an enumeration (by its number) | an integer |
/// | a floating-point number | a number, as `json_double` writes it |
/// | text (`std::string`, anything that converts to `std::string_view`, core's `inplace_string`) | a string |
/// | `std::optional<T>` | `null`, or the value |
/// | `std::vector<T>`, `std::array<T, N>` | an array |
/// | a plain struct | an object of its members by name, or an array of them in order |
///
/// **Relationships.** `concepts/value_codec.hpp` (the contract this models), `json/json_writer.hpp`,
/// `json/json_value.hpp`, `reflect/struct_tuple.hpp`. Group: \ref core.
///
/// **Guarantees.** `decode<T>(encode(v))` is `v`. The bytes are those nlohmann writes for the same document.
/// `encode` replaces what `out` held.
///
/// **Errors.** `decode` throws `json_parse_error` for text that is not JSON and `json_access_error` for JSON that
/// is not a `T` (a missing member, the wrong kind, a number that does not fit, an array of the wrong length).
///
/// **Performance.** Encoding is one pass into the string. Decoding builds a `basic_json_value` first.
///
/// **Tests and demos.** `tests/json/json_value_codec_test.cpp`, `demos/json/json_value_codec_demo.cpp`.
///
/// **Dependencies.** `json/json_writer.hpp`, `json/json_value.hpp`, `reflect/struct_tuple.hpp`; `<array>`,
/// `<optional>`, `<string>`, `<string_view>`, `<tuple>`, `<vector>`.
///
/// **Known issues.** A browser holds integers exactly only to 2^53: `json_codec_options::big_integers_as_strings`
/// writes larger ones as strings (and reads them back from either). A member that is in the struct and not in the
/// text is an error; a member in the text and not in the struct is ignored.
///
/// **Status.** New in 0.32.0.

#ifndef snicholls_core_json_json_value_codec_hpp
#define snicholls_core_json_json_value_codec_hpp

#include <snicholls/core/json/json_value.hpp>
#include <snicholls/core/json/json_writer.hpp>
#include <snicholls/core/reflect/struct_tuple.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <vector>

namespace snicholls {

    /// \brief The names of a plain struct's members, in order: specialise beside the struct to have it written as
    ///        a JSON object. Left empty, the struct is written as an array.
    /// \ingroup core
    /// \tparam T The struct.
    template <typename T>
    inline constexpr std::array<std::string_view, 0> json_member_names{};

    /// \brief How `json_value_codec` writes.
    /// \ingroup core
    struct json_codec_options {
        /// \brief Write an integer beyond 2^53 as a string, for readers (a browser) that hold numbers as doubles.
        bool big_integers_as_strings = false;
    };

    namespace detail {
        template <typename T>
        concept json_text = std::convertible_to<const T&, std::string_view> && !std::is_arithmetic_v<T>;
        template <typename T>
        inline constexpr bool json_is_optional = false;
        template <typename T>
        inline constexpr bool json_is_optional<std::optional<T>> = true;
        template <typename T>
        inline constexpr bool json_is_list = false;
        template <typename T, typename A>
        inline constexpr bool json_is_list<std::vector<T, A>> = true;
        template <typename T>
        inline constexpr bool json_is_array = false;
        template <typename T, std::size_t N>
        inline constexpr bool json_is_array<std::array<T, N>> = true;
    } // namespace detail

    /// \brief A value codec whose bytes are JSON. See the file description.
    /// \ingroup core
    class json_value_codec {
    public:
        /// \brief A codec with the default options.
        constexpr json_value_codec() noexcept = default;
        /// \brief A codec with these options.
        /// \param options How to write.
        constexpr explicit json_value_codec(json_codec_options options) noexcept : options_(options) {}

        /// \brief Replaces `out` with the value as JSON.
        /// \tparam T A type from the table in the file description.
        /// \param value The value.
        /// \param out   The buffer; what it held is gone.
        template <typename T>
        constexpr void encode(const T& value, std::string& out) const
        {
            out.clear();
            json_writer w(out);
            write(w, value);
        }

        /// \brief The value this JSON is.
        /// \tparam T A type from the table in the file description, default constructible.
        /// \param bytes The JSON.
        /// \return The value.
        /// \throws json_parse_error when `bytes` is not JSON.
        /// \throws json_access_error when it is JSON that is not a `T`.
        template <typename T>
        [[nodiscard]] constexpr T decode(std::string_view bytes) const
        {
            T out{};
            read(basic_json_value::parse(bytes), out);
            return out;
        }

        /// \brief Writes the value into a writer: as one value of a larger document.
        /// \tparam T A type from the table in the file description.
        /// \param w     The writer.
        /// \param value The value.
        template <typename T>
        constexpr void write(json_writer& w, const T& value) const
        {
            if constexpr (std::same_as<T, bool>) {
                w.boolean(value);
            } else if constexpr (std::is_enum_v<T>) {
                write(w, static_cast<std::underlying_type_t<T>>(value));
            } else if constexpr (std::integral<T>) {
                constexpr std::uint64_t exact = std::uint64_t{1} << 53;
                const bool negative = std::is_signed_v<T> && value < 0;
                const std::uint64_t magnitude = negative ? std::uint64_t{0} - static_cast<std::uint64_t>(value) : static_cast<std::uint64_t>(value);
                if (options_.big_integers_as_strings && magnitude > exact) {
                    std::string digits;
                    json_writer(digits).value(value);
                    w.string(digits);
                } else {
                    w.value(value);
                }
            } else if constexpr (std::floating_point<T>) {
                w.number(static_cast<double>(value));
            } else if constexpr (detail::json_text<T>) {
                w.string(std::string_view(value));
            } else if constexpr (detail::json_is_optional<T>) {
                if (value)
                    write(w, *value);
                else
                    w.null();
            } else if constexpr (detail::json_is_list<T> || detail::json_is_array<T>) {
                w.begin_array();
                for (const auto& element : value)
                    write(w, element);
                w.end_array();
            } else if constexpr (plain_struct<T>) {
                const auto& names = json_member_names<T>;
                const bool named = names.size() == member_count_v<T>;
                static_assert(names.size() == 0 || names.size() == member_count_v<T>,
                              "snicholls::json_member_names<T>: one name for each member of T");
                if (named)
                    w.begin_object();
                else
                    w.begin_array();
                std::size_t i = 0;
                std::apply(
                    [&](const auto&... member) {
                        ((named ? (void)w.key(names[i]) : (void)0, write(w, member), ++i), ...);
                    },
                    snicholls::tie(value));
                if (named)
                    w.end_object();
                else
                    w.end_array();
            } else {
                static_assert(sizeof(T) == 0, "snicholls::json_value_codec: this type has no JSON form (see the table in json_value_codec.hpp)");
            }
        }

        /// \brief Reads a value out of JSON that is already parsed: one value of a larger document.
        /// \tparam T A type from the table in the file description.
        /// \param j   The JSON.
        /// \param out The value read.
        /// \throws json_access_error when `j` is not a `T`.
        template <typename T>
        constexpr void read(const basic_json_value& j, T& out) const
        {
            if constexpr (std::same_as<T, bool>) {
                out = j.get<bool>();
            } else if constexpr (std::is_enum_v<T>) {
                std::underlying_type_t<T> number{};
                read(j, number);
                out = static_cast<T>(number);
            } else if constexpr (std::integral<T>) {
                out = j.is_string() ? basic_json_value::parse(j.get<std::string>()).template get<T>() : j.get<T>();
            } else if constexpr (std::floating_point<T>) {
                out = j.get<T>();
            } else if constexpr (std::same_as<T, std::string>) {
                out = j.get<std::string>();
            } else if constexpr (requires { { T::make(std::string_view{}).unwrap_or(T{}) } -> std::convertible_to<T>; }) {
                auto made = T::make(j.get<std::string>());                  // core's inplace_string, and its like
                if (made.is_err())
                    throw json_access_error("snicholls::json_value_codec: the text does not fit");
                out = made.unwrap_unchecked();
            } else if constexpr (detail::json_is_optional<T>) {
                if (j.is_null()) {
                    out.reset();
                } else {
                    out.emplace();
                    read(j, *out);
                }
            } else if constexpr (detail::json_is_list<T>) {
                if (!j.is_array())
                    throw json_access_error("snicholls::json_value_codec: an array was expected");
                out.clear();
                for (const basic_json_value& element : j)
                    read(element, out.emplace_back());
            } else if constexpr (detail::json_is_array<T>) {
                if (!j.is_array() || j.size() != out.size())
                    throw json_access_error("snicholls::json_value_codec: an array of that length was expected");
                for (std::size_t i = 0; i != out.size(); ++i)
                    read(j.at(i), out[i]);
            } else if constexpr (plain_struct<T>) {
                const auto& names = json_member_names<T>;
                const bool named = names.size() == member_count_v<T>;
                if (named ? !j.is_object() : (!j.is_array() || j.size() != member_count_v<T>))
                    throw json_access_error("snicholls::json_value_codec: an object, or an array of the struct's length, was expected");
                std::size_t i = 0;
                std::apply([&](auto&... member) { ((read(named ? j.at(names[i]) : j.at(i), member), ++i), ...); }, snicholls::tie(out));
            } else {
                static_assert(sizeof(T) == 0, "snicholls::json_value_codec: this type cannot be read from JSON (see the table in json_value_codec.hpp)");
            }
        }

    private:
        json_codec_options options_{};
    };

} // namespace snicholls

#endif // snicholls_core_json_json_value_codec_hpp
