//
//  twin_key.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `twin_key`: the address of an implementation, `<interface, implementation>`, its text form, and the names in it.
/// \ingroup core
///
/// **Overview.** Every pure virtual interface in core has a concept twin. This header gives the pair a name and gives
/// each implementation of it an address. An interface names itself with a `static constexpr twin_name()`
/// (`"json_value"`); an implementation is named where it is bound (`"core"`, `"nlohmann"`; `twin/twin_bindings.hpp`).
/// The address is `basic_twin_key<S>`, a `std::pair<S, S>` of `<interface, implementation>` over any string-like `S`:
/// `std::string_view` for one that lives in the program, `std::string` for one read from a file. Its text form,
/// `interface:implementation`, is what a configuration file, a message or a log line holds; an empty implementation
/// (`json_value` or `json_value:`) asks for the interface's default.
///
/// \snippet twin/twin_key_demo.cpp key
///
/// **Names.** Lower snake case: a lower-case letter, then lower-case letters, digits and underscores, at most 64
/// characters. `is_twin_name` checks one, at compile time or run time; `has_twin_name<I>` accepts an interface whose
/// `twin_name()` is a constant expression and a valid name. The name is a static member function, not `name()`: several
/// interfaces already have a virtual `name()` of their own (an asset's, a chain's), and the twin's name is the
/// interface's, not a value's. No base class is involved: any type with the member models it.
///
/// **Relationships.** `twin/twin_bindings.hpp` (making an implementation from a key), `twin/twin_selection.hpp`
/// (choosing one), `concepts/named.hpp` (a value's name, not an interface's). Group: \ref core.
///
/// **Guarantees.** Everything here is `constexpr` and allocates nothing but `to_text`'s result. `parse_twin_key`
/// never throws; its views point into the text it was given.
///
/// **Errors.** `parse_twin_key` returns `twin_error{twin_errc::bad_key_text}` for text that is not
/// `name[:name]`; the bindings return the other codes.
///
/// **Performance.** Not benchmarked: a scan of the text.
///
/// **Tests and demos.** `tests/twin/twin_key_test.cpp`, `demos/twin/twin_key_demo.cpp`.
///
/// **Dependencies.** `result.hpp`; `<concepts>`, `<cstddef>`, `<cstdint>`, `<string>`, `<string_view>`,
/// `<type_traits>`, `<utility>`.
///
/// **Known issues.** A key made at compile time is two template arguments (`make<"json_value", "nlohmann">()`), not a
/// `basic_twin_key` of fixed strings: two fixed strings of different lengths are different types, so they cannot be one
/// `std::pair<S, S>`.
///
/// **Status.** New in 0.36.0.

#ifndef snicholls_core_twin_twin_key_hpp
#define snicholls_core_twin_twin_key_hpp

#include <snicholls/core/result.hpp>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace snicholls {

    /// \brief Why an implementation could not be named, made, found or chosen.
    /// \ingroup core
    enum class twin_errc : std::uint8_t {
        bad_key_text,             ///< The text is not `interface[:implementation]` with valid names.
        unknown_interface,        ///< No bindings have that interface name.
        unknown_implementation,   ///< The interface has no implementation of that name (never the default instead).
        wrong_interface,          ///< A handle was asked for an interface it does not hold.
        empty_handle,             ///< A handle holds nothing.
        no_candidate,             ///< No bound implementation meets the request.
    };

    /// \brief An error from the twin machinery: the code says which.
    /// \ingroup core
    struct twin_error {
        twin_errc code = twin_errc::bad_key_text;   ///< Why.
        /// \brief Errors are equal when their codes are.
        /// \return Whether they are.
        [[nodiscard]] friend constexpr bool operator==(const twin_error&, const twin_error&) noexcept = default;
    };

    /// \brief The text of an error code.
    /// \ingroup core
    /// \param code The code.
    /// \return A short sentence; never empty.
    [[nodiscard]] constexpr std::string_view twin_error_text(twin_errc code) noexcept
    {
        switch (code) {
        case twin_errc::bad_key_text: return "not interface[:implementation] with lower_snake names";
        case twin_errc::unknown_interface: return "no bindings for that interface";
        case twin_errc::unknown_implementation: return "no implementation of that name for the interface";
        case twin_errc::wrong_interface: return "the handle holds another interface";
        case twin_errc::empty_handle: return "the handle holds nothing";
        case twin_errc::no_candidate: return "no bound implementation meets the request";
        }
        return "unknown twin error";
    }

    /// \brief The longest name an interface or an implementation may have.
    /// \ingroup core
    inline constexpr std::size_t twin_name_max = 64;

    /// \brief Whether `name` is a valid interface or implementation name: lower snake case, 1 to 64 characters,
    ///        starting with a letter.
    /// \ingroup core
    /// \param name The name.
    /// \return Whether it is.
    [[nodiscard]] constexpr bool is_twin_name(std::string_view name) noexcept
    {
        if (name.empty() || name.size() > twin_name_max || name.front() < 'a' || name.front() > 'z')
            return false;
        for (const char c : name)
            if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_'))
                return false;
        return true;
    }

    /// \brief An interface that names its twin: `I::twin_name()` is a constant expression and a valid name.
    /// \ingroup core
    /// \tparam I The interface (or anything else that names itself so).
    template <typename I>
    concept has_twin_name = requires {
        { I::twin_name() } -> std::convertible_to<std::string_view>;
        requires std::bool_constant<is_twin_name(std::string_view(I::twin_name()))>::value;
    };

    /// \brief The twin name of interface `I`.
    /// \ingroup core
    /// \tparam I An interface that names its twin.
    template <has_twin_name I>
    inline constexpr std::string_view twin_name_v = std::string_view(I::twin_name());

    /// \brief The address of an implementation: `<interface, implementation>`, over any string-like `S`.
    /// \ingroup core
    /// \tparam S `std::string_view`, `std::string`, or anything that converts to `std::string_view`.
    template <typename S>
    using basic_twin_key = std::pair<S, S>;

    /// \brief A key whose names live elsewhere: in the program, or in the text it was parsed from.
    /// \ingroup core
    using twin_key = basic_twin_key<std::string_view>;

    /// \brief Reads `interface`, `interface:` or `interface:implementation`.
    /// \ingroup core
    /// \param text The text; the key's views point into it.
    /// \return The key (an empty implementation for the default), or `twin_errc::bad_key_text`.
    [[nodiscard]] constexpr result<twin_key, twin_error> parse_twin_key(std::string_view text) noexcept
    {
        const std::size_t colon = text.find(':');
        const std::string_view interface = text.substr(0, colon);
        const std::string_view implementation = colon == std::string_view::npos ? std::string_view() : text.substr(colon + 1);
        if (!is_twin_name(interface) || (!implementation.empty() && !is_twin_name(implementation)))
            return err(twin_error{twin_errc::bad_key_text});
        return ok(twin_key{interface, implementation});
    }

    /// \brief Writes a key as `interface:implementation`, or `interface` for the default.
    /// \ingroup core
    /// \tparam S A string-like type.
    /// \param key The key.
    /// \return The text.
    template <typename S>
        requires std::convertible_to<const S&, std::string_view>
    [[nodiscard]] std::string to_text(const basic_twin_key<S>& key)
    {
        std::string text(std::string_view(key.first));
        if (const std::string_view implementation(key.second); !implementation.empty()) {
            text += ':';
            text += implementation;
        }
        return text;
    }

} // namespace snicholls

#endif // snicholls_core_twin_twin_key_hpp
