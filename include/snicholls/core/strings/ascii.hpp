//
//  ascii.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief ASCII character classes and case folding, and case-insensitive equality and order: `strings::iequals`,
///        `strings::icompare`. No locale, `constexpr`, `noexcept`.
/// \ingroup core
///
/// **Overview.** Protocols compare names ignoring case (HTTP header names, hexadecimal digits, ticker symbols, JSON
/// keys from a careless producer), and they mean ASCII case: `'A'` to `'Z'` against `'a'` to `'z'`, every other byte
/// itself. `<cctype>`'s `tolower` depends on the C locale, is not `constexpr`, and is undefined for a negative `char`;
/// these are none of that. They are the base of the `strings/` area (`case.hpp`, `trim.hpp`, `pad.hpp`, `escape.hpp`):
///
/// | function                         | is                                                                    |
/// | -------------------------------- | --------------------------------------------------------------------- |
/// | `is_upper`, `is_lower`, `is_alpha`, `is_digit`, `is_alnum`, `is_space` | the ASCII class of one `char`; `is_space` is `" \t\n\v\f\r"` |
/// | `lower_char(c)`, `upper_char(c)` | the other case of an ASCII letter, every other byte unchanged          |
/// | `iequals(a, b)`                  | equal ignoring ASCII case                                             |
/// | `icompare(a, b)`                 | the order of the lower-cased bytes, as `unsigned char` (a `std::weak_ordering`) |
/// | `istarts_with(s, p)`, `iends_with(s, p)` | `starts_with` / `ends_with` ignoring ASCII case               |
///
/// \snippet strings/ascii_demo.cpp ascii
///
/// **Relationships.** `http_header.hpp` (`ascii_iequals` and `find_header` call `iequals`), `strings/case.hpp` for
/// whole-string case conversion, `ml/unicode.hpp` for Unicode case mapping. Group: \ref core.
///
/// **Implementations / variants.** One. The arguments are `std::string_view`, which every `char` string in core and
/// the standard library converts to (`std::string`, a literal, `const char*`, `fixed_string`, `inplace_string`); the
/// transformations in `strings/text.hpp` take any `char` sequence through `reflect/string_access.hpp`.
///
/// **Guarantees.** `constexpr`, `noexcept`, allocation-free, locale-free; O(length). Bytes from 0x80 up are never
/// letters, so UTF-8 passes through unchanged and is compared byte for byte.
///
/// **Errors.** None.
///
/// **Performance.** Not benchmarked on its own: a byte comparison with one subtraction per letter; measured inside
/// `benchmarks/interfaces/http_handler_benchmark.cpp` through `find_header`.
///
/// **Tests and demos.** `tests/strings/ascii_test.cpp`, `demos/strings/ascii_demo.cpp`.
///
/// **Dependencies.** `<compare>`, `<cstddef>`, `<string_view>`.
///
/// **Known issues and gotchas.** ASCII only, by design: `iequals("STRASSE", "straße")` is false and `"É"` is not a
/// letter here. For Unicode text, case-fold first with `ml/unicode.hpp`.
///
/// **Status.** Experimental, new in 0.29.0 (`iequals` was `ascii_iequals` in `http_header.hpp` from 0.23.0).

#ifndef snicholls_core_strings_ascii_hpp
#define snicholls_core_strings_ascii_hpp

#include <compare>
#include <cstddef>
#include <string_view>

namespace snicholls::strings {

    /// \brief Whether `c` is an ASCII capital letter, `'A'` to `'Z'`.
    /// \ingroup core
    /// \param c The character.
    /// \return `true` when it is.
    [[nodiscard]] constexpr bool is_upper(char c) noexcept { return c >= 'A' && c <= 'Z'; }

    /// \brief Whether `c` is an ASCII small letter, `'a'` to `'z'`.
    /// \ingroup core
    /// \param c The character.
    /// \return `true` when it is.
    [[nodiscard]] constexpr bool is_lower(char c) noexcept { return c >= 'a' && c <= 'z'; }

    /// \brief Whether `c` is an ASCII letter.
    /// \ingroup core
    /// \param c The character.
    /// \return `true` when it is.
    [[nodiscard]] constexpr bool is_alpha(char c) noexcept { return is_upper(c) || is_lower(c); }

    /// \brief Whether `c` is an ASCII digit, `'0'` to `'9'`.
    /// \ingroup core
    /// \param c The character.
    /// \return `true` when it is.
    [[nodiscard]] constexpr bool is_digit(char c) noexcept { return c >= '0' && c <= '9'; }

    /// \brief Whether `c` is an ASCII letter or digit.
    /// \ingroup core
    /// \param c The character.
    /// \return `true` when it is.
    [[nodiscard]] constexpr bool is_alnum(char c) noexcept { return is_alpha(c) || is_digit(c); }

    /// \brief Whether `c` is ASCII white space: space, tab, line feed, vertical tab, form feed, carriage return.
    /// \ingroup core
    /// \param c The character.
    /// \return `true` when it is.
    [[nodiscard]] constexpr bool is_space(char c) noexcept
    {
        return c == ' ' || (c >= '\t' && c <= '\r');
    }

    /// \brief The white space `is_space` accepts, as a set for `trim`.
    /// \ingroup core
    inline constexpr std::string_view whitespace = " \t\n\v\f\r";

    /// \brief `c` in small letters when it is an ASCII capital, else `c`.
    /// \ingroup core
    /// \param c The character.
    /// \return The character.
    [[nodiscard]] constexpr char lower_char(char c) noexcept { return is_upper(c) ? static_cast<char>(c - 'A' + 'a') : c; }

    /// \brief `c` in capitals when it is an ASCII small letter, else `c`.
    /// \ingroup core
    /// \param c The character.
    /// \return The character.
    [[nodiscard]] constexpr char upper_char(char c) noexcept { return is_lower(c) ? static_cast<char>(c - 'a' + 'A') : c; }

    /// \brief Whether two strings are equal ignoring ASCII case.
    /// \ingroup core
    /// \param a One string.
    /// \param b The other.
    /// \return `true` when they have the same length and each pair of bytes agrees after `lower_char`.
    [[nodiscard]] constexpr bool iequals(std::string_view a, std::string_view b) noexcept
    {
        if (a.size() != b.size())
            return false;
        for (std::size_t i = 0; i < a.size(); ++i)
            if (lower_char(a[i]) != lower_char(b[i]))
                return false;
        return true;
    }

    /// \brief The order of two strings ignoring ASCII case: their bytes after `lower_char`, compared as
    /// `unsigned char`, a shorter prefix first (as `std::string_view` orders).
    /// \ingroup core
    /// \param a One string.
    /// \param b The other.
    /// \return `less`, `equivalent` (exactly when `iequals(a, b)`) or `greater`.
    [[nodiscard]] constexpr std::weak_ordering icompare(std::string_view a, std::string_view b) noexcept
    {
        const std::size_t n = a.size() < b.size() ? a.size() : b.size();
        for (std::size_t i = 0; i < n; ++i) {
            const auto x = static_cast<unsigned char>(lower_char(a[i]));
            const auto y = static_cast<unsigned char>(lower_char(b[i]));
            if (x != y)
                return x < y ? std::weak_ordering::less : std::weak_ordering::greater;
        }
        return a.size() <=> b.size();
    }

    /// \brief Whether `s` starts with `prefix`, ignoring ASCII case.
    /// \ingroup core
    /// \param s      The string.
    /// \param prefix The prefix.
    /// \return `true` when it does.
    [[nodiscard]] constexpr bool istarts_with(std::string_view s, std::string_view prefix) noexcept
    {
        return s.size() >= prefix.size() && iequals(s.substr(0, prefix.size()), prefix);
    }

    /// \brief Whether `s` ends with `suffix`, ignoring ASCII case.
    /// \ingroup core
    /// \param s      The string.
    /// \param suffix The suffix.
    /// \return `true` when it does.
    [[nodiscard]] constexpr bool iends_with(std::string_view s, std::string_view suffix) noexcept
    {
        return s.size() >= suffix.size() && iequals(s.substr(s.size() - suffix.size()), suffix);
    }

} // namespace snicholls::strings

#endif // snicholls_core_strings_ascii_hpp
