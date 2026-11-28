//
//  trim.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `strings::trim`, `trim_start`, `trim_end`: a string without the given characters at its ends, as a view,
///        with no copy. `constexpr`, `noexcept`.
/// \ingroup core
///
/// **Overview.** Text from a file, a form or a header arrives with spaces, tabs or line ends around it, or with quotes
/// or zeros a protocol pads with. Trimming never needs a new string: the result is a view of the middle of the input.
/// Each function takes any `char` string and the set of characters to remove, by default ASCII white space (`" \t\n\v\f\r"`,
/// `strings::whitespace`), as lodash's `trim(string, chars)` does:
///
/// \snippet strings/trim_demo.cpp trim
///
/// **Relationships.** `strings/ascii.hpp` (`whitespace`, `is_space`), `reflect/string_access.hpp` (any `char` string
/// in); `containers::inplace_string<N>::make(trim(s))` or `std::string(trim(s))` for an owned copy. Group: \ref core.
///
/// **Implementations / variants.** One each.
///
/// **Guarantees.** `constexpr`, `noexcept`, allocation-free; O(length times the size of the set). The result views the
/// input: it lives as long as the input does, so a temporary owning string is refused at compile time.
///
/// **Errors.** None; a string made only of trimmed characters gives an empty view.
///
/// **Performance.** Not benchmarked: `std::string_view::find_first_not_of` and `find_last_not_of`.
///
/// **Tests and demos.** `tests/strings/trim_test.cpp`, `demos/strings/trim_demo.cpp`.
///
/// **Dependencies.** `<string_view>`, `<type_traits>`, `strings/ascii.hpp`, `strings/text.hpp`.
///
/// **Known issues and gotchas.** ASCII only: Unicode spaces (U+00A0, U+3000) are not trimmed by default; pass their
/// UTF-8 bytes in the set only if no other character shares them. The set is of single bytes, not a substring: `trim(s,
/// "ab")` removes every `a` and `b` at the ends.
///
/// **Status.** Experimental, new in 0.29.0.

#ifndef snicholls_core_strings_trim_hpp
#define snicholls_core_strings_trim_hpp

#include <snicholls/core/strings/ascii.hpp>
#include <snicholls/core/strings/text.hpp>

#include <string_view>
#include <type_traits>

namespace snicholls::strings {

    /// \brief `s` without the characters of `chars` at its start.
    /// \ingroup core
    /// \param s     The text.
    /// \param chars The characters to remove; ASCII white space by default.
    /// \return A view of the rest of `s`.
    template <lasting_text S>
    [[nodiscard]] constexpr std::string_view trim_start(S&& s, std::string_view chars = whitespace) noexcept
    {
        const std::string_view v = strings::view_of(s);
        const auto at = v.find_first_not_of(chars);
        return at == std::string_view::npos ? v.substr(v.size()) : v.substr(at);
    }

    /// \brief `s` without the characters of `chars` at its end.
    /// \ingroup core
    /// \param s     The text.
    /// \param chars The characters to remove; ASCII white space by default.
    /// \return A view of the start of `s`.
    template <lasting_text S>
    [[nodiscard]] constexpr std::string_view trim_end(S&& s, std::string_view chars = whitespace) noexcept
    {
        const std::string_view v = strings::view_of(s);
        const auto at = v.find_last_not_of(chars);
        return at == std::string_view::npos ? v.substr(0, 0) : v.substr(0, at + 1);
    }

    /// \brief `s` without the characters of `chars` at either end.
    /// \ingroup core
    /// \param s     The text.
    /// \param chars The characters to remove; ASCII white space by default.
    /// \return A view of the middle of `s`.
    template <lasting_text S>
    [[nodiscard]] constexpr std::string_view trim(S&& s, std::string_view chars = whitespace) noexcept
    {
        return strings::trim_end(strings::trim_start(s, chars), chars);
    }

} // namespace snicholls::strings

#endif // snicholls_core_strings_trim_hpp
