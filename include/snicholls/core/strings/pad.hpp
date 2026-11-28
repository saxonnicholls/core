//
//  pad.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief lodash's `pad`, `padStart`, `padEnd`, `truncate` and `repeat`: `strings::pad`, `pad_start`, `pad_end`,
///        `truncate` (with an omission marker) and `repeat`, to a width the caller names.
/// \ingroup core
///
/// **Overview.** Fixed-width text (a column of a report, an account number with its leading zeros, a label that
/// must fit a cell) is the input padded or cut to a width:
///
/// | call                                  | `s` shorter than `width`                     | `s` longer       |
/// | ------------------------------------- | -------------------------------------------- | ---------------- |
/// | `pad(s, width, chars = " ")`          | padded both sides, the extra one on the right | `s`             |
/// | `pad_start(s, width, chars = " ")`    | padded on the left                            | `s`             |
/// | `pad_end(s, width, chars = " ")`      | padded on the right                           | `s`             |
/// | `truncate(s, width, omission = "...")`| `s`                                           | cut, the omission marker at the end, `width` in all |
/// | `repeat(s, n)`                        | `s` `n` times                                 |                  |
///
/// The padding is `chars` repeated and cut to the length needed (`pad_start("7", 4, "ab")` is `"aba7"`); an empty
/// `chars` pads nothing. Widths count bytes. Each is a `strings::text_fn` (`strings/text.hpp`): a `std::string`, an
/// `inplace_string<N>` with `strings::into<N>(f, ...)` (`strings/inplace.hpp`), at run time or by the compiler:
///
/// \snippet strings/pad_demo.cpp pad
///
/// **Relationships.** `strings/text.hpp`, `strings/trim.hpp` (the inverse of padding), `time/utc_format.hpp` and
/// `std::format` for numbers formatted to a width. Group: \ref core.
///
/// **Implementations / variants.** One each.
///
/// **Guarantees.** `constexpr`; `into` and `size` are `noexcept` and allocation-free; O(length of the result).
///
/// **Errors.** `into<N>` returns `inplace_string_errc::too_long` when the result does not fit. `truncate` to a width
/// no longer than the omission marker gives the marker alone, as lodash does.
///
/// **Performance.** Not benchmarked: a copy of the input and of the padding, a byte at a time.
///
/// **Tests and demos.** `tests/strings/pad_test.cpp`, `demos/strings/pad_demo.cpp`.
///
/// **Dependencies.** `<cstddef>`, `<string_view>`, `strings/text.hpp`.
///
/// **Known issues and gotchas.** Widths are bytes, not characters: UTF-8 text is padded and cut by its bytes, and
/// `truncate` may cut a multi-byte character in two. lodash's `truncate` option `separator` (cut at a word boundary)
/// is not here.
///
/// **Status.** Experimental, new in 0.29.0.

#ifndef snicholls_core_strings_pad_hpp
#define snicholls_core_strings_pad_hpp

#include <snicholls/core/strings/text.hpp>

#include <cstddef>
#include <string_view>

namespace snicholls::strings {

    /// \cond
    namespace detail {

        template <class Put>
        constexpr void padding(Put& put, std::size_t n, std::string_view chars) noexcept(noexcept(put('a')))
        {
            if (chars.empty())
                return;
            for (std::size_t i = 0; i < n; ++i)
                put(chars[i % chars.size()]);
        }

        template <class Put>
        constexpr void copy(Put& put, std::string_view s) noexcept(noexcept(put('a')))
        {
            for (const char c : s)
                put(c);
        }

        // Where the input goes: 0 left of the padding, 1 split, 2 right.
        template <int Side>
        struct pad_writer {
            template <class Put>
            static constexpr void write(std::string_view in, Put& put, std::size_t width,
                                        std::string_view chars = " ") noexcept(noexcept(put('a')))
            {
                const std::size_t extra = width > in.size() ? width - in.size() : 0;
                const std::size_t left = Side == 0 ? 0 : Side == 2 ? extra : extra / 2;
                detail::padding(put, left, chars);
                detail::copy(put, in);
                detail::padding(put, extra - left, chars);
            }
        };

        struct truncate_writer {
            template <class Put>
            static constexpr void write(std::string_view in, Put& put, std::size_t width,
                                        std::string_view omission = "...") noexcept(noexcept(put('a')))
            {
                if (in.size() <= width) {
                    detail::copy(put, in);
                    return;
                }
                if (width > omission.size())
                    detail::copy(put, in.substr(0, width - omission.size()));
                detail::copy(put, omission);
            }
        };

        struct repeat_writer {
            template <class Put>
            static constexpr void write(std::string_view in, Put& put, std::size_t n) noexcept(noexcept(put('a')))
            {
                for (std::size_t i = 0; i < n; ++i)
                    detail::copy(put, in);
            }
        };

    } // namespace detail
    /// \endcond

    /// \brief `pad(s, width, chars = " ")`: `s` centred in `width`, the odd padding character on the right.
    /// \ingroup core
    inline constexpr text_fn<detail::pad_writer<1>> pad{};
    /// \brief `pad_start(s, width, chars = " ")`: `s` padded on the left to `width` (`pad_start("42", 5, "0")` is `"00042"`).
    /// \ingroup core
    inline constexpr text_fn<detail::pad_writer<2>> pad_start{};
    /// \brief `pad_end(s, width, chars = " ")`: `s` padded on the right to `width`.
    /// \ingroup core
    inline constexpr text_fn<detail::pad_writer<0>> pad_end{};
    /// \brief `truncate(s, width, omission = "...")`: `s` when it fits in `width`, else its start and `omission`,
    /// `width` characters in all.
    /// \ingroup core
    inline constexpr text_fn<detail::truncate_writer> truncate{};
    /// \brief `repeat(s, n)`: `s` `n` times.
    /// \ingroup core
    inline constexpr text_fn<detail::repeat_writer> repeat{};

} // namespace snicholls::strings

#endif // snicholls_core_strings_pad_hpp
