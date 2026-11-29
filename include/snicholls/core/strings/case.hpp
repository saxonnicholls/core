//
//  case.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief lodash's case conversions in ASCII: `camel_case`, `pascal_case`, `kebab_case`, `snake_case`,
///        `constant_case`, `start_case`, `lower_case`, `upper_case`, `to_lower`, `to_upper`, `capitalize`,
///        `upper_first`, `lower_first`, and the word splitter under them, `for_each_word` / `words`.
/// \ingroup core
///
/// **Overview.** A name crosses conventions at every boundary: `user_id` in SQL, `userId` in JSON, `UserId` in C#,
/// `USER_ID` in an environment variable, `user-id` in a URL or a header. Each conversion here splits its input into
/// words and joins them again in the target convention, the way lodash does:
///
/// - Words are runs of ASCII letters and digits; anything else separates them (`-`, `_`, spaces, punctuation).
/// - Inside a run, a word ends before a capital that follows a small letter (`fooBar` is `foo`, `Bar`), before the last
///   capital of a run of capitals followed by a small letter (`XMLHttp` is `XML`, `Http`), and where letters meet
///   digits (`utf8Encoder` is `utf`, `8`, `Encoder`).
/// - An apostrophe between two letters stays inside its word (`don't`); the conversions drop it (`dont`).
///
/// | conversion         | `"XMLHttp request_id"` becomes | lodash        |
/// | ------------------ | ------------------------------ | ------------- |
/// | `camel_case`       | `xmlHttpRequestId`             | `camelCase`   |
/// | `pascal_case`      | `XmlHttpRequestId`             | (`upperFirst(camelCase)`) |
/// | `kebab_case`       | `xml-http-request-id`          | `kebabCase`   |
/// | `snake_case`       | `xml_http_request_id`          | `snakeCase`   |
/// | `constant_case`    | `XML_HTTP_REQUEST_ID`          | (`toUpper(snakeCase)`) |
/// | `lower_case`       | `xml http request id`          | `lowerCase`   |
/// | `upper_case`       | `XML HTTP REQUEST ID`          | `upperCase`   |
/// | `start_case`       | `XML Http Request Id`          | `startCase` (the rest of each word as it was) |
///
/// `to_lower`, `to_upper`, `capitalize` (first capital, the rest small), `upper_first` and `lower_first` change
/// letters in place and keep every other character. Each is a `strings::text_fn` (`strings/text.hpp`): `f(s)` is a
/// `std::string`, `strings::into<N>(f, s)` (`strings/inplace.hpp`) an `inplace_string<N>`, and `fixed_v<f, "literal">` a `fixed_string` made by the
/// compiler, so a field name is converted before the program runs:
///
/// \snippet strings/case_demo.cpp case
///
/// `strings::ct` has the same thirteen names for a literal, each a `fixed_string` that can be a template argument.
/// The type is named by the converted text, so two spellings of one name give one type:
///
/// \snippet strings/case_demo.cpp ct
///
/// **Relationships.** `strings/text.hpp` (the three outputs), `strings/ascii.hpp` (classes and folding),
/// `reflect/string_access.hpp` (any `char` string in). Group: \ref core.
///
/// **Implementations / variants.** One each; all are the same word walk with a different join.
///
/// **Guarantees.** `constexpr`; `into`, `size`, `for_each_word` (for a `noexcept` callback) and `word_count` are
/// `noexcept` and allocation-free; O(length). The input is read once and never modified.
///
/// **Errors.** `into<N>` returns `inplace_string_errc::too_long` when the result does not fit.
///
/// **Examples.** \snippet strings/case_demo.cpp words
///
/// **Performance.** `benchmarks/strings/case_benchmark.cpp`: `strings::into<64>(snake_case, s)` of 256 camel-case field names
/// against the same split and join written by hand.
///
/// **Tests and demos.** `tests/strings/case_test.cpp`, `demos/strings/case_demo.cpp`.
///
/// **Dependencies.** `<cstddef>`, `<string_view>`, `<type_traits>`, `<utility>`, `<vector>` (for `words` only),
/// `strings/ascii.hpp`, `strings/text.hpp`.
///
/// **Known issues and gotchas.** ASCII only: a byte from 0x80 up separates words, so UTF-8 letters are not words
/// (lodash's Unicode word rules and `deburr` are not here). Ordinals split (`1st` is `1`, `st`), where lodash keeps
/// them whole. `words(s)` returns views into `s`, so it refuses a temporary owning string.
///
/// **Status.** Experimental, new in 0.29.0; `strings::ct` in 0.29.1.

#ifndef snicholls_core_strings_case_hpp
#define snicholls_core_strings_case_hpp

#include <snicholls/core/strings/ascii.hpp>
#include <snicholls/core/strings/text.hpp>

#include <cstddef>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace snicholls::strings {

    /// \cond
    namespace detail {

        constexpr bool joins_word(std::string_view s, std::size_t j) noexcept   // s[j] is an apostrophe inside a word
        {
            return s[j] == '\'' && j + 1 < s.size() && is_alpha(s[j - 1]) && is_alpha(s[j + 1]);
        }

        constexpr bool word_breaks_before(std::string_view s, std::size_t j) noexcept
        {
            const char prev = s[j - 1], cur = s[j];
            if (is_lower(prev) && is_upper(cur))
                return true;
            if (is_digit(prev) != is_digit(cur))
                return true;
            return is_upper(prev) && is_upper(cur) && j + 1 < s.size() && is_lower(s[j + 1]);
        }

        template <class F>
        constexpr void each_word(std::string_view s, F& f) noexcept(noexcept(f(s)))
        {
            std::size_t i = 0;
            while (i < s.size()) {
                while (i < s.size() && !is_alnum(s[i]))
                    ++i;
                if (i == s.size())
                    break;
                std::size_t j = i + 1;
                while (j < s.size()) {
                    if (joins_word(s, j))
                        j += 2;
                    else if (is_alnum(s[j]) && !word_breaks_before(s, j))
                        ++j;
                    else
                        break;
                }
                f(s.substr(i, j - i));
                i = j;
            }
        }

        enum class word_style : unsigned char { lower, upper, camel, pascal, start };

        template <word_style Style, char Sep>
        struct words_writer {
            template <class Put>
            static constexpr void write(std::string_view in, Put& put) noexcept(noexcept(put('a')))
            {
                std::size_t index = 0;
                auto word = [&](std::string_view w) noexcept(noexcept(put('a'))) {
                    if (index != 0 && Sep != '\0')
                        put(Sep);
                    bool first = true;
                    for (const char c : w) {
                        if (c == '\'')
                            continue;
                        const bool capital = Style == word_style::upper ||
                                             (first && (Style == word_style::pascal || Style == word_style::start ||
                                                        (Style == word_style::camel && index != 0)));
                        const bool keep = Style == word_style::start && !first;
                        put(keep ? c : capital ? upper_char(c) : lower_char(c));
                        first = false;
                    }
                    ++index;
                };
                detail::each_word(in, word);
            }
        };

        enum class letters : unsigned char { lower, upper, capitalize, upper_first, lower_first };

        template <letters Mode>
        struct letters_writer {
            template <class Put>
            static constexpr void write(std::string_view in, Put& put) noexcept(noexcept(put('a')))
            {
                for (std::size_t i = 0; i < in.size(); ++i) {
                    const char c = in[i];
                    const bool first = i == 0;
                    switch (Mode) {
                    case letters::lower: put(lower_char(c)); break;
                    case letters::upper: put(upper_char(c)); break;
                    case letters::capitalize: put(first ? upper_char(c) : lower_char(c)); break;
                    case letters::upper_first: put(first ? upper_char(c) : c); break;
                    case letters::lower_first: put(first ? lower_char(c) : c); break;
                    }
                }
            }
        };

    } // namespace detail
    /// \endcond

    /// \brief `f(word)` for each word of `s`, in order, as views into `s` (lodash's `words`, ASCII).
    /// \ingroup core
    /// \param s The text, any `char` string.
    /// \param f A callable taking a `std::string_view`.
    template <char_text S, class F>
    constexpr void for_each_word(const S& s, F&& f) noexcept(noexcept(f(std::string_view{})))
    {
        detail::each_word(strings::view_of(s), f);
    }

    /// \brief The number of words in `s`.
    /// \ingroup core
    /// \param s The text.
    /// \return How many words `for_each_word` would give.
    template <char_text S>
    [[nodiscard]] constexpr std::size_t word_count(const S& s) noexcept
    {
        std::size_t n = 0;
        strings::for_each_word(s, [&n](std::string_view) noexcept { ++n; });
        return n;
    }

    /// \brief The words of `s` as views into it (lodash's `words`).
    /// \ingroup core
    /// \param s The text; an lvalue or a view, since the words point into it.
    /// \return The words, in order.
    /// \throws std::bad_alloc when the vector cannot grow.
    template <lasting_text S>
    [[nodiscard]] constexpr std::vector<std::string_view> words(S&& s)
    {
        std::vector<std::string_view> out;
        strings::for_each_word(s, [&out](std::string_view w) { out.push_back(w); });
        return out;
    }

    /// \brief `camel_case(s)`: the words joined, the first in small letters, each other capitalised (`userId`).
    /// \ingroup core
    inline constexpr text_fn<detail::words_writer<detail::word_style::camel, '\0'>> camel_case{};
    /// \brief `pascal_case(s)`: the words joined, each capitalised (`UserId`).
    /// \ingroup core
    inline constexpr text_fn<detail::words_writer<detail::word_style::pascal, '\0'>> pascal_case{};
    /// \brief `kebab_case(s)`: the words in small letters joined by `-` (`user-id`).
    /// \ingroup core
    inline constexpr text_fn<detail::words_writer<detail::word_style::lower, '-'>> kebab_case{};
    /// \brief `snake_case(s)`: the words in small letters joined by `_` (`user_id`).
    /// \ingroup core
    inline constexpr text_fn<detail::words_writer<detail::word_style::lower, '_'>> snake_case{};
    /// \brief `constant_case(s)`: the words in capitals joined by `_` (`USER_ID`).
    /// \ingroup core
    inline constexpr text_fn<detail::words_writer<detail::word_style::upper, '_'>> constant_case{};
    /// \brief `lower_case(s)`: the words in small letters joined by a space (`user id`).
    /// \ingroup core
    inline constexpr text_fn<detail::words_writer<detail::word_style::lower, ' '>> lower_case{};
    /// \brief `upper_case(s)`: the words in capitals joined by a space (`USER ID`).
    /// \ingroup core
    inline constexpr text_fn<detail::words_writer<detail::word_style::upper, ' '>> upper_case{};
    /// \brief `start_case(s)`: the words joined by a space, each first letter a capital, the rest as it was (`User Id`).
    /// \ingroup core
    inline constexpr text_fn<detail::words_writer<detail::word_style::start, ' '>> start_case{};

    /// \brief `to_lower(s)`: every ASCII capital in small letters, every other character kept.
    /// \ingroup core
    inline constexpr text_fn<detail::letters_writer<detail::letters::lower>> to_lower{};
    /// \brief `to_upper(s)`: every ASCII small letter in capitals, every other character kept.
    /// \ingroup core
    inline constexpr text_fn<detail::letters_writer<detail::letters::upper>> to_upper{};
    /// \brief `capitalize(s)`: the first character a capital, the rest in small letters.
    /// \ingroup core
    inline constexpr text_fn<detail::letters_writer<detail::letters::capitalize>> capitalize{};
    /// \brief `upper_first(s)`: the first character a capital, the rest as it was.
    /// \ingroup core
    inline constexpr text_fn<detail::letters_writer<detail::letters::upper_first>> upper_first{};
    /// \brief `lower_first(s)`: the first character in small letters, the rest as it was.
    /// \ingroup core
    inline constexpr text_fn<detail::letters_writer<detail::letters::lower_first>> lower_first{};

    /// \brief The conversions of a literal, as template arguments: `ct::snake_case<"userId">` is the `fixed_string`
    /// `user_id`, made by the compiler.
    namespace ct {
        /// \brief `strings::camel_case` of the literal `S`, a `fixed_string`.
        /// \ingroup core
        template <basic_fixed_string S>
        inline constexpr auto camel_case = fixed_v<strings::camel_case, S>;
        /// \brief `strings::pascal_case` of the literal `S`, a `fixed_string`.
        /// \ingroup core
        template <basic_fixed_string S>
        inline constexpr auto pascal_case = fixed_v<strings::pascal_case, S>;
        /// \brief `strings::kebab_case` of the literal `S`, a `fixed_string`.
        /// \ingroup core
        template <basic_fixed_string S>
        inline constexpr auto kebab_case = fixed_v<strings::kebab_case, S>;
        /// \brief `strings::snake_case` of the literal `S`, a `fixed_string`.
        /// \ingroup core
        template <basic_fixed_string S>
        inline constexpr auto snake_case = fixed_v<strings::snake_case, S>;
        /// \brief `strings::constant_case` of the literal `S`, a `fixed_string`.
        /// \ingroup core
        template <basic_fixed_string S>
        inline constexpr auto constant_case = fixed_v<strings::constant_case, S>;
        /// \brief `strings::lower_case` of the literal `S`, a `fixed_string`.
        /// \ingroup core
        template <basic_fixed_string S>
        inline constexpr auto lower_case = fixed_v<strings::lower_case, S>;
        /// \brief `strings::upper_case` of the literal `S`, a `fixed_string`.
        /// \ingroup core
        template <basic_fixed_string S>
        inline constexpr auto upper_case = fixed_v<strings::upper_case, S>;
        /// \brief `strings::start_case` of the literal `S`, a `fixed_string`.
        /// \ingroup core
        template <basic_fixed_string S>
        inline constexpr auto start_case = fixed_v<strings::start_case, S>;
        /// \brief `strings::to_lower` of the literal `S`, a `fixed_string`.
        /// \ingroup core
        template <basic_fixed_string S>
        inline constexpr auto to_lower = fixed_v<strings::to_lower, S>;
        /// \brief `strings::to_upper` of the literal `S`, a `fixed_string`.
        /// \ingroup core
        template <basic_fixed_string S>
        inline constexpr auto to_upper = fixed_v<strings::to_upper, S>;
        /// \brief `strings::capitalize` of the literal `S`, a `fixed_string`.
        /// \ingroup core
        template <basic_fixed_string S>
        inline constexpr auto capitalize = fixed_v<strings::capitalize, S>;
        /// \brief `strings::upper_first` of the literal `S`, a `fixed_string`.
        /// \ingroup core
        template <basic_fixed_string S>
        inline constexpr auto upper_first = fixed_v<strings::upper_first, S>;
        /// \brief `strings::lower_first` of the literal `S`, a `fixed_string`.
        /// \ingroup core
        template <basic_fixed_string S>
        inline constexpr auto lower_first = fixed_v<strings::lower_first, S>;
    } // namespace ct

} // namespace snicholls::strings

#endif // snicholls_core_strings_case_hpp
