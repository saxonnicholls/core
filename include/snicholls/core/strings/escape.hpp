//
//  escape.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief lodash's `escape` and `unescape`: `strings::escape_html` and `strings::unescape_html`, the five characters
///        HTML gives meaning to (`& < > " '`) as entities and back.
/// \ingroup core
///
/// **Overview.** Text put into HTML (a report, a dashboard cell, an alert's body) must not be read as markup: `&`,
/// `<`, `>`, `"` and `'` become `&amp;`, `&lt;`, `&gt;`, `&quot;` and `&#39;`, exactly lodash's set, enough for element
/// text and quoted attribute values. `unescape_html` turns those five entities back and leaves every other `&`
/// sequence as it is:
///
/// \snippet strings/escape_demo.cpp escape
///
/// **Relationships.** `strings/text.hpp` (a `std::string`, an `inplace_string<N>` with `strings::into<N>(escape_html, s)` (`strings/inplace.hpp`), or a
/// `fixed_string` by the compiler with `fixed_v`). Group: \ref core.
///
/// **Implementations / variants.** One each.
///
/// **Guarantees.** `constexpr`; `into` and `size` are `noexcept` and allocation-free; O(length).
/// `unescape_html(escape_html(s)) == s` for every `s`.
///
/// **Errors.** `into<N>` returns `inplace_string_errc::too_long` when the result does not fit (escaping can grow text
/// up to six times).
///
/// **Performance.** Not benchmarked: one pass, a byte at a time.
///
/// **Tests and demos.** `tests/strings/escape_test.cpp`, `demos/strings/escape_demo.cpp`.
///
/// **Dependencies.** `<cstddef>`, `<string_view>`, `strings/text.hpp`.
///
/// **Known issues and gotchas.** Not a sanitiser: it makes text safe as element content and inside a quoted attribute,
/// not inside a `<script>`, a URL or an unquoted attribute, which have rules of their own. `unescape_html` knows only
/// the five entities (`&#39;` and not `&apos;` or `&#x27;`), as lodash's does.
///
/// **Status.** Experimental, new in 0.29.0.

#ifndef snicholls_core_strings_escape_hpp
#define snicholls_core_strings_escape_hpp

#include <snicholls/core/strings/text.hpp>

#include <cstddef>
#include <string_view>

namespace snicholls::strings {

    /// \cond
    namespace detail {

        struct html_entity {
            char c;
            std::string_view entity;
        };

        inline constexpr html_entity html_entities[]{
            {'&', "&amp;"}, {'<', "&lt;"}, {'>', "&gt;"}, {'"', "&quot;"}, {'\'', "&#39;"},
        };

        struct escape_html_writer {
            template <class Put>
            static constexpr void write(std::string_view in, Put& put) noexcept(noexcept(put('a')))
            {
                for (const char c : in) {
                    std::string_view out(&c, 1);
                    for (const auto& e : html_entities)
                        if (e.c == c) out = e.entity;
                    for (const char o : out)
                        put(o);
                }
            }
        };

        struct unescape_html_writer {
            template <class Put>
            static constexpr void write(std::string_view in, Put& put) noexcept(noexcept(put('a')))
            {
                for (std::size_t i = 0; i < in.size();) {
                    bool replaced = false;
                    if (in[i] == '&')
                        for (const auto& e : html_entities)
                            if (in.substr(i, e.entity.size()) == e.entity) {
                                put(e.c);
                                i += e.entity.size();
                                replaced = true;
                                break;
                            }
                    if (!replaced)
                        put(in[i++]);
                }
            }
        };

    } // namespace detail
    /// \endcond

    /// \brief `escape_html(s)`: `&`, `<`, `>`, `"` and `'` as `&amp;`, `&lt;`, `&gt;`, `&quot;` and `&#39;`.
    /// \ingroup core
    inline constexpr text_fn<detail::escape_html_writer> escape_html{};
    /// \brief `unescape_html(s)`: the five entities `escape_html` writes as their characters, everything else kept.
    /// \ingroup core
    inline constexpr text_fn<detail::unescape_html_writer> unescape_html{};

} // namespace snicholls::strings

#endif // snicholls_core_strings_escape_hpp
