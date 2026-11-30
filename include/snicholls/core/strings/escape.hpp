//
//  escape.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief Escaping in one place, the context a type: `strings::escape<html_text>`, `<html_attribute>`, `<xml_text>`,
///        `<xml_attribute>`, `<json_string>`, `<url_component>`, `<csv_field>`, the matching `unescape` where it is
///        meaningful, and `quote_identifier` for SQL names. SQL values are never escaped: they are bound parameters.
/// \ingroup core
///
/// **Overview.** Text placed inside another language must not be read as that language. What "safe" means depends on
/// where it goes, so the place is a type and there is one function per place:
///
/// | context            | escapes                                                              | standard           | checks UTF-8 | `unescape` |
/// | ------------------ | -------------------------------------------------------------------- | ------------------ | ------------ | ---------- |
/// | `html_text`        | `& < > " '` as `&amp; &lt; &gt; &quot; &#39;` (lodash's `escape`)     | HTML               | no           | yes        |
/// | `html_attribute`   | those and the backquote as `&#96;`, for a quoted attribute value      | HTML               | no           | yes        |
/// | `xml_text`         | `& < >`; refuses the control characters XML 1.0 forbids, U+FFFE, U+FFFF | XML 1.0 (2.2, 2.4) | yes        | no         |
/// | `xml_attribute`    | `& < > " '` and tab, line feed, carriage return as `&#9; &#10; &#13;` | XML 1.0 (3.3.3)    | yes          | no         |
/// | `json_string`      | `"` `\` and controls below U+0020 (`\b \f \n \r \t`, else `\u00xx`); the rest as it is | RFC 8259 (7) | yes | yes   |
/// | `url_component`    | every byte but `A-Z a-z 0-9 - . _ ~` as `%XX`                         | RFC 3986 (2.1, 2.3)| yes          | yes        |
/// | `csv_field`        | quoted when it holds `, " CR LF`, with `"` doubled                    | RFC 4180 (2)       | no           | yes        |
///
/// `escape<C>` writes the inside of the construct (no surrounding quotes for JSON or an attribute; CSV's quotes are
/// part of the field). Every escape that emits UTF-8 into a format that requires it (XML, JSON, URLs) validates its
/// input first (`strings/utf8.hpp`) and refuses invalid text with `text_errc::invalid_utf8` and the offset: never
/// passed through, never replaced. `unescape<C>` refuses what the format does not define (`text_errc::malformed`).
/// The checking contexts are `checked_text_fn`s (`strings/checked.hpp`, results); the others `text_fn`s
/// (`strings/text.hpp`); both give a `std::string`, a sink, a size, `into<N>` and `fixed_v`, so an escaped constant
/// is made by the compiler:
///
/// \snippet strings/escape_demo.cpp escape
///
/// `escape_html` and `unescape_html` are `escape<html_text>` and `unescape<html_text>` by another name.
///
/// **SQL.** There is no SQL string-literal escape, by design: values are bound parameters (`sql_param`,
/// `concepts/sql_dialect.hpp`). An escaped literal is only as safe as the escaper's idea of the connection's character
/// set; with a multibyte set (GBK, Big5, SJIS) a byte that ends a character can be read as a quote, which is how
/// `mysql_real_escape_string` was defeated. Identifiers cannot be parameters, so `quote_identifier(id, open, close)`
/// quotes a name, doubling the closing quote inside it (`"a""b"`; MySQL's backquotes, SQL Server's `[a]]b]`); the
/// dialects call it.
///
/// \snippet strings/escape_demo.cpp sql
///
/// **Relationships.** `strings/text.hpp`, `strings/checked.hpp`, `strings/utf8.hpp`, `strings/inplace.hpp`;
/// `concepts/sql_dialect.hpp` (`append_quoted_identifier` calls `quote_identifier`); `ml/json_schema.hpp` writes its
/// JSON strings with the `json_string` writer. Group: \ref core.
///
/// **Implementations / variants.** One writer per context; `html_text` and `html_attribute` share one, with their
/// tables of entities, as do the XML pair.
///
/// **Guarantees.** `constexpr`; the sizes, sinks and `into` are `noexcept` and allocation-free; O(length).
/// `unescape<C>(escape<C>(s)) == s` for every context with an `unescape` and every `s` its `escape` accepts.
///
/// **Errors.** `text_error` (`invalid_utf8`, `not_allowed`, `malformed`, `too_long` for `into`), with the byte offset.
///
/// **Performance.** Not benchmarked: one pass to check, one to write, a byte at a time.
///
/// **Tests and demos.** `tests/strings/escape_test.cpp` (each standard's examples, every byte round-tripped, every
/// refusal and its offset), `demos/strings/escape_demo.cpp`.
///
/// **Dependencies.** `<array>`, `<cstddef>`, `<cstdint>`, `<string_view>`, `strings/checked.hpp`,
/// `strings/text.hpp`, `strings/utf8.hpp`.
///
/// **Known issues and gotchas.** HTML escaping is for element text and quoted attribute values, not for a
/// `<script>`, a `<style>`, a URL attribute or an unquoted attribute, which have rules of their own (put a URL through
/// `url_component` first). `unescape<html_text>` knows only the entities `escape` writes, as lodash's does. JSON's
/// `\u00xx` uses small hex digits, as nlohmann::json does; `url_component` capitals, as RFC 3986 recommends. `+` is a
/// plus in a URL component, not a space (that is HTML forms' encoding).
///
/// **Status.** Experimental, new in 0.29.0.

#ifndef snicholls_core_strings_escape_hpp
#define snicholls_core_strings_escape_hpp

#include <snicholls/core/strings/checked.hpp>
#include <snicholls/core/strings/text.hpp>
#include <snicholls/core/strings/utf8.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace snicholls::strings {

    /// \brief Element content of an HTML document.
    /// \ingroup core
    struct html_text {};
    /// \brief A quoted attribute value in HTML.
    /// \ingroup core
    struct html_attribute {};
    /// \brief Character data of an XML element.
    /// \ingroup core
    struct xml_text {};
    /// \brief A quoted attribute value in XML.
    /// \ingroup core
    struct xml_attribute {};
    /// \brief The characters between the quotes of a JSON string.
    /// \ingroup core
    struct json_string {};
    /// \brief One component of a URL: a path segment, a query name or value.
    /// \ingroup core
    struct url_component {};
    /// \brief One field of a CSV record.
    /// \ingroup core
    struct csv_field {};

    /// \cond
    namespace detail {

        struct entity {
            char c;
            std::string_view text;
        };

        inline constexpr auto html_text_entities = std::to_array<entity>({
            {'&', "&amp;"}, {'<', "&lt;"}, {'>', "&gt;"}, {'"', "&quot;"}, {'\'', "&#39;"},
        });
        inline constexpr auto html_attribute_entities = std::to_array<entity>({
            {'&', "&amp;"}, {'<', "&lt;"}, {'>', "&gt;"}, {'"', "&quot;"}, {'\'', "&#39;"}, {'`', "&#96;"},
        });
        inline constexpr auto xml_text_entities = std::to_array<entity>({
            {'&', "&amp;"}, {'<', "&lt;"}, {'>', "&gt;"},
        });
        inline constexpr auto xml_attribute_entities = std::to_array<entity>({
            {'&', "&amp;"}, {'<', "&lt;"}, {'>', "&gt;"}, {'"', "&quot;"}, {'\'', "&apos;"},
            {'\t', "&#9;"}, {'\n', "&#10;"}, {'\r', "&#13;"},
        });

        template <class Put>
        constexpr void put_all(Put& put, std::string_view s) noexcept(noexcept(put('a')))
        {
            for (const char c : s)
                put(c);
        }

        template <const auto& Table>
        struct entity_writer {
            template <class Put>
            static constexpr void write(std::string_view in, Put& put) noexcept(noexcept(put('a')))
            {
                for (const char c : in) {
                    std::string_view out(&c, 1);
                    for (const auto& e : Table)
                        if (e.c == c) out = e.text;
                    detail::put_all(put, out);
                }
            }
        };

        template <const auto& Table>
        struct entity_reader {
            template <class Put>
            static constexpr void write(std::string_view in, Put& put) noexcept(noexcept(put('a')))
            {
                for (std::size_t i = 0; i < in.size();) {
                    bool replaced = false;
                    if (in[i] == '&')
                        for (const auto& e : Table)
                            if (in.substr(i, e.text.size()) == e.text) {
                                put(e.c);
                                i += e.text.size();
                                replaced = true;
                                break;
                            }
                    if (!replaced)
                        put(in[i++]);
                }
            }
        };

        constexpr result<void, text_error> check_utf8(std::string_view in) noexcept
        {
            if (const auto v = validate_utf8(in); v.is_err())
                return err(text_error{text_errc::invalid_utf8, v.unwrap_err().offset});
            return ok();
        }

        // XML 1.0's Char: tab, line feed, carriage return, U+0020 and up, but not U+FFFE or U+FFFF
        template <const auto& Table>
        struct xml_writer : entity_writer<Table> {
            static constexpr result<void, text_error> check(std::string_view in) noexcept
            {
                if (const auto v = check_utf8(in); v.is_err())
                    return v;
                for (std::size_t i = 0; i < in.size(); ++i) {
                    const auto b = static_cast<unsigned char>(in[i]);
                    if (b < 0x20 && b != '\t' && b != '\n' && b != '\r')
                        return err(text_error{text_errc::not_allowed, i});
                    if (b == 0xEF && i + 2 < in.size() && static_cast<unsigned char>(in[i + 1]) == 0xBF &&
                        (static_cast<unsigned char>(in[i + 2]) & 0xFE) == 0xBE)
                        return err(text_error{text_errc::not_allowed, i});
                }
                return ok();
            }
        };

        inline constexpr char hex_lower[] = "0123456789abcdef";
        inline constexpr char hex_upper[] = "0123456789ABCDEF";

        constexpr int hex_value(char c) noexcept
        {
            if (c >= '0' && c <= '9')
                return c - '0';
            if (c >= 'a' && c <= 'f')
                return c - 'a' + 10;
            if (c >= 'A' && c <= 'F')
                return c - 'A' + 10;
            return -1;
        }

        // RFC 8259's escapes, nlohmann::json's choices (short forms, \u00xx in small digits, nothing else escaped);
        // ml/json_schema.hpp writes its strings with it, unchecked, as nlohmann::json's dump does
        struct json_writer {
            template <class Put>
            static constexpr void write(std::string_view in, Put& put) noexcept(noexcept(put('a')))
            {
                for (const char c : in) {
                    switch (c) {
                    case '"': put_all(put, "\\\""); break;
                    case '\\': put_all(put, "\\\\"); break;
                    case '\b': put_all(put, "\\b"); break;
                    case '\f': put_all(put, "\\f"); break;
                    case '\n': put_all(put, "\\n"); break;
                    case '\r': put_all(put, "\\r"); break;
                    case '\t': put_all(put, "\\t"); break;
                    default:
                        if (static_cast<unsigned char>(c) < 0x20) {
                            put_all(put, "\\u00");
                            put(hex_lower[(static_cast<unsigned char>(c) >> 4) & 0xf]);
                            put(hex_lower[static_cast<unsigned char>(c) & 0xf]);
                        } else {
                            put(c);
                        }
                    }
                }
            }
        };

        struct json_checked_writer : json_writer {
            static constexpr result<void, text_error> check(std::string_view in) noexcept { return check_utf8(in); }
        };

        // A JSON string's body to UTF-8; with a no-op sink, the check
        template <class Put>
        constexpr result<void, text_error> json_decode(std::string_view in, Put& put) noexcept(noexcept(put('a')))
        {
            if (const auto v = check_utf8(in); v.is_err())
                return v;
            const auto bad = [](std::size_t at) { return err(text_error{text_errc::malformed, at}); };
            const auto hex4 = [&](std::size_t at, std::uint32_t& v) {
                if (at + 4 > in.size())
                    return false;
                v = 0;
                for (std::size_t k = 0; k < 4; ++k) {
                    const int h = hex_value(in[at + k]);
                    if (h < 0)
                        return false;
                    v = (v << 4) | static_cast<std::uint32_t>(h);
                }
                return true;
            };
            for (std::size_t i = 0; i < in.size();) {
                const char c = in[i];
                if (c == '"' || static_cast<unsigned char>(c) < 0x20)
                    return bad(i);   // RFC 8259: a quote or a control character inside a string must be escaped
                if (c != '\\') {
                    put(c);
                    ++i;
                    continue;
                }
                if (i + 1 >= in.size())
                    return bad(i);
                const char e = in[i + 1];
                const char simple = e == '"' ? '"' : e == '\\' ? '\\' : e == '/' ? '/' : e == 'b' ? '\b' : e == 'f' ? '\f'
                                  : e == 'n' ? '\n' : e == 'r' ? '\r' : e == 't' ? '\t' : '\0';
                if (simple != '\0') {
                    put(simple);
                    i += 2;
                    continue;
                }
                std::uint32_t u = 0;
                if (e != 'u' || !hex4(i + 2, u))
                    return bad(i);
                std::size_t next = i + 6;
                if (u >= 0xDC00 && u <= 0xDFFF)
                    return bad(i);   // a low surrogate first
                if (u >= 0xD800 && u <= 0xDBFF) {
                    std::uint32_t lo = 0;
                    if (next + 1 >= in.size() || in[next] != '\\' || in[next + 1] != 'u' || !hex4(next + 2, lo) || lo < 0xDC00 || lo > 0xDFFF)
                        return bad(i);   // an unpaired high surrogate
                    u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
                    next += 6;
                }
                encode_utf8_to(static_cast<char32_t>(u), put);
                i = next;
            }
            return ok();
        }

        struct json_reader {
            static constexpr result<void, text_error> check(std::string_view in) noexcept
            {
                auto none = [](char) noexcept {};
                return json_decode(in, none);
            }
            template <class Put>
            static constexpr void write(std::string_view in, Put& put) noexcept(noexcept(put('a')))
            {
                static_cast<void>(json_decode(in, put));
            }
        };

        constexpr bool url_unreserved(char c) noexcept
        {
            return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '.' ||
                   c == '_' || c == '~';
        }

        struct url_writer {
            static constexpr result<void, text_error> check(std::string_view in) noexcept { return check_utf8(in); }
            template <class Put>
            static constexpr void write(std::string_view in, Put& put) noexcept(noexcept(put('a')))
            {
                for (const char c : in) {
                    if (url_unreserved(c)) {
                        put(c);
                    } else {
                        put('%');
                        put(hex_upper[(static_cast<unsigned char>(c) >> 4) & 0xf]);
                        put(hex_upper[static_cast<unsigned char>(c) & 0xf]);
                    }
                }
            }
        };

        // Percent-decoding; the bytes it makes must be UTF-8
        template <class Put>
        constexpr result<void, text_error> url_decode(std::string_view in, Put& put) noexcept(noexcept(put('a')))
        {
            utf8_checker utf8;
            for (std::size_t i = 0; i < in.size();) {
                char b = in[i];
                std::size_t next = i + 1;
                if (b == '%') {
                    const int hi = i + 2 < in.size() ? hex_value(in[i + 1]) : -1;
                    const int lo = hi >= 0 ? hex_value(in[i + 2]) : -1;
                    if (lo < 0)
                        return err(text_error{text_errc::malformed, i});
                    b = static_cast<char>((hi << 4) | lo);
                    next = i + 3;
                }
                if (!utf8.feed(b))
                    return err(text_error{text_errc::invalid_utf8, i});
                put(b);
                i = next;
            }
            if (!utf8.finish())
                return err(text_error{text_errc::invalid_utf8, in.size()});
            return ok();
        }

        struct url_reader {
            static constexpr result<void, text_error> check(std::string_view in) noexcept
            {
                auto none = [](char) noexcept {};
                return url_decode(in, none);
            }
            template <class Put>
            static constexpr void write(std::string_view in, Put& put) noexcept(noexcept(put('a')))
            {
                static_cast<void>(url_decode(in, put));
            }
        };

        struct csv_writer {
            template <class Put>
            static constexpr void write(std::string_view in, Put& put) noexcept(noexcept(put('a')))
            {
                if (in.find_first_of(",\"\r\n") == std::string_view::npos) {
                    put_all(put, in);
                    return;
                }
                put('"');
                for (const char c : in) {
                    if (c == '"')
                        put('"');
                    put(c);
                }
                put('"');
            }
        };

        template <class Put>
        constexpr result<void, text_error> csv_decode(std::string_view in, Put& put) noexcept(noexcept(put('a')))
        {
            if (in.empty() || in.front() != '"') {
                if (const auto at = in.find_first_of(",\"\r\n"); at != std::string_view::npos)
                    return err(text_error{text_errc::malformed, at});   // these must be quoted
                put_all(put, in);
                return ok();
            }
            if (in.size() < 2 || in.back() != '"')
                return err(text_error{text_errc::malformed, in.size()});   // no closing quote
            for (std::size_t i = 1; i + 1 < in.size(); ++i) {
                if (in[i] == '"') {
                    if (i + 2 >= in.size() || in[i + 1] != '"')
                        return err(text_error{text_errc::malformed, i});   // a quote not doubled
                    ++i;
                }
                put(in[i]);
            }
            return ok();
        }

        struct csv_reader {
            static constexpr result<void, text_error> check(std::string_view in) noexcept
            {
                auto none = [](char) noexcept {};
                return csv_decode(in, none);
            }
            template <class Put>
            static constexpr void write(std::string_view in, Put& put) noexcept(noexcept(put('a')))
            {
                static_cast<void>(csv_decode(in, put));
            }
        };

        struct quote_identifier_writer {
            template <class Put>
            static constexpr void write(std::string_view in, Put& put, char open = '"', char close = '"') noexcept(noexcept(put('a')))
            {
                put(open);
                for (const char c : in) {
                    if (c == close)
                        put(close);
                    put(c);
                }
                put(close);
            }
        };

    } // namespace detail
    /// \endcond

    /// \brief What escaping and unescaping mean in a context: `escaper` and, where the format can be read back,
    /// `unescaper`, each a `text_fn` or a `checked_text_fn`. Specialised for each context above.
    /// \ingroup core
    /// \tparam Context The context type.
    template <class Context>
    struct escape_traits;

    /// \brief HTML element content: lodash's five entities.
    /// \ingroup core
    template <>
    struct escape_traits<html_text> {
        using escaper = text_fn<detail::entity_writer<detail::html_text_entities>>;    ///< `& < > " '`
        using unescaper = text_fn<detail::entity_reader<detail::html_text_entities>>;  ///< those five back
    };

    /// \brief A quoted HTML attribute: the five and the backquote.
    /// \ingroup core
    template <>
    struct escape_traits<html_attribute> {
        using escaper = text_fn<detail::entity_writer<detail::html_attribute_entities>>;    ///< `& < > " '` and the backquote
        using unescaper = text_fn<detail::entity_reader<detail::html_attribute_entities>>;  ///< those six back
    };

    /// \brief XML character data: `& < >`, checked.
    /// \ingroup core
    template <>
    struct escape_traits<xml_text> {
        using escaper = checked_text_fn<detail::xml_writer<detail::xml_text_entities>>;  ///< checked UTF-8 and XML Char
    };

    /// \brief A quoted XML attribute: `& < > " '` and the white space normalisation would change, checked.
    /// \ingroup core
    template <>
    struct escape_traits<xml_attribute> {
        using escaper = checked_text_fn<detail::xml_writer<detail::xml_attribute_entities>>;  ///< checked UTF-8 and XML Char
    };

    /// \brief The body of a JSON string, checked; read back with surrogate pairs joined.
    /// \ingroup core
    template <>
    struct escape_traits<json_string> {
        using escaper = checked_text_fn<detail::json_checked_writer>;  ///< RFC 8259 escapes, checked UTF-8
        using unescaper = checked_text_fn<detail::json_reader>;        ///< every RFC 8259 escape, to UTF-8
    };

    /// \brief A URL component, percent-encoded, checked.
    /// \ingroup core
    template <>
    struct escape_traits<url_component> {
        using escaper = checked_text_fn<detail::url_writer>;    ///< all but the unreserved set as `%XX`
        using unescaper = checked_text_fn<detail::url_reader>;  ///< `%XX` to bytes, which must be UTF-8
    };

    /// \brief A CSV field.
    /// \ingroup core
    template <>
    struct escape_traits<csv_field> {
        using escaper = text_fn<detail::csv_writer>;              ///< quoted when needed, `"` doubled
        using unescaper = checked_text_fn<detail::csv_reader>;    ///< the quotes removed, `""` to `"`
    };

    /// \brief `escape<C>(s)`: `s` made safe inside the context `C` (`html_text`, `json_string`, ...).
    /// \ingroup core
    /// \tparam Context The context.
    template <class Context>
    inline constexpr typename escape_traits<Context>::escaper escape{};

    /// \brief `unescape<C>(s)`: what `escape<C>` wrote, read back; for the contexts that can be read back.
    /// \ingroup core
    /// \tparam Context The context.
    template <class Context>
    inline constexpr typename escape_traits<Context>::unescaper unescape{};

    /// \brief `escape_html(s)`: `escape<html_text>`, lodash's `escape`.
    /// \ingroup core
    inline constexpr const auto& escape_html = escape<html_text>;
    /// \brief `unescape_html(s)`: `unescape<html_text>`, lodash's `unescape`.
    /// \ingroup core
    inline constexpr const auto& unescape_html = unescape<html_text>;

    /// \brief `quote_identifier(id, open = '"', close = '"')`: an SQL identifier between quotes, each `close` inside
    /// doubled: `"a""b"`, MySQL's backquotes, SQL Server's `[a]]b]`. Values are never quoted: they are parameters.
    /// \ingroup core
    inline constexpr text_fn<detail::quote_identifier_writer> quote_identifier{};

} // namespace snicholls::strings

#endif // snicholls_core_strings_escape_hpp
