//
//  utf8.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief UTF-8 in one place: strict validation with the byte offset of the first error, decoding (one code point,
///        or every one), encoding, and a byte-at-a-time checker. `constexpr`, `noexcept`, no allocation.
/// \ingroup core
///
/// **Overview.** Text crosses into JSON, XML, a URL, a database or a tokenizer as UTF-8, and every one of them is
/// wrong in its own way when the bytes are not: a database rejects the row (or worse, with a legacy character set,
/// stores mojibake), a JSON parser refuses the document, a tokenizer splits nonsense. The rules are Unicode's Table
/// 3-7, strictly: no overlong forms, no surrogates (U+D800 to U+DFFF), nothing past U+10FFFF, no sequence cut short.
///
/// | function                          | does                                                                      |
/// | --------------------------------- | ------------------------------------------------------------------------- |
/// | `validate_utf8(s)`                | `result<void, utf8_error>`: the first error's kind and byte offset         |
/// | `is_valid_utf8(s)`                | the same as a `bool`                                                      |
/// | `decode_utf8(s, at)`              | the code point at a byte offset and its length; an invalid byte is one byte of U+FFFD with `valid == false` |
/// | `for_each_code_point(s, f)`       | `f(cp)` for each code point, stopping at the first error, which it returns |
/// | `encode_utf8_to(cp, put)`         | the bytes of `cp` to a sink; `false` and nothing written for a surrogate or a value past U+10FFFF |
/// | `encode_utf8(cp, out)`            | into a buffer, a surrogate or a value past U+10FFFF written as U+FFFD     |
/// | `utf8_length(cp)`                 | the encoded length, 1 to 4                                                |
/// | `replace_invalid_utf8(s, out)`    | a copy with each invalid byte replaced by U+FFFD (lossy, as llama.cpp and Hugging Face decode) |
/// | `utf8_checker`                    | the same rules fed one byte at a time, for bytes made on the fly (percent-decoding) |
///
/// \snippet strings/utf8_demo.cpp utf8
///
/// **Relationships.** `strings/escape.hpp` validates with it before every escape that emits UTF-8 (JSON, XML, URLs);
/// `ml/unicode.hpp` re-exports the decoder for the tokenizers; `sql_value.hpp`'s `sql_check_text` refuses a text
/// parameter that is not UTF-8 before it reaches an engine. Group: \ref core.
///
/// **Implementations / variants.** One decoder: every function here, and `utf8_checker`, apply `decode_utf8`'s rules.
///
/// **Guarantees.** `constexpr`, `noexcept` (for a `noexcept` callback), allocation-free; O(length).
///
/// **Errors.** `validate_utf8` and `for_each_code_point` return `utf8_error`: a `utf8_errc` and the byte offset of the
/// sequence that is wrong.
///
/// **Performance.** `benchmarks/ml/unicode_benchmark.cpp` measures the decoder (267 MiB/s with classification, Apple
/// clang 17, Release, 2026-11-19).
///
/// **Tests and demos.** `tests/strings/utf8_test.cpp` (Table 3-7's edges, every error kind and offset, every code
/// point encoded and decoded back), `demos/strings/utf8_demo.cpp`; the decoder's older tests in
/// `tests/ml/unicode_test.cpp` still run through `ml::`.
///
/// **Dependencies.** `<cstddef>`, `<cstdint>`, `<span>`, `<string_view>`, `result.hpp`.
///
/// **Known issues and gotchas.** UTF-8 only: no UTF-16 or Latin-1 conversions (they belong at the edge that reads such
/// input). A byte-order mark (EF BB BF) is valid UTF-8 (U+FEFF) and is not removed.
///
/// **Status.** Experimental, new in 0.29.0 (the decoder and encoder were `ml/unicode.hpp`'s from 0.17.0).

#ifndef snicholls_core_strings_utf8_hpp
#define snicholls_core_strings_utf8_hpp

#include <snicholls/core/result.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace snicholls::strings {

    /// \brief U+FFFD REPLACEMENT CHARACTER, what an invalid byte decodes as.
    /// \ingroup core
    inline constexpr char32_t replacement_character = U'�';

    /// \brief Why bytes are not UTF-8.
    /// \ingroup core
    enum class utf8_errc : std::uint8_t {
        truncated = 1,            ///< a sequence cut short by the end of the text
        bad_continuation = 2,     ///< a byte inside a sequence that is not a continuation byte (10xxxxxx)
        unexpected_continuation,  ///< a continuation byte where a sequence should start
        overlong,                 ///< a longer form than the code point needs (C0, C1, E0 80-9F, F0 80-8F)
        surrogate,                ///< U+D800 to U+DFFF, which UTF-8 never encodes (ED A0-BF)
        too_large,                ///< past U+10FFFF (F4 90-BF, F5 to F7)
        invalid_byte,             ///< F8 to FF, which never appear in UTF-8
    };

    /// \brief The first error in a text: what, and where.
    /// \ingroup core
    struct utf8_error {
        utf8_errc code{utf8_errc::truncated};  ///< what is wrong
        std::size_t offset = 0;                ///< the byte offset of the sequence that is wrong
        /// \brief Equality of both members.
        friend constexpr bool operator==(const utf8_error&, const utf8_error&) noexcept = default;
    };

    /// \brief One decoded code point: its value, the bytes it took, and whether those bytes were valid UTF-8.
    /// \ingroup core
    struct utf8_decoded {
        char32_t code_point;   ///< The code point, or U+FFFD for an invalid byte.
        std::uint8_t length;   ///< The bytes consumed: 1 to 4, and 1 for an invalid byte; 0 only at the end of the text.
        bool valid;            ///< False when the byte at the offset does not start a well-formed sequence.
    };

    /// \brief Decodes the code point at byte `at` of `text`, strictly (Unicode Table 3-7).
    /// \ingroup core
    /// \param text UTF-8 bytes.
    /// \param at A byte offset; at or past the end gives `{0, 0, false}`.
    /// \return The code point and its length; an invalid byte is one byte of U+FFFD with `valid == false`.
    [[nodiscard]] constexpr utf8_decoded decode_utf8(std::string_view text, std::size_t at) noexcept
    {
        if (at >= text.size())
            return {0, 0, false};
        const auto byte = [&](std::size_t i) -> std::uint32_t { return static_cast<unsigned char>(text[at + i]); };
        const std::size_t left = text.size() - at;
        const std::uint32_t b0 = byte(0);
        constexpr utf8_decoded bad{replacement_character, 1, false};
        if (b0 < 0x80)
            return {b0, 1, true};
        const auto cont = [&](std::size_t i, std::uint32_t lo = 0x80, std::uint32_t hi = 0xBF) {
            return i < left && byte(i) >= lo && byte(i) <= hi;
        };
        if (b0 >= 0xC2 && b0 <= 0xDF)
            return cont(1) ? utf8_decoded{((b0 & 0x1F) << 6) | (byte(1) & 0x3F), 2, true} : bad;
        if (b0 >= 0xE0 && b0 <= 0xEF) {
            const std::uint32_t lo = b0 == 0xE0 ? 0xA0 : 0x80, hi = b0 == 0xED ? 0x9F : 0xBF;
            if (!cont(1, lo, hi) || !cont(2))
                return bad;
            return {((b0 & 0x0F) << 12) | ((byte(1) & 0x3F) << 6) | (byte(2) & 0x3F), 3, true};
        }
        if (b0 >= 0xF0 && b0 <= 0xF4) {
            const std::uint32_t lo = b0 == 0xF0 ? 0x90 : 0x80, hi = b0 == 0xF4 ? 0x8F : 0xBF;
            if (!cont(1, lo, hi) || !cont(2) || !cont(3))
                return bad;
            return {((b0 & 0x07) << 18) | ((byte(1) & 0x3F) << 12) | ((byte(2) & 0x3F) << 6) | (byte(3) & 0x3F), 4, true};
        }
        return bad;
    }

    /// \brief Why the sequence at byte `at` is not UTF-8 (`decode_utf8(text, at).valid` is false).
    /// \ingroup core
    /// \param text The bytes.
    /// \param at   The offset of a sequence `decode_utf8` refused.
    /// \return The reason.
    [[nodiscard]] constexpr utf8_errc utf8_error_at(std::string_view text, std::size_t at) noexcept
    {
        const auto byte = [&](std::size_t i) -> std::uint32_t { return static_cast<unsigned char>(text[at + i]); };
        const std::uint32_t b0 = byte(0);
        if (b0 >= 0x80 && b0 <= 0xBF)
            return utf8_errc::unexpected_continuation;
        if (b0 == 0xC0 || b0 == 0xC1)
            return utf8_errc::overlong;
        if (b0 >= 0xF5 && b0 <= 0xF7)
            return utf8_errc::too_large;
        if (b0 >= 0xF8)
            return utf8_errc::invalid_byte;
        const std::size_t need = b0 >= 0xF0 ? 4 : b0 >= 0xE0 ? 3 : 2;
        for (std::size_t i = 1; i < need; ++i) {
            if (at + i >= text.size())
                return utf8_errc::truncated;
            const std::uint32_t b = byte(i);
            if (b < 0x80 || b > 0xBF)
                return utf8_errc::bad_continuation;
            if (i == 1) {
                if ((b0 == 0xE0 && b < 0xA0) || (b0 == 0xF0 && b < 0x90))
                    return utf8_errc::overlong;
                if (b0 == 0xED && b > 0x9F)
                    return utf8_errc::surrogate;
                if (b0 == 0xF4 && b > 0x8F)
                    return utf8_errc::too_large;
            }
        }
        return utf8_errc::bad_continuation;   // not reached for a sequence decode_utf8 refused
    }

    /// \brief The first error in `text`, if any.
    /// \ingroup core
    /// \param text Any bytes.
    /// \return Success, or the kind and byte offset of the first sequence that is not UTF-8.
    [[nodiscard]] constexpr result<void, utf8_error> validate_utf8(std::string_view text) noexcept
    {
        for (std::size_t i = 0; i < text.size();) {
            const utf8_decoded d = decode_utf8(text, i);
            if (!d.valid)
                return err(utf8_error{utf8_error_at(text, i), i});
            i += d.length;
        }
        return ok();
    }

    /// \brief Whether text is well-formed UTF-8 throughout.
    /// \ingroup core
    /// \param text Any bytes.
    /// \return True when every byte belongs to a valid sequence.
    [[nodiscard]] constexpr bool is_valid_utf8(std::string_view text) noexcept
    {
        for (std::size_t i = 0; i < text.size();) {
            const utf8_decoded d = decode_utf8(text, i);
            if (!d.valid)
                return false;
            i += d.length;
        }
        return true;
    }

    /// \brief `f(cp)` for each code point of `text`, in order, until the first error.
    /// \ingroup core
    /// \param text UTF-8 bytes.
    /// \param f    A callable taking a `char32_t`.
    /// \return Success, or the first error (after `f` has seen every code point before it).
    template <class F>
    constexpr result<void, utf8_error> for_each_code_point(std::string_view text, F&& f) noexcept(noexcept(f(char32_t{})))
    {
        for (std::size_t i = 0; i < text.size();) {
            const utf8_decoded d = decode_utf8(text, i);
            if (!d.valid)
                return err(utf8_error{utf8_error_at(text, i), i});
            f(d.code_point);
            i += d.length;
        }
        return ok();
    }

    /// \cond
    namespace detail {
        // The bit layout of UTF-8 for any value, unchecked (a surrogate is written as its three bytes): one copy, used by
        // the strict encoders below and by ml/json_schema.hpp, which reproduces another program's bytes
        template <class Put>
        constexpr void utf8_bits(std::uint32_t c, Put&& put) noexcept(noexcept(put('a')))
        {
            if (c < 0x80) {
                put(static_cast<char>(c));
            } else if (c < 0x800) {
                put(static_cast<char>(0xc0 | (c >> 6)));
                put(static_cast<char>(0x80 | (c & 0x3f)));
            } else if (c < 0x10000) {
                put(static_cast<char>(0xe0 | (c >> 12)));
                put(static_cast<char>(0x80 | ((c >> 6) & 0x3f)));
                put(static_cast<char>(0x80 | (c & 0x3f)));
            } else {
                put(static_cast<char>(0xf0 | (c >> 18)));
                put(static_cast<char>(0x80 | ((c >> 12) & 0x3f)));
                put(static_cast<char>(0x80 | ((c >> 6) & 0x3f)));
                put(static_cast<char>(0x80 | (c & 0x3f)));
            }
        }
    } // namespace detail
    /// \endcond

    /// \brief Whether `cp` is a Unicode scalar value: at most U+10FFFF and not a surrogate.
    /// \ingroup core
    /// \param cp The value.
    /// \return `true` when UTF-8 can encode it.
    [[nodiscard]] constexpr bool is_scalar_value(char32_t cp) noexcept { return cp <= 0x10FFFF && (cp < 0xD800 || cp > 0xDFFF); }

    /// \brief The UTF-8 bytes of `cp`, each handed to `put`, strictly.
    /// \ingroup core
    /// \param cp  The code point.
    /// \param put A callable taking a `char`.
    /// \return `false`, and nothing written, for a surrogate or a value past U+10FFFF.
    template <class Put>
    constexpr bool encode_utf8_to(char32_t cp, Put&& put) noexcept(noexcept(put('a')))
    {
        if (!is_scalar_value(cp))
            return false;
        detail::utf8_bits(static_cast<std::uint32_t>(cp), put);
        return true;
    }

    /// \brief The UTF-8 length of a code point: 1 to 4 (a surrogate or a value past U+10FFFF counts as U+FFFD's 3).
    /// \ingroup core
    /// \param cp The code point.
    /// \return Its encoded length in bytes.
    [[nodiscard]] constexpr std::size_t utf8_length(char32_t cp) noexcept
    {
        if (cp < 0x80)
            return 1;
        if (cp < 0x800)
            return 2;
        if (cp < 0x10000 || cp > 0x10FFFF)
            return 3;
        return 4;
    }

    /// \brief Encodes a code point as UTF-8; a surrogate or a value past U+10FFFF is written as U+FFFD.
    /// \ingroup core
    /// \param cp The code point.
    /// \param out At least `utf8_length(cp)` bytes.
    /// \return The bytes written: 1 to 4.
    constexpr std::size_t encode_utf8(char32_t cp, char* out) noexcept
    {
        std::size_t n = 0;
        detail::utf8_bits(static_cast<std::uint32_t>(is_scalar_value(cp) ? cp : replacement_character),
                          [&](char c) noexcept { out[n++] = c; });
        return n;
    }

    /// \brief Copies text with every invalid byte replaced by U+FFFD, as llama.cpp and Hugging Face's lossy decoding
    /// treat it.
    /// \ingroup core
    /// \param text Any bytes.
    /// \param out At least `3 * text.size()` bytes.
    /// \return The bytes written.
    constexpr std::size_t replace_invalid_utf8(std::string_view text, std::span<char> out) noexcept
    {
        std::size_t at = 0;
        for (std::size_t i = 0; i < text.size();) {
            const utf8_decoded d = decode_utf8(text, i);
            if (d.valid)
                for (std::size_t k = 0; k < d.length; ++k)
                    out[at++] = text[i + k];
            else
                at += encode_utf8(replacement_character, out.data() + at);
            i += d.length;
        }
        return at;
    }

    /// \brief The UTF-8 rules applied to bytes fed one at a time: for text produced on the fly (percent-decoding, a
    /// stream), so it is checked without being stored.
    /// \ingroup core
    class utf8_checker {
    public:
        /// \brief Feeds one byte.
        /// \param c The byte.
        /// \return `false` once the bytes so far cannot be the start of valid UTF-8 (it stays false).
        constexpr bool feed(char c) noexcept
        {
            if (failed_)
                return false;
            pending_[size_++] = c;
            const auto b0 = static_cast<unsigned char>(pending_[0]);
            const std::size_t need = b0 < 0x80 ? 1 : b0 >= 0xF0 ? 4 : b0 >= 0xE0 ? 3 : 2;
            const std::string_view seq(pending_, size_);
            const utf8_decoded d = decode_utf8(seq, 0);
            if (size_ < need && b0 >= 0xC2 && b0 <= 0xF4) {
                // incomplete: refused only if a complete sequence can no longer begin this way
                if (d.valid || utf8_error_at(seq, 0) == utf8_errc::truncated)
                    return true;
                failed_ = true;
                return false;
            }
            failed_ = !d.valid;
            size_ = 0;
            return !failed_;
        }

        /// \brief Whether everything fed is complete, valid UTF-8.
        /// \return `true` when no sequence is invalid or left unfinished.
        [[nodiscard]] constexpr bool finish() const noexcept { return !failed_ && size_ == 0; }

    private:
        char pending_[4]{};
        std::size_t size_ = 0;
        bool failed_ = false;
    };

} // namespace snicholls::strings

#endif // snicholls_core_strings_utf8_hpp
