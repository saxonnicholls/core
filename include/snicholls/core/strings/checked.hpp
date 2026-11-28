//
//  checked.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `strings::checked_text_fn`, the shape of a `strings/` transformation that can refuse its input (invalid UTF-8,
///        a character the format does not allow, a malformed escape), and `text_error`, what it refuses with.
/// \ingroup core
///
/// **Overview.** Some transformations must not produce output from bad input: JSON, XML and URLs are UTF-8, so text
/// that is not is refused, never passed through and never silently replaced; `unescape` of a malformed JSON string or
/// CSV field is an error, not a guess. Such a transformation checks the whole input first, then writes, so a sink never
/// sees half a result. It has the outputs of `strings::text_fn`, each a `result`:
///
/// | call                       | gives                                                        |
/// | -------------------------- | ------------------------------------------------------------ |
/// | `f.check(s)`               | `result<void, text_error>`                                   |
/// | `f(s)`                     | `result<std::string, text_error>`                            |
/// | `f.write(put, s)`          | `result<void, text_error>`, nothing written on an error      |
/// | `f.size(s)`                | `result<std::size_t, text_error>`                            |
/// | `strings::into<N>(f, s)`   | `result<inplace_string<N>, text_error>` (`strings/inplace.hpp`), `too_long` when it does not fit |
/// | `fixed_v<f, "literal">`    | a `fixed_string` by the compiler; refused input does not compile |
///
/// \snippet strings/checked_demo.cpp checked
///
/// **Relationships.** `strings/text.hpp` (the unchecked shape), `strings/escape.hpp` (the escapes that check),
/// `strings/utf8.hpp`, `result.hpp`. Group: \ref core.
///
/// **Implementations / variants.** One shape; the writers are the caller's or `strings/escape.hpp`'s.
///
/// **Guarantees.** `constexpr`; `check`, `write` (for a `noexcept` sink) and `size` are `noexcept`; `f(s)` may throw
/// `std::bad_alloc`. On an error nothing is written.
///
/// **Errors.** `text_error`: a `text_errc` and the byte offset in the input where the problem is.
/// `exact_size` (what `fixed_v` calls) throws `bad_result_access` for refused input, which at compile time is a
/// compile error.
///
/// **Performance.** Two passes over the input (check, then write). Not benchmarked on its own.
///
/// **Tests and demos.** `tests/strings/checked_test.cpp`, `demos/strings/checked_demo.cpp`.
///
/// **Dependencies.** `<concepts>`, `<cstddef>`, `<cstdint>`, `<string>`, `<string_view>`, `<utility>`, `result.hpp`,
/// `strings/text.hpp`.
///
/// **Known issues and gotchas.** A checked transformation takes no parameters beyond its input.
///
/// **Status.** Experimental, new in 0.29.0.

#ifndef snicholls_core_strings_checked_hpp
#define snicholls_core_strings_checked_hpp

#include <snicholls/core/result.hpp>
#include <snicholls/core/strings/text.hpp>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

namespace snicholls::strings {

    /// \brief Why a checked transformation refused its input.
    /// \ingroup core
    enum class text_errc : std::uint8_t {
        invalid_utf8 = 1,  ///< the input is not UTF-8 (`strings/utf8.hpp`'s rules)
        not_allowed = 2,   ///< a character the output format cannot carry (a control character in XML)
        malformed = 3,     ///< an escape or a quoting the format does not define (`\x` in JSON, `%G1` in a URL)
        too_long = 4,      ///< the result does not fit the capacity asked for (`into<N>`)
    };

    /// \brief A refusal: what, and the byte offset in the input.
    /// \ingroup core
    struct text_error {
        text_errc code{text_errc::malformed};  ///< what is wrong
        std::size_t offset = 0;                ///< where, in bytes from the start of the input
        /// \brief Equality of both members.
        friend constexpr bool operator==(const text_error&, const text_error&) noexcept = default;
    };

    /// \brief A writer that can refuse: `W::check(in)` returns `result<void, text_error>` and `W::write(in, put)` writes
    /// input that passed.
    /// \ingroup core
    /// \tparam W The writer.
    template <class W>
    concept checked_writer = requires(std::string_view in) {
        { W::check(in) } -> std::same_as<result<void, text_error>>;
    };

    /// \brief A transformation that checks its input before writing anything.
    /// \ingroup core
    /// \tparam Writer A `checked_writer`.
    template <checked_writer Writer>
    struct checked_text_fn {
        /// \brief Whether the input would be accepted.
        /// \param s The input.
        /// \return Success, or the refusal.
        template <char_text S>
        [[nodiscard]] constexpr result<void, text_error> check(const S& s) const noexcept
        {
            return Writer::check(strings::view_of(s));
        }

        /// \brief The characters of the result to `put`, after the input is checked; nothing on an error.
        /// \tparam Put A callable taking a `char`.
        /// \param put The sink.
        /// \param s   The input.
        /// \return Success, or the refusal.
        template <class Put, char_text S>
        constexpr result<void, text_error> write(Put&& put, const S& s) const noexcept(noexcept(put('a')))
        {
            const std::string_view in = strings::view_of(s);
            if (const auto c = Writer::check(in); c.is_err())
                return err(c.unwrap_err());
            Writer::write(in, put);
            return ok();
        }

        /// \brief The length of the result.
        /// \param s The input.
        /// \return The number of characters, or the refusal.
        template <char_text S>
        [[nodiscard]] constexpr result<std::size_t, text_error> size(const S& s) const noexcept
        {
            std::size_t n = 0;
            if (const auto c = write([&n](char) noexcept { ++n; }, s); c.is_err())
                return err(c.unwrap_err());
            return ok(n);
        }

        /// \brief The result as a `std::string`.
        /// \param s The input.
        /// \return The new string, or the refusal.
        /// \throws std::bad_alloc when the string cannot grow.
        template <char_text S>
        [[nodiscard]] constexpr result<std::string, text_error> operator()(const S& s) const
        {
            std::string out;
            if (const auto c = write([&out](char ch) { out.push_back(ch); }, s); c.is_err())
                return err(c.unwrap_err());
            return ok(std::move(out));
        }

        /// \brief The length of the result for input that must be accepted: what `fixed_v` calls.
        /// \param s The input.
        /// \return The number of characters.
        /// \throws bad_result_access when the input is refused (at compile time, a compile error).
        template <char_text S>
        [[nodiscard]] constexpr std::size_t exact_size(const S& s) const
        {
            return size(s).unwrap();
        }

        /// \brief The characters of the result for input already checked: what `fixed_v` calls after `exact_size`.
        /// \tparam Put A callable taking a `char`.
        /// \param put The sink.
        /// \param s   The input, which `check` accepts.
        template <class Put, char_text S>
        constexpr void write_valid(Put&& put, const S& s) const noexcept(noexcept(put('a')))
        {
            Writer::write(strings::view_of(s), put);
        }
    };

} // namespace snicholls::strings

#endif // snicholls_core_strings_checked_hpp
