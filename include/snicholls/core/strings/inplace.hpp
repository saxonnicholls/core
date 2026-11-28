//
//  inplace.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `strings::into<N>(f, s, args...)`: any `strings/` transformation written into an `inplace_string<N>`, with
///        no allocation, refused rather than truncated when it does not fit.
/// \ingroup core
///
/// **Overview.** On a hot path, or at compile time with parameters, a converted name should not allocate: `into<N>`
/// runs the transformation's writer into a buffer of `N` characters and returns the `inplace_string<N>`, or
/// `inplace_string_errc::too_long` when the result has more than `N` characters (an identifier cut short is a
/// different identifier). It is the same bytes as `f(s, args...)`:
///
/// \snippet strings/inplace_demo.cpp inplace
///
/// It is a header of its own so that `strings/text.hpp`, and every transformation, stays free of `inplace_string`
/// and `result` (about 28,000 preprocessed lines with libc++) for a caller that wants only `std::string`s.
///
/// **Relationships.** `strings/text.hpp` (`text_fn`, `fixed_from_v` to turn the result into an exact
/// `fixed_string` at compile time), `containers/inplace_string.hpp`, `result.hpp`. Group: \ref core.
///
/// **Implementations / variants.** One.
///
/// **Guarantees.** `constexpr`, `noexcept` (for a writer that is, as every `strings/` writer is), allocation-free;
/// O(length of the result) plus one copy of at most `N` characters.
///
/// **Errors.** `inplace_string_errc::too_long` when the result has more than `N` characters; for a checked
/// transformation (`strings/checked.hpp`), its `text_error`, with `text_errc::too_long` for a result that does not fit.
///
/// **Performance.** `benchmarks/strings/case_benchmark.cpp`: `into<64>(snake_case, s)` against the hand-written split
/// and join into a buffer.
///
/// **Tests and demos.** `tests/strings/inplace_test.cpp`, `demos/strings/inplace_demo.cpp`.
///
/// **Dependencies.** `<cstddef>`, `<string_view>`, `containers/inplace_string.hpp`, `result.hpp`, `strings/checked.hpp`,
/// `strings/text.hpp`.
///
/// **Known issues and gotchas.** The buffer is `N` characters on the stack; for a large `N` at run time, prefer the
/// `std::string` form.
///
/// **Status.** Experimental, new in 0.29.0.

#ifndef snicholls_core_strings_inplace_hpp
#define snicholls_core_strings_inplace_hpp

#include <snicholls/core/containers/inplace_string.hpp>
#include <snicholls/core/result.hpp>
#include <snicholls/core/strings/checked.hpp>
#include <snicholls/core/strings/text.hpp>

#include <cstddef>
#include <string_view>

namespace snicholls::strings {

    /// \brief The result of `f(s, args...)` in an `inplace_string<N>`, without allocating.
    /// \ingroup core
    /// \tparam N The capacity.
    /// \param f    The transformation, a `text_fn` (`strings::snake_case`, `strings::pad_start`, ...).
    /// \param s    The input, any `char` string.
    /// \param args The transformation's parameters, if any.
    /// \return The string, or `inplace_string_errc::too_long` when the result has more than `N` characters.
    template <std::size_t N, class F, char_text S, class... A>
    [[nodiscard]] constexpr result<inplace_string<N>, inplace_string_errc> into(const F& f, const S& s, const A&... args) noexcept
    {
        char buffer[N]{};
        std::size_t n = 0;
        bool over = false;
        f.write(
            [&](char c) noexcept {
                if (n < N)
                    buffer[n++] = c;
                else
                    over = true;
            },
            s, args...);
        if (over)
            return err(inplace_string_errc::too_long);
        return inplace_string<N>::make(std::string_view(buffer, n));
    }

    /// \brief The result of a checked transformation in an `inplace_string<N>`, without allocating.
    /// \ingroup core
    /// \tparam N The capacity.
    /// \param f The transformation, a `checked_text_fn` (`strings::escape<json_string>`, ...).
    /// \param s The input, any `char` string.
    /// \return The string; the transformation's refusal; or `text_errc::too_long` (its offset `N`) when the result
    /// has more than `N` characters.
    template <std::size_t N, class W, char_text S>
    [[nodiscard]] constexpr result<inplace_string<N>, text_error> into(const checked_text_fn<W>& f, const S& s) noexcept
    {
        if (const auto c = f.check(s); c.is_err())
            return err(c.unwrap_err());
        char buffer[N]{};
        std::size_t n = 0;
        bool over = false;
        f.write_valid(
            [&](char c) noexcept {
                if (n < N)
                    buffer[n++] = c;
                else
                    over = true;
            },
            s);
        if (over)
            return err(text_error{text_errc::too_long, N});
        return ok(inplace_string<N>::make(std::string_view(buffer, n)).unwrap());
    }

} // namespace snicholls::strings

#endif // snicholls_core_strings_inplace_hpp
