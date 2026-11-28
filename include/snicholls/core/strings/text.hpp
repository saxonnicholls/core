//
//  text.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `strings::text_fn`, the one shape of every `strings/` transformation: any `char` string in, a `std::string`
///        at run time, the characters to a sink of the caller's, or a `fixed_string` of exactly the result's length
///        made by the compiler (`strings::fixed_v`).
/// \ingroup core
///
/// **Overview.** A transformation of text (`snake_case`, `pad_start`, `escape_html`, ...) is written once, as a
/// *writer*: a function that reads a `std::string_view` and hands each output character, in order, to a callback.
/// `text_fn<Writer>` turns the writer into a function object with these ways out:
///
/// | call                               | gives                                               | allocates | when                      |
/// | ---------------------------------- | --------------------------------------------------- | --------- | ------------------------- |
/// | `f(s, args...)`                    | `std::string`                                       | yes       | run time (and transiently at compile time) |
/// | `f.size(s, args...)`               | the result's length, nothing written                | no        | either                    |
/// | `f.write(put, s, args...)`         | each character to `put(char)`, for a sink of the caller's | no  | either                    |
/// | `fixed_v<f, "literal">`            | `fixed_string<M>`, `M` the result's exact length    | no        | compile time              |
/// | `fixed_from_v<constant>`           | the `fixed_string` of a string constant (an `inplace_string`), of its exact length | no | compile time |
/// | `strings::into<N>(f, s, args...)`  | `result<inplace_string<N>, inplace_string_errc>`, `too_long` when it would not fit (`strings/inplace.hpp`) | no | either |
///
/// `into` lives in `strings/inplace.hpp`, so a translation unit that wants only `std::string`s does not pay for
/// `inplace_string` and `result`. The input `s` is any `char` string, taken through `reflect/string_access.hpp`:
/// `std::string`, `std::string_view`, a literal, `const char*` (null is empty), `std::array<char, N>`,
/// `std::vector<char>`, `std::span<const char>`, `fixed_string`, and any type that converts to `std::string_view`
/// (`inplace_string`). So a JSON field name can be converted by the compiler:
///
/// \snippet strings/text_demo.cpp text
///
/// **Relationships.** `strings/case.hpp`, `strings/pad.hpp`, `strings/escape.hpp` (the transformations),
/// `strings/inplace.hpp` (into an `inplace_string<N>`), `strings/trim.hpp` (views, no copy), `strings/ascii.hpp`,
/// `fixed_string.hpp`, `reflect/string_access.hpp`. Group: \ref core.
///
/// **Implementations / variants.** One. A transformation with parameters (`pad_start(s, width, fill)`) is made at
/// compile time with `into<N>` and `fixed_from_v`; `fixed_v` takes the one-argument ones.
///
/// **Guarantees.** Everything is `constexpr`. `size` and `write` (for a `noexcept` sink) are `noexcept` (the writers
/// are ASCII byte loops); `f(s, ...)` may throw `std::bad_alloc`. The input is never modified and never outlived: the
/// results own their characters.
///
/// **Errors.** `fixed_v` of a string the transformation does not accept does not compile.
///
/// **Performance.** One pass over the input per call (`size` and `fixed_v` two); `std::string` grows by `push_back`.
/// `benchmarks/strings/case_benchmark.cpp` measures `strings::into<64>(snake_case, s)` against the hand-written loop.
///
/// **Tests and demos.** `tests/strings/text_test.cpp`, `demos/strings/text_demo.cpp`.
///
/// **Dependencies.** `<concepts>`, `<cstddef>`, `<string>`, `<string_view>`, `<type_traits>`, `fixed_string.hpp`,
/// `reflect/string_access.hpp` (which brings `<vector>`, `<ranges>` and `<span>` with it: about 50,000 preprocessed
/// lines with libc++, nearly all of this header's weight).
///
/// **Known issues and gotchas.** `fixed_v`'s operation must be a constant (`strings::snake_case`, not a reference to
/// it), as any template argument. Text only, `char`: `wchar_t`, `char8_t`, `char16_t` and `char32_t` strings are not
/// accepted, since the writers are ASCII.
///
/// **Status.** Experimental, new in 0.29.0.

#ifndef snicholls_core_strings_text_hpp
#define snicholls_core_strings_text_hpp

#include <snicholls/core/fixed_string.hpp>
#include <snicholls/core/reflect/string_access.hpp>

#include <concepts>
#include <cstddef>
#include <string>
#include <string_view>
#include <type_traits>

namespace snicholls::strings {

    /// \brief A `char` string of any carrier: what every `strings/` transformation accepts. A sequence
    /// `reflect/string_traits.hpp` classifies, of `char` code units, or a type that converts to `std::string_view`
    /// (`inplace_string`).
    /// \ingroup core
    /// \tparam S The type, any cv / reference.
    template <class S>
    concept char_text = (string_like<S> && std::same_as<code_unit_t<S>, char>) ||
                        (!string_like<S> && std::convertible_to<const std::remove_cvref_t<S>&, std::string_view>);

    /// \brief A `char` string whose characters outlive the call: an lvalue, or a view, never a temporary that owns
    /// its characters (whose view would dangle).
    /// \ingroup core
    /// \tparam S The type as forwarded.
    template <class S>
    concept lasting_text = char_text<S> && (std::is_lvalue_reference_v<S> || (string_like<S> && !is_owning_sequence_v<S>));

    /// \brief A `char` string as a `std::string_view`, from any carrier.
    /// \ingroup core
    /// \param s The string.
    /// \return A view of its characters (a null `const char*` is empty), valid while `s` is.
    template <char_text S>
        requires string_like<S>
    [[nodiscard]] constexpr std::string_view view_of(const S& s) noexcept
    {
        const auto v = to_string_view(s);
        return std::string_view(v.data(), v.size());
    }

    /// \brief A `char` string as a `std::string_view`, from a type that converts to one (`inplace_string`).
    /// \ingroup core
    /// \param s The string.
    /// \return The view it converts to, valid while `s` is.
    template <char_text S>
        requires(!string_like<S>)
    [[nodiscard]] constexpr std::string_view view_of(const S& s) noexcept(noexcept(std::string_view(s)))
    {
        return std::string_view(s);
    }

    /// \brief A transformation of text from its writer: a function object giving a `std::string`, a length, or the
    /// characters to a sink (and, through `strings::into`, an `inplace_string<N>`).
    /// \ingroup core
    /// \tparam Writer A type with `static constexpr void write(std::string_view in, Put& put, Args... args)` that calls
    ///         `put(char)` for each output character, in order, and is `noexcept` when `put` is.
    template <class Writer>
    struct text_fn {
        /// \brief The characters of the result, each handed to `put`.
        /// \tparam Put A callable taking a `char`.
        /// \param put  The sink.
        /// \param s    The input.
        /// \param args The transformation's parameters, if any.
        template <class Put, char_text S, class... A>
        constexpr void write(Put&& put, const S& s, const A&... args) const noexcept(noexcept(put('a')))
        {
            Writer::write(strings::view_of(s), put, args...);
        }

        /// \brief The length of the result, nothing written.
        /// \param s    The input.
        /// \param args The transformation's parameters, if any.
        /// \return The number of characters.
        template <char_text S, class... A>
        [[nodiscard]] constexpr std::size_t size(const S& s, const A&... args) const noexcept
        {
            std::size_t n = 0;
            write([&n](char) noexcept { ++n; }, s, args...);
            return n;
        }

        /// \brief The length of the result: what `fixed_v` calls (a `checked_text_fn` refuses here).
        /// \param s The input.
        /// \return `size(s)`.
        template <char_text S>
        [[nodiscard]] constexpr std::size_t exact_size(const S& s) const noexcept
        {
            return size(s);
        }

        /// \brief The characters of the result: what `fixed_v` calls after `exact_size`.
        /// \tparam Put A callable taking a `char`.
        /// \param put The sink.
        /// \param s   The input.
        template <class Put, char_text S>
        constexpr void write_valid(Put&& put, const S& s) const noexcept(noexcept(put('a')))
        {
            write(put, s);
        }

        /// \brief The result as a `std::string`.
        /// \param s    The input.
        /// \param args The transformation's parameters, if any.
        /// \return The new string.
        /// \throws std::bad_alloc when the string cannot grow.
        template <char_text S, class... A>
        [[nodiscard]] constexpr std::string operator()(const S& s, const A&... args) const
        {
            std::string out;
            write([&out](char c) { out.push_back(c); }, s, args...);
            return out;
        }
    };

    /// \cond
    namespace detail {
        template <std::size_t M, class Fill>
        consteval basic_fixed_string<char, M> make_fixed(Fill fill)
        {
            basic_fixed_string<char, M> out;
            std::size_t i = 0;
            fill([&](char c) { out.elems[i++] = c; });
            return out;
        }
    } // namespace detail
    /// \endcond

    /// \brief `Op` applied to the literal `S` by the compiler: a `fixed_string` of exactly the result's length.
    /// \ingroup core
    /// \tparam Op A `text_fn` or `checked_text_fn` constant taking no parameters (`strings::snake_case`); input a
    ///         `checked_text_fn` refuses does not compile.
    /// \tparam S  The input, a string literal.
    template <auto Op, basic_fixed_string S>
    inline constexpr auto fixed_v =
        detail::make_fixed<Op.exact_size(S.view())>([](auto put) { Op.write_valid(put, S.view()); });

    /// \brief The `fixed_string` of a string constant, of exactly its length: the result of `strings::into<N>` with
    /// parameters (`fixed_from_v<strings::into<8>(strings::pad_start, "7", 3, "0").unwrap()>`).
    /// \ingroup core
    /// \tparam V A constant with `size()` and `view()`: an `inplace_string`, a `fixed_string`.
    template <auto V>
    inline constexpr auto fixed_from_v =
        detail::make_fixed<V.size()>([](auto put) { for (const char c : V.view()) put(c); });

} // namespace snicholls::strings

#endif // snicholls_core_strings_text_hpp
