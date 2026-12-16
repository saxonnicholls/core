//
//  symbols.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::sequence::symbol_sequence` and `symbols`: any text, token ids or mapped data as a sequence of
/// unsigned symbols, for the suffix-array algorithms.
/// \ingroup core
///
/// **Overview.** The suffix array, the LCP and the indexes built on them read a text one symbol at a time by
/// position. A *symbol sequence* is anything that can be read that way: every string `string_like` accepts (a
/// literal, `std::string`, `std::string_view`, `fixed_string`), and any sized random-access range of integers
/// (`std::span<const std::uint16_t>` of token ids, a `std::vector<std::uint8_t>`, a view over a mapped file, a
/// packed DNA view). `symbols(text)` turns one into a range read by index, and `symbol_at(view, i)` reads symbol `i`
/// as an unsigned value: a `char` of `-1` is the symbol 255, never a negative number.
///
/// \snippet sequence/symbols_demo.cpp symbols
///
/// A string keeps the string rules (`reflect/string_traits.hpp`): a character array is a string literal, so its
/// terminating NUL is not a symbol. A range of integers is taken as it is.
///
/// The *alphabet* is the symbols' bound: every symbol is below it. `default_alphabet_v<S>` is `2^bits` for symbols
/// of 16 bits or fewer (256 for text, 65536 for 16-bit token ids); for wider symbols the caller states it.
///
/// **Relationships.** `sequence/suffix_array.hpp` and `sequence/lcp.hpp` take a `symbol_sequence`.
/// `reflect/string_traits.hpp` and `reflect/string_access.hpp` supply the string side. Group: \ref core.
///
/// **Guarantees.** `constexpr`, `noexcept`, no allocation, no copy: `symbols` returns a view of the caller's text,
/// which must outlive it.
///
/// **Errors.** None.
///
/// **Performance.** Not benchmarked: a view and a cast.
///
/// **Tests and demos.** `tests/sequence/symbols_test.cpp`, `demos/sequence/symbols_demo.cpp`.
///
/// **Dependencies.** `<concepts>`, `<cstddef>`, `<limits>`, `<ranges>`, `<type_traits>`,
/// `reflect/string_access.hpp`, `reflect/string_traits.hpp`.
///
/// **Known issues.** `bool` is not a symbol. A `const char*` is a string here (one `strlen`), as everywhere in core.
///
/// **Status.** Experimental, new in 0.40.0.

#ifndef snicholls_core_sequence_symbols_hpp
#define snicholls_core_sequence_symbols_hpp

#include <snicholls/core/reflect/string_access.hpp>
#include <snicholls/core/reflect/string_traits.hpp>

#include <concepts>
#include <cstddef>
#include <limits>
#include <ranges>
#include <type_traits>

namespace snicholls::sequence {

    /// \brief A type that can be a symbol: an integer other than `bool`.
    /// \ingroup core
    template <typename T>
    concept symbol = std::integral<T> && !std::same_as<std::remove_cv_t<T>, bool>;

    /// \brief A sized random-access range of symbols that is not a string: token ids, bytes, a mapped or packed view.
    /// \ingroup core
    template <typename R>
    concept symbol_range = std::ranges::random_access_range<const std::remove_cvref_t<R>>
        && std::ranges::sized_range<const std::remove_cvref_t<R>>
        && symbol<std::ranges::range_value_t<const std::remove_cvref_t<R>>> && !string_like<R>;

    /// \brief What `sa_is` and the LCP accept: a string or a `symbol_range`.
    /// \ingroup core
    template <typename T>
    concept symbol_sequence = string_like<T> || symbol_range<T>;

    /// \brief A string as a view of its characters, by the string rules (a literal's NUL is not a symbol).
    /// \ingroup core
    /// \param text The string.
    /// \return Its `std::basic_string_view`.
    template <string_like S>
    [[nodiscard]] constexpr auto symbols(const S& text) noexcept
    {
        return to_string_view(text);
    }

    /// \brief A `symbol_range` as a view, read by index.
    /// \ingroup core
    /// \param text The range.
    /// \return `std::views::all(text)`: a view of it, no copy.
    template <symbol_range R>
    [[nodiscard]] constexpr auto symbols(const R& text) noexcept
    {
        return std::views::all(text);
    }

    /// \brief The view `symbols` returns for a `T`.
    /// \ingroup core
    template <symbol_sequence T>
    using symbols_t = decltype(symbols(std::declval<const T&>()));

    /// \brief The unsigned type a sequence's symbols are read as.
    /// \ingroup core
    template <symbol_sequence T>
    using symbol_t = std::make_unsigned_t<std::remove_cv_t<std::ranges::range_value_t<symbols_t<T>>>>;

    /// \brief Symbol `i` of a view from `symbols`, as an unsigned value.
    /// \ingroup core
    /// \param view The view.
    /// \param i The position. \pre below its size.
    /// \return The symbol, `char` `-1` as 255.
    template <std::ranges::random_access_range V>
    [[nodiscard]] constexpr auto symbol_at(const V& view, std::size_t i) noexcept
    {
        using value = std::remove_cv_t<std::ranges::range_value_t<V>>;
        return static_cast<std::make_unsigned_t<value>>(
            std::ranges::begin(view)[static_cast<std::ranges::range_difference_t<V>>(i)]);
    }

    /// \brief The alphabet of a symbol type, when it is 16 bits or fewer: `2^bits`; 0 (the caller states it) when wider.
    /// \ingroup core
    template <symbol S>
    inline constexpr std::size_t default_alphabet_v = [] {
        constexpr int bits = std::numeric_limits<std::make_unsigned_t<S>>::digits;
        return bits <= 16 ? std::size_t{1} << (bits <= 16 ? bits : 0) : std::size_t{0};
    }();

} // namespace snicholls::sequence

#endif // snicholls_core_sequence_symbols_hpp
