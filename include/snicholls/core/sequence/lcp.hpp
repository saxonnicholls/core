//
//  lcp.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::sequence::kasai`, `plcp_phi` and `lcp_of`: the longest common prefix of neighbouring suffixes
/// in a suffix array, in linear time.
/// \ingroup core
///
/// **Overview.** `lcp[i]` is the length of the longest common prefix of the suffixes at `sa[i - 1]` and `sa[i]`
/// (`lcp[0]` is 0). With the suffix array it answers the longest repeat (the largest entry), the number of distinct
/// substrings (`n (n + 1) / 2` less the sum), the LCP of any two suffixes (a range minimum) and Manber and Myers's
/// accelerated binary search.
///
/// \snippet sequence/lcp_demo.cpp lcp
///
/// Two linear-time algorithms, both from the fact that the LCP of suffix `i + 1` with its predecessor is at least
/// the LCP of suffix `i` less one, so a running match length only ever falls by one:
///
/// - `kasai` (Kasai, Lee, Arimura, Arikawa and Park, 2001) walks the text in order with the inverse suffix array,
///   and writes the LCP in suffix-array order. Work: `n` entries for the inverse.
/// - `plcp_phi` (Kärkkäinen, Manzini and Puglisi, 2009) computes the *permuted* LCP, `plcp[p]` for the suffix
///   starting at `p` in text order, with no other storage: `plcp` holds `Phi` (each suffix's predecessor in the
///   suffix array) and is overwritten in place. Its main loop reads `plcp` in order and makes one random access a
///   suffix (the text at its predecessor) where Kasai's makes three (the rank, the suffix array, the LCP), so it is
///   the faster on large texts. `lcp[i] = plcp[sa[i]]`; `lcp_from_plcp` writes the array out.
///
/// `lcp_of(text, a, b)` is one pair, by comparison.
///
/// **Relationships.** `sequence/suffix_array.hpp` (`sa_is`, the input), `sequence/symbols.hpp`. Group: \ref core.
///
/// **Guarantees.** `constexpr`, `noexcept`, no allocation. `kasai` and `plcp_phi`: O(n) time (at most `2n` symbol
/// comparisons). `lcp_of`: O(the common prefix).
///
/// **Errors.** None; the outputs and work must be at least the text's length, and `sa` its suffix array (\pre).
///
/// **Performance.** See `benchmarks/sequence/lcp_benchmark.cpp`: both against the naive comparison of neighbours.
///
/// **Tests and demos.** `tests/sequence/lcp_test.cpp`, `demos/sequence/lcp_demo.cpp`.
///
/// **Dependencies.** `<cstddef>`, `<ranges>`, `<span>`, `<type_traits>`, `bits/bits.hpp`, `sequence/symbols.hpp`.
///
/// **Known issues.** The LCP of a highly repetitive text can exceed 32 bits only if the text does; the index type of
/// the suffix array is the LCP's.
///
/// **Status.** Experimental, new in 0.40.0.

#ifndef snicholls_core_sequence_lcp_hpp
#define snicholls_core_sequence_lcp_hpp

#include <snicholls/core/bits/bits.hpp>
#include <snicholls/core/sequence/symbols.hpp>

#include <cstddef>
#include <ranges>
#include <span>
#include <type_traits>

namespace snicholls::sequence {

    namespace detail::lcp {
        // The match length of the suffixes at a and b, starting from h symbols already known to match.
        template <typename V>
        [[nodiscard]] constexpr std::size_t extend(const V& t, std::size_t n, std::size_t a, std::size_t b,
                                                   std::size_t h) noexcept
        {
            while (a + h < n && b + h < n && symbol_at(t, a + h) == symbol_at(t, b + h))
                ++h;
            return h;
        }
    } // namespace detail::lcp

    /// \brief The length of the longest common prefix of the suffixes starting at `a` and `b`.
    /// \ingroup core
    /// \param text The text.
    /// \param a,b The positions. \pre each at most the text's length.
    /// \return The common prefix's length.
    template <symbol_sequence T>
    [[nodiscard]] constexpr std::size_t lcp_of(const T& text, std::size_t a, std::size_t b) noexcept
    {
        const auto t = symbols(text);
        return detail::lcp::extend(t, std::ranges::size(t), a, b, 0);
    }

    /// \brief The LCP array by Kasai's algorithm: `lcp[i]` for the suffixes at `sa[i - 1]` and `sa[i]`, `lcp[0] = 0`.
    /// \ingroup core
    /// \param text The text.
    /// \param sa Its suffix array.
    /// \param lcp Receives the LCP array; at least the text's length.
    /// \param rank Work: at least the text's length; receives the inverse suffix array.
    template <symbol_sequence T, bits::word Index>
    constexpr void kasai(const T& text, std::type_identity_t<std::span<const Index>> sa, std::span<Index> lcp,
                         std::span<Index> rank) noexcept
    {
        const auto t = symbols(text);
        const std::size_t n = std::ranges::size(t);
        for (std::size_t i = 0; i < n; ++i)
            rank[sa[i]] = static_cast<Index>(i);
        std::size_t h = 0;
        for (std::size_t p = 0; p < n; ++p) {
            const std::size_t r = rank[p];
            if (r == 0) {
                lcp[0] = 0;
                h = 0;
                continue;
            }
            h = detail::lcp::extend(t, n, p, sa[r - 1], h);
            lcp[r] = static_cast<Index>(h);
            if (h > 0)
                --h;
        }
    }

    /// \brief The permuted LCP by Kärkkäinen's Phi: `plcp[p]` for the suffix starting at `p` and its predecessor in
    /// the suffix array (0 for the smallest suffix), with no other storage.
    /// \ingroup core
    /// \param text The text.
    /// \param sa Its suffix array.
    /// \param plcp Receives the permuted LCP; at least the text's length. It holds Phi while it is computed.
    template <symbol_sequence T, bits::word Index>
    constexpr void plcp_phi(const T& text, std::type_identity_t<std::span<const Index>> sa,
                            std::span<Index> plcp) noexcept
    {
        const auto t = symbols(text);
        const std::size_t n = std::ranges::size(t);
        if (n == 0)
            return;
        constexpr Index none = static_cast<Index>(~Index{0});
        plcp[sa[0]] = none;
        for (std::size_t i = 1; i < n; ++i)
            plcp[sa[i]] = sa[i - 1];
        std::size_t h = 0;
        for (std::size_t p = 0; p < n; ++p) {
            const Index phi = plcp[p];
            if (phi == none) {
                plcp[p] = 0;
                h = 0;
                continue;
            }
            h = detail::lcp::extend(t, n, p, phi, h);
            plcp[p] = static_cast<Index>(h);
            if (h > 0)
                --h;
        }
    }

    /// \brief The LCP array from the permuted LCP: `lcp[i] = plcp[sa[i]]`.
    /// \ingroup core
    /// \param sa The suffix array.
    /// \param plcp From `plcp_phi`.
    /// \param lcp Receives the LCP array; at least as long as `sa`. It may not be `plcp`.
    template <bits::word Index>
    constexpr void lcp_from_plcp(std::type_identity_t<std::span<const Index>> sa,
                                 std::type_identity_t<std::span<const Index>> plcp, std::span<Index> lcp) noexcept
    {
        for (std::size_t i = 0; i < sa.size(); ++i)
            lcp[i] = plcp[sa[i]];
    }

} // namespace snicholls::sequence

#endif // snicholls_core_sequence_lcp_hpp
