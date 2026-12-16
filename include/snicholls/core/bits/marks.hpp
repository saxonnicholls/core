//
//  marks.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief A flag kept in the top bit of an index: `bits::mark_v`, `is_marked`, `with_mark`, `without_mark`, `toggle_mark`, `mark_if`.
/// \ingroup core
///
/// **Overview.** An index into an array of `n` elements never needs its top bit when `n` is below half its range,
/// so that bit can carry a flag beside the index, with no array of flags beside the array of indices. Induced
/// sorting keeps a suffix's type and an "induced" flag this way, in the suffix array itself; a builder of a
/// permutation marks the slots it has filled. Every function takes the width `W` of the index, so a 40-bit index
/// held in a 64-bit word marks bit 39 (`is_marked<40>(x)`); `W = 0`, the default, means the whole word.
///
/// \snippet bits/marks_demo.cpp marks
///
/// **Relationships.** `bits/bits.hpp` (`word`, `width_v`), `bits/runs.hpp`, `bits/prefetch.hpp`; the suffix array
/// builders in `sequence/`. Group: \ref core.
///
/// **Guarantees.** `constexpr`, `noexcept`, no branch, O(1). `mark_if` is branchless in its condition. The bits below
/// the mark are never touched; bits above the width `W` are left as they are.
///
/// **Errors.** A width of more than the word's bits is a compile error.
///
/// **Performance.** Not benchmarked: one instruction each.
///
/// **Tests and demos.** `tests/bits/marks_test.cpp`, `demos/bits/marks_demo.cpp`.
///
/// **Dependencies.** `bits/bits.hpp`.
///
/// **Known issues.** The caller keeps the index below `2^(W-1)`: a larger index is read back as marked.
///
/// **Status.** New in 0.40.0.

#ifndef snicholls_core_bits_marks_hpp
#define snicholls_core_bits_marks_hpp

#include <snicholls/core/bits/bits.hpp>

namespace snicholls::bits {

    /// \brief The mark: the top bit of a `W`-bit index held in a `T`.
    /// \ingroup core
    /// \tparam W The index's width, 1 to the word's; 0 for the whole word.
    /// \tparam T A word.
    template <unsigned W, word T>
        requires(W <= width_v<T>)
    inline constexpr T mark_v = static_cast<T>(T{1} << ((W == 0 ? width_v<T> : W) - 1));

    /// \brief Whether `x` is marked.
    /// \ingroup core
    /// \tparam W The index's width; 0 for the whole word.
    /// \tparam T A word.
    /// \param x The index.
    /// \return Whether its mark is set.
    template <unsigned W = 0, word T>
        requires(W <= width_v<T>)
    [[nodiscard]] constexpr bool is_marked(T x) noexcept
    {
        return (x & mark_v<W, T>) != 0;
    }

    /// \brief `x` with its mark set.
    /// \ingroup core
    /// \tparam W The index's width; 0 for the whole word.
    /// \tparam T A word.
    /// \param x The index.
    /// \return It, marked.
    template <unsigned W = 0, word T>
        requires(W <= width_v<T>)
    [[nodiscard]] constexpr T with_mark(T x) noexcept
    {
        return static_cast<T>(x | mark_v<W, T>);
    }

    /// \brief `x` with its mark cleared: the index alone.
    /// \ingroup core
    /// \tparam W The index's width; 0 for the whole word.
    /// \tparam T A word.
    /// \param x The index, marked or not.
    /// \return The index.
    template <unsigned W = 0, word T>
        requires(W <= width_v<T>)
    [[nodiscard]] constexpr T without_mark(T x) noexcept
    {
        return static_cast<T>(x & static_cast<T>(~mark_v<W, T>));
    }

    /// \brief `x` with its mark flipped.
    /// \ingroup core
    /// \tparam W The index's width; 0 for the whole word.
    /// \tparam T A word.
    /// \param x The index.
    /// \return It, the mark the other way.
    template <unsigned W = 0, word T>
        requires(W <= width_v<T>)
    [[nodiscard]] constexpr T toggle_mark(T x) noexcept
    {
        return static_cast<T>(x ^ mark_v<W, T>);
    }

    /// \brief `x` marked when `b` holds, unchanged when not: no branch.
    /// \ingroup core
    /// \tparam W The index's width; 0 for the whole word.
    /// \tparam T A word.
    /// \param x The index.
    /// \param b Whether to mark it.
    /// \return `b ? with_mark<W>(x) : x`.
    template <unsigned W = 0, word T>
        requires(W <= width_v<T>)
    [[nodiscard]] constexpr T mark_if(T x, bool b) noexcept
    {
        return static_cast<T>(x | static_cast<T>(static_cast<T>(b) << ((W == 0 ? width_v<T> : W) - 1)));
    }

} // namespace snicholls::bits

#endif /* snicholls_core_bits_marks_hpp */
