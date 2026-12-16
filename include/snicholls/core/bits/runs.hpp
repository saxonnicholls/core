//
//  runs.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief A flag carried through runs of equal neighbours in one addition, and set bits written out as positions: `bits::inherit_through_runs`, `write_positions`.
/// \ingroup core
///
/// **Overview.** Some sequences decide a position's flag from its neighbour when the two are equal, and from the
/// comparison when they are not. A suffix's type in induced sorting is the classic case: S if its symbol is less
/// than the next, L if greater, and the next one's type if equal. A loop over a long run of equal symbols carries
/// the flag one position a step. `inherit_through_runs` does a whole word of positions at once: the carry of one
/// addition runs through each run of equal positions and stops at its end.
///
/// - `inherit_through_runs(decided, equal, carry_in)`: bit `j` of the result is bit `j` of `decided` where bit `j`
///   of `equal` is clear, and bit `j - 1` of the result where it is set (`carry_in` below bit 0). Its top bit is
///   the next word's `carry_in`. Lay positions out so that each one's neighbour is the bit below it: for suffix
///   types, scanning from the end of the text, bit `j` is position `p - j`.
/// - `write_positions(x, base, out)`: writes `base + j` for every set bit `j` of `x`, lowest first, and returns the
///   end, as `std::ranges::copy` does. With `inherit_through_runs` it turns a word of types into the positions of
///   the LMS suffixes (`types & ~(types >> 1)` in that layout, S = 1: an S position whose predecessor is L).
///
/// \snippet bits/runs_demo.cpp runs
///
/// **Relationships.** `bits/lanes.hpp` and `bits/swar.hpp` (`lane_flags_to_mask` of `bytes_greater` and
/// `bytes_equal` gives `decided` and `equal` for eight symbols a word), `bits/marks.hpp`, `bits/permute.hpp`
/// (`set_bits`, the same positions as a range). Group: \ref core.
///
/// **Guarantees.** `constexpr`, `noexcept`. `inherit_through_runs`: O(1), no branch, one addition. `write_positions`:
/// one step per set bit; `noexcept` when writing through `out` is.
///
/// **Errors.** None.
///
/// **Performance.** `benchmarks/bits/runs_benchmark.cpp`, the suffix types of 1 MiB of four letters in runs of 1 to
/// 16 (Intel Xeon W-3245, macOS 26, Apple clang 17, Release, 2026-12-16, a loaded machine): 64 positions a word with
/// `swar.hpp` and `inherit_through_runs` 1.7 GiB/s against 0.37 GiB/s for the loop over positions (4.6 times
/// faster). BENCHMARKS.md has the current figures.
///
/// **Tests and demos.** `tests/bits/runs_test.cpp` (every pair of 8-bit masks and both carries, against the loop),
/// `demos/bits/runs_demo.cpp`.
///
/// **Dependencies.** `bits/bits.hpp`; `<iterator>`.
///
/// **Known issues.** None known.
///
/// **Status.** New in 0.40.0.

#ifndef snicholls_core_bits_runs_hpp
#define snicholls_core_bits_runs_hpp

#include <snicholls/core/bits/bits.hpp>

#include <iterator>

namespace snicholls::bits {

    /// \brief Each bit from `decided` where `equal` is clear, and from the bit below where it is set.
    /// \ingroup core
    /// \tparam T A word.
    /// \param decided The flags of the positions that decide for themselves; read only where `equal` is clear.
    /// \param equal The positions that take the flag of the position below.
    /// \param carry_in The flag below bit 0.
    /// \return The flags; the top bit is the next word's `carry_in`.
    template <word T>
    [[nodiscard]] constexpr T inherit_through_runs(T decided, T equal, bool carry_in) noexcept
    {
        // A set flag below a run of equal bits starts a carry that the addition runs to the run's end
        const T own = static_cast<T>(decided & static_cast<T>(~equal));
        const T seed = static_cast<T>(static_cast<T>(own << 1) | static_cast<T>(carry_in));
        const T carries = static_cast<T>(static_cast<T>(static_cast<T>(equal + seed) ^ equal) ^ seed);
        return static_cast<T>(own | static_cast<T>(equal & static_cast<T>(seed | carries)));
    }

    /// \brief Writes `base + j` for every set bit `j` of `x`, lowest first.
    /// \ingroup core
    /// \tparam T A word.
    /// \tparam I The position type.
    /// \tparam Out An output iterator of `I`.
    /// \param x The bits.
    /// \param base The position of bit 0.
    /// \param out Where to write.
    /// \return The end of what was written.
    template <word T, typename I, std::output_iterator<I> Out>
    constexpr Out write_positions(T x, I base, Out out) noexcept(noexcept(*out++ = base))
    {
        for (; x != 0; x = static_cast<T>(x & static_cast<T>(x - 1)))
            *out++ = static_cast<I>(base + static_cast<I>(trailing_zeros(x)));
        return out;
    }

} // namespace snicholls::bits

#endif /* snicholls_core_bits_runs_hpp */
