//
//  lanes.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief A word as lanes of `L` bits, tested all at once: `bits::zero_lanes`, `lanes_equal`, `count_lanes_equal`, `rank_lanes_equal`, `lane_flags_to_mask`.
/// \ingroup core
///
/// **Overview.** `bits/swar.hpp` tests the bytes of a word together. The same trick works for lanes of any width
/// `L` that divides the word: 2-bit DNA symbols, 4-bit nibbles, 16- or 32-bit indices. Each test returns the word
/// with the top bit of every lane that passed, and nothing else.
///
/// - `broadcast_lanes<L, T>(v)`: `v` in every lane.
/// - `zero_lanes<L>(x)`, `has_zero_lane<L>(x)`: the lanes that are zero (an empty slot among two 32-bit indices).
/// - `lanes_equal<L>(x, y)`: the lanes equal to `y`'s in the same place.
/// - `count_lanes_equal<L>(x, v)` and `rank_lanes_equal<L>(x, v, i)`: how many lanes hold `v`, in all or below lane
///   `i`. For `L = 2` this is an FM-index's occurrence count over a 2-bit packed BWT, 32 bases a word.
/// - `lane_flags_to_mask<L>(flags)`: the flags gathered into the low bits, lane `i` to bit `i`, to combine with
///   `bits/runs.hpp`.
///
/// \snippet bits/lanes_demo.cpp lanes
///
/// Lane 0 is the least significant. The tests are exact in every lane for every value (a borrow never crosses a
/// lane): the top bit of a lane is set alone, so `popcount` counts lanes.
///
/// **Relationships.** `bits/swar.hpp` (the byte case, with `byte_flags`), `bits/bits.hpp` (`popcount`, `low_mask`),
/// `bits/runs.hpp`. Group: \ref core.
///
/// **Guarantees.** `constexpr`, `noexcept`, no allocation, O(1) and no branch except `lane_flags_to_mask`, which is
/// one multiply for bytes in a 64-bit word and a loop over the lanes otherwise.
///
/// **Errors.** A lane width of 0, or one that does not divide the word, is a compile error.
///
/// **Performance.** `benchmarks/bits/lanes_benchmark.cpp`, one base counted in 512 Ki bases packed two bits each
/// (Intel Xeon W-3245, macOS 26, Apple clang 17, Release, 2026-12-16, a loaded machine): `count_lanes_equal<2>` 29 G
/// bases/s against 3.6 G for the loop over bases (8 times faster). BENCHMARKS.md has the current figures.
///
/// **Tests and demos.** `tests/bits/lanes_test.cpp` (every value in every lane for small lanes, against a loop),
/// `demos/bits/lanes_demo.cpp`.
///
/// **Dependencies.** `bits/bits.hpp`.
///
/// **Known issues.** None known.
///
/// **Status.** New in 0.40.0.

#ifndef snicholls_core_bits_lanes_hpp
#define snicholls_core_bits_lanes_hpp

#include <snicholls/core/bits/bits.hpp>

#include <cstdint>
#include <type_traits>

namespace snicholls::bits {

    /// \brief Whether lanes of `L` bits tile a `T`.
    /// \ingroup core
    /// \tparam L The lane width.
    /// \tparam T A word.
    template <unsigned L, typename T>
    concept lane_width = word<T> && L != 0 && L <= width_v<T> && width_v<T> % L == 0;

    /// \brief The word with `v` in every lane of `L` bits.
    /// \ingroup core
    /// \tparam L The lane width.
    /// \tparam T A word.
    /// \param v The value, below `2^L`.
    /// \return The word.
    template <unsigned L, word T>
        requires lane_width<L, T>
    [[nodiscard]] constexpr T broadcast_lanes(T v) noexcept
    {
        if constexpr (L == width_v<T>)
            return v;
        else
            return static_cast<T>(static_cast<T>(static_cast<T>(~T{0}) / static_cast<T>((T{1} << L) - 1)) * v);
    }

    /// \brief The lanes of `x` that are zero.
    /// \ingroup core
    /// \tparam L The lane width.
    /// \tparam T A word.
    /// \param x The word.
    /// \return The top bit of each zero lane.
    template <unsigned L, word T>
        requires lane_width<L, T>
    [[nodiscard]] constexpr T zero_lanes(T x) noexcept
    {
        // Adding all-ones to a lane's low L-1 bits carries into its top bit exactly when they are not all zero
        const T high = static_cast<T>(broadcast_lanes<L, T>(T{1}) << (L - 1));
        const T low = static_cast<T>(~high);
        return static_cast<T>(~(static_cast<T>(static_cast<T>(x & low) + low) | x | low));
    }

    /// \brief Whether any lane of `x` is zero.
    /// \ingroup core
    /// \tparam L The lane width.
    /// \tparam T A word.
    /// \param x The word.
    /// \return `true` if one is.
    template <unsigned L, word T>
        requires lane_width<L, T>
    [[nodiscard]] constexpr bool has_zero_lane(T x) noexcept
    {
        return zero_lanes<L>(x) != 0;
    }

    /// \brief The lanes of `x` equal to the lane of `y` in the same place.
    /// \ingroup core
    /// \tparam L The lane width.
    /// \tparam T A word.
    /// \param x One word.
    /// \param y The other; `broadcast_lanes<L, T>(v)` to compare every lane with `v`.
    /// \return The top bit of each equal lane.
    template <unsigned L, word T>
        requires lane_width<L, T>
    [[nodiscard]] constexpr T lanes_equal(T x, std::type_identity_t<T> y) noexcept
    {
        return zero_lanes<L>(static_cast<T>(x ^ y));
    }

    /// \brief How many lanes of `x` hold `v`.
    /// \ingroup core
    /// \tparam L The lane width.
    /// \tparam T A word.
    /// \param x The word.
    /// \param v The value, below `2^L`.
    /// \return The count.
    template <unsigned L, word T>
        requires lane_width<L, T>
    [[nodiscard]] constexpr unsigned count_lanes_equal(T x, std::type_identity_t<T> v) noexcept
    {
        return popcount(lanes_equal<L>(x, broadcast_lanes<L, T>(v)));
    }

    /// \brief How many of the lanes of `x` below lane `i` hold `v`: rank of a symbol in a packed word.
    /// \ingroup core
    /// \tparam L The lane width.
    /// \tparam T A word.
    /// \param x The word.
    /// \param v The value, below `2^L`.
    /// \param i The lane, 0 to the number of lanes; lane `i` itself is not counted.
    /// \return The count.
    template <unsigned L, word T>
        requires lane_width<L, T>
    [[nodiscard]] constexpr unsigned rank_lanes_equal(T x, std::type_identity_t<T> v, unsigned i) noexcept
    {
        return popcount(static_cast<T>(lanes_equal<L>(x, broadcast_lanes<L, T>(v)) & low_mask<T>(i * L).bits));
    }

    /// \brief Lane flags (the top bit of each lane, as the tests here and in `swar.hpp` return them) gathered into
    /// the low bits: lane `i` to bit `i`.
    /// \ingroup core
    /// \tparam L The lane width.
    /// \tparam T A word.
    /// \param flags The flags; every other bit zero.
    /// \return The mask, in the low `width_v<T> / L` bits.
    template <unsigned L, word T>
        requires lane_width<L, T>
    [[nodiscard]] constexpr T lane_flags_to_mask(T flags) noexcept
    {
        if constexpr (L == 8 && width_v<T> == 64)
            return static_cast<T>(static_cast<T>((flags >> 7) * T{0x0102040810204080}) >> 56);
        else {
            T out{};
            for (unsigned i = 0; i < width_v<T> / L; ++i)
                out = static_cast<T>(out | static_cast<T>(((flags >> (i * L + L - 1)) & T{1}) << i));
            return out;
        }
    }

} // namespace snicholls::bits

#endif /* snicholls_core_bits_lanes_hpp */
