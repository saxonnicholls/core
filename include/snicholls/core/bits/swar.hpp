//
//  swar.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief The bytes of a word tested all at once: `bits::zero_bytes`, `bytes_equal`, `bytes_less`, `bytes_between`, `byte_flags`.
/// \ingroup core
///
/// **Overview.** A 64-bit word is eight bytes, and one subtraction on the word can compare all eight (SIMD within a
/// register; Knuth's broadword computing). The search for a terminator, a delimiter, a quote or any byte in a range
/// then goes a word at a time, in portable C++ and at compile time.
///
/// Every test returns `byte_flags<T>`: one flag for each byte of the word that passed, which answers whether any did
/// (`any`), how many (`count`) and where (`first`, `last`, numbered from the least significant byte).
///
/// - `zero_bytes(x)`, `bytes_equal(x, y)`, `bytes_less(x, y)`, `bytes_greater(x, y)`, `bytes_between(x, lo, hi)`
///   compare byte with byte, unsigned; `broadcast<T>(b)` is the word with `b` in every byte, to compare with one value.
/// - `has_zero_byte(x)` is the shortest form of the commonest question, when only yes or no is wanted.
///
/// \snippet bits/swar_demo.cpp scan
///
/// Sources: "Bit Twiddling Hacks" (determine if a word has a zero byte, a byte equal to, less than, greater than or
/// between) and Knuth, The Art of Computer Programming, Volume 4A, section 7.1.3. The forms on the Stanford page
/// limit the value compared with to 127 or 128 and some flag a byte wrongly above a match; the comparisons here are
/// exact in every byte for every value, at the cost of a few more operations, so `count` and `first` can be trusted.
///
/// **Relationships.** `bits/bits.hpp`; `endian.hpp` (`load_le` makes a word from bytes so that byte 0 is the first
/// in memory on every machine). Group: \ref core.
///
/// **Guarantees.** `constexpr`, `noexcept`, no allocation, O(1), no branch. Each flag depends on its own byte alone.
///
/// **Errors.** None.
///
/// **Performance.** `benchmarks/bits/swar_benchmark.cpp`, 64 KiB of text (Intel Xeon W-3245 at 3.2 GHz, macOS, AppleClang 17, Release, 2026-12-13): counting a byte with
/// `bytes_equal` a word at a time 17.6 GB/s against 4.9 GB/s for the byte loop (3.6 times faster); finding the first
/// of a byte near the end 8.0 GB/s against 2.7 GB/s (2.9 times). BENCHMARKS.md has the current figures.
///
/// **Tests and demos.** `tests/bits/swar_test.cpp` (every pair of byte values in every position),
/// `demos/bits/swar_demo.cpp`.
///
/// **Dependencies.** `bits/bits.hpp`; `<cstdint>`.
///
/// **Known issues.** "First" is the least significant byte. A word read from memory with `memcpy` on a big-endian
/// machine has its first byte in memory at the top: load it with `load_le`.
///
/// **Status.** Experimental; new, not yet released.

#ifndef snicholls_core_bits_swar_hpp
#define snicholls_core_bits_swar_hpp

#include <snicholls/core/bits/bits.hpp>

#include <cstdint>

namespace snicholls::bits {

    /// \brief The word with `b` in every byte.
    /// \ingroup core
    /// \tparam T A word, named by the caller.
    /// \param b The byte.
    /// \return The word.
    template <word T>
    [[nodiscard]] constexpr T broadcast(std::uint8_t b) noexcept
    {
        return static_cast<T>(static_cast<T>(static_cast<T>(~T{0}) / T{255}) * b);
    }

    /// \brief The result of a bytewise test: a flag for each byte of a word.
    /// \ingroup core
    /// \tparam T The word tested.
    template <word T>
    struct byte_flags {
        T bits{};   ///< The top bit of each byte that passed; every other bit zero.

        /// \brief Whether any byte passed.
        /// \return `true` if one did.
        [[nodiscard]] constexpr bool any() const noexcept { return bits != 0; }
        /// \brief How many bytes passed.
        /// \return The count.
        [[nodiscard]] constexpr unsigned count() const noexcept { return popcount(bits); }
        /// \brief The least significant byte that passed.
        /// \return Its number, 0 for the lowest byte; `sizeof(T)` when none passed.
        [[nodiscard]] constexpr unsigned first() const noexcept { return bits == 0 ? static_cast<unsigned>(sizeof(T)) : trailing_zeros(bits) / 8; }
        /// \brief The most significant byte that passed.
        /// \return Its number; `sizeof(T)` when none passed.
        [[nodiscard]] constexpr unsigned last() const noexcept
        {
            return bits == 0 ? static_cast<unsigned>(sizeof(T)) : (width_v<T> - 1 - leading_zeros(bits)) / 8;
        }
        /// \brief Equal when the same bytes passed.
        friend constexpr bool operator==(const byte_flags&, const byte_flags&) noexcept = default;
    };

    /// \brief Whether any byte of `x` is zero: the shortest test, when the place is not wanted.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return `true` if a byte is zero.
    template <word T>
    [[nodiscard]] constexpr bool has_zero_byte(T x) noexcept
    {
        return (static_cast<T>(x - broadcast<T>(0x01)) & static_cast<T>(~x) & broadcast<T>(0x80)) != 0;
    }

    /// \brief The bytes of `x` that are zero.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return A flag for each zero byte.
    template <word T>
    [[nodiscard]] constexpr byte_flags<T> zero_bytes(T x) noexcept
    {
        // Adding 0x7f to the low seven bits of a byte carries into its top bit exactly when they are not all zero
        const T low7 = broadcast<T>(0x7f);
        return {static_cast<T>(~(static_cast<T>(static_cast<T>(x & low7) + low7) | x | low7))};
    }

    /// \brief The bytes of `x` equal to the byte of `y` in the same place.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x One word.
    /// \param y The other; `broadcast<T>(b)` to compare every byte with `b`.
    /// \return A flag for each equal pair.
    template <word T>
    [[nodiscard]] constexpr byte_flags<T> bytes_equal(T x, std::type_identity_t<T> y) noexcept
    {
        return zero_bytes(static_cast<T>(x ^ y));
    }

    /// \brief The bytes of `x` less than the byte of `y` in the same place, compared unsigned.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x One word.
    /// \param y The other; `broadcast<T>(b)` to compare every byte with `b`.
    /// \return A flag for each byte of `x` that is less.
    template <word T>
    [[nodiscard]] constexpr byte_flags<T> bytes_less(T x, std::type_identity_t<T> y) noexcept
    {
        // With the top bit of each byte of x forced on and of y forced off, the subtraction cannot borrow from the
        // next byte, and its top bit is on exactly when the low seven bits of x are not less than those of y.
        // x is less when its top bit is off and y's is on, or the top bits agree and the low seven are less.
        const T high = broadcast<T>(0x80);
        const T low_not_less = static_cast<T>(static_cast<T>(x | high) - static_cast<T>(y & static_cast<T>(~high)));
        return {static_cast<T>((static_cast<T>(~x & y) | static_cast<T>(~(x ^ y) & ~low_not_less)) & high)};
    }

    /// \brief The bytes of `x` greater than the byte of `y` in the same place, compared unsigned.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x One word.
    /// \param y The other.
    /// \return A flag for each byte of `x` that is greater.
    template <word T>
    [[nodiscard]] constexpr byte_flags<T> bytes_greater(T x, std::type_identity_t<T> y) noexcept
    {
        return bytes_less<T>(y, x);
    }

    /// \brief The bytes of `x` from `lo` to `hi` inclusive, byte by byte, compared unsigned.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x  The word.
    /// \param lo The least each byte may be, in the same place.
    /// \param hi The most each byte may be, in the same place.
    /// \return A flag for each byte within its bounds.
    template <word T>
    [[nodiscard]] constexpr byte_flags<T> bytes_between(T x, std::type_identity_t<T> lo, std::type_identity_t<T> hi) noexcept
    {
        return {static_cast<T>(broadcast<T>(0x80) & ~(bytes_less<T>(x, lo).bits | bytes_less<T>(hi, x).bits))};
    }

} // namespace snicholls::bits

#endif /* snicholls_core_bits_swar_hpp */
