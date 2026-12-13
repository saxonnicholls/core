//
//  reverse.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief Bits in the other order: `bits::reverse`, `reverse_low`, `reverse_bytes`, and palindromes of bits.
/// \ingroup core
///
/// **Overview.** `reverse(x)` is `x` with its bits in the opposite order, `reverse_low(x, n)` the same for the lowest
/// `n` bits (the index of a fast Fourier transform, a code read from the other end), and `reverse_bytes` the byte
/// order. A word, or its lowest `n` bits, is a palindrome when it reads the same from both ends: `is_palindrome`
/// tests one, `mirror` and `mirror_odd` make one from its half, and `next_palindrome` steps through them in
/// ascending order.
///
/// \snippet bits/reverse_demo.cpp reverse
///
/// \snippet bits/reverse_demo.cpp palindromes
///
/// Source: "Bit Twiddling Hacks" gives five ways to reverse (a loop, a table, three multiplications, the parallel
/// swap). This header has the parallel swap alone, written once for every width: it is a constant expression, needs
/// no table, and compilers turn it into the reverse instruction where the processor has one.
///
/// **Relationships.** `bits/bits.hpp` (the types and masks); `endian.hpp`, whose `byteswap` is `reverse_bytes`.
/// Group: \ref core.
///
/// **Guarantees.** `constexpr`, `noexcept`, no allocation. `reverse` is one swap for each doubling of the width;
/// the others are a constant number of those. `reverse(reverse(x)) == x`.
///
/// **Errors.** None. `next_palindrome` returns `std::nullopt` after the last palindrome.
///
/// **Performance.** `benchmarks/bits/reverse_benchmark.cpp`, 4,096 random 64-bit words (Intel Xeon W-3245 at 3.2 GHz, macOS, AppleClang 17, Release, 2026-12-13): `reverse` 0.41 ns
/// a word against 17.9 ns for the bit-at-a-time loop (44 times faster); `reverse_low(x, 24)` 0.45 ns, the same as the
/// loop over 24 bits, which the compiler unrolls. BENCHMARKS.md has the current figures.
///
/// **Tests and demos.** `tests/bits/reverse_test.cpp`, `demos/bits/reverse_demo.cpp`.
///
/// **Dependencies.** `bits/bits.hpp`, `endian.hpp`; `<optional>`.
///
/// **Known issues.** A palindrome here is a string of exactly `n` bits, leading zeros included: `0110` is one of
/// four bits, though the number six written without them (`110`) is not.
///
/// **Status.** Experimental; new, not yet released.

#ifndef snicholls_core_bits_reverse_hpp
#define snicholls_core_bits_reverse_hpp

#include <snicholls/core/bits/bits.hpp>
#include <snicholls/core/endian.hpp>

#include <optional>

namespace snicholls::bits {

    /// \brief `x` with its bits in the opposite order: bit 0 becomes the top bit.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return The reversed word.
    template <word T>
    [[nodiscard]] constexpr T reverse(T x) noexcept
    {
        // Swap the halves, then the quarters of each half, down to adjacent bits; m picks the lower of each pair
        T m = static_cast<T>(~T{0});
        for (unsigned s = width_v<T> / 2; s != 0; s /= 2) {
            m = static_cast<T>(m ^ static_cast<T>(m << s));
            x = static_cast<T>(static_cast<T>((x >> s) & m) | static_cast<T>(static_cast<T>(x & m) << s));
        }
        return x;
    }

    /// \brief The lowest `n` bits of `x` in the opposite order; the bits above them are dropped.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \param n How many bits, 0 to the width.
    /// \return The reversed bits, in the lowest `n` positions.
    template <word T>
    [[nodiscard]] constexpr T reverse_low(T x, unsigned n) noexcept
    {
        return n == 0 ? T{0} : shift_right(reverse(x), width_v<T> - n);
    }

    /// \brief `x` with its bytes in the opposite order (`snicholls::byteswap`).
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return The byte-reversed word.
    template <word T>
    [[nodiscard]] constexpr T reverse_bytes(T x) noexcept
    {
        return snicholls::byteswap(x);
    }

    /// \brief Whether the whole word reads the same from both ends.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return `true` for a palindrome.
    template <word T>
    [[nodiscard]] constexpr bool is_palindrome(T x) noexcept
    {
        return reverse(x) == x;
    }

    /// \brief Whether the lowest `n` bits of `x` read the same from both ends; the bits above are ignored.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \param n The length of the string, 0 to the width.
    /// \return `true` for a palindrome; the empty string is one.
    template <word T>
    [[nodiscard]] constexpr bool is_palindrome(T x, unsigned n) noexcept
    {
        return reverse_low(x, n) == static_cast<T>(x & low_mask<T>(n).bits);
    }

    /// \brief The palindrome of `2n` bits whose upper half is the lowest `n` bits of `half`.
    /// \ingroup core
    /// \tparam T A word.
    /// \param half The upper half.
    /// \param n    Its length; `2n` is at most the width.
    /// \return The palindrome.
    template <word T>
    [[nodiscard]] constexpr T mirror(T half, unsigned n) noexcept
    {
        return static_cast<T>(shift_left(static_cast<T>(half & low_mask<T>(n).bits), n) | reverse_low(half, n));
    }

    /// \brief The palindrome of `2n - 1` bits whose upper `n` bits are the lowest `n` bits of `half`: the middle bit is shared.
    /// \ingroup core
    /// \tparam T A word.
    /// \param half The upper half and the middle bit.
    /// \param n    Its length, at least 1; `2n - 1` is at most the width.
    /// \return The palindrome.
    template <word T>
    [[nodiscard]] constexpr T mirror_odd(T half, unsigned n) noexcept
    {
        return static_cast<T>(shift_left(static_cast<T>(half & low_mask<T>(n).bits), n - 1) | (reverse_low(half, n) & low_mask<T>(n - 1).bits));
    }

    /// \brief The smallest palindrome of `n` bits above the lowest `n` bits of `x`.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word; it need not be a palindrome. Bits above `n` are ignored.
    /// \param n The length of the string, 1 to the width.
    /// \return The next palindrome, or `std::nullopt` when there is none (`x` is all ones or above).
    template <word T>
    [[nodiscard]] constexpr std::optional<T> next_palindrome(T x, unsigned n) noexcept
    {
        // A palindrome is its upper half (with the middle bit when n is odd), and they are ordered as those halves are
        const unsigned upper = (n + 1) / 2, lower = n - upper;
        const auto make = [&](T half) { return (n & 1u) != 0 ? mirror_odd(half, upper) : mirror(half, upper); };
        x = static_cast<T>(x & low_mask<T>(n).bits);
        const T half = shift_right(x, lower);
        if (const T same = make(half); same > x)
            return same;
        if (half == low_mask<T>(upper).bits)
            return std::nullopt;
        return make(static_cast<T>(half + 1));
    }

} // namespace snicholls::bits

#endif /* snicholls_core_bits_reverse_hpp */
