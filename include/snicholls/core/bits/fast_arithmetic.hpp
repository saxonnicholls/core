//
//  fast_arithmetic.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief Arithmetic without a division: `bits::power_of_two`, `mersenne`, `fixed_divisor`, `fast_range`, `multiply_high`, averages, alignment.
/// \ingroup core
///
/// **Overview.** A division is the slowest integer instruction, and the remainder after it is what a hash table, a
/// ring buffer and a random index all ask for. When the divisor is special, or known before the data is, the
/// division can go:
///
/// - `power_of_two<T>` is a divisor 2^s held as its exponent, so `div` is a shift, `mod` a mask and `align_up` an
///   add and a mask; the type says which of "8" and "three bits" is meant, and a divisor that is not a power of two
///   cannot be passed (`exact_log2` makes one from a value, or says it is not one).
/// - `mersenne<T>` is a divisor 2^s - 1: `mod` and `div` add the s-bit digits of the number (casting out nines in
///   base 2^s).
/// - `fixed_divisor` is any 32-bit divisor known before the numbers it divides: one multiplication up front, then a
///   remainder, a quotient or a divisibility test is two multiplications or one (Lemire, Kaser and Kurz).
/// - `fast_range(x, n)` maps a full-width random or hashed `x` into `[0, n)` with one multiplication instead of
///   `x % n` (Lemire's multiply-shift); `multiply_high` is the upper half of a product.
/// - `average_floor` and `average_ceil` never overflow, for signed and unsigned.
///
/// \snippet bits/fast_arithmetic_demo.cpp divisors
///
/// \snippet bits/fast_arithmetic_demo.cpp range
///
/// **`fast_range` is not `x % n`.** It is `floor(x * n / 2^w)`: the result follows the high bits of `x`, so `x`
/// must be spread over the whole width (a hash, a generator's output), not a small counter. Each result has
/// `floor(2^w / n)` or one more values of `x` behind it, so the relative bias is below `n / 2^w`: nothing for a
/// table index, not acceptable where exact uniformity is the point (use `stats/random.hpp`, which rejects the
/// excess). It is exact when `n` is a power of two.
///
/// Sources: "Bit Twiddling Hacks" for the modulus by 2^s and by 2^s - 1; D. Lemire, "Fast random integer generation
/// in an interval" (2019) for `fast_range`; D. Lemire, O. Kaser and N. Kurz, "Faster remainder by direct
/// computation" (2019) for `fixed_divisor`.
///
/// **Relationships.** `bits/bits.hpp`; `checked.hpp` owns `saturating_add`, `saturating_sub`, `saturating_mul` and
/// the checked forms, which are not repeated here; `stats/random.hpp` and `stats/uniform_int.hpp` draw unbiased
/// integers; `detail/wide_mul.hpp` is the 64 x 64 multiply used here. Group: \ref core.
///
/// **Guarantees.** `constexpr`, `noexcept`, no allocation. Everything is O(1) except `mod` and `div` by a
/// `mersenne`, which take at most one step for each s-bit digit of the number. No function divides at run time
/// except the constructor of `fixed_divisor`.
///
/// **Errors.** None. `exact_log2` returns `std::nullopt` for a value that is not a power of two. `align_up` wraps
/// to zero when the result does not fit.
///
/// **Performance.** `benchmarks/bits/fast_arithmetic_benchmark.cpp`, 4,096 random words and a divisor the compiler
/// cannot see (Intel Xeon W-3245 at 3.2 GHz, macOS, AppleClang 17, Release, 2026-12-13): `fixed_divisor::mod` 0.53 ns against 2.0 ns for a 32-bit `%` (3.8 times faster); `fast_range`
/// on 64 bits 0.64 ns against 5.7 ns for `%` (8.9 times); `mod` by a 64-bit `mersenne` of 13 bits 4.1 ns against
/// 6.4 ns (1.6 times). BENCHMARKS.md has the current figures.
///
/// **Tests and demos.** `tests/bits/fast_arithmetic_test.cpp`, `demos/bits/fast_arithmetic_demo.cpp`.
///
/// **Dependencies.** `bits/bits.hpp`, `detail/wide_mul.hpp`; `<cstdint>`, `<optional>`, `<type_traits>`.
///
/// **Known issues.** When the divisor is a constant in the source, the compiler already replaces `%` and `/` by
/// multiplications: `fixed_divisor` is for a divisor found at run time and used many times. `fixed_divisor` is
/// 32-bit only.
///
/// **Status.** Experimental; new, not yet released.

#ifndef snicholls_core_bits_fast_arithmetic_hpp
#define snicholls_core_bits_fast_arithmetic_hpp

#include <snicholls/core/bits/bits.hpp>
#include <snicholls/core/detail/wide_mul.hpp>

#include <cstdint>
#include <optional>
#include <type_traits>

namespace snicholls::bits {

    /// \brief The divisor 2^`exponent`, for a `T`.
    /// \ingroup core
    /// \tparam T The word it divides.
    template <word T>
    struct power_of_two {
        unsigned exponent{};   ///< The power, below the width of `T`.

        /// \brief The divisor itself.
        /// \return 2^`exponent`.
        [[nodiscard]] constexpr T value() const noexcept { return shift_left(T{1}, exponent); }
        /// \brief The bits a remainder can have.
        /// \return 2^`exponent` - 1.
        [[nodiscard]] constexpr T low_bits() const noexcept { return low_mask<T>(exponent).bits; }
        /// \brief Equal when the exponents are.
        friend constexpr bool operator==(const power_of_two&, const power_of_two&) noexcept = default;
    };

    /// \brief `value` as a `power_of_two`, if it is one.
    /// \ingroup core
    /// \tparam T A word.
    /// \param value The divisor.
    /// \return The typed divisor, or `std::nullopt` when `value` is zero or has more than one bit set.
    template <word T>
    [[nodiscard]] constexpr std::optional<power_of_two<T>> exact_log2(T value) noexcept
    {
        if (!is_power_of_two(value))
            return std::nullopt;
        return power_of_two<T>{trailing_zeros(value)};
    }

    /// \brief `x / 2^s`.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The dividend.
    /// \param d The divisor.
    /// \return The quotient.
    template <word T>
    [[nodiscard]] constexpr T div(T x, power_of_two<T> d) noexcept
    {
        return shift_right(x, d.exponent);
    }

    /// \brief `x % 2^s`.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The dividend.
    /// \param d The divisor.
    /// \return The remainder.
    template <word T>
    [[nodiscard]] constexpr T mod(T x, power_of_two<T> d) noexcept
    {
        return static_cast<T>(x & d.low_bits());
    }

    /// \brief Whether `x` is a multiple of `a`.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The value.
    /// \param a The alignment.
    /// \return `true` when the low bits are zero.
    template <word T>
    [[nodiscard]] constexpr bool is_aligned(T x, power_of_two<T> a) noexcept
    {
        return (x & a.low_bits()) == 0;
    }

    /// \brief The largest multiple of `a` not above `x`.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The value.
    /// \param a The alignment.
    /// \return The multiple.
    template <word T>
    [[nodiscard]] constexpr T align_down(T x, power_of_two<T> a) noexcept
    {
        return static_cast<T>(x & ~a.low_bits());
    }

    /// \brief The smallest multiple of `a` not below `x`.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The value.
    /// \param a The alignment.
    /// \return The multiple; it wraps to zero when it does not fit `T`.
    template <word T>
    [[nodiscard]] constexpr T align_up(T x, power_of_two<T> a) noexcept
    {
        return static_cast<T>(static_cast<T>(x + a.low_bits()) & ~a.low_bits());
    }

    /// \brief The divisor 2^`exponent` - 1, for a `T`.
    /// \ingroup core
    /// \tparam T The word it divides.
    template <word T>
    struct mersenne {
        unsigned exponent{1};   ///< The power, 1 to the width of `T`.

        /// \brief The divisor itself.
        /// \return 2^`exponent` - 1.
        [[nodiscard]] constexpr T value() const noexcept { return low_mask<T>(exponent).bits; }
        /// \brief Equal when the exponents are.
        friend constexpr bool operator==(const mersenne&, const mersenne&) noexcept = default;
    };

    /// \brief `x % (2^s - 1)`, by adding the s-bit digits of `x`.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The dividend.
    /// \param d The divisor.
    /// \return The remainder.
    template <word T>
    [[nodiscard]] constexpr T mod(T x, mersenne<T> d) noexcept
    {
        // 2^s is 1 more than the divisor, so x = q * 2^s + r has the remainder of q + r
        const T m = d.value();
        while (x > m)
            x = static_cast<T>(static_cast<T>(x & m) + shift_right(x, d.exponent));
        return x == m ? T{0} : x;
    }

    /// \brief `x / (2^s - 1)`, by adding the s-bit digits of `x`.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The dividend.
    /// \param d The divisor.
    /// \return The quotient.
    template <word T>
    [[nodiscard]] constexpr T div(T x, mersenne<T> d) noexcept
    {
        // x = q * 2^s + r = q * (2^s - 1) + (q + r): count q, go on with q + r
        const T m = d.value();
        T quotient = 0;
        while (x > m) {
            const T q = shift_right(x, d.exponent);
            quotient = static_cast<T>(quotient + q);
            x = static_cast<T>(static_cast<T>(x & m) + q);
        }
        return static_cast<T>(quotient + static_cast<T>(x == m));
    }

    /// \brief The upper half of the double-width product `a * b`.
    /// \ingroup core
    /// \tparam T A word.
    /// \param a One factor.
    /// \param b The other.
    /// \return `floor(a * b / 2^w)`, `w` the width of `T`.
    template <word T>
    [[nodiscard]] constexpr T multiply_high(T a, std::type_identity_t<T> b) noexcept
    {
        if constexpr (width_v<T> == 64)
            return static_cast<T>(snicholls::detail::umul128(a, b).high);
        else
            return static_cast<T>((std::uint64_t{a} * std::uint64_t{b}) >> width_v<T>);
    }

    /// \brief A full-width `x` mapped into `[0, n)` by one multiplication: `floor(x * n / 2^w)`. Not `x % n`.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x A value spread over the whole width of `T`: a hash or a random number.
    /// \param n The size of the range.
    /// \return A value below `n`; zero when `n` is zero. The bias is described in the file's overview.
    template <word T>
    [[nodiscard]] constexpr T fast_range(T x, std::type_identity_t<T> n) noexcept
    {
        return multiply_high(x, n);
    }

    /// \brief The mean of `a` and `b` rounded down (towards minus infinity), without overflow.
    /// \ingroup core
    /// \tparam T An integer type, signed or unsigned.
    /// \param a One.
    /// \param b The other.
    /// \return `floor((a + b) / 2)`.
    template <typename T>
        requires word<T> || signed_word<T>
    [[nodiscard]] constexpr T average_floor(T a, std::type_identity_t<T> b) noexcept
    {
        // The bits they share, plus half of the bits in which they differ
        return static_cast<T>((a & b) + ((a ^ b) >> 1));
    }

    /// \brief The mean of `a` and `b` rounded up (towards plus infinity), without overflow.
    /// \ingroup core
    /// \tparam T An integer type, signed or unsigned.
    /// \param a One.
    /// \param b The other.
    /// \return `ceil((a + b) / 2)`.
    template <typename T>
        requires word<T> || signed_word<T>
    [[nodiscard]] constexpr T average_ceil(T a, std::type_identity_t<T> b) noexcept
    {
        return static_cast<T>((a | b) - ((a ^ b) >> 1));
    }

    /// \brief A 32-bit divisor prepared once, so that remainders and quotients by it need no division.
    /// \ingroup core
    class fixed_divisor {
    public:
        /// \brief Prepare `d`: the one division.
        /// \param d The divisor, not zero.
        constexpr explicit fixed_divisor(std::uint32_t d) noexcept : magic_(~std::uint64_t{0} / d + 1), divisor_(d) {}

        /// \brief The divisor.
        /// \return It.
        [[nodiscard]] constexpr std::uint32_t value() const noexcept { return divisor_; }

        /// \brief `x % d`.
        /// \param x The dividend.
        /// \return The remainder.
        [[nodiscard]] constexpr std::uint32_t mod(std::uint32_t x) const noexcept
        {
            // magic_ * x is the fraction x / d in 64 binary places; times d, its integer part is the remainder
            return static_cast<std::uint32_t>(snicholls::detail::umul128(magic_ * x, divisor_).high);
        }

        /// \brief `x / d`.
        /// \param x The dividend.
        /// \return The quotient.
        [[nodiscard]] constexpr std::uint32_t div(std::uint32_t x) const noexcept
        {
            return divisor_ == 1 ? x : static_cast<std::uint32_t>(snicholls::detail::umul128(magic_, x).high);
        }

        /// \brief Whether `d` divides `x`.
        /// \param x The dividend.
        /// \return `true` when the remainder is zero.
        [[nodiscard]] constexpr bool divides(std::uint32_t x) const noexcept { return magic_ * x <= magic_ - 1; }

    private:
        std::uint64_t magic_;
        std::uint32_t divisor_;
    };

} // namespace snicholls::bits

#endif /* snicholls_core_bits_fast_arithmetic_hpp */
