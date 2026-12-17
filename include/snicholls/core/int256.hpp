//
//  int256.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  New in core: the signed 256-bit integer, two's complement over uint256, for the signed amounts an EVM contract
//  keeps (Solidity's int256: a swap's signed deltas, a tick's net liquidity).
//
/// \file
/// \brief `snicholls::int256`: a 256-bit signed integer, two's complement over `uint256`, constexpr, exact.
/// \ingroup core
///
/// **Overview.** Solidity's `int256` and the EVM's signed opcodes: two's complement in 256 bits, from -2^255 to
/// 2^255 - 1. A Uniswap v3 swap returns its two amounts signed (what the pool receives is positive, what it pays
/// negative) and a tick's net liquidity changes sign as the price crosses it; matching them to the last unit needs
/// the exact type, not a `double` and not a sign carried beside a `uint256` by hand:
///
/// \snippet int256_demo.cpp signed
///
/// The bits are a `uint256` (`bits()`, `from_bits`): addition, subtraction and multiplication are the unsigned ones,
/// as on the EVM. Division and remainder truncate toward zero, the remainder taking the dividend's sign (C++,
/// Solidity's `/` and `%`, the EVM's `SDIV` and `SMOD`); `>>` is arithmetic (`SAR`). `magnitude()` is |x| as a
/// `uint256`, exact for `min()` too, and the way into `uint256::mul_div` for a signed amount. Solidity's narrower
/// signed types (`int128` for a tick's net liquidity, `int24` for a tick) are an `int256` whose `fits_bits(n)` holds,
/// as `SafeCast` checks them; there is no separate `int128`.
///
/// **Relationships.** `uint256.hpp` holds the bits and every algorithm; this header adds the sign. Group: \ref core.
///
/// **Guarantees.** A literal type of exactly 32 bytes, trivially copyable, standard layout. Every operation is
/// `constexpr`; everything but division and the text is `noexcept`. `+`, `-`, `*`, unary `-` and `<<` wrap modulo
/// 2^256 like the EVM (`-min() == min()`); the `checked_` forms return `std::nullopt` on overflow. `min() / -1`
/// wraps to `min()` as `SDIV` does; `checked_div` refuses it. Division by zero is a precondition violation
/// (asserted); `checked_div` and `checked_mod` return `std::nullopt` for it.
///
/// **Errors.** None thrown by the arithmetic. `to_string` allocates and can throw `std::bad_alloc`. Parsing and the
/// checked operations report through `std::optional`, as `uint256`'s do.
///
/// **Performance.** Benchmarked in `benchmarks/int256_benchmark.cpp` against the same operations written by hand on
/// `uint256` (the sign test, the negation, the unsigned operation on magnitudes, the sign bit flipped for `<`), after
/// a fairness check. Release, Apple clang 17, Xeon W-3245 under a load average of 270 to 330, 2026-12-17, CPU time
/// per operation: `+` 2.8 ns and 2.8 ns by hand; `/` 132 ns and 128 ns; `<` 1.8 ns and 1.6 ns. Zero overhead within
/// the noise of a loaded machine.
///
/// **Tests and demos.** `tests/int256_test.cpp`, `demos/int256_demo.cpp`.
///
/// **Dependencies.** `<compare>`, `<cstdint>`, `<functional>`, `<optional>`, `<ostream>`, `<string>`,
/// `<string_view>`, `<utility>` and `uint256.hpp`.
///
/// **Known issues.** Construction is implicit from `std::int64_t` only; a `uint256` becomes an `int256` through
/// `from_bits` (reinterpreting, Solidity's `int256(x)`) or `from_uint256` (checked).
///
/// **Status.** New in 0.46.0.

#ifndef snicholls_core_int256_hpp
#define snicholls_core_int256_hpp

#include <snicholls/core/uint256.hpp>

#include <compare>
#include <cstdint>
#include <functional>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>

namespace snicholls {

    /// \brief A 256-bit signed integer: two's complement over a `uint256`, constexpr throughout.
    /// \ingroup core
    class int256 {
    public:
        /// \brief Zero.
        constexpr int256() noexcept = default;

        /// \brief The value of a 64-bit integer, sign-extended. Implicit, so `int256 x = -5;` and `x + 1` read naturally.
        /// \param v The value.
        constexpr int256(std::int64_t v) noexcept   // NOLINT(google-explicit-constructor)
            : bits_(v < 0 ? ~uint256{} << 64 | uint256{static_cast<std::uint64_t>(v)} : uint256{static_cast<std::uint64_t>(v)})
        {
        }

        /// \brief The value whose two's complement bits are `bits`: Solidity's `int256(x)` of a `uint256`.
        /// \param bits The bits.
        /// \return The value; negative when bit 255 is set.
        [[nodiscard]] static constexpr int256 from_bits(const uint256& bits) noexcept
        {
            int256 v;
            v.bits_ = bits;
            return v;
        }

        /// \brief The same value, when it fits: `v < 2^255`.
        /// \param v The value.
        /// \return It, or `std::nullopt` when it exceeds `max()`.
        [[nodiscard]] static constexpr std::optional<int256> from_uint256(const uint256& v) noexcept
        {
            if (v.bit(255))
                return std::nullopt;
            return from_bits(v);
        }

        /// \brief -2^255.
        /// \return The least value.
        [[nodiscard]] static constexpr int256 min() noexcept { return from_bits(uint256{1} << 255); }
        /// \brief 2^255 - 1.
        /// \return The greatest value.
        [[nodiscard]] static constexpr int256 max() noexcept { return from_bits(uint256::max() >> 1); }

        /// \brief The two's complement bits.
        /// \return The bits as a `uint256`.
        [[nodiscard]] constexpr const uint256& bits() const noexcept { return bits_; }

        /// \brief Whether the value is below 0.
        /// \return Bit 255.
        [[nodiscard]] constexpr bool is_negative() const noexcept { return bits_.bit(255); }
        /// \brief Whether the value is 0.
        /// \return true for 0.
        [[nodiscard]] constexpr bool is_zero() const noexcept { return bits_.is_zero(); }
        /// \brief true when the value is not 0, like an integer.
        /// \return `!is_zero()`.
        [[nodiscard]] constexpr explicit operator bool() const noexcept { return !is_zero(); }
        /// \brief The sign.
        /// \return -1, 0 or 1.
        [[nodiscard]] constexpr int signum() const noexcept { return is_negative() ? -1 : is_zero() ? 0 : 1; }

        /// \brief |x| as a `uint256`: exact for every value, 2^255 for `min()`.
        /// \return The magnitude.
        [[nodiscard]] constexpr uint256 magnitude() const noexcept { return is_negative() ? uint256{} - bits_ : bits_; }

        /// \brief Whether the value fits a signed integer of `bits` bits, [-2^(bits-1), 2^(bits-1) - 1]: Solidity's
        /// `SafeCast.toInt128` and the like succeed exactly when this holds (a tick's `liquidityNet` is an int128).
        /// \param bits The width, 1 to 256.
        /// \return Whether it fits.
        [[nodiscard]] constexpr bool fits_bits(unsigned bits) const noexcept
        {
            // the bits above the sign bit of the narrower type are all copies of it
            return (is_negative() ? ~bits_ : bits_).bit_width() < static_cast<int>(bits);
        }

        /// \brief The value as a `uint256`, when it is not negative.
        /// \return It, or `std::nullopt` for a negative value.
        [[nodiscard]] constexpr std::optional<uint256> to_uint256() const noexcept
        {
            if (is_negative())
                return std::nullopt;
            return bits_;
        }

        /// \brief The value as a `std::int64_t`, when it fits.
        /// \return It, or `std::nullopt` outside [-2^63, 2^63 - 1].
        [[nodiscard]] constexpr std::optional<std::int64_t> to_int64() const noexcept
        {
            const std::uint64_t low = bits_.low64();
            if (*this != int256{static_cast<std::int64_t>(low)})
                return std::nullopt;
            return static_cast<std::int64_t>(low);
        }

        /// \brief The nearest `double`, ties to even, as `uint256::to_double` of the magnitude, signed.
        /// \return The value as a `double`.
        [[nodiscard]] constexpr double to_double() const noexcept
        {
            const double m = magnitude().to_double();
            return is_negative() ? -m : m;
        }

        /// \brief The integer part of a `double`, truncated toward zero.
        /// \param x The value.
        /// \return The value, or `std::nullopt` for NaN and when the truncated value is outside [-2^255, 2^255 - 1].
        [[nodiscard]] static constexpr std::optional<int256> from_double(double x) noexcept
        {
            const bool negative = x < 0;
            const auto m = uint256::from_double(negative ? -x : x);
            if (!m || (!negative && m->bit(255)) || (negative && *m > (uint256{1} << 255)))
                return std::nullopt;
            return negative ? -from_bits(*m) : from_bits(*m);
        }

        // ---- comparison ----------------------------------------------------------------------------------------

        /// \brief Equality of the bits.
        /// \param a One value.
        /// \param b The other.
        /// \return Whether they are equal.
        friend constexpr bool operator==(const int256& a, const int256& b) noexcept = default;

        /// \brief Signed ordering: the top limbs as signed 64-bit integers, then, when they are equal (so the signs
        /// are), the bits as unsigned.
        /// \param a One value.
        /// \param b The other.
        /// \return The ordering.
        friend constexpr std::strong_ordering operator<=>(const int256& a, const int256& b) noexcept
        {
            const auto high_a = static_cast<std::int64_t>(a.bits_.limb(3));
            const auto high_b = static_cast<std::int64_t>(b.bits_.limb(3));
            if (high_a != high_b)
                return high_a <=> high_b;
            return a.bits_ <=> b.bits_;
        }

        // ---- arithmetic ----------------------------------------------------------------------------------------

        /// \brief Add, wrapping.
        /// \param o The addend.
        /// \return `*this`.
        constexpr int256& operator+=(const int256& o) noexcept { return bits_ += o.bits_, *this; }
        /// \brief Subtract, wrapping.
        /// \param o The subtrahend.
        /// \return `*this`.
        constexpr int256& operator-=(const int256& o) noexcept { return bits_ -= o.bits_, *this; }
        /// \brief Multiply, wrapping: the low 256 bits of the product, the same for signed and unsigned.
        /// \param o The factor.
        /// \return `*this`.
        constexpr int256& operator*=(const int256& o) noexcept { return bits_ *= o.bits_, *this; }
        /// \brief Divide, truncating toward zero; `min() / -1` wraps to `min()`. \pre `o != 0` (asserted).
        /// \param o The divisor.
        /// \return `*this`.
        constexpr int256& operator/=(const int256& o)
        {
            const uint256 q = magnitude() / o.magnitude();
            bits_ = is_negative() != o.is_negative() ? uint256{} - q : q;
            return *this;
        }
        /// \brief Remainder, with the sign of the dividend. \pre `o != 0` (asserted).
        /// \param o The divisor.
        /// \return `*this`.
        constexpr int256& operator%=(const int256& o)
        {
            const uint256 r = magnitude() % o.magnitude();
            bits_ = is_negative() ? uint256{} - r : r;
            return *this;
        }
        /// \brief Bitwise and. \param o The other. \return `*this`.
        constexpr int256& operator&=(const int256& o) noexcept { return bits_ &= o.bits_, *this; }
        /// \brief Bitwise or. \param o The other. \return `*this`.
        constexpr int256& operator|=(const int256& o) noexcept { return bits_ |= o.bits_, *this; }
        /// \brief Bitwise xor. \param o The other. \return `*this`.
        constexpr int256& operator^=(const int256& o) noexcept { return bits_ ^= o.bits_, *this; }
        /// \brief Shift left, wrapping; 256 or more gives 0. \param n The bits. \return `*this`.
        constexpr int256& operator<<=(unsigned n) noexcept { return bits_ <<= n, *this; }
        /// \brief Shift right, arithmetic (`SAR`): toward minus infinity; 256 or more gives 0 or -1.
        /// \param n The bits.
        /// \return `*this`.
        constexpr int256& operator>>=(unsigned n) noexcept
        {
            bits_ = is_negative() ? ~(~bits_ >> n) : bits_ >> n;
            return *this;
        }
        /// \brief Increment, wrapping. \return `*this`.
        constexpr int256& operator++() noexcept { return *this += 1; }
        /// \brief Decrement, wrapping. \return `*this`.
        constexpr int256& operator--() noexcept { return *this -= 1; }
        /// \brief Post-increment, wrapping. \return The value before.
        constexpr int256 operator++(int) noexcept
        {
            const int256 old = *this;
            ++*this;
            return old;
        }
        /// \brief Post-decrement, wrapping. \return The value before.
        constexpr int256 operator--(int) noexcept
        {
            const int256 old = *this;
            --*this;
            return old;
        }

        /// \name The binary operators, from the compound ones
        ///@{
        /// \brief The binary form of the compound operator of the same name.
        /// \param a The left operand.
        /// \param b The right operand.
        /// \return The result.
        friend constexpr int256 operator+(int256 a, const int256& b) noexcept { return a += b; }
        friend constexpr int256 operator-(int256 a, const int256& b) noexcept { return a -= b; }
        friend constexpr int256 operator*(int256 a, const int256& b) noexcept { return a *= b; }
        friend constexpr int256 operator/(int256 a, const int256& b) { return a /= b; }
        friend constexpr int256 operator%(int256 a, const int256& b) { return a %= b; }
        friend constexpr int256 operator&(int256 a, const int256& b) noexcept { return a &= b; }
        friend constexpr int256 operator|(int256 a, const int256& b) noexcept { return a |= b; }
        friend constexpr int256 operator^(int256 a, const int256& b) noexcept { return a ^= b; }
        ///@}
        /// \brief Shift left, wrapping. \param a The value. \param n The bits. \return The result.
        friend constexpr int256 operator<<(int256 a, unsigned n) noexcept { return a <<= n; }
        /// \brief Shift right, arithmetic. \param a The value. \param n The bits. \return The result.
        friend constexpr int256 operator>>(int256 a, unsigned n) noexcept { return a >>= n; }
        /// \brief Negate, wrapping: `-min() == min()`. \param a The value. \return `0 - a`.
        friend constexpr int256 operator-(const int256& a) noexcept { return from_bits(uint256{} - a.bits_); }
        /// \brief Bitwise not: `-a - 1`. \param a The value. \return The complement.
        friend constexpr int256 operator~(const int256& a) noexcept { return from_bits(~a.bits_); }

        // ---- checked arithmetic --------------------------------------------------------------------------------

        /// \brief `a + b`, or `std::nullopt` on overflow: Solidity 0.8's checked `+`.
        /// \param a One addend.
        /// \param b The other.
        /// \return The sum when it fits.
        [[nodiscard]] static constexpr std::optional<int256> checked_add(const int256& a, const int256& b) noexcept
        {
            const int256 s = a + b;
            if (a.is_negative() == b.is_negative() && s.is_negative() != a.is_negative())
                return std::nullopt;
            return s;
        }

        /// \brief `a - b`, or `std::nullopt` on overflow.
        /// \param a The minuend.
        /// \param b The subtrahend.
        /// \return The difference when it fits.
        [[nodiscard]] static constexpr std::optional<int256> checked_sub(const int256& a, const int256& b) noexcept
        {
            const int256 d = a - b;
            if (a.is_negative() != b.is_negative() && d.is_negative() != a.is_negative())
                return std::nullopt;
            return d;
        }

        /// \brief `a * b`, or `std::nullopt` on overflow.
        /// \param a One factor.
        /// \param b The other.
        /// \return The product when it fits.
        [[nodiscard]] static constexpr std::optional<int256> checked_mul(const int256& a, const int256& b) noexcept
        {
            const auto m = uint256::checked_mul(a.magnitude(), b.magnitude());
            if (!m)
                return std::nullopt;
            const bool negative = a.is_negative() != b.is_negative();
            if (negative ? *m > (uint256{1} << 255) : m->bit(255))
                return std::nullopt;
            return negative ? -from_bits(*m) : from_bits(*m);
        }

        /// \brief `a / b`, truncating, or `std::nullopt` when `b` is 0 or for `min() / -1`.
        /// \param a The dividend.
        /// \param b The divisor.
        /// \return The quotient.
        [[nodiscard]] static constexpr std::optional<int256> checked_div(const int256& a, const int256& b) noexcept
        {
            if (b.is_zero() || (a == min() && b == -1))
                return std::nullopt;
            return a / b;
        }

        /// \brief `a % b`, with the sign of `a`, or `std::nullopt` when `b` is 0.
        /// \param a The dividend.
        /// \param b The divisor.
        /// \return The remainder.
        [[nodiscard]] static constexpr std::optional<int256> checked_mod(const int256& a, const int256& b) noexcept
        {
            if (b.is_zero())
                return std::nullopt;
            return a % b;
        }

        // ---- text ----------------------------------------------------------------------------------------------

        /// \brief The value of a decimal string: an optional `-`, then digits; no `+`, no separators.
        /// \param text The text.
        /// \return The value, or `std::nullopt` when malformed or outside [-2^255, 2^255 - 1].
        [[nodiscard]] static constexpr std::optional<int256> from_decimal(std::string_view text) noexcept
        {
            const bool negative = !text.empty() && text[0] == '-';
            if (negative)
                text.remove_prefix(1);
            const auto m = uint256::from_decimal(text);
            if (!m || (!negative && m->bit(255)) || (negative && *m > (uint256{1} << 255)))
                return std::nullopt;
            return negative ? -from_bits(*m) : from_bits(*m);
        }

        /// \brief The value in decimal, `-` before a negative one.
        /// \return The text.
        /// \throws std::bad_alloc.
        [[nodiscard]] std::string to_string() const
        {
            return is_negative() ? "-" + magnitude().to_string() : bits_.to_string();
        }

        /// \brief Write the value in decimal to a stream: the `snicholls::printable` member.
        /// \param os The stream.
        /// \throws std::bad_alloc.
        void print(std::ostream& os) const { os << to_string(); }

    private:
        uint256 bits_{};
    };

} // namespace snicholls

/// \brief `std::hash` of a `snicholls::int256`: the hash of its bits.
/// \ingroup core
template <>
struct std::hash<snicholls::int256> {
    /// \brief The hash.
    /// \param v The value.
    /// \return The hash of the bits.
    std::size_t operator()(const snicholls::int256& v) const noexcept { return std::hash<snicholls::uint256>{}(v.bits()); }
};

#endif /* snicholls_core_int256_hpp */
