//
//  uint256.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The limbs, the never-throwing parsers and the exact decimal rendering are the source's. Core makes
//  everything constexpr and portable (no __int128: the 128-bit products come from detail/wide_mul.hpp),
//  completes the arithmetic (multiply, divide, remainder, shifts, bit operations, comparisons) and replaces
//  the bool-plus-out-parameter calls with std::optional.
//

/// \file
/// \brief `snicholls::uint256`: a 256-bit unsigned integer, constexpr, exact, for amounts that do not fit a `uint64_t`.
/// \ingroup core
///
/// **Overview.** Every EVM token amount is a 256-bit unsigned integer; one token with 18
/// decimals is 10^18 base units, and a `std::uint64_t` overflows at 18.4 of them. A
/// `double` holds 15 to 17 significant digits and silently rounds the rest. `uint256` is the
/// native type: four 64-bit limbs, little-endian, every operation `constexpr`, and arithmetic
/// that behaves like the built-in unsigned types (modulo 2^256) with checked forms beside it
/// that report overflow instead of wrapping:
///
/// \snippet uint256_demo.cpp amounts
///
/// A token amount as people write it goes through `parse_units("250.12", 6)` and
/// `format_units(6)`: 6 decimals for USDT and USDC, 18 for ETH, any count up to 77. Digits past the
/// token's decimals are accepted only when they are zeros (Binance's eight-place strings for a
/// 6-decimal token), so nothing is ever rounded away.
///
/// Parsing never throws: `from_decimal` and `from_hex` return `std::nullopt` on any bad
/// input or overflow, because a money path must be able to refuse bad input without
/// unwinding through a half-completed transaction. Rendering is exact: `to_string` is the
/// full decimal, `to_hex` the minimal `0x` form, `to_abi_word` the 64-nibble word an ABI
/// encoder wants.
///
/// An AMM quote is `a * b / d` on amounts whose product overflows 256 bits: `mul_div` and `mul_div_rounding_up` keep
/// the product to 512 bits and divide it exactly, Uniswap's `FullMath`, so a quote matches the pool to the last base
/// unit. `isqrt` is the exact integer square root (Uniswap v2's `Math.sqrt`, v3's `sqrtPriceX96` from a ratio):
///
/// \snippet uint256_demo.cpp amm
///
/// The rest of Uniswap's integer libraries: `div_rounding_up` (`UnsafeMath`), `countl_zero` / `countr_zero` (`BitMath`'s
/// most and least significant bit, a tick bitmap's search), `fits_bits` (`SafeCast`), `checked_pow`; and the EVM word
/// as bytes, `to_be_bytes` / `from_be_bytes`:
///
/// \snippet uint256_demo.cpp bitmap
///
/// `to_double` (correctly rounded) and `from_double` (truncating) are the bridge to a model, a Monte Carlo or a
/// chart, never to the arithmetic that must agree with a chain. `int256.hpp` is the signed form.
///
/// **Relationships.** `detail/wide_mul.hpp` for the 128-bit products; `hash_combine` for
/// `std::hash`; `wyhash` where a `uint256` is a key across machines; `int256` for signed amounts (a tick's net
/// liquidity, a signed swap amount). Scaling to human units
/// is the caller's, from the amount and its decimals together (`pow10`). Group: \ref core.
///
/// **Guarantees.** A literal type of exactly 32 bytes, trivially copyable, standard layout.
/// Every operation is `constexpr`; everything but division and the string renderings is
/// `noexcept`. `+`, `-`, `*`, `<<`, `>>` wrap modulo 2^256 like `unsigned`; the `checked_`
/// forms return `std::nullopt` instead. Division by zero is a precondition violation
/// (asserted); `checked_div` and `checked_divmod` return `std::nullopt` for it. Shifts by
/// 256 or more give 0. Decimal and hexadecimal round trips are exact. `mul_div` is exact for every input whose
/// quotient fits; `to_double` rounds to nearest, ties to even, exactly as a hardware conversion of the full integer
/// would; `from_double` of an integral `double` below 2^256 is exact.
///
/// **The 64-bit fast path.** Most amounts in a ledger fit in 64 bits (a share count, cents). When both operands' high
/// limbs are zero, `divmod`, `/`, `%`, `checked_div` and `checked_divmod` are one hardware division and `checked_mul`
/// one 64 x 64 -> 128-bit product (`detail::mul_div`, behind `money/rate.hpp`, takes the same branch). The results are
/// bit-identical to the general path, which the tests prove against it; the wrapping `*` keeps the general loop,
/// which is as fast as the hand-written one.
///
/// **Errors.** None thrown by the arithmetic. `to_string`, `to_hex` and `to_abi_word`
/// allocate and can throw `std::bad_alloc`. The parsers and the checked operations report
/// through `std::optional`: this header deliberately does not include `result.hpp`, so
/// that a numeric vocabulary type stays light; wrap the optional in a `result` at the call
/// site where the reason matters.
///
/// **Performance.** Benchmarked in `benchmarks/uint256_benchmark.cpp`: addition and
/// multiplication against the same limb loops written out by hand, after a fairness check;
/// division and `to_string` alone, since their hand-written equivalents are the same
/// algorithms. Release, Apple clang 17, Xeon W-3245, 2026-11-06, 4,096 pairs of every width:
/// addition 2.0 ns through the class and 2.0 ns by hand, multiplication 4.3 ns and 4.4 ns,
/// `divmod` 45 ns (Knuth D, base 2^32), `to_string` 540 ns (nine digits per 32-bit division,
/// plus the string building). Zero overhead on the operators.
///
/// The fast path, against the same division and 128-bit product written on `std::uint64_t` (4,096 pairs that fit in
/// 64 bits; Release, Apple clang 17, Xeon W-3245 under a load average of 130 to 180, 2026-11-26, CPU time): `divmod`
/// 10.0 ns (31.3 ns before the fast path; 7.6 ns by hand), `checked_mul` 3.4 ns (17.3 ns before; 1.2 ns by hand, which
/// returns 16 bytes where `checked_mul` returns a 40-byte `std::optional<uint256>`).
///
/// `mul_div` and the rest (Release, Apple clang 17, Xeon W-3245 under a load average of 270 to 330, 2026-12-17, CPU
/// time per call, so absolute values are high and only the ratios carry): `mul_div` on the wide pairs 230 ns, where
/// `divmod` on the same machine and run is 77 ns; `mul_div` on 64-bit operands 55 ns against 22 ns for
/// `unsigned __int128` by hand (the 128-bit product goes through the general division when it exceeds 64 bits);
/// `isqrt` about 1 us on values of every width (a division per Newton step); `to_double` 13 ns.
/// Not benchmarked: `countl_zero`, `countr_zero`, `popcount`, `fits_bits` and the byte forms (a few instructions per
/// limb), `div_rounding_up` (one `divmod`), `checked_pow` (a `checked_mul` per bit of the exponent).
///
/// **Tests and demos.** `tests/uint256_test.cpp`, `demos/uint256_demo.cpp`.
///
/// **Dependencies.** `<array>`, `<bit>`, `<cassert>`, `<compare>`, `<cstddef>`, `<cstdint>`,
/// `<functional>`, `<optional>`, `<ostream>`, `<span>`, `<string>`, `<string_view>`, `<utility>`,
/// `detail/wide_mul.hpp` and `hash/hash_combine.hpp`. `print(std::ostream&) const` makes it a
/// `snicholls::printable` for `acout.hpp` without including it.
///
/// **Known issues.** Construction is from `std::uint64_t` only; a negative `int` converts
/// to a large value as it would for `unsigned`. `to_double` is lossy above 2^53 by nature: scale to human units by
/// division and `format_units`, which are exact, where the digits matter.
///
/// **Status.** New in 0.5.0; the 64-bit fast path in 0.27.0; `mul_div`, `mul_div_rounding_up`, `mul_divmod`,
/// `div_rounding_up`, `checked_pow`, `countl_zero`, `countr_zero`, `popcount`, `fits_bits`, `to_be_bytes`,
/// `from_be_bytes`, `to_double`, `from_double` and `isqrt` in 0.46.0.

#ifndef snicholls_core_uint256_hpp
#define snicholls_core_uint256_hpp

#include <snicholls/core/detail/wide_mul.hpp>
#include <snicholls/core/hash/hash_combine.hpp>

#include <array>
#include <bit>
#include <cassert>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace snicholls {

    namespace detail::u256 {
        // Knuth's algorithm D (TAOCP 4.3.1), base 2^32, in the form of Hacker's Delight's divmnu: the quotient and
        // remainder of a dividend of U 32-bit digits by a non-zero divisor of 8, least significant first. 8 digits
        // for uint256's divmod, 16 for mul_div's 512-bit product. The remainder is below the divisor: 8 digits.
        template <std::size_t U>
        constexpr std::pair<std::array<std::uint32_t, U>, std::array<std::uint32_t, 8>>
        knuth_divide(const std::array<std::uint32_t, U>& u, const std::array<std::uint32_t, 8>& v) noexcept
        {
            int n = 8;
            while (n > 1 && v[static_cast<std::size_t>(n - 1)] == 0)
                --n;
            int u_digits = static_cast<int>(U);
            while (u_digits > 0 && u[static_cast<std::size_t>(u_digits - 1)] == 0)
                --u_digits;
            std::array<std::uint32_t, U> q{};
            std::array<std::uint32_t, 8> r{};
            if (u_digits < n) {   // the dividend is below the divisor, so it fits 8 digits
                for (std::size_t i = 0; i < 8; ++i)
                    r[i] = u[i];
                return {q, r};
            }

            if (n == 1) {   // short division
                std::uint64_t k = 0;
                for (int j = u_digits - 1; j >= 0; --j) {
                    const auto idx = static_cast<std::size_t>(j);
                    const std::uint64_t cur = (k << 32) | u[idx];
                    q[idx] = static_cast<std::uint32_t>(cur / v[0]);
                    k = cur % v[0];
                }
                r[0] = static_cast<std::uint32_t>(k);
                return {q, r};
            }

            const int m = u_digits - n;
            const int s = std::countl_zero(v[static_cast<std::size_t>(n - 1)]);   // normalise so vn[n-1] has its top bit set
            std::array<std::uint32_t, 8> vn{};
            std::array<std::uint32_t, U + 1> un{};
            for (int i = n - 1; i > 0; --i)
                vn[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(
                    (static_cast<std::uint64_t>(v[static_cast<std::size_t>(i)]) << s) |
                    (static_cast<std::uint64_t>(v[static_cast<std::size_t>(i - 1)]) >> (32 - s)));
            vn[0] = v[0] << s;
            un[static_cast<std::size_t>(u_digits)] = static_cast<std::uint32_t>(
                static_cast<std::uint64_t>(u[static_cast<std::size_t>(u_digits - 1)]) >> (32 - s));
            for (int i = u_digits - 1; i > 0; --i)
                un[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(
                    (static_cast<std::uint64_t>(u[static_cast<std::size_t>(i)]) << s) |
                    (static_cast<std::uint64_t>(u[static_cast<std::size_t>(i - 1)]) >> (32 - s)));
            un[0] = u[0] << s;

            constexpr std::uint64_t base = std::uint64_t{1} << 32;
            for (int j = m; j >= 0; --j) {
                const auto jn = static_cast<std::size_t>(j + n);
                const std::uint64_t numerator = (static_cast<std::uint64_t>(un[jn]) << 32) | un[jn - 1];
                std::uint64_t qhat = numerator / vn[static_cast<std::size_t>(n - 1)];
                std::uint64_t rhat = numerator % vn[static_cast<std::size_t>(n - 1)];
                while (qhat >= base ||
                       qhat * vn[static_cast<std::size_t>(n - 2)] > ((rhat << 32) | un[jn - 2])) {
                    --qhat;
                    rhat += vn[static_cast<std::size_t>(n - 1)];
                    if (rhat >= base)
                        break;
                }
                // multiply and subtract
                std::int64_t k = 0;
                std::int64_t t = 0;
                for (int i = 0; i < n; ++i) {
                    const auto ij = static_cast<std::size_t>(i + j);
                    const std::uint64_t p = qhat * vn[static_cast<std::size_t>(i)];
                    t = static_cast<std::int64_t>(un[ij]) - k - static_cast<std::int64_t>(p & 0xffffffffu);
                    un[ij] = static_cast<std::uint32_t>(t);
                    k = static_cast<std::int64_t>(p >> 32) - (t >> 32);
                }
                t = static_cast<std::int64_t>(un[jn]) - k;
                un[jn] = static_cast<std::uint32_t>(t);
                q[static_cast<std::size_t>(j)] = static_cast<std::uint32_t>(qhat);
                if (t < 0) {   // qhat was one too large: add back
                    --q[static_cast<std::size_t>(j)];
                    std::uint64_t carry = 0;
                    for (int i = 0; i < n; ++i) {
                        const auto ij = static_cast<std::size_t>(i + j);
                        const std::uint64_t sum = static_cast<std::uint64_t>(un[ij]) + vn[static_cast<std::size_t>(i)] + carry;
                        un[ij] = static_cast<std::uint32_t>(sum);
                        carry = sum >> 32;
                    }
                    un[jn] = static_cast<std::uint32_t>(un[jn] + carry);
                }
            }
            // the remainder is un, un-normalised
            for (int i = 0; i < n; ++i) {
                const auto idx = static_cast<std::size_t>(i);
                r[idx] = static_cast<std::uint32_t>((static_cast<std::uint64_t>(un[idx]) >> s) |
                                                    (static_cast<std::uint64_t>(un[idx + 1]) << (32 - s)));
            }
            return {q, r};
        }
    } // namespace detail::u256

    /// \brief A 256-bit unsigned integer: four 64-bit limbs, little-endian, constexpr throughout.
    /// \ingroup core
    class uint256 {
    public:
        /// \brief One limb.
        using limb_type = std::uint64_t;
        /// \brief The number of limbs.
        static constexpr std::size_t limb_count = 4;

        /// \brief Zero.
        constexpr uint256() noexcept = default;

        /// \brief The value of a 64-bit integer. Implicit, so `uint256 x = 5;` and `x + 1` read naturally.
        /// \param low The value.
        constexpr uint256(std::uint64_t low) noexcept : limbs_{{low, 0, 0, 0}} {}   // NOLINT(google-explicit-constructor)

        /// \brief The value with these limbs, least significant first.
        /// \param l0 Bits 0 to 63.
        /// \param l1 Bits 64 to 127.
        /// \param l2 Bits 128 to 191.
        /// \param l3 Bits 192 to 255.
        /// \return The value.
        [[nodiscard]] static constexpr uint256 from_limbs(std::uint64_t l0, std::uint64_t l1 = 0, std::uint64_t l2 = 0,
                                                          std::uint64_t l3 = 0) noexcept
        {
            uint256 v;
            v.limbs_ = {{l0, l1, l2, l3}};
            return v;
        }

        /// \brief 2^256 - 1.
        /// \return The largest value.
        [[nodiscard]] static constexpr uint256 max() noexcept { return from_limbs(~0ull, ~0ull, ~0ull, ~0ull); }

        /// \brief 10^n: the scale of a token with `n` decimals.
        /// \pre `n <= 77` (10^77 is the largest power of ten that fits).
        /// \param n The exponent.
        /// \return The power.
        [[nodiscard]] static constexpr uint256 pow10(unsigned n) noexcept
        {
            assert(n <= 77 && "snicholls::uint256::pow10: 10^n does not fit in 256 bits");
            uint256 v{1};
            for (unsigned i = 0; i < n; ++i)
                v.mul_small(10);
            return v;
        }

        // ---- observers ------------------------------------------------------------------------------------------

        /// \brief The limbs, least significant first.
        /// \return The four limbs.
        [[nodiscard]] constexpr const std::array<std::uint64_t, 4>& limbs() const noexcept { return limbs_; }

        /// \brief Limb `i`.
        /// \pre `i < 4`.
        /// \param i The index, 0 the least significant.
        /// \return The limb.
        [[nodiscard]] constexpr std::uint64_t limb(std::size_t i) const noexcept { return limbs_[i]; }

        /// \brief Whether the value is 0.
        /// \return true for 0.
        [[nodiscard]] constexpr bool is_zero() const noexcept { return (limbs_[0] | limbs_[1] | limbs_[2] | limbs_[3]) == 0; }

        /// \brief true when the value is not 0, like an integer.
        /// \return `!is_zero()`.
        [[nodiscard]] constexpr explicit operator bool() const noexcept { return !is_zero(); }

        /// \brief The number of bits needed to represent the value: 0 for 0, 256 for `max()`.
        /// \return The width.
        [[nodiscard]] constexpr int bit_width() const noexcept
        {
            for (int i = 3; i >= 0; --i)
                if (limbs_[static_cast<std::size_t>(i)] != 0)
                    return 64 * i + (64 - std::countl_zero(limbs_[static_cast<std::size_t>(i)]));
            return 0;
        }

        /// \brief Bit `i` of the value.
        /// \pre `i < 256`.
        /// \param i The bit, 0 the least significant.
        /// \return Whether it is set.
        [[nodiscard]] constexpr bool bit(std::size_t i) const noexcept { return (limbs_[i / 64] >> (i % 64)) & 1u; }

        /// \brief The number of zero bits above the highest set bit, as `std::countl_zero`: 256 for 0. Uniswap's
        /// `BitMath.mostSignificantBit(x)` is `255 - countl_zero()` for `x != 0`.
        /// \return 0 to 256.
        [[nodiscard]] constexpr int countl_zero() const noexcept { return 256 - bit_width(); }

        /// \brief The number of zero bits below the lowest set bit, as `std::countr_zero`: 256 for 0. Uniswap's
        /// `BitMath.leastSignificantBit(x)` for `x != 0`, the step a tick bitmap search takes within a word.
        /// \return 0 to 256.
        [[nodiscard]] constexpr int countr_zero() const noexcept
        {
            for (std::size_t i = 0; i < 4; ++i)
                if (limbs_[i] != 0)
                    return static_cast<int>(64 * i) + std::countr_zero(limbs_[i]);
            return 256;
        }

        /// \brief The number of set bits, as `std::popcount`.
        /// \return 0 to 256.
        [[nodiscard]] constexpr int popcount() const noexcept
        {
            return std::popcount(limbs_[0]) + std::popcount(limbs_[1]) + std::popcount(limbs_[2]) + std::popcount(limbs_[3]);
        }

        /// \brief Whether the value fits in `bits` bits: Solidity's `SafeCast.toUint160`, `toUint128` and the like
        /// succeed exactly when this holds.
        /// \param bits The width, 0 to 256.
        /// \return `bit_width() <= bits`.
        [[nodiscard]] constexpr bool fits_bits(unsigned bits) const noexcept { return bit_width() <= static_cast<int>(bits); }

        /// \brief The value as a `std::uint64_t`, when it fits.
        /// \return The value, or `std::nullopt` when any bit above 63 is set.
        [[nodiscard]] constexpr std::optional<std::uint64_t> to_uint64() const noexcept
        {
            if ((limbs_[1] | limbs_[2] | limbs_[3]) != 0)
                return std::nullopt;
            return limbs_[0];
        }

        /// \brief The low 64 bits, truncating.
        /// \return Limb 0.
        [[nodiscard]] constexpr std::uint64_t low64() const noexcept { return limbs_[0]; }

        /// \brief The nearest `double`, ties to even: the value a correctly rounded conversion gives (Python's
        /// `float(n)`). Exact up to 2^53; `max()` gives 2^256, about 1.158e77. For models and display, never for
        /// arithmetic that must match on chain.
        /// \return The value as a `double`.
        [[nodiscard]] constexpr double to_double() const noexcept
        {
            const int width = bit_width();
            if (width <= 64)
                return static_cast<double>(limbs_[0]);
            // The top 64 bits, with every bit below them folded into the lowest (a sticky bit): a double keeps 53,
            // so the lowest is below the rounding bit and decides only a tie, as the dropped bits would.
            const auto shift = static_cast<unsigned>(width - 64);
            const bool sticky = !(*this << (256 - shift)).is_zero();
            const std::uint64_t top = (*this >> shift).limbs_[0] | (sticky ? 1u : 0u);
            return static_cast<double>(top) * std::bit_cast<double>(std::uint64_t{1023 + shift} << 52);   // * 2^shift, exact
        }

        /// \brief The integer part of a `double`, truncated toward zero as a cast to an integer type is.
        /// \param x The value.
        /// \return The value, or `std::nullopt` for NaN, and when the truncated value is negative or at least 2^256.
        [[nodiscard]] static constexpr std::optional<uint256> from_double(double x) noexcept
        {
            if (!(x > -1.0 && x < 0x1p256))   // NaN fails both
                return std::nullopt;
            if (x < 0x1p64)
                return uint256{static_cast<std::uint64_t>(x)};
            // At least 2^64, so an integer: the 53-bit significand shifted left by at least 12.
            const auto bits = std::bit_cast<std::uint64_t>(x);
            const auto exponent = static_cast<unsigned>((bits >> 52) & 0x7ffu) - 1075u;
            const std::uint64_t significand = (bits & ((std::uint64_t{1} << 52) - 1)) | (std::uint64_t{1} << 52);
            return uint256{significand} << exponent;
        }

        // ---- comparison -----------------------------------------------------------------------------------------

        /// \brief Equality, limb by limb.
        /// \param a One value.
        /// \param b The other.
        /// \return Whether they are equal.
        friend constexpr bool operator==(const uint256& a, const uint256& b) noexcept = default;

        /// \brief Ordering, most significant limb first.
        /// \param a One value.
        /// \param b The other.
        /// \return The ordering.
        friend constexpr std::strong_ordering operator<=>(const uint256& a, const uint256& b) noexcept
        {
            for (int i = 3; i >= 0; --i) {
                const auto idx = static_cast<std::size_t>(i);
                if (a.limbs_[idx] != b.limbs_[idx])
                    return a.limbs_[idx] <=> b.limbs_[idx];
            }
            return std::strong_ordering::equal;
        }

        // ---- arithmetic, modulo 2^256 ---------------------------------------------------------------------------

        /// \brief Add, wrapping.
        /// \param other The addend.
        /// \return `*this`.
        constexpr uint256& operator+=(const uint256& other) noexcept
        {
            add_with_carry(other);
            return *this;
        }

        /// \brief Subtract, wrapping.
        /// \param other The subtrahend.
        /// \return `*this`.
        constexpr uint256& operator-=(const uint256& other) noexcept
        {
            sub_with_borrow(other);
            return *this;
        }

        /// \brief Multiply, keeping the low 256 bits.
        /// \param other The multiplier.
        /// \return `*this`.
        constexpr uint256& operator*=(const uint256& other) noexcept
        {
            const auto full = mul_full(*this, other);
            limbs_ = {{full[0], full[1], full[2], full[3]}};
            return *this;
        }

        /// \brief Divide.
        /// \pre `!other.is_zero()`.
        /// \param other The divisor.
        /// \return `*this`.
        constexpr uint256& operator/=(const uint256& other)
        {
            *this = divmod(other).first;
            return *this;
        }

        /// \brief Remainder.
        /// \pre `!other.is_zero()`.
        /// \param other The divisor.
        /// \return `*this`.
        constexpr uint256& operator%=(const uint256& other)
        {
            *this = divmod(other).second;
            return *this;
        }

        /// \brief Bitwise and.
        /// \param other The other operand.
        /// \return `*this`.
        constexpr uint256& operator&=(const uint256& other) noexcept
        {
            for (std::size_t i = 0; i < 4; ++i)
                limbs_[i] &= other.limbs_[i];
            return *this;
        }

        /// \brief Bitwise or.
        /// \param other The other operand.
        /// \return `*this`.
        constexpr uint256& operator|=(const uint256& other) noexcept
        {
            for (std::size_t i = 0; i < 4; ++i)
                limbs_[i] |= other.limbs_[i];
            return *this;
        }

        /// \brief Bitwise xor.
        /// \param other The other operand.
        /// \return `*this`.
        constexpr uint256& operator^=(const uint256& other) noexcept
        {
            for (std::size_t i = 0; i < 4; ++i)
                limbs_[i] ^= other.limbs_[i];
            return *this;
        }

        /// \brief Shift left; 256 or more gives 0.
        /// \param n The shift.
        /// \return `*this`.
        constexpr uint256& operator<<=(unsigned n) noexcept
        {
            if (n >= 256) {
                limbs_ = {};
                return *this;
            }
            const std::size_t limb_shift = n / 64;
            const unsigned bit_shift = n % 64;
            std::array<std::uint64_t, 4> out{};
            for (std::size_t i = 0; i < 4; ++i) {
                if (i < limb_shift)
                    continue;
                const std::size_t from = i - limb_shift;
                out[i] = limbs_[from] << bit_shift;
                if (bit_shift != 0 && from > 0)
                    out[i] |= limbs_[from - 1] >> (64 - bit_shift);
            }
            limbs_ = out;
            return *this;
        }

        /// \brief Shift right; 256 or more gives 0.
        /// \param n The shift.
        /// \return `*this`.
        constexpr uint256& operator>>=(unsigned n) noexcept
        {
            if (n >= 256) {
                limbs_ = {};
                return *this;
            }
            const std::size_t limb_shift = n / 64;
            const unsigned bit_shift = n % 64;
            std::array<std::uint64_t, 4> out{};
            for (std::size_t i = 0; i < 4; ++i) {
                const std::size_t from = i + limb_shift;
                if (from >= 4)
                    continue;
                out[i] = limbs_[from] >> bit_shift;
                if (bit_shift != 0 && from + 1 < 4)
                    out[i] |= limbs_[from + 1] << (64 - bit_shift);
            }
            limbs_ = out;
            return *this;
        }

        /// \brief Increment, wrapping.
        /// \return `*this`.
        constexpr uint256& operator++() noexcept { return *this += uint256{1}; }
        /// \brief Decrement, wrapping.
        /// \return `*this`.
        constexpr uint256& operator--() noexcept { return *this -= uint256{1}; }
        /// \brief Post-increment, wrapping.
        /// \return The old value.
        constexpr uint256 operator++(int) noexcept
        {
            const uint256 old = *this;
            ++*this;
            return old;
        }
        /// \brief Post-decrement, wrapping.
        /// \return The old value.
        constexpr uint256 operator--(int) noexcept
        {
            const uint256 old = *this;
            --*this;
            return old;
        }

        /// \name The binary operators, from the compound ones
        ///@{
        /// \brief The binary form of the compound operator of the same name: wrapping for `+ - *` and the
        ///        shifts; `/` and `%` need a non-zero divisor.
        /// \param a The left operand, by value.
        /// \param b The right operand.
        /// \return The result.
        friend constexpr uint256 operator+(uint256 a, const uint256& b) noexcept { return a += b; }
        friend constexpr uint256 operator-(uint256 a, const uint256& b) noexcept { return a -= b; }
        friend constexpr uint256 operator*(uint256 a, const uint256& b) noexcept { return a *= b; }
        friend constexpr uint256 operator/(uint256 a, const uint256& b) { return a /= b; }
        friend constexpr uint256 operator%(uint256 a, const uint256& b) { return a %= b; }
        friend constexpr uint256 operator&(uint256 a, const uint256& b) noexcept { return a &= b; }
        friend constexpr uint256 operator|(uint256 a, const uint256& b) noexcept { return a |= b; }
        friend constexpr uint256 operator^(uint256 a, const uint256& b) noexcept { return a ^= b; }
        /// \brief Shift left, 256 or more giving 0.
        /// \param a The value, by value.
        /// \param n The shift.
        /// \return The result.
        friend constexpr uint256 operator<<(uint256 a, unsigned n) noexcept { return a <<= n; }
        /// \brief Shift right, 256 or more giving 0.
        /// \param a The value, by value.
        /// \param n The shift.
        /// \return The result.
        friend constexpr uint256 operator>>(uint256 a, unsigned n) noexcept { return a >>= n; }
        ///@}

        /// \brief Bitwise not.
        /// \param a The value.
        /// \return Its complement.
        friend constexpr uint256 operator~(uint256 a) noexcept
        {
            for (auto& l : a.limbs_)
                l = ~l;
            return a;
        }

        // ---- checked arithmetic ---------------------------------------------------------------------------------

        /// \brief `a + b`, or `std::nullopt` on overflow.
        /// \param a One addend.
        /// \param b The other.
        /// \return The sum when it fits.
        [[nodiscard]] static constexpr std::optional<uint256> checked_add(uint256 a, const uint256& b) noexcept
        {
            if (a.add_with_carry(b))
                return std::nullopt;
            return a;
        }

        /// \brief `a - b`, or `std::nullopt` when `b > a`.
        /// \param a The minuend.
        /// \param b The subtrahend.
        /// \return The difference when it is not negative.
        [[nodiscard]] static constexpr std::optional<uint256> checked_sub(uint256 a, const uint256& b) noexcept
        {
            if (a.sub_with_borrow(b))
                return std::nullopt;
            return a;
        }

        /// \brief `a * b`, or `std::nullopt` on overflow.
        /// \param a One factor.
        /// \param b The other.
        /// \return The product when it fits.
        [[nodiscard]] static constexpr std::optional<uint256> checked_mul(const uint256& a, const uint256& b) noexcept
        {
            if (both_fit_64(a, b)) {   // the fast path: a 128-bit product never overflows
                const detail::wide_product p = detail::umul128(a.limbs_[0], b.limbs_[0]);
                return from_limbs(p.low, p.high);
            }
            const auto full = mul_full(a, b);
            if ((full[4] | full[5] | full[6] | full[7]) != 0)
                return std::nullopt;
            return from_limbs(full[0], full[1], full[2], full[3]);
        }

        /// \brief The quotient and remainder of `*this / divisor`.
        /// \pre `!divisor.is_zero()` (asserted).
        /// \param divisor The divisor.
        /// \return `{quotient, remainder}`.
        [[nodiscard]] constexpr std::pair<uint256, uint256> divmod(const uint256& divisor) const
        {
            assert(!divisor.is_zero() && "snicholls::uint256: division by zero");
            return divmod_any(*this, divisor);
        }

        /// \brief `a / b`, or `std::nullopt` when `b` is 0.
        /// \param a The dividend.
        /// \param b The divisor.
        /// \return The quotient.
        [[nodiscard]] static constexpr std::optional<uint256> checked_div(const uint256& a, const uint256& b) noexcept
        {
            if (b.is_zero())
                return std::nullopt;
            return divmod_any(a, b).first;
        }

        /// \brief `{a / b, a % b}`, or `std::nullopt` when `b` is 0.
        /// \param a The dividend.
        /// \param b The divisor.
        /// \return The quotient and remainder.
        [[nodiscard]] static constexpr std::optional<std::pair<uint256, uint256>> checked_divmod(const uint256& a,
                                                                                                 const uint256& b) noexcept
        {
            if (b.is_zero())
                return std::nullopt;
            return divmod_any(a, b);
        }

        /// \brief `ceil(a / b)`: Uniswap's `UnsafeMath.divRoundingUp`.
        /// \param a The dividend.
        /// \param b The divisor.
        /// \return The quotient rounded up, or `std::nullopt` when `b` is 0.
        [[nodiscard]] static constexpr std::optional<uint256> div_rounding_up(const uint256& a, const uint256& b) noexcept
        {
            if (b.is_zero())
                return std::nullopt;
            const auto [q, r] = divmod_any(a, b);
            return r.is_zero() ? q : q + 1;   // q < 2^256 - 1 whenever r != 0, so q + 1 fits
        }

        /// \brief `base^exponent`, by squaring, or `std::nullopt` when it exceeds 2^256 - 1. `0^0` is 1.
        /// \param base     The base.
        /// \param exponent The exponent.
        /// \return The power when it fits.
        [[nodiscard]] static constexpr std::optional<uint256> checked_pow(uint256 base, unsigned exponent) noexcept
        {
            uint256 result{1};
            for (;;) {
                if (exponent & 1u) {
                    const auto r = checked_mul(result, base);
                    if (!r)
                        return std::nullopt;
                    result = *r;
                }
                exponent >>= 1;
                if (exponent == 0)
                    return result;
                const auto b = checked_mul(base, base);
                if (!b)
                    return std::nullopt;   // a later factor would overflow: exponent is still non-zero
                base = *b;
            }
        }

        // ---- a * b / d with a 512-bit product ------------------------------------------------------------------

        /// \brief `floor(a * b / denominator)` with the product kept to 512 bits: Uniswap's `FullMath.mulDiv`.
        ///
        /// The product of two amounts overflows 256 bits long before the quotient does (a price in Q96 times an
        /// amount), and dividing first loses the units a quote must match. `mul_div` never does either: the full
        /// product is divided exactly, and the result is refused only when the quotient itself does not fit.
        /// \param a           One factor.
        /// \param b           The other.
        /// \param denominator The divisor.
        /// \return The quotient rounded down, or `std::nullopt` when `denominator` is 0 or the quotient exceeds
        ///         2^256 - 1: where `mulDiv` reverts.
        [[nodiscard]] static constexpr std::optional<uint256> mul_div(const uint256& a, const uint256& b,
                                                                      const uint256& denominator) noexcept
        {
            const auto qr = mul_divmod(a, b, denominator);
            if (!qr)
                return std::nullopt;
            return qr->first;
        }

        /// \brief `ceil(a * b / denominator)` with the product kept to 512 bits: Uniswap's
        /// `FullMath.mulDivRoundingUp`.
        /// \param a           One factor.
        /// \param b           The other.
        /// \param denominator The divisor.
        /// \return The quotient rounded up, or `std::nullopt` when `denominator` is 0 or the rounded quotient exceeds
        ///         2^256 - 1.
        [[nodiscard]] static constexpr std::optional<uint256> mul_div_rounding_up(const uint256& a, const uint256& b,
                                                                                  const uint256& denominator) noexcept
        {
            const auto qr = mul_divmod(a, b, denominator);
            if (!qr)
                return std::nullopt;
            if (qr->second.is_zero())
                return qr->first;
            return checked_add(qr->first, 1);
        }

        /// \brief `{floor(a * b / denominator), a * b % denominator}` with the product kept to 512 bits.
        /// \param a           One factor.
        /// \param b           The other.
        /// \param denominator The divisor.
        /// \return The quotient and remainder, or `std::nullopt` when `denominator` is 0 or the quotient exceeds
        ///         2^256 - 1.
        [[nodiscard]] static constexpr std::optional<std::pair<uint256, uint256>>
        mul_divmod(const uint256& a, const uint256& b, const uint256& denominator) noexcept
        {
            if (denominator.is_zero())
                return std::nullopt;
            if (both_fit_64(a, b)) {   // a 128-bit product: one division, fast when everything fits 64 bits
                const detail::wide_product p = detail::umul128(a.limbs_[0], b.limbs_[0]);
                return divmod_any(from_limbs(p.low, p.high), denominator);
            }
            const auto full = mul_full(a, b);
            const uint256 high = from_limbs(full[4], full[5], full[6], full[7]);
            if (high.is_zero())
                return divmod_any(from_limbs(full[0], full[1], full[2], full[3]), denominator);
            if (high >= denominator)
                return std::nullopt;   // the quotient is at least 2^256
            std::array<std::uint32_t, 16> u{};
            for (std::size_t i = 0; i < 8; ++i) {
                u[2 * i] = static_cast<std::uint32_t>(full[i]);
                u[2 * i + 1] = static_cast<std::uint32_t>(full[i] >> 32);
            }
            const auto [q, r] = detail::u256::knuth_divide(u, denominator.digits());
            std::array<std::uint32_t, 8> low{};
            for (std::size_t i = 0; i < 8; ++i)
                low[i] = q[i];   // q[8..15] are 0: high < denominator
            return std::pair{from_digits(low), from_digits(r)};
        }

        // ---- text ----------------------------------------------------------------------------------------------

        /// \brief The value of a decimal string: digits only, no sign, no separators.
        /// \param text The digits.
        /// \return The value, or `std::nullopt` when the text is empty, has a non-digit, or exceeds 2^256 - 1.
        [[nodiscard]] static constexpr std::optional<uint256> from_decimal(std::string_view text) noexcept
        {
            if (text.empty())
                return std::nullopt;
            uint256 acc;
            for (const char c : text) {
                if (c < '0' || c > '9')
                    return std::nullopt;
                if (acc.mul_small(10) != 0)
                    return std::nullopt;
                if (acc.add_small(static_cast<std::uint64_t>(c - '0')) != 0)
                    return std::nullopt;
            }
            return acc;
        }

        /// \brief The value of a hexadecimal string, with or without `0x`, either case, leading zeros allowed.
        /// \param text The digits.
        /// \return The value, or `std::nullopt` when there are no digits, a non-hex character, or more than 64 significant nibbles.
        [[nodiscard]] static constexpr std::optional<uint256> from_hex(std::string_view text) noexcept
        {
            if (text.size() >= 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X'))
                text.remove_prefix(2);
            if (text.empty())
                return std::nullopt;
            while (text.size() > 1 && text[0] == '0')
                text.remove_prefix(1);
            if (text.size() > 64)
                return std::nullopt;
            uint256 acc;
            for (const char c : text) {
                std::uint64_t d = 0;
                if (c >= '0' && c <= '9')
                    d = static_cast<std::uint64_t>(c - '0');
                else if (c >= 'a' && c <= 'f')
                    d = static_cast<std::uint64_t>(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F')
                    d = static_cast<std::uint64_t>(c - 'A' + 10);
                else
                    return std::nullopt;
                acc <<= 4;
                acc.limbs_[0] |= d;
            }
            return acc;
        }

        /// \brief The value in decimal.
        /// \return The digits, `"0"` for 0.
        /// \throws std::bad_alloc.
        [[nodiscard]] std::string to_string() const
        {
            if (is_zero())
                return "0";
            std::string out;
            uint256 v = *this;
            while (!v.is_zero()) {
                const std::uint32_t chunk = v.divmod_small(1'000'000'000u);   // nine digits at a time
                std::string digits = std::to_string(chunk);
                if (!v.is_zero())
                    digits.insert(0, 9 - digits.size(), '0');
                out.insert(0, digits);
            }
            return out;
        }

        /// \brief The base units in a decimal amount of a token with `decimals` decimals: ethers' `parseUnits`.
        ///
        /// `parse_units("10000.5", 6)` is 10,000,500,000 (USDT and USDC have 6 decimals; ETH 18). Digits beyond
        /// `decimals` are accepted only when they are zeros, so Binance's eight-place strings (`"0.00100000"`) parse
        /// for a 6-decimal token, but nothing is ever rounded away.
        /// \param text     Digits with at most one `.`: `"12"`, `"12.5"`, `".5"`, `"12."`; no sign, no separators.
        /// \param decimals The token's decimals, at most 77.
        /// \return The base units, or `std::nullopt` for malformed text, a non-zero digit past `decimals`, or overflow.
        [[nodiscard]] static constexpr std::optional<uint256> parse_units(std::string_view text, unsigned decimals) noexcept
        {
            if (decimals > 77)
                return std::nullopt;
            const std::size_t point = text.find('.');
            const std::string_view whole = text.substr(0, point);
            const std::string_view fraction = point == std::string_view::npos ? std::string_view{} : text.substr(point + 1);
            if (whole.empty() && fraction.empty())
                return std::nullopt;
            uint256 acc;
            const auto push = [&acc](char c) {
                return c >= '0' && c <= '9' && acc.mul_small(10) == 0 && acc.add_small(static_cast<std::uint64_t>(c - '0')) == 0;
            };
            for (const char c : whole)
                if (!push(c))
                    return std::nullopt;
            for (std::size_t i = 0; i < fraction.size(); ++i) {
                const char c = fraction[i];
                if (i < decimals) {
                    if (!push(c))
                        return std::nullopt;
                } else if (c != '0') {
                    return std::nullopt;   // a digit the token cannot hold; never rounded
                }
            }
            for (std::size_t i = fraction.size(); i < decimals; ++i)
                if (acc.mul_small(10) != 0)
                    return std::nullopt;
            return acc;
        }

        /// \brief How `format_units` writes the fraction.
        enum class fraction_digits {
            all,       ///< Exactly `decimals` digits: `"9997.500000"`.
            trimmed,   ///< Trailing zeros removed, and the point with them: `"9997.5"`, `"10000"`.
        };

        /// \brief The value as a decimal amount of a token with `decimals` decimals: ethers' `formatUnits`.
        /// \param decimals The token's decimals; 0 gives the integer.
        /// \param digits   All of the fraction's digits, or trimmed.
        /// \return The text, exact.
        /// \throws std::bad_alloc.
        [[nodiscard]] std::string format_units(unsigned decimals, fraction_digits digits = fraction_digits::all) const
        {
            std::string text = to_string();
            if (decimals == 0)
                return text;
            if (text.size() <= decimals)
                text.insert(0, decimals + 1 - text.size(), '0');
            text.insert(text.size() - decimals, 1, '.');
            if (digits == fraction_digits::trimmed) {
                text.erase(text.find_last_not_of('0') + 1);
                if (text.back() == '.')
                    text.pop_back();
            }
            return text;
        }

        /// \brief The value in hexadecimal: `0x`, lowercase, no leading zeros, `"0x0"` for 0.
        /// \return The text.
        /// \throws std::bad_alloc.
        [[nodiscard]] std::string to_hex() const
        {
            const std::string word = to_abi_word();
            const std::size_t first = word.find_first_not_of('0');
            return "0x" + (first == std::string::npos ? std::string{"0"} : word.substr(first));
        }

        /// \brief Write the value in decimal to a stream: the `snicholls::printable` member, so `acout{} << amount` works.
        /// \param os The stream.
        /// \throws std::bad_alloc.
        void print(std::ostream& os) const { os << to_string(); }

        /// \brief The value as 32 big-endian bytes: an EVM word, a storage slot's value, `endian.hpp`'s `to_be_bytes`.
        /// \return The bytes, most significant first.
        [[nodiscard]] constexpr std::array<unsigned char, 32> to_be_bytes() const noexcept
        {
            std::array<unsigned char, 32> out{};
            for (std::size_t i = 0; i < 32; ++i)
                out[31 - i] = static_cast<unsigned char>(limbs_[i / 8] >> (8 * (i % 8)));
            return out;
        }

        /// \brief The value of up to 32 big-endian bytes: an EVM word, or a shorter value read as left-padded with zeros.
        /// \param bytes The bytes, most significant first; empty is 0.
        /// \return The value, or `std::nullopt` for more than 32 bytes.
        [[nodiscard]] static constexpr std::optional<uint256> from_be_bytes(std::span<const unsigned char> bytes) noexcept
        {
            if (bytes.size() > 32)
                return std::nullopt;
            uint256 v;
            for (std::size_t i = 0; i < bytes.size(); ++i)
                v.limbs_[i / 8] |= static_cast<std::uint64_t>(bytes[bytes.size() - 1 - i]) << (8 * (i % 8));
            return v;
        }

        /// \brief The value as one ABI word: 64 lowercase hex digits, zero-padded, no prefix.
        /// \return The text.
        /// \throws std::bad_alloc.
        [[nodiscard]] std::string to_abi_word() const
        {
            constexpr const char* hex = "0123456789abcdef";
            std::string out(64, '0');
            for (std::size_t i = 0; i < 4; ++i)
                for (std::size_t n = 0; n < 16; ++n)
                    out[63 - (i * 16 + n)] = hex[(limbs_[i] >> (4 * n)) & 0xfu];
            return out;
        }

    private:
        // Add with carry out: returns 1 on overflow.
        constexpr std::uint64_t add_with_carry(const uint256& other) noexcept
        {
            std::uint64_t carry = 0;
            for (std::size_t i = 0; i < 4; ++i) {
                const std::uint64_t sum = limbs_[i] + other.limbs_[i];
                std::uint64_t c = sum < limbs_[i] ? 1u : 0u;
                const std::uint64_t with_carry = sum + carry;
                c += with_carry < sum ? 1u : 0u;
                limbs_[i] = with_carry;
                carry = c;
            }
            return carry;
        }

        // Subtract with borrow out: returns 1 when other > *this.
        constexpr std::uint64_t sub_with_borrow(const uint256& other) noexcept
        {
            std::uint64_t borrow = 0;
            for (std::size_t i = 0; i < 4; ++i) {
                const std::uint64_t diff = limbs_[i] - other.limbs_[i];
                std::uint64_t b = limbs_[i] < other.limbs_[i] ? 1u : 0u;
                const std::uint64_t with_borrow = diff - borrow;
                b += diff < borrow ? 1u : 0u;
                limbs_[i] = with_borrow;
                borrow = b;
            }
            return borrow;
        }

        // Multiply by a 64-bit value in place; returns the limb that fell off the top (0 when it fits).
        constexpr std::uint64_t mul_small(std::uint64_t m) noexcept
        {
            std::uint64_t carry = 0;
            for (std::size_t i = 0; i < 4; ++i) {
                const detail::wide_product p = detail::umul128(limbs_[i], m);
                const std::uint64_t low = p.low + carry;
                limbs_[i] = low;
                carry = p.high + (low < carry ? 1u : 0u);
            }
            return carry;
        }

        // Add a 64-bit value in place; returns the carry out.
        constexpr std::uint64_t add_small(std::uint64_t v) noexcept { return add_with_carry(uint256{v}); }

        // Divide in place by a 32-bit value; returns the remainder.
        constexpr std::uint32_t divmod_small(std::uint32_t d) noexcept
        {
            std::uint64_t rem = 0;
            for (int i = 3; i >= 0; --i) {
                const auto idx = static_cast<std::size_t>(i);
                const std::uint64_t high = (rem << 32) | (limbs_[idx] >> 32);
                const std::uint64_t qh = high / d;
                rem = high % d;
                const std::uint64_t low = (rem << 32) | (limbs_[idx] & 0xffffffffu);
                const std::uint64_t ql = low / d;
                rem = low % d;
                limbs_[idx] = (qh << 32) | ql;
            }
            return static_cast<std::uint32_t>(rem);
        }

        // Whether both values fit in 64 bits: every high limb is zero.
        static constexpr bool both_fit_64(const uint256& a, const uint256& b) noexcept
        {
            return (a.limbs_[1] | a.limbs_[2] | a.limbs_[3] | b.limbs_[1] | b.limbs_[2] | b.limbs_[3]) == 0;
        }

        // The full 512-bit product, as eight limbs.
        static constexpr std::array<std::uint64_t, 8> mul_full(const uint256& a, const uint256& b) noexcept
        {
            std::array<std::uint64_t, 8> r{};
            for (std::size_t i = 0; i < 4; ++i) {
                std::uint64_t carry = 0;
                for (std::size_t j = 0; j < 4; ++j) {
                    const detail::wide_product p = detail::umul128(a.limbs_[i], b.limbs_[j]);
                    std::uint64_t low = r[i + j] + p.low;
                    std::uint64_t c = low < p.low ? 1u : 0u;
                    const std::uint64_t with_carry = low + carry;
                    c += with_carry < low ? 1u : 0u;
                    r[i + j] = with_carry;
                    carry = p.high + c;   // p.high <= 2^64 - 2, so no overflow
                }
                r[i + 4] = carry;
            }
            return r;
        }

        // Division: Knuth's algorithm D (detail::u256::knuth_divide) behind the 64-bit fast path, which is small enough
        // to inline at every call: one hardware division, the same bits.
        static constexpr std::pair<uint256, uint256> divmod_any(const uint256& dividend, const uint256& divisor) noexcept
        {
            if (both_fit_64(dividend, divisor))
                return {uint256{dividend.limbs_[0] / divisor.limbs_[0]}, uint256{dividend.limbs_[0] % divisor.limbs_[0]}};
            return divmod_knuth(dividend, divisor);
        }

        static constexpr std::pair<uint256, uint256> divmod_knuth(const uint256& dividend, const uint256& divisor) noexcept
        {
            const auto [q, r] = detail::u256::knuth_divide(dividend.digits(), divisor.digits());
            return {from_digits(q), from_digits(r)};
        }

        // The value as eight 32-bit digits, least significant first.
        constexpr std::array<std::uint32_t, 8> digits() const noexcept
        {
            std::array<std::uint32_t, 8> d{};
            for (std::size_t i = 0; i < 4; ++i) {
                d[2 * i] = static_cast<std::uint32_t>(limbs_[i]);
                d[2 * i + 1] = static_cast<std::uint32_t>(limbs_[i] >> 32);
            }
            return d;
        }

        static constexpr uint256 from_digits(const std::array<std::uint32_t, 8>& d) noexcept
        {
            return from_limbs(d[0] | (static_cast<std::uint64_t>(d[1]) << 32), d[2] | (static_cast<std::uint64_t>(d[3]) << 32),
                              d[4] | (static_cast<std::uint64_t>(d[5]) << 32), d[6] | (static_cast<std::uint64_t>(d[7]) << 32));
        }

        std::array<std::uint64_t, 4> limbs_{};
    };

    /// \brief `floor(sqrt(n))`, exactly: the largest `r` with `r * r <= n`. Uniswap v2's `Math.sqrt`, and the square root
    /// of a Q192 price ratio that gives v3's `sqrtPriceX96`.
    /// \ingroup core
    ///
    /// Newton's iteration on integers from a power of two at or above the root: it decreases to the floor and stops,
    /// in about log2(bits) steps after the first few. Each step is one `uint256` division, the 64-bit fast path
    /// when `n` fits in 64 bits.
    /// \param n The value.
    /// \return The integer square root; 0 for 0, 2^128 - 1 for `uint256::max()`.
    [[nodiscard]] constexpr uint256 isqrt(const uint256& n) noexcept
    {
        if (n < 2)
            return n;
        uint256 x = uint256{1} << static_cast<unsigned>((n.bit_width() + 1) / 2);   // 2^ceil(w/2) > sqrt(n)
        for (;;) {
            const uint256 y = (x + n / x) >> 1;   // x <= 2^128 and n / x < 2^128: no overflow
            if (y >= x)
                return x;
            x = y;
        }
    }

} // namespace snicholls

/// \brief `std::hash` of a `snicholls::uint256`: `hash_combine` over the limbs.
/// \ingroup core
template <>
struct std::hash<snicholls::uint256> {
    /// \brief The hash.
    /// \param v The value.
    /// \return The combined limb hashes.
    std::size_t operator()(const snicholls::uint256& v) const noexcept
    {
        std::size_t seed = 0;
        for (const auto limb : v.limbs())
            seed = snicholls::hash_combine(seed, limb);
        return seed;
    }
};

#endif /* snicholls_core_uint256_hpp */
