//
//  bits.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief The bits of one word: `bits::word`, `bit_index`, `mask`, single bits, fields, counts, rank and select, signs, powers of two.
/// \ingroup core
///
/// **Overview.** Flags, codes, sets of small integers and packed fields are all one unsigned word and a few operations
/// on it. This header is those operations, each under one name, typed so that the usual mistakes do not compile, and
/// `constexpr` so that a table or a layout is settled by the compiler.
///
/// - **Types.** `bits::word` is an unsigned integer type that is not `bool` or a character type. A position is a
///   `bit_index` (0 is the least significant bit) and a set of positions is a `mask<T>`: `set(flags, 3)` does not
///   compile, `set(flags, bit_index{3})` and `set(flags, low_mask<std::uint8_t>(3))` do, and a 16-bit mask cannot be
///   applied to an 8-bit word. Every result has the type of its argument: on `std::uint8_t` and `std::uint16_t`,
///   where the language promotes `~x` and `x << n` to `int`, nothing leaks above the word.
/// - **One bit and many.** `test`, `set`, `clear`, `flip`, `assign`, by index or by mask; `assign` by mask is the
///   branch-free conditional set or clear.
/// - **Fields.** `field` and `with_field` for a run of adjacent bits; `compress` and `expand` for the bits a mask
///   picks, wherever they are (the PEXT and PDEP instructions, in software when the processor lacks them or the
///   compiler is evaluating a constant); `mux` to take each bit from one of two words; `majority` of three;
///   `swap_bits`, `swap_fields` and `delta_swap` to exchange bits within a word.
/// - **Counting.** `popcount`, `parity`, `rank` (the set bits below a position) and `select` (the position of the
///   r-th set bit); `lowest_set`, `highest_set`, `clear_lowest_set` and their indices; the four run counts.
/// - **Signs.** `sign_of`, `opposite_signs`, `unsigned_abs`, `negate_if`, `branchless_min` / `branchless_max`,
///   `sign_extend`.
/// - **Powers of two and logarithms.** `is_power_of_two`, `ceil_power_of_two`, `floor_power_of_two`, `floor_log2`,
///   `ceil_log2`, `floor_log10`.
///
/// \snippet bits/bits_demo.cpp flags
///
/// \snippet bits/bits_demo.cpp fields
///
/// Two sources. Sean Anderson's "Bit Twiddling Hacks" (Stanford): signs, conditional set and negate, merge by mask,
/// counting, rank and select, parity, swapping bit ranges, logarithms, rounding to a power of two. Knuth, The Art of
/// Computer Programming, Volume 4A, section 7.1.3: the ruler function rho (`lowest_set_index`), lambda
/// (`floor_log2`), nu or sideways addition (`popcount`), `mux`, the median `majority`, `delta_swap`, compress and
/// expand, and a word as a set (its smallest element is `lowest_set_index`, removing it is `clear_lowest_set`). Where
/// those pages give several ways to one result, this header has one: the `<bit>` function or the expression today's
/// compilers turn into one instruction.
///
/// **Relationships.** Built on `<bit>`; `std::rotl`, `std::rotr`, `std::bit_cast` and `std::endian` are used as they
/// are. The rest of `bits/`: `reverse.hpp`, `interleave.hpp`, `permute.hpp`, `fast_arithmetic.hpp`, `swar.hpp`,
/// `paths.hpp`, `tree_index.hpp`. `checked.hpp` (checked and saturating arithmetic), `endian.hpp` (`byteswap`, loads
/// and stores), `containers/hierarchical_bitset.hpp` (a set of many words). Group: \ref core.
///
/// **Guarantees.** Every function is `constexpr`, `noexcept`, allocates nothing and is O(1) except `compress`,
/// `expand` (one step for each set bit of the mask in software) and `select` (one step for each doubling of the
/// width). A shift never reaches the width of its operand: `low_mask<T>(n)` and `field` take `n` equal to the width.
/// Preconditions are stated with each function; outside them the result is unspecified, never undefined behaviour.
///
/// **Errors.** None.
///
/// **Performance.** Not benchmarked: each function is a `<bit>` call or a few logical operations. `compress` and
/// `expand` use the BMI2 instructions at run time when the translation unit is compiled for them (`__BMI2__`, GCC
/// and Clang).
///
/// **Tests and demos.** `tests/bits/bits_test.cpp` (every function over all 8-bit values and, against a loop, over
/// 16-, 32- and 64-bit values), `demos/bits/bits_demo.cpp`.
///
/// **Dependencies.** `<array>`, `<bit>`, `<compare>`, `<concepts>`, `<cstdint>`, `<limits>`, `<type_traits>`.
///
/// **Known issues.** `compress` and `expand` in software cost a step for each set bit of the mask; a caller on a
/// processor without BMI2 that applies one fixed mask to many words is better served by `delta_swap` steps worked
/// out for that mask.
///
/// **Status.** Experimental; new, not yet released.

#ifndef snicholls_core_bits_bits_hpp
#define snicholls_core_bits_bits_hpp

#include <array>
#include <bit>
#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace snicholls::bits {

    /// \brief An unsigned integer type whose bits can be worked on: not `bool`, not a character type.
    /// \ingroup core
    /// \tparam T The type.
    template <typename T>
    concept word = std::same_as<T, unsigned char> || std::same_as<T, unsigned short> || std::same_as<T, unsigned int> ||
                   std::same_as<T, unsigned long> || std::same_as<T, unsigned long long>;

    /// \brief A signed integer type, for the operations that are about the sign.
    /// \ingroup core
    /// \tparam T The type.
    template <typename T>
    concept signed_word = std::same_as<T, signed char> || std::same_as<T, short> || std::same_as<T, int> || std::same_as<T, long> ||
                          std::same_as<T, long long>;

    /// \brief The number of bits of `T`.
    /// \ingroup core
    /// \tparam T A word.
    template <word T>
    inline constexpr unsigned width_v = static_cast<unsigned>(std::numeric_limits<T>::digits);

    /// \brief The position of a bit in a word; 0 is the least significant.
    /// \ingroup core
    struct bit_index {
        unsigned value{};   ///< The position.
        /// \brief Ordered as the positions are.
        friend constexpr auto operator<=>(const bit_index&, const bit_index&) noexcept = default;
    };

    /// \brief A set of bit positions of a `T`: a word used to pick bits, not as a value.
    /// \ingroup core
    /// \tparam T The word it applies to.
    template <word T>
    struct mask {
        T bits{};   ///< The positions, as set bits.

        /// \brief Equal when the positions are.
        friend constexpr bool operator==(const mask&, const mask&) noexcept = default;
        /// \brief The positions in either.
        /// \param a One.
        /// \param b The other.
        /// \return The union.
        friend constexpr mask operator|(mask a, mask b) noexcept { return {static_cast<T>(a.bits | b.bits)}; }
        /// \brief The positions in both.
        /// \param a One.
        /// \param b The other.
        /// \return The intersection.
        friend constexpr mask operator&(mask a, mask b) noexcept { return {static_cast<T>(a.bits & b.bits)}; }
        /// \brief The positions in exactly one.
        /// \param a One.
        /// \param b The other.
        /// \return The symmetric difference.
        friend constexpr mask operator^(mask a, mask b) noexcept { return {static_cast<T>(a.bits ^ b.bits)}; }
        /// \brief The positions not in `a`.
        /// \param a The mask.
        /// \return The complement, within `T`.
        friend constexpr mask operator~(mask a) noexcept { return {static_cast<T>(~a.bits)}; }
        /// \brief Whether no position is picked.
        /// \return `true` for the empty mask.
        [[nodiscard]] constexpr bool empty() const noexcept { return bits == 0; }
    };

    // ---- shifts that take any count ---------------------------------------------------------------------------------

    /// \brief `x` shifted left by `n`, zero when `n` is the width or more (the built-in shift is undefined there).
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \param n The count, any.
    /// \return The shifted word, in `T`.
    template <word T>
    [[nodiscard]] constexpr T shift_left(T x, unsigned n) noexcept
    {
        return n >= width_v<T> ? T{0} : static_cast<T>(x << n);
    }

    /// \brief `x` shifted right by `n`, zero when `n` is the width or more.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \param n The count, any.
    /// \return The shifted word.
    template <word T>
    [[nodiscard]] constexpr T shift_right(T x, unsigned n) noexcept
    {
        return n >= width_v<T> ? T{0} : static_cast<T>(x >> n);
    }

    // ---- masks ------------------------------------------------------------------------------------------------------

    /// \brief The mask of one position.
    /// \ingroup core
    /// \tparam T A word.
    /// \param i The position; the mask is empty when it is outside the word.
    /// \return The mask.
    template <word T>
    [[nodiscard]] constexpr mask<T> bit_mask(bit_index i) noexcept
    {
        return {shift_left(T{1}, i.value)};
    }

    /// \brief The mask of the lowest `n` positions.
    /// \ingroup core
    /// \tparam T A word.
    /// \param n How many; the whole word when `n` is its width or more.
    /// \return The mask.
    template <word T>
    [[nodiscard]] constexpr mask<T> low_mask(unsigned n) noexcept
    {
        return {static_cast<T>(shift_left(T{1}, n) - T{1})};
    }

    /// \brief The mask of `n` adjacent positions from `first` upwards.
    /// \ingroup core
    /// \tparam T A word.
    /// \param first The lowest position.
    /// \param n     How many; positions beyond the word are dropped.
    /// \return The mask.
    template <word T>
    [[nodiscard]] constexpr mask<T> range_mask(bit_index first, unsigned n) noexcept
    {
        return {shift_left(low_mask<T>(n).bits, first.value)};
    }

    // ---- one bit ----------------------------------------------------------------------------------------------------

    /// \brief Whether the bit at `i` is set.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \param i The position; `false` outside the word.
    /// \return The bit.
    template <word T>
    [[nodiscard]] constexpr bool test(T x, bit_index i) noexcept
    {
        return (shift_right(x, i.value) & 1u) != 0;
    }

    /// \brief `x` with the bit at `i` set.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \param i The position.
    /// \return The new word.
    template <word T>
    [[nodiscard]] constexpr T set(T x, bit_index i) noexcept
    {
        return static_cast<T>(x | bit_mask<T>(i).bits);
    }

    /// \brief `x` with the bit at `i` cleared.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \param i The position.
    /// \return The new word.
    template <word T>
    [[nodiscard]] constexpr T clear(T x, bit_index i) noexcept
    {
        return static_cast<T>(x & ~bit_mask<T>(i).bits);
    }

    /// \brief `x` with the bit at `i` inverted.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \param i The position.
    /// \return The new word.
    template <word T>
    [[nodiscard]] constexpr T flip(T x, bit_index i) noexcept
    {
        return static_cast<T>(x ^ bit_mask<T>(i).bits);
    }

    /// \brief `x` with the bit at `i` made `value`.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x     The word.
    /// \param i     The position.
    /// \param value The bit to store.
    /// \return The new word.
    template <word T>
    [[nodiscard]] constexpr T assign(T x, bit_index i, bool value) noexcept
    {
        return static_cast<T>((x & ~bit_mask<T>(i).bits) | shift_left(static_cast<T>(value), i.value));
    }

    // ---- many bits --------------------------------------------------------------------------------------------------

    /// \brief Whether any bit of `x` picked by `m` is set.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \param m The positions.
    /// \return `true` if one is set.
    template <word T>
    [[nodiscard]] constexpr bool test_any(T x, mask<T> m) noexcept
    {
        return (x & m.bits) != 0;
    }

    /// \brief Whether every bit of `x` picked by `m` is set.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \param m The positions.
    /// \return `true` if all are set; `true` for the empty mask.
    template <word T>
    [[nodiscard]] constexpr bool test_all(T x, mask<T> m) noexcept
    {
        return (x & m.bits) == m.bits;
    }

    /// \brief `x` with the bits picked by `m` set.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \param m The positions.
    /// \return The new word.
    template <word T>
    [[nodiscard]] constexpr T set(T x, mask<T> m) noexcept
    {
        return static_cast<T>(x | m.bits);
    }

    /// \brief `x` with the bits picked by `m` cleared.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \param m The positions.
    /// \return The new word.
    template <word T>
    [[nodiscard]] constexpr T clear(T x, mask<T> m) noexcept
    {
        return static_cast<T>(x & ~m.bits);
    }

    /// \brief `x` with the bits picked by `m` inverted.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \param m The positions.
    /// \return The new word.
    template <word T>
    [[nodiscard]] constexpr T flip(T x, mask<T> m) noexcept
    {
        return static_cast<T>(x ^ m.bits);
    }

    /// \brief `x` with the bits picked by `m` all set if `value`, all cleared if not, without a branch.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x     The word.
    /// \param m     The positions.
    /// \param value Set or clear.
    /// \return The new word.
    template <word T>
    [[nodiscard]] constexpr T assign(T x, mask<T> m, bool value) noexcept
    {
        const T all = static_cast<T>(T{0} - static_cast<T>(value));
        return static_cast<T>(x ^ ((all ^ x) & m.bits));
    }

    /// \brief Each bit from `a` where `m` is set and from `b` where it is not (bitwise select, Knuth's mux).
    /// \ingroup core
    /// \tparam T A word.
    /// \param m Which word each position comes from.
    /// \param a The word taken where `m` is set.
    /// \param b The word taken where `m` is clear.
    /// \return The merged word.
    template <word T>
    [[nodiscard]] constexpr T mux(mask<T> m, std::type_identity_t<T> a, std::type_identity_t<T> b) noexcept
    {
        return static_cast<T>(b ^ ((a ^ b) & m.bits));
    }

    /// \brief At each position, the value two or more of `a`, `b` and `c` have (the bitwise median).
    /// \ingroup core
    /// \tparam T A word.
    /// \param a One.
    /// \param b Another.
    /// \param c The third.
    /// \return The majority word.
    template <word T>
    [[nodiscard]] constexpr T majority(T a, T b, T c) noexcept
    {
        return static_cast<T>((a & b) | (c & (a | b)));
    }

    // ---- fields -----------------------------------------------------------------------------------------------------

    /// \brief The `n` adjacent bits of `x` from `first` upwards, moved down to position 0.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x     The word.
    /// \param first The field's lowest position.
    /// \param n     Its width; bits beyond the word read as zero.
    /// \return The field's value.
    template <word T>
    [[nodiscard]] constexpr T field(T x, bit_index first, unsigned n) noexcept
    {
        return static_cast<T>(shift_right(x, first.value) & low_mask<T>(n).bits);
    }

    /// \brief `x` with the `n` adjacent bits from `first` upwards replaced by the low `n` bits of `value`.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x     The word.
    /// \param first The field's lowest position.
    /// \param n     Its width.
    /// \param value The new contents; bits above `n` are ignored.
    /// \return The new word.
    template <word T>
    [[nodiscard]] constexpr T with_field(T x, bit_index first, unsigned n, std::type_identity_t<T> value) noexcept
    {
        const T m = range_mask<T>(first, n).bits;
        return static_cast<T>((x & ~m) | (shift_left(value, first.value) & m));
    }

    /// \brief Whether `compress` and `expand` use the processor's PEXT and PDEP at run time in this translation unit.
    /// \ingroup core
#if defined(__BMI2__) && (defined(__GNUC__) || defined(__clang__))
    inline constexpr bool hardware_compress = true;
#else
    inline constexpr bool hardware_compress = false;
#endif

    /// \brief The bits of `x` picked by `m`, packed together at the bottom in the same order (PEXT).
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \param m The positions to gather.
    /// \return The gathered bits; `popcount(m.bits)` of them.
    template <word T>
    [[nodiscard]] constexpr T compress(T x, mask<T> m) noexcept
    {
#if defined(__BMI2__) && (defined(__GNUC__) || defined(__clang__))
        if (!std::is_constant_evaluated()) {
#if defined(__x86_64__)
            if (sizeof(T) > 4)
                return static_cast<T>(__builtin_ia32_pext_di(x, m.bits));
#endif
            if (sizeof(T) <= 4)
                return static_cast<T>(__builtin_ia32_pext_si(x, m.bits));
        }
#endif
        T out = 0;
        unsigned k = 0;
        for (T rest = m.bits; rest != 0; rest = static_cast<T>(rest & (rest - 1)), ++k)
            out = static_cast<T>(out | shift_left(static_cast<T>(shift_right(x, static_cast<unsigned>(std::countr_zero(rest))) & 1u), k));
        return out;
    }

    /// \brief The low bits of `x` spread out to the positions `m` picks, in the same order (PDEP).
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The bits to spread; the lowest `popcount(m.bits)` are used.
    /// \param m The positions to fill.
    /// \return The spread word; zero outside `m`.
    template <word T>
    [[nodiscard]] constexpr T expand(T x, mask<T> m) noexcept
    {
#if defined(__BMI2__) && (defined(__GNUC__) || defined(__clang__))
        if (!std::is_constant_evaluated()) {
#if defined(__x86_64__)
            if (sizeof(T) > 4)
                return static_cast<T>(__builtin_ia32_pdep_di(x, m.bits));
#endif
            if (sizeof(T) <= 4)
                return static_cast<T>(__builtin_ia32_pdep_si(x, m.bits));
        }
#endif
        T out = 0;
        unsigned k = 0;
        for (T rest = m.bits; rest != 0; rest = static_cast<T>(rest & (rest - 1)), ++k)
            out = static_cast<T>(out | shift_left(static_cast<T>(shift_right(x, k) & 1u), static_cast<unsigned>(std::countr_zero(rest))));
        return out;
    }

    /// \brief `x` with the bits at `i` and `j` exchanged.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \param i One position, inside the word.
    /// \param j The other, inside the word.
    /// \return The new word.
    template <word T>
    [[nodiscard]] constexpr T swap_bits(T x, bit_index i, bit_index j) noexcept
    {
        const T d = static_cast<T>((shift_right(x, i.value) ^ shift_right(x, j.value)) & 1u);
        return static_cast<T>(x ^ (shift_left(d, i.value) | shift_left(d, j.value)));
    }

    /// \brief `x` with the `n`-bit fields at `i` and `j` exchanged.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \param i The lowest position of one field.
    /// \param j The lowest position of the other.
    /// \param n The width of each.
    /// \pre The two fields lie inside the word and do not overlap.
    /// \return The new word.
    template <word T>
    [[nodiscard]] constexpr T swap_fields(T x, bit_index i, bit_index j, unsigned n) noexcept
    {
        const T d = static_cast<T>((shift_right(x, i.value) ^ shift_right(x, j.value)) & low_mask<T>(n).bits);
        return static_cast<T>(x ^ (shift_left(d, i.value) | shift_left(d, j.value)));
    }

    /// \brief `x` with each bit picked by `m` exchanged with the bit `delta` places above it (Knuth's delta swap).
    ///
    /// One mask moves many pairs at once: any fixed permutation of the bits of a word is a few delta swaps.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x     The word.
    /// \param m     The lower bit of each pair.
    /// \param delta The distance between the two bits of a pair.
    /// \pre `m` and `m` moved up by `delta` do not overlap, and the move loses no bit.
    /// \return The new word.
    template <word T>
    [[nodiscard]] constexpr T delta_swap(T x, mask<T> m, unsigned delta) noexcept
    {
        const T d = static_cast<T>((x ^ shift_right(x, delta)) & m.bits);
        return static_cast<T>(x ^ d ^ shift_left(d, delta));
    }

    // ---- counting ---------------------------------------------------------------------------------------------------

    /// \brief The number of set bits (sideways addition, Knuth's nu).
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return The count, 0 to the width.
    template <word T>
    [[nodiscard]] constexpr unsigned popcount(T x) noexcept
    {
        return static_cast<unsigned>(std::popcount(x));
    }

    /// \brief Whether the number of set bits is odd.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return `true` for an odd count.
    template <word T>
    [[nodiscard]] constexpr bool parity(T x) noexcept
    {
        return (std::popcount(x) & 1) != 0;
    }

    /// \brief The number of zero bits below the lowest set bit; the width for zero.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return The count.
    template <word T>
    [[nodiscard]] constexpr unsigned trailing_zeros(T x) noexcept
    {
        return static_cast<unsigned>(std::countr_zero(x));
    }

    /// \brief The number of set bits below the lowest zero bit; the width for all ones.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return The count.
    template <word T>
    [[nodiscard]] constexpr unsigned trailing_ones(T x) noexcept
    {
        return static_cast<unsigned>(std::countr_one(x));
    }

    /// \brief The number of zero bits above the highest set bit; the width for zero.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return The count.
    template <word T>
    [[nodiscard]] constexpr unsigned leading_zeros(T x) noexcept
    {
        return static_cast<unsigned>(std::countl_zero(x));
    }

    /// \brief The number of set bits above the highest zero bit; the width for all ones.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return The count.
    template <word T>
    [[nodiscard]] constexpr unsigned leading_ones(T x) noexcept
    {
        return static_cast<unsigned>(std::countl_one(x));
    }

    /// \brief The lowest set bit of `x` alone; zero for zero.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return A word with at most one bit set.
    template <word T>
    [[nodiscard]] constexpr T lowest_set(T x) noexcept
    {
        return static_cast<T>(x & (T{0} - x));
    }

    /// \brief The highest set bit of `x` alone; zero for zero.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return A word with at most one bit set.
    template <word T>
    [[nodiscard]] constexpr T highest_set(T x) noexcept
    {
        return std::bit_floor(x);
    }

    /// \brief `x` without its lowest set bit; zero for zero.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return The new word.
    template <word T>
    [[nodiscard]] constexpr T clear_lowest_set(T x) noexcept
    {
        return static_cast<T>(x & static_cast<T>(x - T{1}));
    }

    /// \brief The position of the lowest set bit (the ruler function, Knuth's rho): the smallest element of the set.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return The position; the width for zero.
    template <word T>
    [[nodiscard]] constexpr bit_index lowest_set_index(T x) noexcept
    {
        return {trailing_zeros(x)};
    }

    /// \brief The position of the highest set bit: the largest element of the set.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return The position; the width for zero.
    template <word T>
    [[nodiscard]] constexpr bit_index highest_set_index(T x) noexcept
    {
        return {x == 0 ? width_v<T> : width_v<T> - 1 - leading_zeros(x)};
    }

    /// \brief The number of set bits of `x` below position `i`.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \param i The position; the bit at `i` itself is not counted. At the width or above, every bit is.
    /// \return The count.
    template <word T>
    [[nodiscard]] constexpr unsigned rank(T x, bit_index i) noexcept
    {
        return popcount(static_cast<T>(x & low_mask<T>(i.value).bits));
    }

    /// \brief The position of the set bit of `x` with `r` set bits below it: the inverse of `rank`.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \param r Which set bit, counted from 0 at the least significant.
    /// \return The position; the width when `x` has `r` set bits or fewer.
    template <word T>
    [[nodiscard]] constexpr bit_index select(T x, unsigned r) noexcept
    {
        // Halve the window that holds the answer: it is in the low half exactly when that half has more than r set bits
        unsigned at = 0;
        for (unsigned half = width_v<T> / 2; half != 0; half /= 2) {
            const unsigned below = popcount(static_cast<T>(shift_right(x, at) & low_mask<T>(half).bits));
            if (r >= below) {
                r -= below;
                at += half;
            }
        }
        return {r == 0 && test(x, bit_index{at}) ? at : width_v<T>};
    }

    // ---- signs ------------------------------------------------------------------------------------------------------

    /// \brief The sign of `v`: -1, 0 or +1.
    /// \ingroup core
    /// \tparam S A signed integer type.
    /// \param v The value.
    /// \return Its sign.
    template <signed_word S>
    [[nodiscard]] constexpr int sign_of(S v) noexcept
    {
        return static_cast<int>(v > 0) - static_cast<int>(v < 0);
    }

    /// \brief Whether one of `a` and `b` is negative and the other is not.
    /// \ingroup core
    /// \tparam S A signed integer type.
    /// \param a One.
    /// \param b The other.
    /// \return `true` when the sign bits differ; zero counts as not negative.
    template <signed_word S>
    [[nodiscard]] constexpr bool opposite_signs(S a, std::type_identity_t<S> b) noexcept
    {
        return static_cast<S>(a ^ b) < 0;
    }

    /// \brief The magnitude of `v` as an unsigned value, without a branch; right for the most negative value too.
    /// \ingroup core
    /// \tparam S A signed integer type.
    /// \param v The value.
    /// \return `|v|`.
    template <signed_word S>
    [[nodiscard]] constexpr std::make_unsigned_t<S> unsigned_abs(S v) noexcept
    {
        using U = std::make_unsigned_t<S>;
        const U all = static_cast<U>(U{0} - static_cast<U>(v < 0));
        return static_cast<U>((static_cast<U>(v) ^ all) - all);
    }

    /// \brief `-v` if `negate`, `v` if not, without a branch.
    /// \ingroup core
    /// \tparam S A signed integer type.
    /// \param v      The value.
    /// \param negate Whether to negate.
    /// \return The result; the most negative value negates to itself.
    template <signed_word S>
    [[nodiscard]] constexpr S negate_if(S v, bool negate) noexcept
    {
        using U = std::make_unsigned_t<S>;
        const U all = static_cast<U>(U{0} - static_cast<U>(negate));
        return static_cast<S>(static_cast<U>((static_cast<U>(v) ^ all) - all));
    }

    /// \brief The smaller of `a` and `b` by a mask, never a branch: for code whose timing must not depend on the data.
    ///
    /// Elsewhere `std::min` is as good: compilers make a conditional move of it.
    /// \ingroup core
    /// \tparam T An integer type, signed or unsigned.
    /// \param a One.
    /// \param b The other.
    /// \return The smaller.
    template <typename T>
        requires word<T> || signed_word<T>
    [[nodiscard]] constexpr T branchless_min(T a, std::type_identity_t<T> b) noexcept
    {
        using U = std::make_unsigned_t<T>;
        const U ua = static_cast<U>(a), ub = static_cast<U>(b), all = static_cast<U>(U{0} - static_cast<U>(a < b));
        return static_cast<T>(static_cast<U>(ub ^ ((ua ^ ub) & all)));
    }

    /// \brief The larger of `a` and `b` by a mask, never a branch.
    /// \ingroup core
    /// \tparam T An integer type, signed or unsigned.
    /// \param a One.
    /// \param b The other.
    /// \return The larger.
    template <typename T>
        requires word<T> || signed_word<T>
    [[nodiscard]] constexpr T branchless_max(T a, std::type_identity_t<T> b) noexcept
    {
        using U = std::make_unsigned_t<T>;
        const U ua = static_cast<U>(a), ub = static_cast<U>(b), all = static_cast<U>(U{0} - static_cast<U>(a < b));
        return static_cast<T>(static_cast<U>(ua ^ ((ua ^ ub) & all)));
    }

    /// \brief The low `n` bits of `x` read as a two's-complement number of `n` bits.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word; bits above `n` are ignored.
    /// \param n The width of the number, 1 to the width of `T`.
    /// \return The signed value.
    template <word T>
    [[nodiscard]] constexpr std::make_signed_t<T> sign_extend(T x, unsigned n) noexcept
    {
        const T top = shift_left(T{1}, n - 1);
        const T low = static_cast<T>(x & low_mask<T>(n).bits);
        return static_cast<std::make_signed_t<T>>(static_cast<T>((low ^ top) - top));
    }

    // ---- powers of two and logarithms -------------------------------------------------------------------------------

    /// \brief Whether `x` is a power of two; zero is not.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return `true` when exactly one bit is set.
    template <word T>
    [[nodiscard]] constexpr bool is_power_of_two(T x) noexcept
    {
        return std::has_single_bit(x);
    }

    /// \brief The smallest power of two not below `x`; 1 for zero.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return The power of two, or zero when it does not fit `T` (`std::bit_ceil` is undefined there).
    template <word T>
    [[nodiscard]] constexpr T ceil_power_of_two(T x) noexcept
    {
        return x <= 1 ? T{1} : shift_left(T{1}, width_v<T> - leading_zeros(static_cast<T>(x - 1)));
    }

    /// \brief The largest power of two not above `x`; zero for zero.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return The power of two.
    template <word T>
    [[nodiscard]] constexpr T floor_power_of_two(T x) noexcept
    {
        return std::bit_floor(x);
    }

    /// \brief The base-2 logarithm of `x`, rounded down (Knuth's lambda).
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \pre `x != 0`.
    /// \return The logarithm.
    template <word T>
    [[nodiscard]] constexpr unsigned floor_log2(T x) noexcept
    {
        return static_cast<unsigned>(std::bit_width(x)) - 1;
    }

    /// \brief The base-2 logarithm of `x`, rounded up.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \pre `x != 0`.
    /// \return The logarithm; 0 for 1.
    template <word T>
    [[nodiscard]] constexpr unsigned ceil_log2(T x) noexcept
    {
        return static_cast<unsigned>(std::bit_width(static_cast<T>(x - T{1})));
    }

    namespace detail {
        inline constexpr std::array<std::uint64_t, 20> powers_of_ten = [] {
            std::array<std::uint64_t, 20> p{};
            std::uint64_t v = 1;
            for (std::size_t i = 0; i < p.size(); ++i) {
                p[i] = v;
                if (i + 1 < p.size())
                    v *= 10;
            }
            return p;
        }();
    } // namespace detail

    /// \brief The base-10 logarithm of `x`, rounded down: one less than its number of decimal digits.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \pre `x != 0`.
    /// \return The logarithm.
    template <word T>
    [[nodiscard]] constexpr unsigned floor_log10(T x) noexcept
    {
        // 1233 / 4096 is log10(2) to four places: the estimate is the answer or one above it
        const unsigned estimate = static_cast<unsigned>(std::bit_width(x)) * 1233u >> 12;
        return estimate - static_cast<unsigned>(x < detail::powers_of_ten[estimate]);
    }

} // namespace snicholls::bits

#endif /* snicholls_core_bits_bits_hpp */
