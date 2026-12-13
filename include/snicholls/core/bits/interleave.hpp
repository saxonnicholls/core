//
//  interleave.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief Bits woven together: `bits::interleave`, `zip` / `unzip`, Morton codes (`morton<D, Code>`) and Gray codes (`gray<T>`).
/// \ingroup core
///
/// **Overview.** Interleaving puts the bits of two or three numbers in alternate positions of one. The result, a
/// Morton code, orders points of a grid along a Z-shaped curve: points close in the plane or in space are mostly
/// close in the code, so one sorted array or one integer key serves as a spatial index.
///
/// - `spread` and `squeeze` move the low half of a word to its even positions and back; `interleave` and
///   `deinterleave` weave two words into one of twice the width and split it again; `zip` and `unzip` do the same to
///   the two halves of one word (the perfect shuffle and its inverse).
/// - `morton<2>` and `morton<3>` are codes that know their dimension and the width of a component: a
///   `morton<2, std::uint32_t>` is not a `morton<3, std::uint32_t>` nor a plain integer, and compares in Z-order.
/// - `to_gray` and `from_gray` convert to and from the reflected binary Gray code, in which consecutive numbers
///   differ in one bit, and which is cyclic: the last code of `n` bits differs from the first in one bit too. A
///   `gray<T>` is its own type so a code is never used as the number it stands for.
///
/// \snippet bits/interleave_demo.cpp morton
///
/// \snippet bits/interleave_demo.cpp gray
///
/// Sources: "Bit Twiddling Hacks" for interleaving by binary magic numbers (the one of its four ways kept: no table,
/// a constant expression, a few shifts and masks); Knuth, The Art of Computer Programming, Volume 4A, section 7.1.3
/// for zip and unzip and for the Gray binary code and the ruler function that says which bit changes.
///
/// **Relationships.** `bits/bits.hpp` (`expand` and `compress` with a mask of alternate bits are the same
/// operations, in one instruction where the processor has PDEP and PEXT); `bits/permute.hpp` (`gray_subsets`, the
/// subsets of a mask in Gray-code order). Group: \ref core.
///
/// **Guarantees.** `constexpr`, `noexcept`, no allocation; one shift and mask for each doubling of the width.
/// `deinterleave(interleave(x, y))` is `{x, y}`; `morton::decode` undoes `morton::encode` for components within
/// `component_bits`; `from_gray(to_gray(x)) == x`.
///
/// **Errors.** None. A component wider than `component_bits` loses its upper bits.
///
/// **Performance.** Not benchmarked.
///
/// **Tests and demos.** `tests/bits/interleave_test.cpp`, `demos/bits/interleave_demo.cpp`.
///
/// **Dependencies.** `bits/bits.hpp`; `<array>`, `<compare>`, `<cstddef>`, `<cstdint>`.
///
/// **Known issues.** A 64-bit word has no wider word to interleave into: `interleave` takes 8-, 16- and 32-bit
/// words, and `zip` or `morton<2, std::uint64_t>` weave two 32-bit halves inside a 64-bit word.
///
/// **Status.** Experimental; new, not yet released.

#ifndef snicholls_core_bits_interleave_hpp
#define snicholls_core_bits_interleave_hpp

#include <snicholls/core/bits/bits.hpp>

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>

namespace snicholls::bits {

    namespace detail {

        template <unsigned Width>
        struct sized_word;
        template <>
        struct sized_word<8> : std::type_identity<std::uint8_t> {};
        template <>
        struct sized_word<16> : std::type_identity<std::uint16_t> {};
        template <>
        struct sized_word<32> : std::type_identity<std::uint32_t> {};
        template <>
        struct sized_word<64> : std::type_identity<std::uint64_t> {};

        // Runs of k ones and k zeros, the lowest run ones: 0x0f0f... for k = 4
        template <word T>
        constexpr T alternating(unsigned k) noexcept
        {
            return static_cast<T>(static_cast<T>(~T{0}) / static_cast<T>(shift_left(T{1}, k) + T{1}));
        }

        // The low 21 bits of x, two zeros after each
        constexpr std::uint64_t spread3(std::uint64_t x) noexcept
        {
            x &= 0x1fffffu;
            x = (x | x << 32) & 0x001f00000000ffffull;
            x = (x | x << 16) & 0x001f0000ff0000ffull;
            x = (x | x << 8) & 0x100f00f00f00f00full;
            x = (x | x << 4) & 0x10c30c30c30c30c3ull;
            x = (x | x << 2) & 0x1249249249249249ull;
            return x;
        }

        // Every third bit of x, packed
        constexpr std::uint64_t squeeze3(std::uint64_t x) noexcept
        {
            x &= 0x1249249249249249ull;
            x = (x | x >> 2) & 0x10c30c30c30c30c3ull;
            x = (x | x >> 4) & 0x100f00f00f00f00full;
            x = (x | x >> 8) & 0x001f0000ff0000ffull;
            x = (x | x >> 16) & 0x001f00000000ffffull;
            x = (x | x >> 32) & 0x1fffffu;
            return x;
        }

    } // namespace detail

    /// \brief The unsigned type of twice the width of `T`, for `T` of 8, 16 or 32 bits.
    /// \ingroup core
    /// \tparam T A word.
    template <word T>
        requires(width_v<T> <= 32)
    using double_width_t = typename detail::sized_word<width_v<T> * 2>::type;

    /// \brief The unsigned type of half the width of `T`, for `T` of 16, 32 or 64 bits.
    /// \ingroup core
    /// \tparam T A word.
    template <word T>
        requires(width_v<T> >= 16)
    using half_width_t = typename detail::sized_word<width_v<T> / 2>::type;

    /// \brief The low half of `x` moved to the even positions: bit `i` goes to bit `2i`, with zeros between.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word; its upper half is ignored.
    /// \return The spread word.
    template <word T>
    [[nodiscard]] constexpr T spread(T x) noexcept
    {
        x = static_cast<T>(x & low_mask<T>(width_v<T> / 2).bits);
        for (unsigned s = width_v<T> / 4; s != 0; s /= 2)
            x = static_cast<T>((x | static_cast<T>(x << s)) & detail::alternating<T>(s));
        return x;
    }

    /// \brief The even positions of `x` packed into the low half: bit `2i` goes to bit `i`. The inverse of `spread`.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word; its odd positions are ignored.
    /// \return The packed word.
    template <word T>
    [[nodiscard]] constexpr T squeeze(T x) noexcept
    {
        x = static_cast<T>(x & detail::alternating<T>(1));
        for (unsigned s = 1; s < width_v<T> / 2; s *= 2)
            x = static_cast<T>((x | static_cast<T>(x >> s)) & detail::alternating<T>(2 * s));
        return x;
    }

    /// \brief The two words of a `deinterleave`.
    /// \ingroup core
    /// \tparam T The type of each.
    template <word T>
    struct deinterleaved {
        T even{};   ///< The bits that were at even positions.
        T odd{};    ///< The bits that were at odd positions.
        /// \brief Equal when both words are.
        friend constexpr bool operator==(const deinterleaved&, const deinterleaved&) noexcept = default;
    };

    /// \brief The bits of `even` and `odd` in alternate positions: bit `i` of `even` at `2i`, of `odd` at `2i + 1`.
    /// \ingroup core
    /// \tparam T A word of 8, 16 or 32 bits.
    /// \param even The word that takes the even positions.
    /// \param odd  The word that takes the odd positions.
    /// \return The interleaved word, twice as wide.
    template <word T>
        requires(width_v<T> <= 32)
    [[nodiscard]] constexpr double_width_t<T> interleave(T even, std::type_identity_t<T> odd) noexcept
    {
        using W = double_width_t<T>;
        return static_cast<W>(spread(static_cast<W>(even)) | static_cast<W>(spread(static_cast<W>(odd)) << 1));
    }

    /// \brief The even and the odd positions of `z` as two words. The inverse of `interleave`.
    /// \ingroup core
    /// \tparam W A word of 16, 32 or 64 bits.
    /// \param z The interleaved word.
    /// \return The two halves.
    template <word W>
        requires(width_v<W> >= 16)
    [[nodiscard]] constexpr deinterleaved<half_width_t<W>> deinterleave(W z) noexcept
    {
        using T = half_width_t<W>;
        return {static_cast<T>(squeeze(z)), static_cast<T>(squeeze(static_cast<W>(z >> 1)))};
    }

    /// \brief The perfect shuffle of the halves of `x`: the low half to the even positions, the high half to the odd.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return The shuffled word.
    template <word T>
    [[nodiscard]] constexpr T zip(T x) noexcept
    {
        return static_cast<T>(spread(x) | static_cast<T>(spread(static_cast<T>(x >> (width_v<T> / 2))) << 1));
    }

    /// \brief The inverse of `zip`: the even positions to the low half, the odd positions to the high half.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return The unshuffled word.
    template <word T>
    [[nodiscard]] constexpr T unzip(T x) noexcept
    {
        return static_cast<T>(squeeze(x) | static_cast<T>(squeeze(static_cast<T>(x >> 1)) << (width_v<T> / 2)));
    }

    /// \brief A Morton code: the components of a point of a `D`-dimensional grid, interleaved, component 0 lowest.
    ///
    /// Codes compare in Z-order. The type carries the dimension and the code's width, so codes of different grids
    /// do not mix.
    /// \ingroup core
    /// \tparam D    The dimension, 2 or 3.
    /// \tparam Code The word that holds the code.
    template <std::size_t D, word Code = std::uint64_t>
        requires(D == 2 || D == 3)
    struct morton {
        Code code{};   ///< The interleaved bits.

        /// \brief The dimension.
        static constexpr std::size_t dimensions = D;
        /// \brief The bits each component has: the code's width divided by the dimension, rounded down.
        static constexpr unsigned component_bits = width_v<Code> / static_cast<unsigned>(D);
        /// \brief The largest value a component can have.
        static constexpr Code component_max = low_mask<Code>(component_bits).bits;

        /// \brief The code of a point.
        /// \param point Its components; each is used up to `component_max`, and bits above are dropped.
        /// \return The code.
        [[nodiscard]] static constexpr morton encode(const std::array<Code, D>& point) noexcept
        {
            if constexpr (D == 2) {
                return {static_cast<Code>(spread(point[0]) | static_cast<Code>(spread(point[1]) << 1))};
            } else {
                std::uint64_t z = 0;
                for (std::size_t axis = 0; axis < D; ++axis)
                    z |= detail::spread3(point[axis] & component_max) << axis;
                return {static_cast<Code>(z)};
            }
        }

        /// \brief One component of the point.
        /// \param axis Which, below `D`.
        /// \return The component.
        [[nodiscard]] constexpr Code component(std::size_t axis) const noexcept
        {
            if constexpr (D == 2)
                return squeeze(static_cast<Code>(code >> axis));
            else
                return static_cast<Code>(detail::squeeze3(std::uint64_t{code} >> axis) & component_max);
        }

        /// \brief The point of the code.
        /// \return Its components.
        [[nodiscard]] constexpr std::array<Code, D> decode() const noexcept
        {
            std::array<Code, D> point{};
            for (std::size_t axis = 0; axis < D; ++axis)
                point[axis] = component(axis);
            return point;
        }

        /// \brief Ordered along the Z-order curve.
        friend constexpr auto operator<=>(const morton&, const morton&) noexcept = default;
    };

    /// \brief A number in the reflected binary Gray code.
    /// \ingroup core
    /// \tparam T The word that holds it.
    template <word T>
    struct gray {
        T code{};   ///< The code's bits.
        /// \brief Equal when the codes are.
        friend constexpr bool operator==(const gray&, const gray&) noexcept = default;
    };

    /// \brief The Gray code of `x`: `to_gray(x)` and `to_gray(x + 1)` differ in exactly one bit.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The number.
    /// \return Its code.
    template <word T>
    [[nodiscard]] constexpr gray<T> to_gray(T x) noexcept
    {
        return {static_cast<T>(x ^ static_cast<T>(x >> 1))};
    }

    /// \brief The number a Gray code stands for. The inverse of `to_gray`.
    /// \ingroup core
    /// \tparam T A word.
    /// \param g The code.
    /// \return The number.
    template <word T>
    [[nodiscard]] constexpr T from_gray(gray<T> g) noexcept
    {
        T x = g.code;
        for (unsigned s = 1; s < width_v<T>; s *= 2)
            x = static_cast<T>(x ^ static_cast<T>(x >> s));
        return x;
    }

    /// \brief The bit in which `to_gray(k - 1)` and `to_gray(k)` differ: the ruler function of `k`.
    /// \ingroup core
    /// \tparam T A word.
    /// \param k The step, not zero.
    /// \return The position that changes.
    template <word T>
    [[nodiscard]] constexpr bit_index gray_change(T k) noexcept
    {
        return lowest_set_index(k);
    }

} // namespace snicholls::bits

#endif /* snicholls_core_bits_interleave_hpp */
