//
//  paths.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief Paths of up and down steps as words, and the barriers they touch: `bits::path`, `running_extremes`, `first_hit`, `reflect_after_first_hit`, `ladder`.
/// \ingroup core
///
/// **Overview.** A walk that goes up one or down one at each step is a string of bits: 1 for up, 0 for down. This
/// header reads such a `path` as the walk it encodes. **Bit 0 is the first step**; the walk starts at level 0, and
/// its level after `t` steps is the number of ones less the number of zeros among the lowest `t` bits (the excess).
///
/// - `excess` is where the path ends; `running_extremes` the highest and lowest levels it reaches, the start
///   included.
/// - One barrier: `touches`, `crosses`, and `first_hit`, the number of steps taken when a level is first reached.
/// - Two barriers: `stays_within(p, lo, hi)`.
/// - `is_ballot` (never below zero) and `is_dyck` (never below zero and back at zero).
/// - `reflect_after_first_hit(p, level)` flips every step after the first touch of a level: the reflection
///   principle as a function. It pairs each path that touches `b` and ends at `k` with one that ends at `2b - k`,
///   so the first kind is counted by a binomial coefficient.
/// - A `ladder` is several levels at once, below and above the start (`B3 < B2 < B1 < 0 < A1 < A2 < A3`):
///   `touched` is the set of rungs a path reached, as a `level_set`; `first_touches` the step at which each was
///   first reached; `order_of_touch` the rungs in the order they were reached; and `eligible` the rule "all of
///   these and none of those".
/// - `for_each_path(n, ups, f)` visits every path of `n` steps with a given number of up steps.
///
/// \snippet bits/paths_demo.cpp barrier
///
/// \snippet bits/paths_demo.cpp ladder
///
/// This is counting and nothing else: no probabilities, no prices.
///
/// **Relationships.** `bits/bits.hpp`; `bits/permute.hpp` (`combinations` enumerates the paths with a given number
/// of up steps; `combination_rank` numbers them); `combinatorics/subsets.hpp` (`checked_binomial`, the closed forms
/// the tests check the counts against). Group: \ref core.
///
/// **Guarantees.** `constexpr`, `noexcept`, no allocation. The extremes and the first hit read the path a byte at a
/// time from a table of 256 entries built by the compiler: at most eight steps of work for a 64-step path, where
/// the plain loop takes 64. A path holds at most 64 steps; bits above its length are ignored.
///
/// **Errors.** None. `first_hit` returns `never` for a level the path does not reach.
///
/// **Performance.** `benchmarks/bits/paths_benchmark.cpp`, 4,096 random paths, after checking that the table and
/// the loop agree (Intel Xeon W-3245 at 3.2 GHz, macOS, AppleClang 17, Release, 2026-12-13): `running_extremes` of 64 steps 9.4 ns against 56 ns for the step-by-step loop (5.9 times
/// faster), of 20 steps 3.9 ns against 18 ns (4.6 times); `first_hit` of a level on 64 steps 9.0 ns against 54 ns
/// (5.9 times). BENCHMARKS.md has the current figures.
///
/// **Tests and demos.** `tests/bits/paths_test.cpp` (every path of up to 16 steps against the loop; counts against
/// the reflection principle's closed forms, one barrier and two), `demos/bits/paths_demo.cpp`.
///
/// **Dependencies.** `bits/bits.hpp`, `bits/permute.hpp`; `<array>`, `<cstddef>`, `<cstdint>`.
///
/// **Known issues.** A ladder has at most 32 rungs, strictly ascending.
///
/// **Status.** Experimental; new, not yet released.

#ifndef snicholls_core_bits_paths_hpp
#define snicholls_core_bits_paths_hpp

#include <snicholls/core/bits/bits.hpp>
#include <snicholls/core/bits/permute.hpp>

#include <array>
#include <cstddef>
#include <cstdint>

namespace snicholls::bits {

    /// \brief A walk of up and down steps: bit `t` of `steps` is step `t`, 1 for up, 0 for down; bit 0 is the first.
    /// \ingroup core
    struct path {
        std::uint64_t steps{};   ///< The steps; bits at `length` and above are ignored.
        unsigned length{};       ///< The number of steps, at most 64.
        /// \brief Equal when the members are.
        friend constexpr bool operator==(const path&, const path&) noexcept = default;
    };

    /// \brief The highest and the lowest level a path reaches, its start at level 0 included.
    /// \ingroup core
    struct extremes {
        int max{};   ///< The highest level, never below 0.
        int min{};   ///< The lowest level, never above 0.
        /// \brief Equal when the members are.
        friend constexpr bool operator==(const extremes&, const extremes&) noexcept = default;
    };

    /// \brief What `first_hit` returns for a level that is never reached.
    /// \ingroup core
    inline constexpr unsigned never = ~0u;

    namespace detail {

        // For each byte read as eight steps: where it ends, and the highest and lowest level on the way
        struct path_byte_table {
            std::array<std::int8_t, 256> sum{};
            std::array<std::int8_t, 256> max{};
            std::array<std::int8_t, 256> min{};
        };

        inline constexpr path_byte_table path_bytes = [] {
            path_byte_table t{};
            for (unsigned b = 0; b < 256; ++b) {
                int level = 0, hi = 0, lo = 0;
                for (unsigned i = 0; i < 8; ++i) {
                    level += ((b >> i) & 1u) != 0 ? 1 : -1;
                    hi = level > hi ? level : hi;
                    lo = level < lo ? level : lo;
                }
                t.sum[b] = static_cast<std::int8_t>(level);
                t.max[b] = static_cast<std::int8_t>(hi);
                t.min[b] = static_cast<std::int8_t>(lo);
            }
            return t;
        }();

        constexpr std::uint64_t path_steps(path p) noexcept { return p.steps & low_mask<std::uint64_t>(p.length).bits; }

        // The steps taken when an upward level is first reached; level > 0
        constexpr unsigned first_hit_above(std::uint64_t steps, unsigned length, int level) noexcept
        {
            int at = 0;
            for (unsigned done = 0; done < length; done += 8, steps >>= 8) {
                const auto b = static_cast<unsigned>(steps & 0xffu);
                // Steps past the end read as down steps, which cannot be the first to reach a level above
                if (at + path_bytes.max[b] >= level) {
                    for (unsigned i = 0;; ++i) {
                        at += ((b >> i) & 1u) != 0 ? 1 : -1;
                        if (at == level)
                            return done + i + 1;
                    }
                }
                at += path_bytes.sum[b];
            }
            return never;
        }

    } // namespace detail

    /// \brief The first `t` steps of a path.
    /// \ingroup core
    /// \param p The path.
    /// \param t How many steps to keep; the whole path when `t` is its length or more.
    /// \return The shorter path.
    [[nodiscard]] constexpr path prefix(path p, unsigned t) noexcept
    {
        const unsigned n = t < p.length ? t : p.length;
        return {p.steps & low_mask<std::uint64_t>(n).bits, n};
    }

    /// \brief The level at which a path ends: its up steps less its down steps.
    /// \ingroup core
    /// \param p The path.
    /// \return The final level, from `-length` to `length`.
    [[nodiscard]] constexpr int excess(path p) noexcept
    {
        return 2 * static_cast<int>(popcount(detail::path_steps(p))) - static_cast<int>(p.length);
    }

    /// \brief The highest and lowest levels a path reaches.
    /// \ingroup core
    /// \param p The path.
    /// \return The extremes over every prefix, the empty one included.
    [[nodiscard]] constexpr extremes running_extremes(path p) noexcept
    {
        std::uint64_t steps = detail::path_steps(p);
        unsigned left = p.length;
        int at = 0;
        extremes e{};
        for (; left >= 8; left -= 8, steps >>= 8) {
            const auto b = static_cast<unsigned>(steps & 0xffu);
            const int hi = at + detail::path_bytes.max[b], lo = at + detail::path_bytes.min[b];
            e.max = hi > e.max ? hi : e.max;
            e.min = lo < e.min ? lo : e.min;
            at += detail::path_bytes.sum[b];
        }
        if (left != 0) {
            // A short last byte: padded with down steps it has the right maximum, padded with up steps the right minimum
            const auto down = static_cast<unsigned>(steps & 0xffu), up = (down | (0xffu << left)) & 0xffu;
            const int hi = at + detail::path_bytes.max[down], lo = at + detail::path_bytes.min[up];
            e.max = hi > e.max ? hi : e.max;
            e.min = lo < e.min ? lo : e.min;
        }
        return e;
    }

    /// \brief The number of steps taken when a path first stands at `level`.
    /// \ingroup core
    /// \param p     The path.
    /// \param level The level, above or below the start.
    /// \return 0 for level 0 (the start); otherwise 1 to the length; `never` if the level is not reached.
    [[nodiscard]] constexpr unsigned first_hit(path p, int level) noexcept
    {
        if (level == 0)
            return 0;
        const std::uint64_t steps = detail::path_steps(p);
        // A level below is a level above for the path with every step inverted
        return level > 0 ? detail::first_hit_above(steps, p.length, level)
                         : detail::first_hit_above(steps ^ low_mask<std::uint64_t>(p.length).bits, p.length, -level);
    }

    /// \brief Whether a path ever stands at `level`.
    /// \ingroup core
    /// \param p     The path.
    /// \param level The level.
    /// \return `true` if it does; always for level 0.
    [[nodiscard]] constexpr bool touches(path p, int level) noexcept
    {
        const extremes e = running_extremes(p);
        return e.min <= level && level <= e.max;
    }

    /// \brief Whether a path goes beyond `level`: above a level above the start, below a level below it.
    /// \ingroup core
    /// \param p     The path.
    /// \param level The level.
    /// \return `true` if it passes the level; for level 0, if it stands both above and below the start.
    [[nodiscard]] constexpr bool crosses(path p, int level) noexcept
    {
        const extremes e = running_extremes(p);
        return level > 0 ? e.max > level : level < 0 ? e.min < level : (e.max > 0 && e.min < 0);
    }

    /// \brief Whether a path keeps to the band from `lo` to `hi`, both included.
    /// \ingroup core
    /// \param p  The path.
    /// \param lo The lowest level allowed, at most 0.
    /// \param hi The highest level allowed, at least 0.
    /// \return `true` if no prefix leaves the band.
    [[nodiscard]] constexpr bool stays_within(path p, int lo, int hi) noexcept
    {
        const extremes e = running_extremes(p);
        return lo <= e.min && e.max <= hi;
    }

    /// \brief Whether a path never goes below its start (a ballot sequence).
    /// \ingroup core
    /// \param p The path.
    /// \return `true` if every prefix has at least as many up steps as down steps.
    [[nodiscard]] constexpr bool is_ballot(path p) noexcept
    {
        return running_extremes(p).min == 0;
    }

    /// \brief Whether a path never goes below its start and ends at it (a Dyck word, balanced brackets).
    /// \ingroup core
    /// \param p The path.
    /// \return `true` for a Dyck path.
    [[nodiscard]] constexpr bool is_dyck(path p) noexcept
    {
        return excess(p) == 0 && is_ballot(p);
    }

    /// \brief A path with every step after its first touch of `level` inverted: the reflection principle.
    ///
    /// The result touches `level` at the same step, and ends at `2 * level - excess(p)`. Applying it twice gives
    /// the path back.
    /// \ingroup core
    /// \param p     The path.
    /// \param level The level to reflect in.
    /// \return The reflected path; `p` itself when it never touches the level.
    [[nodiscard]] constexpr path reflect_after_first_hit(path p, int level) noexcept
    {
        const unsigned t = first_hit(p, level);
        if (t == never)
            return p;
        return {detail::path_steps(p) ^ (low_mask<std::uint64_t>(p.length).bits & ~low_mask<std::uint64_t>(t).bits), p.length};
    }

    /// \brief Call `f(path)` for every path of `n` steps with exactly `ups` up steps, in ascending order of the word.
    /// \ingroup core
    /// \tparam F The callable's type.
    /// \param n   The number of steps, at most 64.
    /// \param ups The number of up steps; nothing is called when it is more than `n`.
    /// \param f   Called as `f(path)`.
    template <typename F>
    constexpr void for_each_path(unsigned n, unsigned ups, F&& f) noexcept(noexcept(f(path{})))
    {
        for (const std::uint64_t steps : combinations<std::uint64_t>(n, ups))
            f(path{steps, n});
    }

    // ---- several levels at once -------------------------------------------------------------------------------------

    /// \brief A set of the rungs of a ladder, by their index in it.
    /// \ingroup core
    struct level_set {
        std::uint32_t bits{};   ///< Bit `i` for rung `i`.

        /// \brief The set of the rungs named.
        /// \tparam Is Integer types.
        /// \param indices Indices into the ladder, each below 32.
        /// \return The set.
        template <typename... Is>
        [[nodiscard]] static constexpr level_set of(Is... indices) noexcept
        {
            return {static_cast<std::uint32_t>((std::uint32_t{0} | ... | (std::uint32_t{1} << static_cast<unsigned>(indices))))};
        }
        /// \brief Whether rung `i` is in the set.
        /// \param i Its index in the ladder.
        /// \return `true` if it is.
        [[nodiscard]] constexpr bool contains(std::size_t i) const noexcept { return i < 32 && ((bits >> i) & 1u) != 0; }
        /// \brief How many rungs are in the set.
        /// \return The count.
        [[nodiscard]] constexpr unsigned count() const noexcept { return popcount(bits); }
        /// \brief Equal when the same rungs are in both.
        friend constexpr bool operator==(const level_set&, const level_set&) noexcept = default;
    };

    /// \brief Levels to watch, below and above the start: `ladder<6>{{-3, -2, -1, 1, 2, 3}}`.
    /// \ingroup core
    /// \tparam N The number of rungs, at most 32.
    template <std::size_t N>
    struct ladder {
        std::array<int, N> levels{};   ///< The levels, strictly ascending.
    };

    /// \brief A rule over the rungs of a ladder: a path qualifies if it touches all of some and none of others.
    /// \ingroup core
    struct eligibility {
        level_set all_of{};    ///< Rungs that must be touched.
        level_set none_of{};   ///< Rungs that must not be touched.
    };

    /// \brief The rungs of a ladder in the order a path first touched them.
    /// \ingroup core
    /// \tparam N The number of rungs.
    template <std::size_t N>
    struct touch_order {
        std::array<std::uint8_t, N> rungs{};   ///< Indices into the ladder, earliest first; the first `count` are meaningful.
        unsigned count{};                      ///< How many rungs were touched.
        /// \brief Equal when the members are.
        friend constexpr bool operator==(const touch_order&, const touch_order&) noexcept = default;
    };

    /// \brief The rungs of a ladder a path touches.
    /// \ingroup core
    /// \tparam N The number of rungs.
    /// \param p The path.
    /// \param l The ladder.
    /// \return The set of rungs reached at some step, the start included.
    template <std::size_t N>
    [[nodiscard]] constexpr level_set touched(path p, const ladder<N>& l) noexcept
    {
        static_assert(N <= 32, "snicholls::bits::ladder: at most 32 rungs");
        // A path moves one level at a time, so it touches exactly the levels between its extremes
        const extremes e = running_extremes(p);
        level_set s{};
        for (std::size_t i = 0; i < N; ++i)
            if (e.min <= l.levels[i] && l.levels[i] <= e.max)
                s.bits |= std::uint32_t{1} << i;
        return s;
    }

    /// \brief The number of steps taken when a path first touches each rung of a ladder.
    /// \ingroup core
    /// \tparam N The number of rungs.
    /// \param p The path.
    /// \param l The ladder.
    /// \return For each rung, what `first_hit` returns: `never` for a rung not reached.
    template <std::size_t N>
    [[nodiscard]] constexpr std::array<unsigned, N> first_touches(path p, const ladder<N>& l) noexcept
    {
        std::array<unsigned, N> steps{};
        for (std::size_t i = 0; i < N; ++i)
            steps[i] = first_hit(p, l.levels[i]);
        return steps;
    }

    /// \brief The rungs of a ladder in the order a path first touches them.
    /// \ingroup core
    /// \tparam N The number of rungs.
    /// \param p The path.
    /// \param l The ladder.
    /// \return The touched rungs, earliest first. No two are first touched at the same step.
    template <std::size_t N>
    [[nodiscard]] constexpr touch_order<N> order_of_touch(path p, const ladder<N>& l) noexcept
    {
        static_assert(N <= 32, "snicholls::bits::ladder: at most 32 rungs");
        const std::array<unsigned, N> steps = first_touches(p, l);
        touch_order<N> order{};
        for (std::size_t i = 0; i < N; ++i) {
            if (steps[i] == never)
                continue;
            // Insert rung i before the rungs touched later
            std::size_t at = order.count++;
            for (; at > 0 && steps[order.rungs[at - 1]] > steps[i]; --at)
                order.rungs[at] = order.rungs[at - 1];
            order.rungs[at] = static_cast<std::uint8_t>(i);
        }
        return order;
    }

    /// \brief Whether a set of touched rungs satisfies a rule.
    /// \ingroup core
    /// \param reached The rungs touched.
    /// \param rule    The rule.
    /// \return `true` if every rung of `all_of` and no rung of `none_of` was touched.
    [[nodiscard]] constexpr bool eligible(level_set reached, eligibility rule) noexcept
    {
        return (reached.bits & rule.all_of.bits) == rule.all_of.bits && (reached.bits & rule.none_of.bits) == 0;
    }

    /// \brief Whether a path satisfies a rule over the rungs of a ladder.
    /// \ingroup core
    /// \tparam N The number of rungs.
    /// \param p    The path.
    /// \param l    The ladder.
    /// \param rule The rule.
    /// \return `true` if the path touches every rung of `all_of` and no rung of `none_of`.
    template <std::size_t N>
    [[nodiscard]] constexpr bool eligible(path p, const ladder<N>& l, eligibility rule) noexcept
    {
        return eligible(touched(p, l), rule);
    }

} // namespace snicholls::bits

#endif /* snicholls_core_bits_paths_hpp */
