//
//  suffix_array.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::sequence::sa_is`: the suffix array of a text in linear time by induced sorting, into the
/// caller's storage, with the induce scans as per-block pieces a parallel driver schedules.
/// \ingroup core
///
/// **Overview.** The suffix array of a text of `n` symbols lists the positions `0 .. n-1` in the order of the
/// suffixes that start there: `sa[0]` is where the smallest suffix starts. A suffix that is a prefix of another is
/// the smaller (the text ends with a virtual sentinel below every symbol). It is the index under substring search,
/// the LCP (`sequence/lcp.hpp`), the Burrows-Wheeler transform and the FM-index, and it costs 4 or 8 bytes a symbol
/// where a suffix tree costs about 20.
///
/// \snippet sequence/suffix_array_demo.cpp sa_is
///
/// `sa_is` is SA-IS (Nong, Zhang and Chan, 2009), O(n) time:
///
/// 1. One right-to-left pass classifies every suffix as S (smaller than the next) or L (larger) and drops the
///    leftmost S of each run, the LMS suffixes, at the ends of their buckets. No type array is kept.
/// 2. Induced sorting (an L scan left to right, an S scan right to left) sorts the LMS substrings; equal ones get
///    equal names, and the names form a text at most half as long.
/// 3. If a name repeats, steps 1 to 3 run on that text: the recursion is a loop over levels, each level's text and
///    suffix array inside the level above's suffix array, so the depth costs no stack.
/// 4. The sorted LMS suffixes go back to their bucket ends and one more induced sort orders every suffix.
///
/// Flags live in the index's top bit (`bits/marks.hpp`), never a side array: during a scan a marked entry is one
/// whose predecessor is induced by the other scan. Each scan prefetches the text `PrefetchDistance` entries ahead
/// (`bits/prefetch.hpp`).
///
/// **Storage.** `sa` receives the suffix array in its first `n` entries; anything past `n` is free space. `work`
/// holds the bucket counters. The top level needs `sigma` entries (two `sigma` save a counting pass per scan). A
/// level below needs a counter per name, at most `n / 2`; it takes the largest of `work`, the free space past `n`
/// and the free space the levels above leave inside `sa`. `sa_is_work_size(n, sigma)`, a few percent of `sa`, is
/// enough for real and random text; a text built against it (a period-two run of distinct triples over a large
/// alphabet) can need more, and then `sa_is` returns `suffix_array_error::short_work`. A `work` of
/// `sa_is_work_bound(n, sigma)` (`max(sigma, n / 2)`) never does.
///
/// **Per-block induce, for a parallel driver.** `sort_lms` runs steps 1 to 3 and leaves `sa` ready for the final
/// induced sort, which is the scans `induce_l` and `induce_s` after `induce_seed`. The scans split into a pure
/// gather and a sequential place:
///
/// - `gather_l(text, sa, first, last, cache)` reads `sa[first, last)` and the text and writes, for each entry, the
///   suffix it induces and that suffix's bucket. It writes nothing in `sa`, so several workers may gather disjoint
///   sub-ranges of one round at once; the random reads of the text, the expensive part, happen here.
/// - `place_l(text, sa, first, last, cache, heads)` writes them in order. A suffix induced into the round itself
///   has its own cache entry recomputed, so the round's result is the sequential scan's.
/// - `gather_s` and `place_s` are the same for the S scan, right to left, with bucket tails.
///
/// A driver runs rounds in order, each round gathered in parallel and placed; core's tests check that every block
/// size gives `sa_is`'s array exactly.
///
/// **Relationships.** `sequence/symbols.hpp` (what a text is), `sequence/lcp.hpp` (the LCP array),
/// `bits/marks.hpp`, `bits/prefetch.hpp`, `result.hpp`. `naive_suffix_array` is the reference the tests compare
/// with. Group: \ref core.
///
/// **Guarantees.** `constexpr`, `noexcept`, no allocation, no recursion: `sa_is` is checked at compile time.
/// O(n) time; storage as above. Deterministic: a suffix array is unique.
///
/// **Errors.** `suffix_array_error`: `short_output` (`sa` shorter than the text), `short_work`, `text_too_long`
/// (`n` must stay below the index's top bit, `max_text_v<Index>`), `symbol_out_of_range` (a symbol not below
/// `sigma`). On an error `sa` holds nothing useful.
///
/// **Performance.** Xeon W-3245 (macOS, Apple Clang, Release, 32-bit index, 2026-12-17), 4 MB texts: random DNA
/// 11 MB/s, random bytes 10, English-like words 16, DNA with mutated repeats 15. That is about divsufsort's speed
/// and a third of libsais's single-threaded 31 to 55 MB/s on the same machine (ts-moveables' baseline). The gap is
/// the libsais work listed under Known issues. In core it is benchmarked against the naive sort only
/// (`benchmarks/sequence/suffix_array_benchmark.cpp`); ts-moveables benchmarks it against libsais and divsufsort.
///
/// **Tests and demos.** `tests/sequence/suffix_array_test.cpp`, `demos/sequence/suffix_array_demo.cpp`.
///
/// **Dependencies.** `<algorithm>`, `<array>`, `<concepts>`, `<cstddef>`, `<cstdint>`, `<limits>`, `<memory>`,
/// `<ranges>`, `<span>`, `bits/marks.hpp`, `bits/prefetch.hpp`, `result.hpp`, `sequence/symbols.hpp`.
///
/// **Known issues.** Written from the papers (Nong, Zhang and Chan 2009; Xie, Nong, Lao and Xu 2020) and an
/// analysis of libsais's design, not from its code. Not yet here: names assigned inside the induce, unique-name
/// compaction and the BWT written during the final induce. Step 2 in parallel is `sa_is_parallel`
/// (`sequence/parallel_suffix_array.hpp`).
///
/// **Status.** Experimental, new in 0.40.0.

#ifndef snicholls_core_sequence_suffix_array_hpp
#define snicholls_core_sequence_suffix_array_hpp

#include <snicholls/core/bits/marks.hpp>
#include <snicholls/core/bits/prefetch.hpp>
#include <snicholls/core/result.hpp>
#include <snicholls/core/sequence/symbols.hpp>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <ranges>
#include <span>
#include <type_traits>

namespace snicholls::sequence {

    /// \brief Why a suffix array could not be built.
    /// \ingroup core
    enum class suffix_array_error : std::uint8_t {
        short_output = 1,        ///< `sa` is shorter than the text.
        short_work = 2,          ///< The bucket counters do not fit in `work` and the free space.
        text_too_long = 3,       ///< The text does not fit the index with its mark: longer than `max_text_v`.
        symbol_out_of_range = 4, ///< A symbol is not below the alphabet.
        short_scratch = 5,       ///< `sa_is_parallel`'s scratch is smaller than `parallel_scratch_size`.
    };

    /// \brief The value of an empty suffix-array entry while it is built: every bit set.
    /// \ingroup core
    template <bits::word Index>
    inline constexpr Index empty_v = static_cast<Index>(~Index{0});

    /// \brief The longest text an `Index` can sort: the top bit is the mark, and the all-ones value means empty.
    /// \ingroup core
    template <bits::word Index>
    inline constexpr std::size_t max_text_v = static_cast<std::size_t>(static_cast<Index>(~Index{0}) >> 1);

    /// \brief The `work` entries to give `sa_is` for a text of `n` symbols below `sigma`:
    /// `max(sigma, min(n / 2, sigma + n / 64 + 1024))`, a few percent of `sa` on a large text.
    /// \ingroup core
    ///
    /// The top level needs `sigma`. A level below needs a counter per name, and on text that looks random (LMS
    /// suffixes a third of the text, nearly every name distinct) the free space inside `sa` falls short of the names
    /// by about the square root of the length; `n / 64 + 1024` covers that. Only `sa_is_work_bound` is a guarantee.
    /// \param n The text's length.
    /// \param sigma The alphabet.
    /// \return The entries, or 0 for an empty text.
    [[nodiscard]] constexpr std::size_t sa_is_work_size(std::size_t n, std::size_t sigma) noexcept
    {
        return n == 0 ? 0 : std::max(sigma, std::min(n / 2, sigma + n / 64 + 1024));
    }

    /// \brief The `work` entries with which `sa_is` never returns `short_work`, whatever the text: `max(sigma, n / 2)`.
    /// \ingroup core
    /// \param n The text's length.
    /// \param sigma The alphabet.
    /// \return `max(sigma, n / 2)`, or 0 for an empty text.
    [[nodiscard]] constexpr std::size_t sa_is_work_bound(std::size_t n, std::size_t sigma) noexcept
    {
        return n == 0 ? 0 : std::max(sigma, n / 2);
    }

    /// \brief One entry of an induce cache: the suffix an entry induces and its bucket.
    /// \ingroup core
    /// \tparam Index The suffix array's index type.
    template <bits::word Index>
    struct induced {
        Index symbol = 0;              ///< The induced suffix's first symbol: its bucket.
        Index value = empty_v<Index>;  ///< The induced suffix, marked as the scan stores it; `empty_v` for none.
    };

    namespace detail::sais {

        template <typename V>
        [[nodiscard]] constexpr std::size_t at(const V& v, std::size_t i) noexcept
        {
            return static_cast<std::size_t>(symbol_at(v, i));
        }

        // A hint for symbol i of a contiguous text; nothing for any other.
        template <std::ranges::contiguous_range V>
        constexpr void prefetch_symbol(const V& v, std::size_t i) noexcept
        {
            bits::prefetch_read(std::ranges::data(v) + i);
        }
        template <std::ranges::random_access_range V>
        constexpr void prefetch_symbol(const V&, std::size_t) noexcept
        {
        }

        // Counters in up to two pieces of free space: entry c is lo[c], or hi[c - lo.size()] past lo.
        template <bits::word Index>
        struct counters {
            std::span<Index> lo;
            std::span<Index> hi;
            [[nodiscard]] constexpr Index& operator[](std::size_t c) const noexcept
            {
                // Two selects, no branch: a split level's symbols fall either side at random.
                const bool low = c < lo.size();
                Index* const base = low ? lo.data() : hi.data();
                return base[low ? c : c - lo.size()];
            }
            [[nodiscard]] constexpr std::size_t size() const noexcept { return lo.size() + hi.size(); }
            [[nodiscard]] constexpr bool empty() const noexcept { return size() == 0; }
        };

        template <bits::word Index>
        struct buckets {
            counters<Index> b; // heads or tails
            counters<Index> c; // the counts, kept; empty when they are recounted
        };

        template <typename V, bits::word Index>
        constexpr void count(const V& t, std::size_t n, counters<Index> c) noexcept
        {
            std::ranges::fill(c.lo, Index{0});
            std::ranges::fill(c.hi, Index{0});
            constexpr std::size_t d = 32;
            const bool far = c.size() > 4096;
            for (std::size_t i = 0; i < n; ++i) {
                if (far && i + d < n)
                    bits::prefetch_write(&c[at(t, i + d)]);
                ++c[at(t, i)];
            }
        }

        template <typename V, bits::word Index>
        constexpr void bounds(const V& t, std::size_t n, buckets<Index> bk, bool tails) noexcept
        {
            if (bk.c.empty())
                count(t, n, bk.b);
            const counters<Index> c = bk.c.empty() ? bk.b : bk.c;
            Index sum = 0;
            for (std::size_t k = 0; k < bk.b.size(); ++k) {
                const Index x = c[k];
                bk.b[k] = tails ? static_cast<Index>(sum + x) : sum;
                sum = static_cast<Index>(sum + x);
            }
        }

        // Calls f(p) for every LMS position p, right to left: one pass, no type array.
        template <typename V, typename F>
        constexpr void for_each_lms(const V& t, std::size_t n, F f) noexcept
        {
            if (n < 2)
                return;
            bool s_next = false; // suffix n-1 is L: the sentinel is below it
            std::size_t c_next = at(t, n - 1);
            for (std::size_t i = n - 1; i-- > 0;) {
                const std::size_t c = at(t, i);
                const bool s = c < c_next || (c == c_next && s_next);
                if (!s && s_next)
                    f(i + 1);
                s_next = s;
                c_next = c;
            }
        }

        template <typename V>
        [[nodiscard]] constexpr bool is_lms(const V& t, std::size_t n, std::size_t p) noexcept
        {
            if (p == 0 || at(t, p - 1) <= at(t, p))
                return false;
            std::size_t j = p + 1;
            while (j < n && at(t, j) == at(t, p))
                ++j;
            return j < n && at(t, j) > at(t, p);
        }

        template <typename V, bits::word Index>
        [[nodiscard]] constexpr induced<Index> gather_one_l(const V& t, Index v) noexcept
        {
            if (bits::is_marked(v))
                return {};
            const std::size_t q = static_cast<std::size_t>(v) - 1;
            const std::size_t c = at(t, q);
            return {static_cast<Index>(c), bits::mark_if(static_cast<Index>(q), q == 0 || at(t, q - 1) < c)};
        }

        template <typename V, bits::word Index>
        [[nodiscard]] constexpr induced<Index> gather_one_s(const V& t, Index v) noexcept
        {
            if (!bits::is_marked(v) || v == empty_v<Index>)
                return {};
            const std::size_t p = bits::without_mark(v);
            if (p == 0)
                return {};
            const std::size_t q = p - 1;
            const std::size_t c = at(t, q);
            return {static_cast<Index>(c), bits::mark_if(static_cast<Index>(q), q > 0 && at(t, q - 1) <= c)};
        }

        template <std::size_t D, typename V, bits::word Index, typename Heads>
        constexpr void scan_l(const V& t, std::span<Index> sa, std::size_t first, std::size_t last,
                              Heads heads) noexcept
        {
            // Two stages: the symbol 2D entries ahead, then its counter D ahead, once the symbol is cached. A small
            // alphabet's counters stay in L1 and skip the second.
            const bool far = heads.size() > 4096;
            for (std::size_t j = first; j < last; ++j) {
                if (j + 2 * D < last) {
                    const Index ahead = sa[j + 2 * D];
                    if (!bits::is_marked(ahead))
                        prefetch_symbol(t, static_cast<std::size_t>(ahead) - 1);
                }
                if (far && j + D < last) {
                    const Index ahead = sa[j + D];
                    if (!bits::is_marked(ahead))
                        bits::prefetch_write(&heads[at(t, static_cast<std::size_t>(ahead) - 1)]);
                }
                const induced<Index> it = gather_one_l(t, sa[j]);
                if (it.value != empty_v<Index>)
                    sa[heads[it.symbol]++] = it.value;
            }
        }

        template <std::size_t D, typename V, bits::word Index, typename Tails>
        constexpr void scan_s(const V& t, std::span<Index> sa, std::size_t first, std::size_t last,
                              Tails tails) noexcept
        {
            const bool far = tails.size() > 4096;
            auto inducing = [](Index v) { return bits::is_marked(v) && v != empty_v<Index> && bits::without_mark(v) != 0; };
            for (std::size_t j = last; j-- > first;) {
                if (j >= first + 2 * D) {
                    const Index ahead = sa[j - 2 * D];
                    if (inducing(ahead))
                        prefetch_symbol(t, static_cast<std::size_t>(bits::without_mark(ahead)) - 1);
                }
                if (far && j >= first + D) {
                    const Index ahead = sa[j - D];
                    if (inducing(ahead))
                        bits::prefetch_write(&tails[at(t, static_cast<std::size_t>(bits::without_mark(ahead)) - 1)]);
                }
                const Index v = sa[j];
                const induced<Index> it = gather_one_s(t, v);
                if (bits::is_marked(v) && v != empty_v<Index>)
                    sa[j] = bits::without_mark(v);
                if (it.value != empty_v<Index>)
                    sa[--tails[it.symbol]] = it.value;
            }
        }

        // Suffix n-1 at the head of its bucket: the sentinel induces it.
        template <typename V, bits::word Index, typename Heads>
        constexpr void seed(const V& t, std::size_t n, std::span<Index> sa, Heads heads) noexcept
        {
            const std::size_t q = n - 1;
            const std::size_t c = at(t, q);
            sa[heads[c]++] = bits::mark_if(static_cast<Index>(q), q == 0 || at(t, q - 1) < c);
        }

        // Whether LMS substrings at p and q, of lengths lp and lq, are equal: the naming test.
        template <typename V>
        [[nodiscard]] constexpr bool same_lms(const V& t, std::size_t n, std::size_t p, std::size_t lp, std::size_t q,
                                              std::size_t lq) noexcept
        {
            if (lp != lq || p + lp > n || q + lq > n)
                return false;
            for (std::size_t j = 0; j < lp; ++j)
                if (at(t, p + j) != at(t, q + j))
                    return false;
            return true;
        }

        // The passes one level runs, whole and in order; sequence/parallel_suffix_array.hpp runs them in blocks.
        template <std::size_t D>
        struct sequential_scans {
            template <typename V, bits::word Index, typename Heads>
            constexpr void l(const V& t, std::span<Index> sa, Heads heads) const noexcept
            {
                scan_l<D>(t, sa, 0, sa.size(), heads);
            }
            template <typename V, bits::word Index, typename Tails>
            constexpr void s(const V& t, std::span<Index> sa, Tails tails) const noexcept
            {
                scan_s<D>(t, sa, 0, sa.size(), tails);
            }
            template <typename V, bits::word Index>
            constexpr void count(const V& t, std::size_t n, counters<Index> c) const noexcept
            {
                sais::count(t, n, c);
            }
            template <bits::word Index>
            constexpr void fill(std::span<Index> s, Index v) const noexcept
            {
                std::ranges::fill(s, v);
            }

            // Every LMS suffix at the tail of its bucket, the rightmost last; returns how many.
            template <typename V, bits::word Index, typename Tails>
            constexpr std::size_t lms_to_tails(const V& t, std::size_t n, std::span<Index> sa, Tails tails) const noexcept
            {
                std::size_t m = 0;
                for_each_lms(t, n, [&](std::size_t p) {
                    sa[--tails[at(t, p)]] = static_cast<Index>(p);
                    ++m;
                });
                return m;
            }

            // The LMS suffixes of the induced sa[0, n), in order, into sa[0, m).
            template <typename V, bits::word Index>
            constexpr void compact_lms(const V& t, std::size_t n, std::span<Index> sa) const noexcept
            {
                std::size_t k = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    if (i + D < n && sa[i + D] != 0)
                        prefetch_symbol(t, static_cast<std::size_t>(sa[i + D]) - 1);
                    if (is_lms(t, n, sa[i]))
                        sa[k++] = sa[i];
                }
            }

            // Each LMS substring's length at m + p/2 (LMS positions are at least two apart); sa[m, n) is empty.
            template <typename V, bits::word Index>
            constexpr void lengths(const V& t, std::size_t n, std::span<Index> sa, std::size_t m) const noexcept
            {
                std::size_t next = n; // the sentinel
                for_each_lms(t, n, [&](std::size_t p) {
                    sa[m + p / 2] = static_cast<Index>(next - p + 1);
                    next = p;
                });
            }

            // Names in order of the sorted LMS substrings, over their lengths at m + p/2; returns how many.
            template <typename V, bits::word Index>
            constexpr std::size_t name(const V& t, std::size_t n, std::span<Index> sa, std::size_t m) const noexcept
            {
                std::size_t names = 0;
                std::size_t prev = 0;
                std::size_t prev_len = 0;
                for (std::size_t i = 0; i < m; ++i) {
                    if (i + D < m) {
                        const std::size_t ahead = sa[i + D];
                        bits::prefetch_read(&sa[m + ahead / 2]);
                        prefetch_symbol(t, ahead);
                    }
                    const std::size_t p = sa[i];
                    const std::size_t len = sa[m + p / 2];
                    if (i == 0 || !same_lms(t, n, p, len, prev, prev_len))
                        ++names;
                    prev = p;
                    prev_len = len;
                    sa[m + p / 2] = static_cast<Index>(names - 1);
                }
                return names;
            }

            // The names in sa[m, n), in text order, packed into sa[n - m, n).
            template <bits::word Index>
            constexpr void to_end(std::span<Index> sa, std::size_t n, std::size_t m) const noexcept
            {
                std::size_t j = n;
                for (std::size_t i = n; i-- > m;)
                    if (sa[i] != empty_v<Index>)
                        sa[--j] = sa[i];
            }

            // sa[0, m) holds indices into the list of LMS positions; replaces each with its position.
            template <typename V, bits::word Index>
            constexpr void lms_positions(const V& t, std::size_t n, std::span<Index> sa, std::size_t m) const noexcept
            {
                std::size_t at_list = n;
                for_each_lms(t, n, [&](std::size_t p) { sa[--at_list] = static_cast<Index>(p); });
                for (std::size_t i = 0; i < m; ++i) {
                    if (i + D < m)
                        bits::prefetch_read(&sa[n - m + sa[i + D]]);
                    sa[i] = sa[n - m + sa[i]];
                }
            }

            // The sorted LMS suffixes in sa[0, m) to the tails of their buckets; sa[m, n) is empty.
            template <typename V, bits::word Index, typename Tails>
            constexpr void place_sorted(const V& t, std::span<Index> sa, std::size_t m, Tails tails) const noexcept
            {
                for (std::size_t i = m; i-- > 0;) {
                    if (i >= D)
                        prefetch_symbol(t, sa[i - D]);
                    const Index p = sa[i];
                    sa[i] = empty_v<Index>;
                    sa[--tails[at(t, p)]] = p;
                }
            }
        };

        template <typename V, bits::word Index, typename Scans>
        constexpr void bounds(const V& t, std::size_t n, buckets<Index> bk, bool tails, const Scans& sc) noexcept
        {
            if (bk.c.empty())
                sc.count(t, n, bk.b);
            const counters<Index> c = bk.c.empty() ? bk.b : bk.c;
            Index sum = 0;
            for (std::size_t k = 0; k < bk.b.size(); ++k) {
                const Index x = c[k];
                bk.b[k] = tails ? static_cast<Index>(sum + x) : sum;
                sum = static_cast<Index>(sum + x);
            }
        }

        template <typename V, bits::word Index, typename Scans>
        constexpr void induce(const V& t, std::size_t n, std::span<Index> sa, buckets<Index> bk,
                              const Scans& sc) noexcept
        {
            bounds(t, n, bk, false, sc);
            seed(t, n, sa, bk.b);
            sc.l(t, sa.first(n), bk.b);
            bounds(t, n, bk, true, sc);
            sc.s(t, sa.first(n), bk.b);
        }

        struct reduced {
            std::size_t m = 0;     // LMS suffixes: the reduced text's length
            std::size_t names = 0; // distinct LMS substrings: its alphabet
        };

        // Steps 1 and 2 on one level: the reduced text ends up in sa[n - m, n).
        template <typename V, bits::word Index, typename Scans>
        constexpr reduced reduce(const V& t, std::size_t n, std::span<Index> sa, buckets<Index> bk,
                                 const Scans& sc) noexcept
        {
            sc.fill(sa, empty_v<Index>);
            if (!bk.c.empty())
                sc.count(t, n, bk.c);
            bounds(t, n, bk, true, sc);
            const std::size_t m = sc.lms_to_tails(t, n, sa, bk.b);
            induce(t, n, sa, bk, sc);
            sc.compact_lms(t, n, sa);
            sc.fill(sa.subspan(m), empty_v<Index>);
            sc.lengths(t, n, sa, m);
            const std::size_t names = sc.name(t, n, sa, m);
            sc.to_end(sa, n, m);
            return {m, names};
        }

        // Step 4's first half: the sorted LMS suffixes (indices into the LMS list, in sa[0, m)) at their bucket ends.
        template <typename V, bits::word Index, typename Scans>
        constexpr void place_lms(const V& t, std::size_t n, std::size_t m, std::span<Index> sa,
                                 buckets<Index> bk, const Scans& sc) noexcept
        {
            if (!bk.c.empty())
                sc.count(t, n, bk.c);
            if (m == 0) {
                sc.fill(sa, empty_v<Index>);
                return;
            }
            sc.lms_positions(t, n, sa, m);
            sc.fill(sa.subspan(m), empty_v<Index>);
            bounds(t, n, bk, true, sc);
            sc.place_sorted(t, sa, m, bk.b);
        }

        struct level {
            std::size_t n = 0;
            std::size_t sigma = 0;
        };

        // Where a level's counters go: the two largest of work, the space past the text and the free middles the
        // levels leave (level j's lies between its suffix array and its text), the larger first.
        template <bits::word Index>
        [[nodiscard]] constexpr buckets<Index> storage(std::span<Index> sa, std::span<Index> work,
                                                       std::span<const level> levels, std::size_t sigma) noexcept
        {
            std::span<Index> first = work;
            std::span<Index> second;
            auto consider = [&](std::span<Index> s) {
                if (s.size() > first.size()) {
                    second = first;
                    first = s;
                } else if (s.size() > second.size()) {
                    second = s;
                }
            };
            consider(sa.subspan(levels[0].n));
            for (std::size_t j = 1; j < levels.size(); ++j)
                consider(sa.subspan(levels[j].n, levels[j - 1].n - 2 * levels[j].n));
            auto take = [&](std::size_t k) -> counters<Index> {
                if (first.size() + second.size() < k)
                    return {};
                const std::size_t from_first = std::min(k, first.size());
                const counters<Index> c{first.first(from_first), second.first(k - from_first)};
                first = first.subspan(from_first);
                second = second.subspan(k - from_first);
                return c;
            };
            const counters<Index> b = take(sigma);
            if (b.empty() && sigma != 0)
                return {};
            return {b, take(sigma)};
        }

        template <typename V>
        [[nodiscard]] constexpr bool symbols_below(const V& t, std::size_t n, std::size_t sigma) noexcept
        {
            for (std::size_t i = 0; i < n; ++i)
                if (at(t, i) >= sigma)
                    return false;
            return true;
        }

        // Every level runs its passes with `top`.
        template <std::size_t D, typename V, bits::word Index, typename Scans>
        [[nodiscard]] constexpr result<std::size_t, suffix_array_error>
        sort_lms(const V& t, std::size_t sigma, std::span<Index> sa, std::span<Index> work, const Scans& top) noexcept
        {
            const std::size_t n = std::ranges::size(t);
            if (sa.size() < n)
                return err(suffix_array_error::short_output);
            if (n > max_text_v<Index>)
                return err(suffix_array_error::text_too_long);
            if (!symbols_below(t, n, sigma))
                return err(suffix_array_error::symbol_out_of_range);
            if (n == 0)
                return ok(std::size_t{0});
            if (work.size() < sigma)
                return err(suffix_array_error::short_work);

            std::array<level, std::numeric_limits<std::size_t>::digits + 1> levels{};
            levels[0] = {n, sigma};
            std::size_t depth = 0;
            auto at_depth = [&](std::size_t d) { return std::span<const level>(levels.data(), d + 1); };

            reduced r = reduce(t, n, sa.first(n), storage(sa, work, at_depth(0), sigma), top);
            while (r.names < r.m) {
                const std::size_t parent = levels[depth].n;
                levels[++depth] = {r.m, r.names};
                const std::span<const Index> text = sa.subspan(parent - r.m, r.m);
                const buckets<Index> bk = storage(sa, work, at_depth(depth), r.names);
                if (bk.b.size() != r.names)
                    return err(suffix_array_error::short_work);
                r = reduce(text, r.m, sa.first(r.m), bk, top);
            }
            // The deepest reduced text has distinct names: its suffix array is the inverse permutation.
            {
                const std::size_t parent = levels[depth].n;
                for (std::size_t i = 0; i < r.m; ++i)
                    sa[sa[parent - r.m + i]] = static_cast<Index>(i);
            }
            for (std::size_t d = depth; d > 0; --d) {
                const std::size_t nd = levels[d].n;
                const std::span<const Index> text = sa.subspan(levels[d - 1].n - nd, nd);
                const buckets<Index> bk = storage(sa, work, at_depth(d), levels[d].sigma);
                const std::size_t m = d == depth ? r.m : levels[d + 1].n;
                place_lms(text, nd, m, sa.first(nd), bk, top);
                induce(text, nd, sa.first(nd), bk, top);
            }
            const std::size_t m = depth == 0 ? r.m : levels[1].n;
            place_lms(t, n, m, sa.first(n), storage(sa, work, at_depth(0), sigma), top);
            return ok(m);
        }

        // Steps 1 to 4 with level 0's scans and counts run by `top`.
        template <std::size_t D, typename V, bits::word Index, typename Scans>
        [[nodiscard]] constexpr result<void, suffix_array_error>
        sa_is(const V& t, std::size_t sigma, std::span<Index> sa, std::span<Index> work, const Scans& top) noexcept
        {
            const std::size_t n = std::ranges::size(t);
            const auto sorted = sort_lms<D>(t, sigma, sa, work, top);
            if (!sorted)
                return err(sorted.unwrap_err_unchecked());
            if (n == 0)
                return ok();
            const buckets<Index> bk{{work.first(sigma), {}}, {}};
            induce(t, n, sa, bk, top);
            return ok();
        }

    } // namespace detail::sais

    /// \brief Bucket heads: `heads[c]` is where the first suffix starting with `c` goes.
    /// \ingroup core
    /// \param text The text.
    /// \param heads Receives them; its size is the alphabet. \pre every symbol below it.
    template <symbol_sequence T, bits::word Index>
    constexpr void bucket_heads(const T& text, std::span<Index> heads) noexcept
    {
        const auto t = symbols(text);
        detail::sais::bounds(t, std::ranges::size(t), detail::sais::buckets<Index>{{heads, {}}, {}}, false);
    }

    /// \brief Bucket tails: `tails[c]` is one past where the last suffix starting with `c` goes.
    /// \ingroup core
    /// \param text The text.
    /// \param tails Receives them; its size is the alphabet. \pre every symbol below it.
    template <symbol_sequence T, bits::word Index>
    constexpr void bucket_tails(const T& text, std::span<Index> tails) noexcept
    {
        const auto t = symbols(text);
        detail::sais::bounds(t, std::ranges::size(t), detail::sais::buckets<Index>{{tails, {}}, {}}, true);
    }

    /// \brief Steps 1 to 3 and half of 4: leaves `sa` with the sorted LMS suffixes at their bucket ends and every
    /// other entry `empty_v`, ready for `induce_seed`, the L scan and the S scan.
    /// \ingroup core
    /// \tparam PrefetchDistance How far ahead the scans prefetch, in entries.
    /// \param text The text.
    /// \param sigma Its alphabet: every symbol is below it.
    /// \param sa At least the text's length; free space past it is used.
    /// \param work The bucket counters: at least `sa_is_work_size(n, sigma)`.
    /// \return The number of LMS suffixes, or the error.
    template <std::size_t PrefetchDistance = 64, symbol_sequence T, bits::word Index>
    [[nodiscard]] constexpr result<std::size_t, suffix_array_error>
    sort_lms(const T& text, std::size_t sigma, std::span<Index> sa, std::span<Index> work) noexcept
    {
        return detail::sais::sort_lms<PrefetchDistance>(symbols(text), sigma, sa, work,
                                                        detail::sais::sequential_scans<PrefetchDistance>{});
    }

    /// \brief The final induced sort's first write: suffix `n - 1` at the head of its bucket.
    /// \ingroup core
    /// \param text The text, not empty.
    /// \param sa As `sort_lms` left it.
    /// \param heads From `bucket_heads`; advanced.
    template <symbol_sequence T, bits::word Index>
    constexpr void induce_seed(const T& text, std::span<Index> sa, std::span<Index> heads) noexcept
    {
        const auto t = symbols(text);
        detail::sais::seed(t, std::ranges::size(t), sa, heads);
    }

    /// \brief The L scan over `sa[first, last)`, left to right: each entry induces its L-type predecessor.
    /// \ingroup core
    /// \tparam PrefetchDistance How far ahead to prefetch, in entries.
    /// \param text The text.
    /// \param sa The suffix array being built.
    /// \param first,last The range; scans run over `[0, n)` in consecutive ranges.
    /// \param heads The bucket heads, advanced as suffixes are placed.
    template <std::size_t PrefetchDistance = 64, symbol_sequence T, bits::word Index>
    constexpr void induce_l(const T& text, std::span<Index> sa, std::size_t first, std::size_t last,
                            std::span<Index> heads) noexcept
    {
        detail::sais::scan_l<PrefetchDistance>(symbols(text), sa, first, last, heads);
    }

    /// \brief The S scan over `sa[first, last)`, right to left: each marked entry induces its S-type predecessor.
    /// \ingroup core
    /// \tparam PrefetchDistance How far ahead to prefetch, in entries.
    /// \param text The text.
    /// \param sa The suffix array being built.
    /// \param first,last The range; scans run over `[0, n)` in consecutive ranges, from the right.
    /// \param tails The bucket tails, moved down as suffixes are placed.
    template <std::size_t PrefetchDistance = 64, symbol_sequence T, bits::word Index>
    constexpr void induce_s(const T& text, std::span<Index> sa, std::size_t first, std::size_t last,
                            std::span<Index> tails) noexcept
    {
        detail::sais::scan_s<PrefetchDistance>(symbols(text), sa, first, last, tails);
    }

    /// \brief The pure half of the L scan over `sa[first, last)`: what each entry induces, into `cache`.
    /// \ingroup core
    /// \param text The text.
    /// \param sa The suffix array being built; read only.
    /// \param first,last The range.
    /// \param cache At least `last - first` entries.
    template <symbol_sequence T, bits::word Index>
    constexpr void gather_l(const T& text, std::type_identity_t<std::span<const Index>> sa, std::size_t first, std::size_t last,
                            std::span<induced<Index>> cache) noexcept
    {
        const auto t = symbols(text);
        for (std::size_t j = first; j < last; ++j)
            cache[j - first] = detail::sais::gather_one_l(t, sa[j]);
    }

    /// \brief The sequential half of the L scan over `sa[first, last)`: places what `gather_l` found, in order.
    /// \ingroup core
    /// \param text The text.
    /// \param sa The suffix array being built.
    /// \param first,last The range `gather_l` read (it may have been gathered in parts).
    /// \param cache From `gather_l`; entries for suffixes induced into the range are recomputed here.
    /// \param heads The bucket heads, advanced.
    template <symbol_sequence T, bits::word Index>
    constexpr void place_l(const T& text, std::span<Index> sa, std::size_t first, std::size_t last,
                           std::span<induced<Index>> cache, std::span<Index> heads) noexcept
    {
        const auto t = symbols(text);
        for (std::size_t j = first; j < last; ++j) {
            const induced<Index> it = cache[j - first];
            if (it.value == empty_v<Index>)
                continue;
            const std::size_t to = heads[it.symbol]++;
            sa[to] = it.value;
            if (to < last) // always after j: an L suffix is induced ahead of the scan
                cache[to - first] = detail::sais::gather_one_l(t, it.value);
        }
    }

    /// \brief The pure half of the S scan over `sa[first, last)`: what each entry induces, into `cache`.
    /// \ingroup core
    /// \param text The text.
    /// \param sa The suffix array being built; read only.
    /// \param first,last The range.
    /// \param cache At least `last - first` entries.
    template <symbol_sequence T, bits::word Index>
    constexpr void gather_s(const T& text, std::type_identity_t<std::span<const Index>> sa, std::size_t first, std::size_t last,
                            std::span<induced<Index>> cache) noexcept
    {
        const auto t = symbols(text);
        for (std::size_t j = first; j < last; ++j)
            cache[j - first] = detail::sais::gather_one_s(t, sa[j]);
    }

    /// \brief The sequential half of the S scan over `sa[first, last)`, right to left: places what `gather_s` found
    /// and clears the marks it read.
    /// \ingroup core
    /// \param text The text.
    /// \param sa The suffix array being built.
    /// \param first,last The range `gather_s` read.
    /// \param cache From `gather_s`; entries for suffixes induced into the range are recomputed here.
    /// \param tails The bucket tails, moved down.
    template <symbol_sequence T, bits::word Index>
    constexpr void place_s(const T& text, std::span<Index> sa, std::size_t first, std::size_t last,
                           std::span<induced<Index>> cache, std::span<Index> tails) noexcept
    {
        const auto t = symbols(text);
        for (std::size_t j = last; j-- > first;) {
            const Index v = sa[j];
            if (bits::is_marked(v) && v != empty_v<Index>)
                sa[j] = bits::without_mark(v);
            const induced<Index> it = cache[j - first];
            if (it.value == empty_v<Index>)
                continue;
            const std::size_t to = --tails[it.symbol];
            const Index stored = it.value;
            sa[to] = stored;
            if (to >= first) // always before j: an S suffix is induced ahead of the scan
                cache[to - first] = detail::sais::gather_one_s(t, stored);
        }
    }

    /// \brief The suffix array of `text` by SA-IS, into `sa[0, n)`.
    /// \ingroup core
    /// \tparam PrefetchDistance How far ahead the scans prefetch, in entries.
    /// \param text The text: a string or a range of symbols.
    /// \param sigma Its alphabet: every symbol is below it.
    /// \param sa Receives the suffix array; at least the text's length, and any entries past it are used as space.
    /// \param work The bucket counters: at least `sa_is_work_size(n, sigma)`; `sa_is_work_bound` never runs short.
    /// \return Nothing, or the error.
    template <std::size_t PrefetchDistance = 64, symbol_sequence T, bits::word Index>
    [[nodiscard]] constexpr result<void, suffix_array_error>
    sa_is(const T& text, std::size_t sigma, std::span<Index> sa, std::span<Index> work) noexcept
    {
        return detail::sais::sa_is<PrefetchDistance>(symbols(text), sigma, sa, work,
                                                     detail::sais::sequential_scans<PrefetchDistance>{});
    }

    /// \brief The suffix array of `text` by SA-IS, with the symbol type's whole range as the alphabet.
    /// \ingroup core
    /// \param text The text: a string, bytes or 16-bit symbols.
    /// \param sa Receives the suffix array.
    /// \param work The bucket counters: at least `default_alphabet_v` of the symbol type.
    /// \return Nothing, or the error.
    template <std::size_t PrefetchDistance = 64, symbol_sequence T, bits::word Index>
        requires(default_alphabet_v<symbol_t<T>> != 0)
    [[nodiscard]] constexpr result<void, suffix_array_error> sa_is(const T& text, std::span<Index> sa,
                                                                   std::span<Index> work) noexcept
    {
        return sa_is<PrefetchDistance>(text, default_alphabet_v<symbol_t<T>>, sa, work);
    }

    /// \brief The suffix array by sorting the suffixes: O(n^2 log n), the reference `sa_is` is tested against.
    /// \ingroup core
    /// \param text The text.
    /// \param sa Receives the suffix array. \pre at least the text's length.
    template <symbol_sequence T, bits::word Index>
    constexpr void naive_suffix_array(const T& text, std::span<Index> sa) noexcept
    {
        const auto t = symbols(text);
        const std::size_t n = std::ranges::size(t);
        for (std::size_t i = 0; i < n; ++i)
            sa[i] = static_cast<Index>(i);
        std::sort(sa.begin(), sa.begin() + static_cast<std::ptrdiff_t>(n), [&](Index a, Index b) {
            for (std::size_t i = a, j = b; i < n && j < n; ++i, ++j) {
                const auto x = symbol_at(t, i);
                const auto y = symbol_at(t, j);
                if (x != y)
                    return x < y;
            }
            return a > b; // the shorter suffix, which starts later, is the smaller
        });
    }

} // namespace snicholls::sequence

#endif // snicholls_core_sequence_suffix_array_hpp
