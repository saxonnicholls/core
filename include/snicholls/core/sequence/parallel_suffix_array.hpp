//
//  parallel_suffix_array.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::sequence::sa_is_parallel`: SA-IS with its passes run as blocks on the caller's threads,
/// placing as well as gathering.
/// \ingroup core
///
/// **Overview.** `sa_is_parallel` builds the same suffix array as `sa_is` (`sequence/suffix_array.hpp`), with its
/// passes split into blocks a runner the caller supplies executes: the bucket counts, the four induce scans (two to
/// sort the LMS substrings, two to order every suffix), placing the LMS suffixes, compacting them, their lengths and
/// names, packing the reduced text and placing the sorted LMS suffixes back. Core starts no thread: the runner
/// is `run(count, f)`, which calls `f(0) .. f(count - 1)`, in any order and at once if it likes, and returns when
/// all have. `sequential_runner` is the one-thread runner; ts-moveables passes its pool.
///
/// \snippet sequence/parallel_suffix_array_demo.cpp sa_is_parallel
///
/// An induce scan reads `sa` in order and writes each suffix it induces at its bucket's head (the L scan) or tail
/// (the S scan). A round of `blocks * block` entries runs in four steps:
///
/// 1. **Gather**, a block each: what every entry induces and that suffix's bucket. The random reads of the text
///    happen here.
/// 2. **Count**, a block each: how many suffixes each block induces into each bucket.
/// 3. **Offsets**, a slice of the alphabet each: the counts summed across blocks into each block's own head in
///    each bucket; then each block turns its suffixes' buckets into their positions.
/// 4. **Place**, a block each: every suffix written at its position.
///
/// Steps 2 and 3's offsets need a row of counters per block, one per symbol. Gathering counts as it goes; when no
/// bucket that receives suffixes has its head inside the round, step 3's positions and step 4 are one pass.
///
/// A suffix induced into the round itself was not there to be gathered. The first such position is the cut:
/// everything before it is exact, so the round commits up to the cut and the next round starts there. When the cut
/// leaves less than a block (a run of one symbol induces its own next entry), that block is scanned sequentially and
/// the rounds shrink until they commit whole again.
///
/// **Relationships.** `sequence/suffix_array.hpp` (`sa_is`, the per-block pieces, the errors), `bits/prefetch.hpp`.
/// Group: \ref core.
///
/// **Guarantees.** The result is `sa_is`'s, for every layout and every order the runner runs blocks in; the tests
/// run them backwards. `constexpr` with `sequential_runner`; no allocation; no recursion. O(n) work plus
/// O(blocks * sigma) a round. Blocks of one round touch disjoint memory, so the runner needs no locks; it must
/// return only when every block has finished. A level whose alphabet (the number of names) is wider than `sigma`
/// has no rows: its scans gather in parallel and place in order, and its counts and its LMS placements run in order;
/// its other passes run in blocks.
///
/// **Storage.** `sa` and `work` as for `sa_is`; `scratch` at least `parallel_scratch_size(sigma, layout)`:
/// two entries per entry of a round, `sigma` counters per block and one entry per block.
///
/// **Errors.** As `sa_is`, plus `suffix_array_error::short_scratch`. A runner that throws terminates the program:
/// the function is `noexcept`.
///
/// **Performance.** Xeon W-3245, Apple Clang, Release, 2026-12-17, on a machine under load (load average 14 to 120;
/// the numbers are ratios within one run). On one thread the rounds cost about 1.4 times `sa_is` on 64 MB of random
/// DNA (`benchmarks/sequence/parallel_suffix_array_benchmark.cpp` at 1 MiB). On 256 MB, 82 to 88% of the one-thread
/// time is in passes the runner runs in parallel, a cap of about 5 to 7 times on 32 threads; the rest is mostly the
/// in-order placing at the levels below, whose alphabets are too wide for rows. Core has no threads; ts-moveables
/// benchmarks it against libsais with OpenMP at 256 MB and 1 GB.
///
/// **Tests and demos.** `tests/sequence/parallel_suffix_array_test.cpp`,
/// `demos/sequence/parallel_suffix_array_demo.cpp`.
///
/// **Dependencies.** `<algorithm>`, `<concepts>`, `<cstddef>`, `<span>`, `bits/marks.hpp`, `bits/prefetch.hpp`,
/// `result.hpp`, `sequence/suffix_array.hpp`.
///
/// **Known issues.** Written from the papers and from first principles, not from libsais's code. The in-order
/// placing at levels with wide alphabets is Amdahl's next target.
///
/// **Status.** Experimental, new in 0.41.0; every pass in blocks from 0.42.0.

#ifndef snicholls_core_sequence_parallel_suffix_array_hpp
#define snicholls_core_sequence_parallel_suffix_array_hpp

#include <snicholls/core/bits/marks.hpp>
#include <snicholls/core/bits/prefetch.hpp>
#include <snicholls/core/result.hpp>
#include <snicholls/core/sequence/suffix_array.hpp>

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <span>

namespace snicholls::sequence {

    /// \brief How `sa_is_parallel` splits a round: `blocks` blocks of `block` entries.
    /// \ingroup core
    struct parallel_layout {
        std::size_t blocks = 1;          ///< Blocks a round: about the number of threads.
        std::size_t block = 1U << 16;    ///< Entries a block.
    };

    /// \brief The `scratch` entries `sa_is_parallel` needs: `2 * blocks * block + blocks * sigma + blocks`, with
    /// `blocks` and `block` at least 1, as `sa_is_parallel` takes them.
    /// \ingroup core
    /// \param sigma The text's alphabet.
    /// \param layout The layout.
    /// \return The entries.
    [[nodiscard]] constexpr std::size_t parallel_scratch_size(std::size_t sigma, parallel_layout layout) noexcept
    {
        const std::size_t blocks = std::max<std::size_t>(1, layout.blocks);
        const std::size_t block = std::max<std::size_t>(1, layout.block);
        return 2 * blocks * block + blocks * sigma + blocks;
    }

    namespace detail::sais {
        struct block_probe {
            constexpr void operator()(std::size_t) const noexcept {}
        };
    } // namespace detail::sais

    /// \brief A runner: `run(count, f)` calls `f(i)` for every `i` below `count`, in any order or at once, and returns
    /// when all have returned.
    /// \ingroup core
    template <typename R>
    concept block_runner = std::invocable<R&, std::size_t, const detail::sais::block_probe&>;

    /// \brief The one-thread runner: `f(0)`, `f(1)`, ... in order.
    /// \ingroup core
    struct sequential_runner {
        /// \brief Calls `f(i)` for `i` from 0 to `count - 1`.
        /// \param count The blocks.
        /// \param f The block's work.
        template <typename F>
        constexpr void operator()(std::size_t count, F&& f) const
        {
            for (std::size_t i = 0; i < count; ++i)
                f(i);
        }
    };

    namespace detail::sais {

        [[nodiscard]] constexpr std::size_t blocks_of(std::size_t length, std::size_t block) noexcept
        {
            return (length + block - 1) / block;
        }

        // Level 0's counts and scans as rounds of blocks. sym and val hold a round's gathered suffixes: the bucket,
        // then the position once offsets are known, and the suffix as stored.
        // The type of suffix i, S or L, from the right: forward to the first different symbol.
        template <typename V>
        [[nodiscard]] constexpr bool s_type(const V& t, std::size_t n, std::size_t i) noexcept
        {
            const std::size_t c = at(t, i);
            std::size_t j = i + 1;
            while (j < n && at(t, j) == c)
                ++j;
            return j < n && c < at(t, j);
        }

        // f(p) for every LMS position p in [lo, hi), right to left.
        template <typename V, typename F>
        constexpr void lms_in(const V& t, std::size_t n, std::size_t lo, std::size_t hi, F f) noexcept
        {
            if (hi <= lo)
                return;
            bool s_next = s_type(t, n, hi - 1);
            std::size_t c_next = at(t, hi - 1);
            for (std::size_t i = hi - 1; i-- > (lo == 0 ? 0 : lo - 1);) {
                const std::size_t c = at(t, i);
                const bool s = c < c_next || (c == c_next && s_next);
                if (!s && s_next)
                    f(i + 1);
                s_next = s;
                c_next = c;
            }
        }

        template <std::size_t D, bits::word Index, typename Run>
        struct block_scans : sequential_scans<D> {
            Run* run;
            std::span<Index> sym;
            std::span<Index> val;
            std::span<Index> rows; // blocks * sigma
            std::span<Index> aux;  // blocks
            std::size_t blocks;
            std::size_t block;
            std::size_t sigma;

            [[nodiscard]] constexpr std::span<Index> row(std::size_t b) const noexcept
            {
                return rows.subspan(b * sigma, sigma);
            }

            // Calls f(lo, hi) for slices of an alphabet of `width` symbols, a block each.
            template <typename F>
            constexpr void by_symbol(std::size_t width, F f) const noexcept
            {
                const std::size_t slice = std::max<std::size_t>(1, blocks_of(width, blocks));
                (*run)(blocks_of(width, slice), [&](std::size_t s) { f(s * slice, std::min(width, (s + 1) * slice)); });
            }

            template <typename V>
            constexpr void count(const V& t, std::size_t n, counters<Index> c) const noexcept
            {
                if (!rows_fit(c.size())) {
                    sequential_scans<D>::count(t, n, c);
                    return;
                }
                const std::size_t part = std::max<std::size_t>(1, blocks_of(n, blocks));
                const std::size_t k = blocks_of(n, part);
                (*run)(k, [&](std::size_t b) {
                    const std::span<Index> r = row(b);
                    std::ranges::fill(r, Index{0});
                    for (std::size_t i = b * part, e = std::min(n, i + part); i < e; ++i)
                        ++r[at(t, i)];
                });
                by_symbol(c.size(), [&](std::size_t lo, std::size_t hi) {
                    for (std::size_t x = lo; x < hi; ++x) {
                        Index s = 0;
                        for (std::size_t b = 0; b < k; ++b)
                            s = static_cast<Index>(s + rows[b * sigma + x]);
                        c[x] = s;
                    }
                });
            }

            // [lo, hi) of n in about `blocks` parts: calls f(b, lo, hi) for each, through the runner; returns the parts.
            template <typename F>
            constexpr std::size_t in_parts(std::size_t n, F f) const noexcept
            {
                const std::size_t part = std::max<std::size_t>(1, blocks_of(n, blocks));
                const std::size_t k = blocks_of(n, part);
                (*run)(k, [&](std::size_t b) { f(b, b * part, std::min(n, (b + 1) * part)); });
                return k;
            }

            [[nodiscard]] constexpr bool rows_fit(std::size_t alphabet) const noexcept { return alphabet <= sigma; }

            constexpr void fill(std::span<Index> s, Index v) const noexcept
            {
                in_parts(s.size(), [&](std::size_t, std::size_t lo, std::size_t hi) {
                    std::ranges::fill(s.subspan(lo, hi - lo), v);
                });
            }

            template <typename V, typename Tails>
            constexpr std::size_t lms_to_tails(const V& t, std::size_t n, std::span<Index> sa, Tails tails) const noexcept
            {
                if (!rows_fit(tails.size()))
                    return sequential_scans<D>::lms_to_tails(t, n, sa, tails);
                const std::size_t k = in_parts(n, [&](std::size_t b, std::size_t lo, std::size_t hi) {
                    const std::span<Index> r = row(b).first(tails.size());
                    std::ranges::fill(r, Index{0});
                    Index m = 0;
                    lms_in(t, n, lo, hi, [&](std::size_t p) {
                        ++r[at(t, p)];
                        ++m;
                    });
                    aux[b] = m;
                });
                ends(k, tails);
                in_parts(n, [&](std::size_t b, std::size_t lo, std::size_t hi) {
                    const std::span<Index> r = row(b);
                    lms_in(t, n, lo, hi, [&](std::size_t p) { sa[--r[at(t, p)]] = static_cast<Index>(p); });
                });
                std::size_t m = 0;
                for (std::size_t b = 0; b < k; ++b)
                    m += aux[b];
                return m;
            }

            // Turns k rows of counts into each row's end in each bucket, the last row nearest the tail.
            template <typename Tails>
            constexpr void ends(std::size_t k, Tails tails) const noexcept
            {
                const std::size_t width = tails.size();
                const std::size_t slice = std::max<std::size_t>(1, blocks_of(width, blocks));
                (*run)(blocks_of(width, slice), [&](std::size_t s) {
                    for (std::size_t x = s * slice, e = std::min(width, x + slice); x < e; ++x) {
                        Index end = tails[x];
                        for (std::size_t b = k; b-- > 0;) {
                            const Index c = rows[b * sigma + x];
                            rows[b * sigma + x] = end;
                            end = static_cast<Index>(end - c);
                        }
                    }
                });
            }

            // Moves each part's kept prefix [lo, lo + aux[b]) down to follow the parts before it.
            constexpr std::size_t pack_down(std::span<Index> s, std::size_t k) const noexcept
            {
                const std::size_t part = std::max<std::size_t>(1, blocks_of(s.size(), blocks));
                std::size_t to = 0;
                for (std::size_t b = 0; b < k; ++b) {
                    const std::size_t lo = b * part;
                    if (to != lo)
                        std::copy(s.begin() + static_cast<std::ptrdiff_t>(lo),
                                  s.begin() + static_cast<std::ptrdiff_t>(lo + aux[b]),
                                  s.begin() + static_cast<std::ptrdiff_t>(to));
                    to += aux[b];
                }
                return to;
            }

            template <typename V>
            constexpr void compact_lms(const V& t, std::size_t n, std::span<Index> sa) const noexcept
            {
                const std::size_t k = in_parts(n, [&](std::size_t b, std::size_t lo, std::size_t hi) {
                    std::size_t kept = lo;
                    for (std::size_t i = lo; i < hi; ++i) {
                        if (i + D < hi && sa[i + D] != 0)
                            prefetch_symbol(t, static_cast<std::size_t>(sa[i + D]) - 1);
                        if (is_lms(t, n, sa[i]))
                            sa[kept++] = sa[i];
                    }
                    aux[b] = static_cast<Index>(kept - lo);
                });
                pack_down(sa.first(n), k);
            }

            template <typename V>
            constexpr void lengths(const V& t, std::size_t n, std::span<Index> sa, std::size_t m) const noexcept
            {
                // Each part sets every length but its rightmost LMS's, whose end is the next part's leftmost.
                constexpr Index none = empty_v<Index>;
                const std::size_t k = in_parts(n, [&](std::size_t b, std::size_t lo, std::size_t hi) {
                    Index next = none;
                    sym[b] = none;
                    lms_in(t, n, lo, hi, [&](std::size_t p) {
                        if (next == none)
                            sym[b] = static_cast<Index>(p);
                        else
                            sa[m + p / 2] = static_cast<Index>(next - p + 1);
                        next = static_cast<Index>(p);
                    });
                    val[b] = next;
                });
                std::size_t next = n;
                for (std::size_t b = k; b-- > 0;) {
                    if (sym[b] == none)
                        continue;
                    sa[m + sym[b] / 2] = static_cast<Index>(next - sym[b] + 1);
                    next = val[b];
                }
            }

            template <typename V>
            constexpr std::size_t name(const V& t, std::size_t n, std::span<Index> sa, std::size_t m) const noexcept
            {
                // Marks each first of a new name in place, then numbers them from each part's offset. A part reads
                // its predecessor's entry from sym, taken before any mark is set.
                const std::size_t part = std::max<std::size_t>(1, blocks_of(m, blocks));
                const std::size_t k = blocks_of(m, part);
                for (std::size_t b = 0; b < k; ++b)
                    sym[b] = b == 0 ? Index{0} : sa[b * part - 1];
                in_parts(m, [&](std::size_t b, std::size_t lo, std::size_t hi) {
                    Index fresh = 0;
                    std::size_t prev = sym[b];
                    for (std::size_t i = lo; i < hi; ++i) {
                        if (i + D < hi) {
                            const std::size_t ahead = sa[i + D];
                            bits::prefetch_read(&sa[m + ahead / 2]);
                            prefetch_symbol(t, ahead);
                        }
                        const std::size_t p = sa[i];
                        if (i == 0 || !same_lms(t, n, p, sa[m + p / 2], prev, sa[m + prev / 2])) {
                            ++fresh;
                            sa[i] = bits::with_mark(sa[i]);
                        }
                        prev = p;
                    }
                    aux[b] = fresh;
                });
                std::size_t names = 0;
                for (std::size_t b = 0; b < k; ++b) {
                    const std::size_t c = aux[b];
                    aux[b] = static_cast<Index>(names);
                    names += c;
                }
                in_parts(m, [&](std::size_t b, std::size_t lo, std::size_t hi) {
                    std::size_t name = aux[b];
                    for (std::size_t i = lo; i < hi; ++i) {
                        const Index v = sa[i];
                        name += bits::is_marked(v);
                        const std::size_t p = bits::without_mark(v);
                        sa[i] = static_cast<Index>(p);
                        sa[m + p / 2] = static_cast<Index>(name - 1);
                    }
                });
                return names;
            }

            constexpr void to_end(std::span<Index> sa, std::size_t n, std::size_t m) const noexcept
            {
                const std::span<Index> s = sa.subspan(m, n - m);
                const std::size_t part = std::max<std::size_t>(1, blocks_of(s.size(), blocks));
                const std::size_t k = in_parts(s.size(), [&](std::size_t b, std::size_t lo, std::size_t hi) {
                    std::size_t kept = hi;
                    for (std::size_t i = hi; i-- > lo;)
                        if (s[i] != empty_v<Index>)
                            s[--kept] = s[i];
                    aux[b] = static_cast<Index>(hi - kept);
                });
                std::size_t to = s.size();
                for (std::size_t b = k; b-- > 0;) {
                    const std::size_t hi = std::min(s.size(), (b + 1) * part);
                    if (to != hi)
                        std::copy_backward(s.begin() + static_cast<std::ptrdiff_t>(hi - aux[b]),
                                           s.begin() + static_cast<std::ptrdiff_t>(hi),
                                           s.begin() + static_cast<std::ptrdiff_t>(to));
                    to -= aux[b];
                }
            }

            template <typename V>
            constexpr void lms_positions(const V& t, std::size_t n, std::span<Index> sa, std::size_t m) const noexcept
            {
                // The list of LMS positions into sa[n - m, n): counted per part, then written from each part's offset.
                const std::size_t k = in_parts(n, [&](std::size_t b, std::size_t lo, std::size_t hi) {
                    Index c = 0;
                    lms_in(t, n, lo, hi, [&](std::size_t) { ++c; });
                    aux[b] = c;
                });
                std::size_t end = n - m;
                for (std::size_t b = 0; b < k; ++b) {
                    end += aux[b];
                    aux[b] = static_cast<Index>(end);
                }
                in_parts(n, [&](std::size_t b, std::size_t lo, std::size_t hi) {
                    std::size_t to = aux[b];
                    lms_in(t, n, lo, hi, [&](std::size_t p) { sa[--to] = static_cast<Index>(p); });
                });
                in_parts(m, [&](std::size_t, std::size_t lo, std::size_t hi) {
                    for (std::size_t i = lo; i < hi; ++i) {
                        if (i + D < hi)
                            bits::prefetch_read(&sa[n - m + sa[i + D]]);
                        sa[i] = sa[n - m + sa[i]];
                    }
                });
            }

            template <typename V, typename Tails>
            constexpr void place_sorted(const V& t, std::span<Index> sa, std::size_t m, Tails tails) const noexcept
            {
                // From the largest, a round at a time: copied out to val and cleared, counted, placed. The i-th
                // smallest goes at or above i, so a round never writes over one still to be read.
                if (!rows_fit(tails.size())) {
                    sequential_scans<D>::place_sorted(t, sa, m, tails);
                    return;
                }
                const std::size_t full = blocks * block;
                for (std::size_t hi = m; hi > 0;) {
                    const std::size_t lo = hi > full ? hi - full : 0;
                    const std::size_t k = blocks_of(hi - lo, block);
                    (*run)(k, [&](std::size_t b) {
                        const std::span<Index> r = row(b).first(tails.size());
                        std::ranges::fill(r, Index{0});
                        for (std::size_t i = lo + b * block, e = std::min(hi, i + block); i < e; ++i) {
                            if (i + D < e)
                                prefetch_symbol(t, sa[i + D]);
                            const Index p = sa[i];
                            val[i - lo] = p;
                            sym[i - lo] = static_cast<Index>(at(t, p));
                            ++r[sym[i - lo]];
                            sa[i] = empty_v<Index>;
                        }
                    });
                    ends(k, tails);
                    (*run)(k, [&](std::size_t b) {
                        const std::span<Index> r = row(b);
                        const std::size_t from = lo + b * block;
                        for (std::size_t i = std::min(hi, from + block); i-- > from;)
                            sa[--r[sym[i - lo]]] = val[i - lo];
                    });
                    by_symbol(tails.size(), [&](std::size_t x0, std::size_t x1) {
                        for (std::size_t x = x0; x < x1; ++x)
                            tails[x] = rows[x];
                    });
                    hi = lo;
                }
            }

            // Step 1, a block each: what each entry of [first, last) induces, and with `Count`, each block's count of
            // suffixes per bucket in its row.
            template <bool Count, typename V, typename Gather>
            constexpr void gather(const V& t, std::span<Index> sa, std::size_t first, std::size_t last,
                                  std::size_t width, Gather one) const noexcept
            {
                (*run)(blocks_of(last - first, block), [&](std::size_t b) {
                    const std::size_t lo = first + b * block;
                    const std::size_t hi = std::min(last, lo + block);
                    const std::span<Index> r = row(b);
                    if constexpr (Count)
                        std::ranges::fill(r.first(width), Index{0});
                    for (std::size_t j = lo; j < hi; ++j) {
                        if (j + D < hi) {
                            const Index ahead = bits::without_mark(sa[j + D]);
                            if (ahead != 0 && sa[j + D] != empty_v<Index>)
                                prefetch_symbol(t, static_cast<std::size_t>(ahead) - 1);
                        }
                        const induced<Index> it = one(t, sa[j]);
                        sym[j - first] = it.symbol;
                        val[j - first] = it.value;
                        if constexpr (Count)
                            r[it.symbol] = static_cast<Index>(r[it.symbol] + (it.value != empty_v<Index>));
                    }
                });
            }

            // Step 3's first half, a slice of the alphabet each: the counts into each block's offset in each bucket.
            // Returns whether a bucket that receives suffixes has its head (L) or tail (S) inside the round, the only
            // way the round can induce into itself.
            template <bool Left, typename Heads>
            [[nodiscard]] constexpr bool combine(std::size_t first, std::size_t last, std::size_t k,
                                                 Heads heads) const noexcept
            {
                const std::size_t width = heads.size();
                const std::size_t slice = std::max<std::size_t>(1, blocks_of(width, blocks));
                const std::size_t slices = blocks_of(width, slice);
                (*run)(slices, [&](std::size_t s) {
                    bool self = false;
                    for (std::size_t x = s * slice, e = std::min(width, x + slice); x < e; ++x) {
                        const Index h = heads[x];
                        Index o = h;
                        for (std::size_t i = 0; i < k; ++i) {
                            const std::size_t b = Left ? i : k - 1 - i;
                            const Index c = rows[b * sigma + x];
                            rows[b * sigma + x] = o;
                            o = Left ? static_cast<Index>(o + c) : static_cast<Index>(o - c);
                        }
                        self |= o != h && (Left ? h < last : h > first);
                    }
                    aux[s] = self;
                });
                bool self = false;
                for (std::size_t s = 0; s < slices; ++s)
                    self |= aux[s] != 0;
                return self;
            }

            // Steps 3 and 4 at once when the round cannot induce into itself: each block takes its positions and
            // writes, clearing the marks the S scan read.
            template <bool Left>
            constexpr void place_direct(std::span<Index> sa, std::size_t first, std::size_t last,
                                        std::size_t k) const noexcept
            {
                (*run)(k, [&](std::size_t b) {
                    const std::span<Index> r = row(b);
                    const std::size_t lo = first + b * block;
                    const std::size_t hi = std::min(last, lo + block);
                    auto one = [&](std::size_t j) {
                        if constexpr (!Left) {
                            const Index here = sa[j];
                            if (bits::is_marked(here) && here != empty_v<Index>)
                                sa[j] = bits::without_mark(here);
                        }
                        const Index v = val[j - first];
                        if (v == empty_v<Index>)
                            return;
                        Index& o = r[sym[j - first]];
                        sa[Left ? o++ : --o] = v;
                    };
                    if constexpr (Left)
                        for (std::size_t j = lo; j < hi; ++j)
                            one(j);
                    else
                        for (std::size_t j = hi; j-- > lo;)
                            one(j);
                });
            }

            // Step 3's second half, a block each: every gathered suffix's position, in sym. Returns the cut: the first
            // position (L) or one past the last (S) that the round induces into itself.
            template <bool Left>
            [[nodiscard]] constexpr std::size_t positions(std::size_t first, std::size_t last,
                                                          std::size_t k) const noexcept
            {
                (*run)(k, [&](std::size_t b) {
                    const std::span<Index> r = row(b);
                    const std::size_t lo = first + b * block;
                    const std::size_t hi = std::min(last, lo + block);
                    Index cut = Left ? empty_v<Index> : Index{0};
                    auto position = [&](std::size_t j) {
                        if (val[j - first] == empty_v<Index>)
                            return;
                        Index& o = r[sym[j - first]];
                        const Index to = Left ? o++ : --o;
                        sym[j - first] = to;
                        if (Left && to < last)
                            cut = std::min(cut, to);
                        if (!Left && to >= first)
                            cut = std::max(cut, static_cast<Index>(to + 1));
                    };
                    if constexpr (Left)
                        for (std::size_t j = lo; j < hi; ++j)
                            position(j);
                    else
                        for (std::size_t j = hi; j-- > lo;)
                            position(j);
                    aux[b] = cut;
                });
                std::size_t cut = Left ? last : first;
                for (std::size_t b = 0; b < k; ++b)
                    cut = Left ? std::min<std::size_t>(cut, aux[b]) : std::max<std::size_t>(cut, aux[b]);
                return cut;
            }

            // Step 4 for [lo, hi) of the round, positions in sym, clearing the marks the S scan read.
            template <bool Left>
            constexpr void place(std::span<Index> sa, std::size_t first, std::size_t lo, std::size_t hi) const noexcept
            {
                (*run)(blocks_of(hi - lo, block), [&](std::size_t b) {
                    const std::size_t from = lo + b * block;
                    const std::size_t to = std::min(hi, from + block);
                    for (std::size_t j = from; j < to; ++j) {
                        if (j + D < to && val[j + D - first] != empty_v<Index>)
                            bits::prefetch_write(&sa[sym[j + D - first]]);
                        if constexpr (!Left) {
                            const Index v = sa[j];
                            if (bits::is_marked(v) && v != empty_v<Index>)
                                sa[j] = bits::without_mark(v);
                        }
                        if (val[j - first] != empty_v<Index>)
                            sa[sym[j - first]] = val[j - first];
                    }
                });
            }

            // The heads (or tails) after committing [first, cut) (or [cut, last)): the next block's offsets, plus the
            // committed part of the block the cut falls in, counted again from the text.
            template <bool Left, typename V, typename Heads>
            constexpr void advance(const V& t, std::size_t first, std::size_t last, std::size_t cut,
                                   Heads heads) const noexcept
            {
                const std::size_t k = blocks_of(last - first, block);
                const std::size_t bc = (cut - first) / block; // the block holding the cut
                const bool whole = Left ? cut == last : cut == first;
                const bool from_heads = whole ? false : Left ? bc == 0 : bc + 1 >= k;
                const std::size_t next = whole ? (Left ? k - 1 : 0) : (Left ? bc - (bc > 0) : bc + 1);
                if (!from_heads)
                    by_symbol(heads.size(), [&](std::size_t lo, std::size_t hi) {
                        for (std::size_t x = lo; x < hi; ++x)
                            heads[x] = rows[next * sigma + x];
                    });
                if (whole)
                    return;
                const std::size_t lo = Left ? first + bc * block : cut;
                const std::size_t hi = Left ? cut : std::min(last, first + (bc + 1) * block);
                for (std::size_t j = lo; j < hi; ++j) {
                    const Index v = val[j - first];
                    if (v == empty_v<Index>)
                        continue;
                    Index& h = heads[at(t, bits::without_mark(v))];
                    h = Left ? static_cast<Index>(h + 1) : static_cast<Index>(h - 1);
                }
            }

            // One round of [first, last): how many entries it committed, from the left (L) or the right (S); 0 when
            // too few to be worth it, and then nothing has changed.
            template <bool Left, typename V, typename Heads>
            constexpr std::size_t round(const V& t, std::span<Index> sa, std::size_t first, std::size_t last,
                                        Heads heads) const noexcept
            {
                const std::size_t k = blocks_of(last - first, block);
                if constexpr (Left)
                    gather<true>(t, sa, first, last, heads.size(), [](const V& tt, Index v) { return gather_one_l(tt, v); });
                else
                    gather<true>(t, sa, first, last, heads.size(), [](const V& tt, Index v) { return gather_one_s(tt, v); });
                if (!combine<Left>(first, last, k, heads)) {
                    place_direct<Left>(sa, first, last, k);
                    advance<Left>(t, first, last, Left ? last : first, heads);
                    return last - first;
                }
                const std::size_t cut = positions<Left>(first, last, k);
                const std::size_t kept = Left ? cut - first : last - cut;
                if (kept < block)
                    return 0;
                place<Left>(sa, first, Left ? first : cut, Left ? cut : last);
                advance<Left>(t, first, last, cut, heads);
                return kept;
            }

            // An alphabet too wide for a row per block: rounds gathered in parallel and placed in order, each suffix
            // induced into its own round gathered again as it lands.
            template <bool Left, typename V, typename Heads>
            constexpr void scan_wide(const V& t, std::span<Index> sa, Heads heads) const noexcept
            {
                const std::size_t n = sa.size();
                const std::size_t full = blocks * block;
                for (std::size_t done = 0; done < n;) {
                    const std::size_t len = std::min(full, n - done);
                    const std::size_t first = Left ? done : n - done - len;
                    const std::size_t last = first + len;
                    done += len;
                    if constexpr (Left) {
                        gather<false>(t, sa, first, last, 0, [](const V& tt, Index v) { return gather_one_l(tt, v); });
                        for (std::size_t j = first; j < last; ++j) {
                            if (j + D < last && val[j + D - first] != empty_v<Index>)
                                bits::prefetch_write(&heads[sym[j + D - first]]);
                            const Index v = val[j - first];
                            if (v == empty_v<Index>)
                                continue;
                            const std::size_t to = heads[sym[j - first]]++;
                            sa[to] = v;
                            if (to < last) {
                                const induced<Index> it = gather_one_l(t, v);
                                sym[to - first] = it.symbol;
                                val[to - first] = it.value;
                            }
                        }
                    } else {
                        gather<false>(t, sa, first, last, 0, [](const V& tt, Index v) { return gather_one_s(tt, v); });
                        for (std::size_t j = last; j-- > first;) {
                            if (j >= first + D && val[j - D - first] != empty_v<Index>)
                                bits::prefetch_write(&heads[sym[j - D - first]]);
                            const Index here = sa[j];
                            if (bits::is_marked(here) && here != empty_v<Index>)
                                sa[j] = bits::without_mark(here);
                            const Index v = val[j - first];
                            if (v == empty_v<Index>)
                                continue;
                            const std::size_t to = --heads[sym[j - first]];
                            sa[to] = v;
                            if (to >= first) {
                                const induced<Index> it = gather_one_s(t, v);
                                sym[to - first] = it.symbol;
                                val[to - first] = it.value;
                            }
                        }
                    }
                }
            }

            template <bool Left, typename V, typename Heads>
            constexpr void scan(const V& t, std::span<Index> sa, Heads heads) const noexcept
            {
                if (!rows_fit(heads.size())) {
                    scan_wide<Left>(t, sa, heads);
                    return;
                }
                const std::size_t n = sa.size();
                const std::size_t full = blocks * block;
                std::size_t span = full;
                std::size_t done = 0; // entries scanned, from the left (L) or the right (S)
                while (done < n) {
                    const std::size_t len = std::min(span, n - done);
                    const std::size_t first = Left ? done : n - done - len;
                    const std::size_t last = first + len;
                    const std::size_t kept = len <= block ? 0 : round<Left>(t, sa, first, last, heads);
                    if (kept == 0) { // one block in order, and smaller rounds for a while
                        const std::size_t step = std::min(len, block);
                        const std::size_t lo = Left ? first : last - step;
                        if constexpr (Left)
                            scan_l<D>(t, sa, lo, lo + step, heads);
                        else
                            scan_s<D>(t, sa, lo, lo + step, heads);
                        done += step;
                        span = std::max(block, span / 2);
                        continue;
                    }
                    done += kept;
                    span = kept == len ? std::min(full, 2 * span) : std::max(block, span / 2);
                }
            }

            template <typename V, typename Heads>
            constexpr void l(const V& t, std::span<Index> sa, Heads heads) const noexcept
            {
                scan<true>(t, sa, heads);
            }
            template <typename V, typename Tails>
            constexpr void s(const V& t, std::span<Index> sa, Tails tails) const noexcept
            {
                scan<false>(t, sa, tails);
            }
        };

    } // namespace detail::sais

    /// \brief The suffix array of `text` by SA-IS, with the passes over the text run in blocks by `run`.
    /// \ingroup core
    /// \tparam PrefetchDistance How far ahead the scans prefetch, in entries.
    /// \param text The text: a string or a range of symbols.
    /// \param sigma Its alphabet: every symbol is below it.
    /// \param sa Receives the suffix array, as for `sa_is`.
    /// \param work The bucket counters, as for `sa_is`.
    /// \param scratch At least `parallel_scratch_size(sigma, layout)` entries.
    /// \param layout Blocks a round and entries a block; both at least 1.
    /// \param run The runner: `run(count, f)`.
    /// \return Nothing, or the error.
    template <std::size_t PrefetchDistance = 64, symbol_sequence T, bits::word Index, block_runner Run>
    [[nodiscard]] constexpr result<void, suffix_array_error>
    sa_is_parallel(const T& text, std::size_t sigma, std::span<Index> sa, std::span<Index> work,
                   std::span<Index> scratch, parallel_layout layout, Run&& run) noexcept
    {
        layout.blocks = std::max<std::size_t>(1, layout.blocks);
        layout.block = std::max<std::size_t>(1, layout.block);
        if (scratch.size() < parallel_scratch_size(sigma, layout))
            return err(suffix_array_error::short_scratch);
        const std::size_t r = layout.blocks * layout.block;
        const detail::sais::block_scans<PrefetchDistance, Index, std::remove_reference_t<Run>> sc{{},
            &run,          scratch.first(r),  scratch.subspan(r, r), scratch.subspan(2 * r, layout.blocks * sigma),
            scratch.subspan(2 * r + layout.blocks * sigma, layout.blocks), layout.blocks, layout.block, sigma};
        return detail::sais::sa_is<PrefetchDistance>(symbols(text), sigma, sa, work, sc);
    }

} // namespace snicholls::sequence

#endif // snicholls_core_sequence_parallel_suffix_array_hpp
