//
//  parallel_suffix_array.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::sequence::sa_is_parallel`: SA-IS with every pass over the full text run as blocks on the
/// caller's threads, placing as well as gathering.
/// \ingroup core
///
/// **Overview.** `sa_is_parallel` builds the same suffix array as `sa_is` (`sequence/suffix_array.hpp`), with the
/// passes over the whole text (the bucket counts and the four induce scans: two to sort the LMS substrings, two to
/// order every suffix) split into blocks a runner the caller supplies executes. Core starts no thread: the runner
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
/// return only when every block has finished. The levels below the first, at most half the text, run sequentially.
///
/// **Storage.** `sa` and `work` as for `sa_is`; `scratch` at least `parallel_scratch_size(sigma, layout)`:
/// two entries per entry of a round, `sigma` counters per block and one entry per block.
///
/// **Errors.** As `sa_is`, plus `suffix_array_error::short_scratch`. A runner that throws terminates the program:
/// the function is `noexcept`.
///
/// **Performance.** On one thread, the rounds cost little against `sa_is`
/// (`benchmarks/sequence/parallel_suffix_array_benchmark.cpp`). On 256 MB of random DNA, 49% of the one-thread time
/// is in the passes that run in parallel (Xeon W-3245, Apple Clang, Release, 2026-12-17, load average 16 to 50), so
/// the speed-up is capped at about 1.9x until the rest runs in parallel too: level 0's LMS placement, compaction,
/// lengths and naming (about a quarter) and the levels below (about a quarter). Core has no threads; ts-moveables
/// benchmarks it against libsais with OpenMP at 256 MB and 1 GB.
///
/// **Tests and demos.** `tests/sequence/parallel_suffix_array_test.cpp`,
/// `demos/sequence/parallel_suffix_array_demo.cpp`.
///
/// **Dependencies.** `<algorithm>`, `<concepts>`, `<cstddef>`, `<span>`, `bits/marks.hpp`, `bits/prefetch.hpp`,
/// `result.hpp`, `sequence/suffix_array.hpp`.
///
/// **Known issues.** Written from the papers and from first principles, not from libsais's code. The levels below
/// the first and the passes between the scans (LMS placement, compaction, naming) are sequential: Amdahl's next
/// targets.
///
/// **Status.** Experimental, new in 0.41.0.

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
        template <std::size_t D, bits::word Index, typename Run>
        struct block_scans {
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

            // Calls f(lo, hi) for slices of the alphabet, a block each.
            template <typename F>
            constexpr void by_symbol(F f) const noexcept
            {
                const std::size_t slice = std::max<std::size_t>(1, blocks_of(sigma, blocks));
                (*run)(blocks_of(sigma, slice), [&](std::size_t s) { f(s * slice, std::min(sigma, (s + 1) * slice)); });
            }

            template <typename V>
            constexpr void count(const V& t, std::size_t n, counters<Index> c) const noexcept
            {
                const std::size_t part = std::max<std::size_t>(1, blocks_of(n, blocks));
                const std::size_t k = blocks_of(n, part);
                (*run)(k, [&](std::size_t b) {
                    const std::span<Index> r = row(b);
                    std::ranges::fill(r, Index{0});
                    for (std::size_t i = b * part, e = std::min(n, i + part); i < e; ++i)
                        ++r[at(t, i)];
                });
                by_symbol([&](std::size_t lo, std::size_t hi) {
                    for (std::size_t x = lo; x < hi; ++x) {
                        Index s = 0;
                        for (std::size_t b = 0; b < k; ++b)
                            s = static_cast<Index>(s + rows[b * sigma + x]);
                        c[x] = s;
                    }
                });
            }

            template <typename V, typename Gather>
            constexpr void gather(const V& t, std::span<Index> sa, std::size_t first, std::size_t last,
                                  Gather one) const noexcept
            {
                (*run)(blocks_of(last - first, block), [&](std::size_t b) {
                    const std::size_t lo = first + b * block;
                    const std::size_t hi = std::min(last, lo + block);
                    for (std::size_t j = lo; j < hi; ++j) {
                        if (j + D < hi) {
                            const Index ahead = bits::without_mark(sa[j + D]);
                            if (ahead != 0 && sa[j + D] != empty_v<Index>)
                                prefetch_symbol(t, static_cast<std::size_t>(ahead) - 1);
                        }
                        const induced<Index> it = one(t, sa[j]);
                        sym[j - first] = it.symbol;
                        val[j - first] = it.value;
                    }
                });
            }

            // Steps 2 and 3: positions for every gathered suffix; returns the cut, the first position (L, from the
            // left) or one past the last (S, from the right) that the round induces into itself.
            template <bool Left, typename Heads>
            [[nodiscard]] constexpr std::size_t offsets(std::size_t first, std::size_t last, Heads heads) const noexcept
            {
                const std::size_t k = blocks_of(last - first, block);
                (*run)(k, [&](std::size_t b) {
                    const std::span<Index> r = row(b);
                    std::ranges::fill(r, Index{0});
                    for (std::size_t j = first + b * block, e = std::min(last, j + block); j < e; ++j)
                        if (val[j - first] != empty_v<Index>)
                            ++r[sym[j - first]];
                });
                by_symbol([&](std::size_t lo, std::size_t hi) {
                    for (std::size_t x = lo; x < hi; ++x) {
                        Index s = heads[x];
                        for (std::size_t i = 0; i < k; ++i) {
                            const std::size_t b = Left ? i : k - 1 - i;
                            const Index c = rows[b * sigma + x];
                            rows[b * sigma + x] = s;
                            s = Left ? static_cast<Index>(s + c) : static_cast<Index>(s - c);
                        }
                    }
                });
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

            // Step 4 for [lo, hi) of the round, clearing the marks the S scan read.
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
                    by_symbol([&](std::size_t lo, std::size_t hi) {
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

            template <bool Left, typename V, typename Heads>
            constexpr void scan(const V& t, std::span<Index> sa, Heads heads) const noexcept
            {
                const std::size_t n = sa.size();
                const std::size_t full = blocks * block;
                std::size_t round = full;
                std::size_t done = 0; // entries scanned, from the left (L) or the right (S)
                while (done < n) {
                    const std::size_t len = std::min(round, n - done);
                    const std::size_t first = Left ? done : n - done - len;
                    const std::size_t last = first + len;
                    if (len <= block) {
                        if constexpr (Left)
                            scan_l<D>(t, sa, first, last, heads);
                        else
                            scan_s<D>(t, sa, first, last, heads);
                        done += len;
                        round = std::min(full, 2 * block);
                        continue;
                    }
                    if constexpr (Left)
                        gather(t, sa, first, last, [](const V& tt, Index v) { return gather_one_l(tt, v); });
                    else
                        gather(t, sa, first, last, [](const V& tt, Index v) { return gather_one_s(tt, v); });
                    const std::size_t cut = offsets<Left>(first, last, heads);
                    const std::size_t kept = Left ? cut - first : last - cut;
                    if (kept < block) { // too little to commit: shrink, and scan a block in order
                        round = std::max(block, round / 2);
                        const std::size_t lo = Left ? first : last - block;
                        if constexpr (Left)
                            scan_l<D>(t, sa, lo, lo + block, heads);
                        else
                            scan_s<D>(t, sa, lo, lo + block, heads);
                        done += block;
                        continue;
                    }
                    place<Left>(sa, first, Left ? first : cut, Left ? cut : last);
                    advance<Left>(t, first, last, cut, heads);
                    done += kept;
                    round = kept == len ? std::min(full, 2 * round) : std::max(block, round / 2);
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
        const detail::sais::block_scans<PrefetchDistance, Index, std::remove_reference_t<Run>> sc{
            &run,          scratch.first(r),  scratch.subspan(r, r), scratch.subspan(2 * r, layout.blocks * sigma),
            scratch.subspan(2 * r + layout.blocks * sigma, layout.blocks), layout.blocks, layout.block, sigma};
        return detail::sais::sa_is<PrefetchDistance>(symbols(text), sigma, sa, work, sc);
    }

} // namespace snicholls::sequence

#endif // snicholls_core_sequence_parallel_suffix_array_hpp
