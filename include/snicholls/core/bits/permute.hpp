//
//  permute.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief Words as sets and as combinations: `bits::set_bits`, `subsets`, `gray_subsets`, `combinations`, `next_combination`, rank and unrank.
/// \ingroup core
///
/// **Overview.** A word is a set of small integers, and a word of `n` bits with `k` of them set is one way of
/// choosing `k` things from `n`. This header walks those sets and numbers them, each as a range for a range-`for`
/// that is also a constant expression:
///
/// - `set_bits(x)`: the positions of the set bits, lowest first.
/// - `subsets(m)`: every subset of a mask in ascending order; `next_subset` is one step. `gray_subsets(m)`: the same
///   subsets in Gray-code order, each differing from the one before in a single element, for work that is cheaper
///   to update than to redo.
/// - `combinations<T>(n, k)`: every word of `n` bits with `k` set, in ascending order (which is lexicographic
///   order); `next_combination` and `previous_combination` are one step (Gosper's hack).
/// - Enumerative coding (Cover, 1973): a word is named by its length, its weight (the number of ones) and its place
///   among the words of that weight. `combination_rank` is that place and `combination_unrank` the word at a place
///   (the combinatorial number system); `type_class_size(n, k)` is how many there are, and `sum_over_type_class`
///   adds a function over all of them.
///
/// \snippet bits/permute_demo.cpp walk
///
/// \snippet bits/permute_demo.cpp rank
///
/// Sources: "Bit Twiddling Hacks" for the next bit permutation; Knuth, The Art of Computer Programming, Volume 4A,
/// section 7.1.3 for a word as a set, the next subset of a mask and Gray-code order; T. M. Cover, "Enumerative
/// source encoding", IEEE Transactions on Information Theory 19 (1973), for rank and unrank.
///
/// **Relationships.** `bits/bits.hpp`; `combinatorics/subsets.hpp`, whose `checked_binomial` counts a type class
/// and whose `for_each_combination` gives the chosen positions as an array instead of a word; `game/coalition.hpp`
/// (the same walks named for players and coalitions); `bits/paths.hpp` (paths with a given number of up steps are
/// `combinations`). Group: \ref core.
///
/// **Guarantees.** `constexpr`, `noexcept`, no allocation. A step of any range is O(1). `combination_rank` is one
/// binomial coefficient for each set bit; `combination_unrank` at most one for each position of the word. Every
/// iterator is a `std::forward_iterator` and each range ends at `std::default_sentinel`.
///
/// **Errors.** None. `next_combination` and `previous_combination` return zero when there is no such word;
/// `type_class_size` returns `std::nullopt` when the count does not fit 64 bits (it always fits for `n` up to 67).
///
/// **Performance.** Not benchmarked.
///
/// **Tests and demos.** `tests/bits/permute_test.cpp`, `demos/bits/permute_demo.cpp`.
///
/// **Dependencies.** `bits/bits.hpp`, `combinatorics/subsets.hpp`; `<cstddef>`, `<cstdint>`, `<iterator>`,
/// `<optional>`, `<type_traits>`.
///
/// **Known issues.** `subsets` and `gray_subsets` of a mask with 64 set bits never end in practice.
///
/// **Status.** Experimental; new, not yet released.

#ifndef snicholls_core_bits_permute_hpp
#define snicholls_core_bits_permute_hpp

#include <snicholls/core/bits/bits.hpp>
#include <snicholls/core/combinatorics/subsets.hpp>

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <type_traits>

namespace snicholls::bits {

    // ---- the set bits of a word -------------------------------------------------------------------------------------

    /// \brief The positions of the set bits of a word, lowest first: `for (bit_index i : set_bits(x))`.
    /// \ingroup core
    /// \tparam T A word.
    template <word T>
    class set_bits {
    public:
        /// \brief Walks the set bits.
        class iterator {
        public:
            using value_type = bit_index;             ///< A position.
            using difference_type = std::ptrdiff_t;   ///< As iterators need.
            /// \brief At the end.
            constexpr iterator() noexcept = default;
            /// \brief At the lowest set bit of `rest`.
            /// \param rest The bits still to visit.
            constexpr explicit iterator(T rest) noexcept : rest_(rest) {}
            /// \brief The position of the current bit.
            /// \return The position.
            [[nodiscard]] constexpr bit_index operator*() const noexcept { return lowest_set_index(rest_); }
            /// \brief To the next set bit.
            /// \return This iterator.
            constexpr iterator& operator++() noexcept
            {
                rest_ = clear_lowest_set(rest_);
                return *this;
            }
            /// \brief To the next set bit.
            /// \return The iterator as it was.
            constexpr iterator operator++(int) noexcept
            {
                const iterator was = *this;
                ++*this;
                return was;
            }
            /// \brief Equal when the same bits remain.
            friend constexpr bool operator==(const iterator&, const iterator&) noexcept = default;
            /// \brief Whether no bit remains.
            /// \param i The iterator.
            /// \return `true` at the end.
            friend constexpr bool operator==(const iterator& i, std::default_sentinel_t) noexcept { return i.rest_ == 0; }

        private:
            T rest_{};
        };

        /// \brief The set bits of `x`.
        /// \param x The word.
        constexpr explicit set_bits(T x) noexcept : x_(x) {}
        /// \brief The lowest set bit.
        /// \return An iterator at it.
        [[nodiscard]] constexpr iterator begin() const noexcept { return iterator(x_); }
        /// \brief The end.
        /// \return The sentinel.
        [[nodiscard]] constexpr std::default_sentinel_t end() const noexcept { return {}; }

    private:
        T x_;
    };

    // ---- the subsets of a mask --------------------------------------------------------------------------------------

    /// \brief The subset of `m` after `x` in ascending order; the empty set after `m` itself.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x A subset of `m`.
    /// \param m The mask.
    /// \return The next subset.
    template <word T>
    [[nodiscard]] constexpr T next_subset(T x, mask<T> m) noexcept
    {
        return static_cast<T>(static_cast<T>(x - m.bits) & m.bits);
    }

    /// \brief Every subset of a mask, in ascending order from the empty set to the mask: `for (T s : subsets(m))`.
    /// \ingroup core
    /// \tparam T A word.
    template <word T>
    class subsets {
    public:
        /// \brief Walks the subsets.
        class iterator {
        public:
            using value_type = T;                     ///< A subset.
            using difference_type = std::ptrdiff_t;   ///< As iterators need.
            /// \brief At the end of an empty walk.
            constexpr iterator() noexcept = default;
            /// \brief At the empty subset of `m`.
            /// \param m The mask.
            constexpr explicit iterator(mask<T> m) noexcept : mask_(m.bits) {}
            /// \brief The current subset.
            /// \return The subset.
            [[nodiscard]] constexpr T operator*() const noexcept { return current_; }
            /// \brief To the next subset.
            /// \return This iterator.
            constexpr iterator& operator++() noexcept
            {
                done_ = current_ == mask_;
                current_ = next_subset(current_, mask<T>{mask_});
                return *this;
            }
            /// \brief To the next subset.
            /// \return The iterator as it was.
            constexpr iterator operator++(int) noexcept
            {
                const iterator was = *this;
                ++*this;
                return was;
            }
            /// \brief Equal at the same place of the same walk.
            friend constexpr bool operator==(const iterator&, const iterator&) noexcept = default;
            /// \brief Whether every subset has been visited.
            /// \param i The iterator.
            /// \return `true` at the end.
            friend constexpr bool operator==(const iterator& i, std::default_sentinel_t) noexcept { return i.done_; }

        private:
            T mask_{};
            T current_{};
            bool done_{false};
        };

        /// \brief The subsets of `m`.
        /// \param m The mask.
        constexpr explicit subsets(mask<T> m) noexcept : mask_(m) {}
        /// \brief The empty subset.
        /// \return An iterator at it.
        [[nodiscard]] constexpr iterator begin() const noexcept { return iterator(mask_); }
        /// \brief The end.
        /// \return The sentinel.
        [[nodiscard]] constexpr std::default_sentinel_t end() const noexcept { return {}; }

    private:
        mask<T> mask_;
    };

    /// \brief One step of `gray_subsets`: a subset, and the single element by which it differs from the one before.
    /// \ingroup core
    /// \tparam T A word.
    template <word T>
    struct gray_step {
        T subset{};    ///< The subset.
        T changed{};   ///< The element added or removed to reach it, as one set bit; zero for the first, empty, subset.
        /// \brief Equal when both members are.
        friend constexpr bool operator==(const gray_step&, const gray_step&) noexcept = default;
    };

    /// \brief Every subset of a mask in Gray-code order: each differs from the one before in one element.
    ///
    /// The first is the empty set. `for (auto [subset, changed] : gray_subsets(m))`: the element was added if
    /// `subset & changed` is not zero, removed otherwise.
    /// \ingroup core
    /// \tparam T A word.
    template <word T>
    class gray_subsets {
    public:
        /// \brief Walks the subsets.
        class iterator {
        public:
            using value_type = gray_step<T>;          ///< A step.
            using difference_type = std::ptrdiff_t;   ///< As iterators need.
            /// \brief At the end of an empty walk.
            constexpr iterator() noexcept = default;
            /// \brief At the empty subset of `m`.
            /// \param m The mask.
            constexpr explicit iterator(mask<T> m) noexcept : mask_(m.bits) {}
            /// \brief The current step.
            /// \return The subset and what changed.
            [[nodiscard]] constexpr gray_step<T> operator*() const noexcept { return step_; }
            /// \brief To the next subset.
            /// \return This iterator.
            constexpr iterator& operator++() noexcept
            {
                // counter_ counts within the mask; the element that changes is its ruler function, as in the Gray code
                counter_ = next_subset(counter_, mask<T>{mask_});
                done_ = counter_ == 0;
                step_.changed = lowest_set(counter_);
                step_.subset = static_cast<T>(step_.subset ^ step_.changed);
                return *this;
            }
            /// \brief To the next subset.
            /// \return The iterator as it was.
            constexpr iterator operator++(int) noexcept
            {
                const iterator was = *this;
                ++*this;
                return was;
            }
            /// \brief Equal at the same place of the same walk.
            friend constexpr bool operator==(const iterator&, const iterator&) noexcept = default;
            /// \brief Whether every subset has been visited.
            /// \param i The iterator.
            /// \return `true` at the end.
            friend constexpr bool operator==(const iterator& i, std::default_sentinel_t) noexcept { return i.done_; }

        private:
            T mask_{};
            T counter_{};
            gray_step<T> step_{};
            bool done_{false};
        };

        /// \brief The subsets of `m`.
        /// \param m The mask.
        constexpr explicit gray_subsets(mask<T> m) noexcept : mask_(m) {}
        /// \brief The empty subset.
        /// \return An iterator at it.
        [[nodiscard]] constexpr iterator begin() const noexcept { return iterator(mask_); }
        /// \brief The end.
        /// \return The sentinel.
        [[nodiscard]] constexpr std::default_sentinel_t end() const noexcept { return {}; }

    private:
        mask<T> mask_;
    };

    // ---- words with a given number of set bits ----------------------------------------------------------------------

    /// \brief The next larger word with as many set bits as `x` (Gosper's hack).
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return The next word; zero when `x` is zero or already the largest such word of `T`.
    template <word T>
    [[nodiscard]] constexpr T next_combination(T x) noexcept
    {
        // Move the top bit of the lowest run of ones up one place, and the rest of that run to the bottom
        const T ripple = static_cast<T>(x + lowest_set(x));
        return ripple == 0 ? T{0} : static_cast<T>(ripple | shift_right(static_cast<T>(x ^ ripple), trailing_zeros(x) + 2));
    }

    /// \brief The next smaller word with as many set bits as `x`.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return The previous word; zero when `x` is already the smallest such word.
    template <word T>
    [[nodiscard]] constexpr T previous_combination(T x) noexcept
    {
        // Among words of one weight, complementing reverses the order
        const T next = next_combination(static_cast<T>(~x));
        return next == 0 ? T{0} : static_cast<T>(~next);
    }

    /// \brief Every word of `n` bits with exactly `k` set, in ascending order: `for (T w : combinations<T>(n, k))`.
    ///
    /// Ascending order of the words is lexicographic order of the bit strings read from the top bit.
    /// \ingroup core
    /// \tparam T A word.
    template <word T>
    class combinations {
    public:
        /// \brief Walks the words.
        class iterator {
        public:
            using value_type = T;                     ///< A word.
            using difference_type = std::ptrdiff_t;   ///< As iterators need.
            /// \brief At the end of an empty walk.
            constexpr iterator() noexcept = default;
            /// \brief At `first`, to stop after `last`.
            /// \param first The smallest word.
            /// \param last  The largest word.
            /// \param done  Whether the walk is empty.
            constexpr iterator(T first, T last, bool done) noexcept : current_(first), last_(last), done_(done) {}
            /// \brief The current word.
            /// \return The word.
            [[nodiscard]] constexpr T operator*() const noexcept { return current_; }
            /// \brief To the next word.
            /// \return This iterator.
            constexpr iterator& operator++() noexcept
            {
                done_ = current_ == last_;
                current_ = next_combination(current_);
                return *this;
            }
            /// \brief To the next word.
            /// \return The iterator as it was.
            constexpr iterator operator++(int) noexcept
            {
                const iterator was = *this;
                ++*this;
                return was;
            }
            /// \brief Equal at the same place of the same walk.
            friend constexpr bool operator==(const iterator&, const iterator&) noexcept = default;
            /// \brief Whether every word has been visited.
            /// \param i The iterator.
            /// \return `true` at the end.
            friend constexpr bool operator==(const iterator& i, std::default_sentinel_t) noexcept { return i.done_; }

        private:
            T current_{};
            T last_{};
            bool done_{true};
        };

        /// \brief The words of `n` bits with `k` set.
        /// \param n The length, 0 to the width of `T`.
        /// \param k The weight; the range is empty when `k > n`.
        constexpr combinations(unsigned n, unsigned k) noexcept : n_(n), k_(k) {}
        /// \brief The smallest word: the lowest `k` bits.
        /// \return An iterator at it.
        [[nodiscard]] constexpr iterator begin() const noexcept
        {
            const T first = low_mask<T>(k_).bits;
            return k_ > n_ ? iterator() : iterator(first, shift_left(first, n_ - k_), false);
        }
        /// \brief The end.
        /// \return The sentinel.
        [[nodiscard]] constexpr std::default_sentinel_t end() const noexcept { return {}; }

    private:
        unsigned n_;
        unsigned k_;
    };

    // ---- enumerative coding -----------------------------------------------------------------------------------------

    /// \brief The number of words of `n` bits with `k` set: the binomial coefficient C(n, k) (`checked_binomial`).
    /// \ingroup core
    /// \param n The length.
    /// \param k The weight.
    /// \return The count; zero when `k > n`; `std::nullopt` when it does not fit 64 bits.
    [[nodiscard]] constexpr std::optional<std::uint64_t> type_class_size(unsigned n, unsigned k) noexcept
    {
        return snicholls::checked_binomial(n, k);
    }

    /// \brief The place of `x` among the words with as many set bits, in ascending order, counted from 0.
    ///
    /// The place does not depend on the length the word is taken to have: the words of weight `k` and `n` bits are
    /// the first C(n, k) of those of weight `k` and any greater length.
    /// \ingroup core
    /// \tparam T A word.
    /// \param x The word.
    /// \return Its rank, below C(width, popcount).
    template <word T>
    [[nodiscard]] constexpr std::uint64_t combination_rank(T x) noexcept
    {
        // The combinatorial number system: the j-th set bit (from 1), at position p, has C(p, j) words below it
        std::uint64_t rank = 0;
        std::uint64_t j = 1;
        for (const bit_index p : set_bits<T>(x))
            rank += snicholls::checked_binomial(p.value, j++).value_or(0);
        return rank;
    }

    /// \brief The word with `k` set bits at place `rank` in ascending order. The inverse of `combination_rank`.
    /// \ingroup core
    /// \tparam T A word.
    /// \param rank The place, counted from 0.
    /// \param k    The weight, at most the width of `T`.
    /// \pre `rank < C(width, k)`.
    /// \return The word.
    template <word T>
    [[nodiscard]] constexpr T combination_unrank(std::uint64_t rank, unsigned k) noexcept
    {
        // The highest set bit is the largest p with C(p, k) <= rank; take it off and go on with one bit fewer
        T x = 0;
        unsigned p = width_v<T>;
        for (unsigned j = k; j != 0; --j) {
            std::uint64_t below = 0;
            do {
                --p;
                below = snicholls::checked_binomial(p, j).value_or(~std::uint64_t{0});
            } while (below > rank && p >= j);
            x = set(x, bit_index{p});
            rank -= below;
        }
        return x;
    }

    /// \brief Call `f(word)` for every word of `n` bits with `k` set, in ascending order.
    /// \ingroup core
    /// \tparam T A word, named by the caller.
    /// \tparam F The callable's type.
    /// \param n The length, 0 to the width of `T`.
    /// \param k The weight.
    /// \param f Called as `f(T)`.
    template <word T, typename F>
    constexpr void for_each_in_type_class(unsigned n, unsigned k, F&& f) noexcept(noexcept(f(T{})))
    {
        for (const T w : combinations<T>(n, k))
            f(w);
    }

    /// \brief The sum of `f(word)` over every word of `n` bits with `k` set.
    /// \ingroup core
    /// \tparam T A word, named by the caller.
    /// \tparam F The callable's type.
    /// \param n The length, 0 to the width of `T`.
    /// \param k The weight.
    /// \param f Called as `f(T)`; its results are added with `+=`, starting from a value-initialised one.
    /// \return The sum; value-initialised when the class is empty.
    template <word T, typename F>
    [[nodiscard]] constexpr auto sum_over_type_class(unsigned n, unsigned k, F&& f) noexcept(noexcept(f(T{})))
    {
        std::remove_cvref_t<std::invoke_result_t<F&, T>> total{};
        for (const T w : combinations<T>(n, k))
            total += f(w);
        return total;
    }

} // namespace snicholls::bits

#endif /* snicholls_core_bits_permute_hpp */
