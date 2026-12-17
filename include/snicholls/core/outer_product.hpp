//
//  outer_product.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::outer_product(a, b, ...)`: every combination of run-time ranges as a lazy view, filtered by a
/// test, and totalled along any axes with the caller's exact arithmetic.
/// \ingroup core
///
/// **Overview.** A report whose axes are data, such as balances = asset × holder × chain read from a configuration
/// file, is an outer product of run-time ranges. Most of its cells are meaningless (the asset is not deployed on that
/// chain), and what is shown are its totals: per row, per column, per group of rows, overall. This header gives the
/// three pieces and nothing more:
///
/// - `outer_product(r...)`: a lazy view of every combination. Each element is a `std::tuple` of references, one per
///   range, the first range varying slowest (the order of `meta::outer_product_t`). Any number of axes, each any
///   container or view that can be walked twice (`outer_product_range`: `std::vector<std::string>` ×
///   `std::array<std::string_view, 4>` × `std::list<int>` × `std::set<char>`, a `std::map`, a C array), in any mix of
///   element types. It has `size()`, the per-axis `extents()` and the two index maps `flat_index` / `multi_index`;
///   random access by flat index (`p[i]`, `p.at({i, j, ...})`) when every axis is random-access. Its iterators carry
///   their position: `it.index()` is the multi-index and `it.flat()` the flat one.
/// - The cell is the caller's choice. `outer_product` gives the tuple of references; `outer_product_as<T>` a
///   `T{a, b, ...}` (a struct of the caller's, `std::pair<...>`); `outer_product_as<C>` for a template `C` a
///   `C<value types...>{a, b, ...}` (`std::tuple`, `std::pair`, a `container<Ts...>` of the caller's); and
///   `outer_product_with(f, r...)` whatever `f(a, b, ...)` returns, the run-time `meta::outer_with_t`. Whatever the
///   cell, `it.elements()` is still the tuple of references, and a test or a value function may take either the
///   elements spread (`f(a, b, ...)`, tried first) or the cell (`f(cell)`).
/// - `p.where(pred)`: the sparse product, only the cells where `pred(a, b, ...)` (or `pred(cell)`) holds. It is a lazy filter: the dense
///   product is never stored.
/// - `marginal<Keep...>(cells, value, init, op)`: folds `value(a, b, ...)` of every cell into a `marginal_table`
///   indexed by the axes `Keep...`, totalling the others away. `marginal<>` is the grand total; `marginal<0, 2>` keeps
///   axes 0 and 2. The value type and the fold are the caller's, so one view can be folded twice with different
///   types (token amounts within an asset, US dollars across assets). Without `init`, each cell is seeded by its first
///   value and the table holds `std::optional`: empty means "no cell", distinct from zero, and an amount whose zero
///   needs a parameter (an asset's scale) needs no zero at all.
/// - `grouped_axis<T>` and `group_totals`: an axis made of named groups (stables, gold, native) flattens to its members
///   for the product; `group_totals` turns a table's axis of members into an axis of groups, the subtotals.
///
/// \snippet outer_product_demo.cpp outer_product
///
/// \snippet outer_product_demo.cpp cells
///
/// Use it for products of a few to a few hundred thousand cells built at run time. For types, use
/// `meta::outer_product_t`; for ranges walked together rather than crossed, `zip`.
///
/// **Relationships.** `meta/type_list.hpp` (`outer_product_t`, the same order over types), `zip.hpp`, `result.hpp`
/// (a fold that returns `result<V, E>` stops at the first error and the whole call returns `result<table, E>`),
/// `money/money.hpp` (`add` is such a fold). Group: \ref core.
///
/// **Guarantees.** `constexpr` throughout. The views allocate nothing; a range passed as an lvalue is referred to and
/// must outlive the view, one passed as an rvalue is moved into it (`std::views::all`). The product view is a
/// `forward_range` and `sized_range`; the filtered view a `forward_range`. A step advances one iterator per axis, an
/// odometer, so no axis needs random access. `marginal` and `group_totals` allocate the
/// table once (`std::bad_alloc`) and otherwise throw only what `value` and `op` throw; they visit each cell of their
/// input once, so O(cells) applications of `value` and `op`, plus one `pred` per dense cell when filtered.
///
/// **Errors.** An out-of-range index is a precondition violation (`assert`). A fold returning `result<V, E>` that
/// fails ends the fold: the call returns that error.
///
/// **Performance.** Not benchmarked: it is a report-building view. A step costs an odometer increment (amortised O(1))
/// and a tuple of references.
///
/// **Implementations.** `outer_product`, `outer_product_as<T>`, `outer_product_as<C>` and `outer_product_with` all
/// return a `basic_outer_product_view<Make, Views...>` and differ only in `Make`, the cell maker; a tuple of references
/// costs nothing, a cell by value copies what it holds.
///
/// **Tests and demos.** `tests/outer_product_test.cpp`, `demos/outer_product_demo.cpp`.
///
/// **Dependencies.** `<array>`, `<cassert>`, `<cstddef>`, `<functional>`, `<iterator>`, `<optional>`, `<ranges>`,
/// `<span>`, `<string>`, `<tuple>`, `<type_traits>`, `<utility>`, `<vector>`, and core's `result.hpp`. `<ranges>`
/// is heavier than it looks.
///
/// **Known issues.** Every axis must be iterable as `const`: a `std::views::filter` over a container is not, so
/// copy it into a container first. A single-pass range (an input stream) cannot be an axis: each axis is walked once
/// per combination of the axes before it. The product view has no reverse iteration. `Keep...` are compile-time axis
/// numbers, strictly increasing.
///
/// **Status.** Experimental; new in 0.45.0.

#ifndef snicholls_core_outer_product_hpp
#define snicholls_core_outer_product_hpp

#include <snicholls/core/result.hpp>

#include <array>
#include <cassert>
#include <cstddef>
#include <functional>
#include <iterator>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace snicholls {

    /// \brief A range `outer_product` accepts: any range that can be walked more than once, also as `const`.
    /// `std::vector`, `std::array`, `std::deque`, `std::list`, `std::forward_list`, `std::set`, `std::map`, a C
    /// array, `std::span`, `std::string_view`, `std::views::iota`, in any mix of element types.
    /// \ingroup core
    /// \tparam R The range.
    template <typename R>
    concept outer_product_range = std::ranges::viewable_range<R> && std::ranges::forward_range<const std::views::all_t<R>>;

    namespace detail::outer {
        /// Row-major strides: the last axis is contiguous.
        template <std::size_t N>
        constexpr std::size_t flat(const std::array<std::size_t, N>& ext, const std::array<std::size_t, N>& i) noexcept
        {
            std::size_t f = 0;
            for (std::size_t a = 0; a < N; ++a) {
                assert(i[a] < ext[a]);
                f = f * ext[a] + i[a];
            }
            return f;
        }

        template <std::size_t N>
        constexpr std::array<std::size_t, N> multi(const std::array<std::size_t, N>& ext, std::size_t f) noexcept
        {
            std::array<std::size_t, N> i{};
            for (std::size_t a = N; a-- > 0;) {
                if (ext[a] == 0)
                    return {};   // an empty product: only its end, at 0
                i[a] = f % ext[a];
                f /= ext[a];
            }
            return i;
        }

        template <std::size_t N>
        constexpr std::size_t product(const std::array<std::size_t, N>& ext) noexcept
        {
            std::size_t n = 1;
            for (auto e : ext)
                n *= e;
            return n;
        }

        template <std::size_t... Keep>
        constexpr bool increasing() noexcept
        {
            constexpr std::array<std::size_t, sizeof...(Keep)> k{Keep...};
            for (std::size_t a = 1; a < k.size(); ++a)
                if (k[a] <= k[a - 1])
                    return false;
            return true;
        }
    } // namespace detail::outer

    /// \brief The table `marginal` and `group_totals` return: one cell per combination of the kept axes, row-major.
    /// \ingroup core
    /// \tparam T    The cell type: the fold's value type, or `std::optional` of it when seeded by the first value.
    /// \tparam Rank The number of kept axes; 0 for a grand total, one cell at `{}`.
    template <typename T, std::size_t Rank>
    class marginal_table {
    public:
        /// \brief A cell's position, one index per kept axis.
        using index_type = std::array<std::size_t, Rank>;
        /// \brief The number of axes.
        static constexpr std::size_t rank = Rank;

        /// \brief A table of extents 0: no cells, or one default `T` when `Rank` is 0.
        constexpr marginal_table() : cells_(detail::outer::product(extents_)) {}

        /// \brief A table of the given extents, every cell `fill`.
        /// \param extents The kept axes' sizes.
        /// \param fill    The initial cell.
        /// \throws std::bad_alloc, and what copying `T` throws.
        constexpr marginal_table(const index_type& extents, const T& fill)
            : extents_(extents), cells_(detail::outer::product(extents), fill)
        {
        }

        /// \brief The kept axes' sizes.
        /// \return The extents.
        [[nodiscard]] constexpr const index_type& extents() const noexcept { return extents_; }
        /// \brief The number of cells.
        /// \return The product of the extents.
        [[nodiscard]] constexpr std::size_t size() const noexcept { return cells_.size(); }
        /// \brief The cell at `i`. \pre each `i[a] < extents()[a]`.
        /// \param i The position.
        /// \return The cell.
        [[nodiscard]] constexpr T& operator[](const index_type& i) noexcept { return cells_[detail::outer::flat(extents_, i)]; }
        /// \brief The cell at `i`. \pre each `i[a] < extents()[a]`.
        /// \param i The position.
        /// \return The cell.
        [[nodiscard]] constexpr const T& operator[](const index_type& i) const noexcept
        {
            return cells_[detail::outer::flat(extents_, i)];
        }
        /// \brief Every cell, row-major (the last kept axis contiguous).
        /// \return The cells.
        [[nodiscard]] constexpr std::span<T> cells() noexcept { return cells_; }
        /// \brief Every cell, row-major.
        /// \return The cells.
        [[nodiscard]] constexpr std::span<const T> cells() const noexcept { return cells_; }

    private:
        index_type extents_{};
        std::vector<T> cells_;
    };

    namespace detail::outer {
        // A callable held by a view. Views must be assignable, and a lambda with captures is not, so assignment
        // re-constructs it in place (the standard library's movable-box, in brief).
        template <typename F>
        class box {
        public:
            constexpr box() = default;
            constexpr explicit box(F f) : f_(std::move(f)) {}
            constexpr box(const box&) = default;
            constexpr box(box&&) = default;
            constexpr box& operator=(const box& o)
            {
                if (this != &o) {
                    if (o.f_)
                        f_.emplace(*o.f_);
                    else
                        f_.reset();
                }
                return *this;
            }
            constexpr box& operator=(box&& o) noexcept(std::is_nothrow_move_constructible_v<F>)
            {
                if (this != &o) {
                    if (o.f_)
                        f_.emplace(std::move(*o.f_));
                    else
                        f_.reset();
                }
                return *this;
            }
            constexpr const F& operator*() const noexcept { return *f_; }

        private:
            std::optional<F> f_;
        };

        // The cell makers: the tuple of references itself, f(a, b, ...), T{a, b, ...}.
        struct elements {
            template <typename Tuple>
            constexpr Tuple operator()(Tuple t) const noexcept(std::is_nothrow_move_constructible_v<Tuple>)
            {
                return t;
            }
        };
        template <typename F>
        struct spread {
            F f;
            template <typename Tuple>
            constexpr decltype(auto) operator()(const Tuple& t) const
            {
                return std::apply(f, t);
            }
        };
        template <typename T>
        struct construct {
            template <typename Tuple>
            constexpr T operator()(const Tuple& t) const
            {
                return std::apply([](auto&&... x) { return T{std::forward<decltype(x)>(x)...}; }, t);
            }
        };

        // Whether f takes the cell's elements spread, f(a, b, ...).
        template <typename F, typename Tuple>
        struct spreads : std::false_type {};
        template <typename F, typename... Ts>
        struct spreads<F, std::tuple<Ts...>> : std::bool_constant<std::is_invocable_v<F&, Ts...>> {};

        // A test or a value of a cell: f(a, b, ...) when f takes the elements, otherwise f(cell).
        template <typename F, typename It>
            requires spreads<F, std::remove_cvref_t<decltype(std::declval<const It&>().elements())>>::value
        constexpr decltype(auto) call(F& f, const It& it)
        {
            return std::apply(f, it.elements());
        }
        template <typename F, typename It>
            requires(!spreads<F, std::remove_cvref_t<decltype(std::declval<const It&>().elements())>>::value &&
                     std::is_invocable_v<F&, decltype(*std::declval<const It&>())>)
        constexpr decltype(auto) call(F& f, const It& it)
        {
            return std::invoke(f, *it);
        }
    } // namespace detail::outer

    template <typename Cells, typename Pred>
    class filtered_product;

    /// \brief The view the `outer_product` functions return: every combination of its views, the first varying
    /// slowest, each made into a cell by `Make`.
    /// \ingroup core
    /// \tparam Make  Makes a cell from the tuple of references: the tuple itself for `outer_product`.
    /// \tparam Views The views; at least one, each a forward range as `const`.
    template <typename Make, std::ranges::view... Views>
        requires(sizeof...(Views) > 0 && (std::ranges::forward_range<const Views> && ...))
    class basic_outer_product_view : public std::ranges::view_interface<basic_outer_product_view<Make, Views...>> {
    public:
        /// \brief The number of axes.
        static constexpr std::size_t rank = sizeof...(Views);
        /// \brief A cell's position, one index per axis.
        using index_type = std::array<std::size_t, rank>;
        /// \brief The elements of a cell: a tuple of references into the ranges, one per axis.
        using elements_type = std::tuple<std::ranges::range_reference_t<const Views>...>;
        /// \brief A cell, as `Make` returns it: `elements_type` for `outer_product`.
        using reference = std::invoke_result_t<const Make&, elements_type>;
        /// \brief Whether every axis is random-access, so that `at` and `operator[]` exist.
        static constexpr bool random_access = (std::ranges::random_access_range<const Views> && ...);

        /// \brief The iterator: forward, carrying its multi-index and flat index.
        class iterator {
        public:
            /// \brief Forward.
            using iterator_concept = std::forward_iterator_tag;
            /// \brief Input: a dereference yields the cell by value.
            using iterator_category = std::input_iterator_tag;
            /// \brief The cell's type.
            using value_type = std::remove_cvref_t<reference>;
            /// \brief A signed count.
            using difference_type = std::ptrdiff_t;

            /// \brief A singular iterator.
            constexpr iterator() = default;
            /// \brief The first cell of `*v`, or its end. The view's `begin` and `end` call this; it is public because
            /// MSVC refuses the view's friendship here in constant evaluation.
            /// \param v The view, which must outlive the iterator.
            /// \param at_end Whether to stand at the end rather than the first cell.
            constexpr iterator(const basic_outer_product_view* v, bool at_end)
                : view_(v), its_(std::apply([](const auto&... r) { return iterators(std::ranges::begin(r)...); }, v->views_)),
                  flat_(at_end ? v->size() : 0)
            {
            }

            /// \brief The current cell.
            /// \return The cell `Make` makes of the elements.
            [[nodiscard]] constexpr reference operator*() const { return std::invoke(*view_->make_, elements()); }
            /// \brief The current cell's elements, whatever the cell's type.
            /// \return A tuple of references, one per range.
            [[nodiscard]] constexpr elements_type elements() const
            {
                return std::apply([](const auto&... it) { return elements_type(*it...); }, its_);
            }
            /// \brief The current cell's multi-index.
            /// \return The index.
            [[nodiscard]] constexpr const index_type& index() const noexcept { return index_; }
            /// \brief The current cell's flat index.
            /// \return The index.
            [[nodiscard]] constexpr std::size_t flat() const noexcept { return flat_; }

            /// \brief Advance one cell: the last axis fastest.
            /// \return `*this`.
            constexpr iterator& operator++()
            {
                ++flat_;
                step<rank - 1>();
                return *this;
            }
            /// \brief Advance one cell.
            /// \return The iterator before.
            constexpr iterator operator++(int)
            {
                auto old = *this;
                ++*this;
                return old;
            }
            /// \brief Same position.
            friend constexpr bool operator==(const iterator& a, const iterator& b) noexcept { return a.flat_ == b.flat_; }

        private:
            friend class basic_outer_product_view;
            using iterators = std::tuple<std::ranges::iterator_t<const Views>...>;
            // The odometer: advance axis A; when it wraps, rewind it and carry into A - 1. Axis 0 never wraps: it
            // runs to its end, which is the product's end.
            template <std::size_t A>
            constexpr void step()
            {
                ++std::get<A>(its_);
                if (++index_[A] < view_->extents_[A])
                    return;
                if constexpr (A > 0) {
                    std::get<A>(its_) = std::ranges::begin(std::get<A>(view_->views_));
                    index_[A] = 0;
                    step<A - 1>();
                }
            }
            const basic_outer_product_view* view_ = nullptr;
            iterators its_{};
            index_type index_{};
            std::size_t flat_ = 0;
        };

        /// \brief An empty product.
        constexpr basic_outer_product_view() = default;

        /// \brief The product of `views`. O(size of each) for an axis that is not sized, to count it once.
        /// \param make  The cell maker.
        /// \param views The axes.
        constexpr explicit basic_outer_product_view(Make make, Views... views)
            : make_(std::move(make)), views_(std::move(views)...),
              extents_(std::apply(
                  [](const auto&... v) { return index_type{static_cast<std::size_t>(std::ranges::distance(v))...}; }, views_))
        {
        }

        /// \brief The axes' sizes.
        /// \return The extents.
        [[nodiscard]] constexpr const index_type& extents() const noexcept { return extents_; }
        /// \brief The number of cells, dense.
        /// \return The product of the extents.
        [[nodiscard]] constexpr std::size_t size() const noexcept { return detail::outer::product(extents_); }
        /// \brief The flat index of a multi-index, row-major. \pre each `i[a] < extents()[a]`.
        /// \param i The multi-index.
        /// \return The flat index.
        [[nodiscard]] constexpr std::size_t flat_index(const index_type& i) const noexcept
        {
            return detail::outer::flat(extents_, i);
        }
        /// \brief The multi-index of a flat index. \pre `f < size()`.
        /// \param f The flat index.
        /// \return The multi-index.
        [[nodiscard]] constexpr index_type multi_index(std::size_t f) const noexcept
        {
            assert(f < size());
            return detail::outer::multi(extents_, f);
        }
        /// \brief The cell at a multi-index, when every axis is random-access. \pre each `i[a] < extents()[a]`.
        /// \param i The multi-index.
        /// \return The cell.
        [[nodiscard]] constexpr reference at(const index_type& i) const
            requires random_access
        {
            return std::invoke(*make_, [&]<std::size_t... A>(std::index_sequence<A...>) {
                return elements_type(std::ranges::begin(std::get<A>(views_))[static_cast<std::ptrdiff_t>(i[A])]...);
            }(std::make_index_sequence<rank>{}));
        }
        /// \brief The cell at a flat index, when every axis is random-access. \pre `f < size()`.
        /// \param f The flat index.
        /// \return The cell.
        [[nodiscard]] constexpr reference operator[](std::size_t f) const
            requires random_access
        {
            return at(multi_index(f));
        }

        /// \brief The first cell.
        /// \return The iterator.
        [[nodiscard]] constexpr iterator begin() const { return iterator(this, false); }
        /// \brief One past the last cell.
        /// \return The iterator.
        [[nodiscard]] constexpr iterator end() const { return iterator(this, true); }

        /// \brief The cells where `pred` holds, lazily: the sparse product. `pred(a, b, ...)` with the elements when
        /// it takes them, otherwise `pred(cell)`.
        /// \param pred The test.
        /// \return The filtered view; it refers to `*this`, which must outlive it.
        template <typename Pred>
        [[nodiscard]] constexpr filtered_product<basic_outer_product_view, Pred> where(Pred pred) const&
        {
            return filtered_product<basic_outer_product_view, Pred>(*this, std::move(pred));
        }

    private:
        detail::outer::box<Make> make_{};
        std::tuple<Views...> views_{};
        index_type extents_{};
    };

    /// \brief The view `outer_product` returns: cells are tuples of references.
    /// \ingroup core
    /// \tparam Views The views.
    template <std::ranges::view... Views>
    using outer_product_view = basic_outer_product_view<detail::outer::elements, Views...>;

    /// \brief The view `basic_outer_product_view::where` returns: the cells of a product where a test holds.
    /// \ingroup core
    /// \tparam Cells The product view.
    /// \tparam Pred  The test: of the elements, or of the cell.
    template <typename Cells, typename Pred>
    class filtered_product : public std::ranges::view_interface<filtered_product<Cells, Pred>> {
    public:
        /// \brief The number of axes.
        static constexpr std::size_t rank = Cells::rank;
        /// \brief A cell's position in the dense product.
        using index_type = typename Cells::index_type;

        /// \brief The iterator: forward, skipping the cells the test rejects.
        class iterator {
            using base = typename Cells::iterator;

        public:
            /// \brief Forward.
            using iterator_concept = std::forward_iterator_tag;
            /// \brief Input: a dereference yields the cell by value.
            using iterator_category = std::input_iterator_tag;
            /// \brief The cell's type.
            using value_type = typename base::value_type;
            /// \brief A signed count.
            using difference_type = std::ptrdiff_t;

            /// \brief A singular iterator.
            constexpr iterator() = default;
            /// \brief The current cell.
            /// \return The cell.
            [[nodiscard]] constexpr typename Cells::reference operator*() const { return *it_; }
            /// \brief The current cell's elements.
            /// \return A tuple of references, one per range.
            [[nodiscard]] constexpr typename Cells::elements_type elements() const { return it_.elements(); }
            /// \brief The current cell's multi-index in the dense product.
            /// \return The index.
            [[nodiscard]] constexpr const index_type& index() const noexcept { return it_.index(); }
            /// \brief The current cell's flat index in the dense product.
            /// \return The index.
            [[nodiscard]] constexpr std::size_t flat() const noexcept { return it_.flat(); }
            /// \brief Advance to the next accepted cell.
            /// \return `*this`.
            constexpr iterator& operator++()
            {
                ++it_;
                settle();
                return *this;
            }
            /// \brief Advance to the next accepted cell.
            /// \return The iterator before.
            constexpr iterator operator++(int)
            {
                auto old = *this;
                ++*this;
                return old;
            }
            /// \brief Same position.
            friend constexpr bool operator==(const iterator& a, const iterator& b) noexcept { return a.it_ == b.it_; }

        private:
            friend class filtered_product;
            constexpr iterator(const filtered_product* f, base it) : f_(f), it_(it) { settle(); }
            constexpr void settle()
            {
                const auto e = f_->cells_->end();
                while (it_ != e && !static_cast<bool>(detail::outer::call(*f_->pred_, it_)))
                    ++it_;
            }
            const filtered_product* f_ = nullptr;
            base it_{};
        };

        /// \brief Nothing.
        constexpr filtered_product() = default;
        /// \brief The cells of `cells` where `pred` holds.
        /// \param cells The product; it must outlive this view.
        /// \param pred  The test.
        constexpr filtered_product(const Cells& cells, Pred pred) : cells_(&cells), pred_(std::move(pred)) {}

        /// \brief The dense product's sizes.
        /// \return The extents.
        [[nodiscard]] constexpr const index_type& extents() const noexcept { return cells_->extents(); }
        /// \brief The first accepted cell. O(cells skipped).
        /// \return The iterator.
        [[nodiscard]] constexpr iterator begin() const { return iterator(this, cells_->begin()); }
        /// \brief One past the last cell.
        /// \return The iterator.
        [[nodiscard]] constexpr iterator end() const { return iterator(this, cells_->end()); }

    private:
        const Cells* cells_ = nullptr;
        // mutable: the test is called through a const view, and a test may keep state of its own (a counter)
        mutable detail::outer::box<Pred> pred_{};
    };

    /// \brief Every combination of `ranges`, lazily: cell `(a, b, ...)` is a `std::tuple` of references, the first
    /// range varying slowest.
    /// \ingroup core
    /// \tparam Ranges Ranges walkable more than once; an lvalue is referred to, an rvalue moved in.
    /// \param ranges The axes.
    /// \return The view.
    template <outer_product_range... Ranges>
        requires(sizeof...(Ranges) > 0)
    [[nodiscard]] constexpr auto outer_product(Ranges&&... ranges)
    {
        return outer_product_view<std::views::all_t<Ranges>...>(detail::outer::elements{},
                                                                std::views::all(std::forward<Ranges>(ranges))...);
    }

    /// \brief Every combination of `ranges`, each cell `f(a, b, ...)`: any type `f` returns. The run-time
    /// `meta::outer_with_t`.
    /// \ingroup core
    /// \tparam F      Called with one element of each range.
    /// \tparam Ranges Ranges walkable more than once.
    /// \param f      The cell maker.
    /// \param ranges The axes.
    /// \return The view.
    template <typename F, outer_product_range... Ranges>
        requires(sizeof...(Ranges) > 0 && std::is_invocable_v<const F&, std::ranges::range_reference_t<const std::views::all_t<Ranges>>...>)
    [[nodiscard]] constexpr auto outer_product_with(F f, Ranges&&... ranges)
    {
        return basic_outer_product_view<detail::outer::spread<F>, std::views::all_t<Ranges>...>(
            detail::outer::spread<F>{std::move(f)}, std::views::all(std::forward<Ranges>(ranges))...);
    }

    /// \brief Every combination of `ranges`, each cell a `T{a, b, ...}`: a struct, `std::pair`, a type of the
    /// caller's.
    /// \ingroup core
    /// \tparam T      The cell type, brace-initialised from one element of each range (no narrowing).
    /// \tparam Ranges Ranges walkable more than once.
    /// \param ranges The axes.
    /// \return The view.
    template <typename T, outer_product_range... Ranges>
        requires(sizeof...(Ranges) > 0)
    [[nodiscard]] constexpr auto outer_product_as(Ranges&&... ranges)
    {
        return basic_outer_product_view<detail::outer::construct<T>, std::views::all_t<Ranges>...>(
            detail::outer::construct<T>{}, std::views::all(std::forward<Ranges>(ranges))...);
    }

    /// \brief Every combination of `ranges`, each cell a `C<value types...>{a, b, ...}`: `std::tuple`, `std::pair`,
    /// `std::variant`'s cousins, a `container<Ts...>` of the caller's. The elements are copied in.
    /// \ingroup core
    /// \tparam C      The cell template, given the ranges' value types.
    /// \tparam Ranges Ranges walkable more than once.
    /// \param ranges The axes.
    /// \return The view.
    template <template <typename...> class C, outer_product_range... Ranges>
        requires(sizeof...(Ranges) > 0)
    [[nodiscard]] constexpr auto outer_product_as(Ranges&&... ranges)
    {
        using T = C<std::ranges::range_value_t<std::views::all_t<Ranges>>...>;
        return outer_product_as<T>(std::forward<Ranges>(ranges)...);
    }

    /// \brief An axis of named groups of members (stables {USDC, USDT}, gold {XAUT}): flattened to its members for
    /// `outer_product`, its groups for `group_totals`.
    /// \ingroup core
    /// \tparam T The member type.
    template <typename T>
    class grouped_axis {
    public:
        /// \brief No groups.
        constexpr grouped_axis() = default;
        /// \brief The groups in order.
        /// \param groups `{name, {members...}}` pairs.
        /// \throws std::bad_alloc.
        constexpr grouped_axis(std::initializer_list<std::pair<std::string, std::vector<T>>> groups)
        {
            for (const auto& [name, members] : groups)
                add(name, members);
        }

        /// \brief Append a group.
        /// \param name    Its name.
        /// \param members Its members, appended to the axis in order.
        /// \throws std::bad_alloc.
        constexpr void add(std::string name, const std::vector<T>& members)
        {
            names_.push_back(std::move(name));
            for (const auto& m : members) {
                members_.push_back(m);
                group_of_.push_back(names_.size() - 1);
            }
            starts_.push_back(members_.size());
        }

        /// \brief The members, group after group.
        /// \return The members.
        [[nodiscard]] constexpr std::span<const T> members() const noexcept { return members_; }
        /// \brief The first member. \return An iterator.
        [[nodiscard]] constexpr auto begin() const noexcept { return members_.begin(); }
        /// \brief One past the last member. \return An iterator.
        [[nodiscard]] constexpr auto end() const noexcept { return members_.end(); }
        /// \brief The number of members.
        /// \return The count.
        [[nodiscard]] constexpr std::size_t size() const noexcept { return members_.size(); }
        /// \brief The number of groups.
        /// \return The count.
        [[nodiscard]] constexpr std::size_t group_count() const noexcept { return names_.size(); }
        /// \brief A group's name. \pre `g < group_count()`.
        /// \param g The group.
        /// \return The name.
        [[nodiscard]] constexpr const std::string& group_name(std::size_t g) const noexcept { return names_[g]; }
        /// \brief The group of member `i`. \pre `i < size()`.
        /// \param i The member.
        /// \return The group.
        [[nodiscard]] constexpr std::size_t group_of(std::size_t i) const noexcept { return group_of_[i]; }
        /// \brief A group's members. \pre `g < group_count()`.
        /// \param g The group.
        /// \return The members.
        [[nodiscard]] constexpr std::span<const T> group(std::size_t g) const noexcept
        {
            const std::size_t from = g == 0 ? 0 : starts_[g - 1];
            return std::span<const T>(members_).subspan(from, starts_[g] - from);
        }

    private:
        std::vector<T> members_;
        std::vector<std::string> names_;
        std::vector<std::size_t> starts_;   // one past each group's last member
        std::vector<std::size_t> group_of_;
    };

    /// \brief A grouping `group_totals` accepts: `group_count()` and `group_of(member)`.
    /// \ingroup core
    /// \tparam G The grouping.
    template <typename G>
    concept member_grouping = requires(const G& g, std::size_t i) {
        { g.group_count() } -> std::convertible_to<std::size_t>;
        { g.group_of(i) } -> std::convertible_to<std::size_t>;
    };

    namespace detail::outer {
        /// The error type of an infallible fold.
        struct no_error {
            friend constexpr bool operator==(no_error, no_error) noexcept = default;
        };

        template <typename R>
        struct error_of {
            using type = no_error;
        };
        template <typename V, typename E>
        struct error_of<result<V, E>> {
            using type = E;
        };
        template <typename Op, typename V, typename X>
        using error_t = typename error_of<std::remove_cvref_t<std::invoke_result_t<Op&, const V&, X>>>::type;

        // acc = op(acc, x); false, with the error kept, when a fallible op fails.
        template <typename V, typename Op, typename X>
        constexpr bool fold(V& acc, Op& op, X&& x, std::optional<no_error>&)
        {
            acc = std::invoke(op, std::as_const(acc), std::forward<X>(x));
            return true;
        }
        template <typename V, typename Op, typename X, typename E>
        constexpr bool fold(V& acc, Op& op, X&& x, std::optional<E>& failed)
        {
            auto r = std::invoke(op, std::as_const(acc), std::forward<X>(x));
            if (!r) {
                failed.emplace(std::move(r).unwrap_err_unchecked());
                return false;
            }
            acc = *std::move(r);
            return true;
        }
        // A seeded cell: the first value is the cell.
        template <typename V, typename Op, typename X, typename E>
        constexpr bool seed_fold(std::optional<V>& acc, Op& op, X&& x, std::optional<E>& failed)
        {
            if (!acc) {
                acc.emplace(std::forward<X>(x));
                return true;
            }
            return fold(*acc, op, std::forward<X>(x), failed);
        }

        template <typename T>
        constexpr T finish(T&& t, std::optional<no_error>&)
        {
            return std::move(t);
        }
        template <typename T, typename E>
        constexpr result<T, E> finish(T&& t, std::optional<E>& failed)
        {
            if (failed)
                return err(std::move(*failed));
            return ok(std::move(t));
        }

        template <std::size_t... Keep, typename Cells, typename ValueFn, typename Cell, typename Step>
        constexpr void marginal(const Cells& cells, ValueFn& value, marginal_table<Cell, sizeof...(Keep)>& out, Step step)
        {
            for (auto it = cells.begin(); it != cells.end(); ++it) {
                const auto& i = it.index();
                if (!step(out[{i[Keep]...}], call(value, it)))
                    return;
            }
        }

        template <typename Cell, std::size_t Rank, typename Groups, typename Step>
        constexpr marginal_table<Cell, Rank> regroup(const auto& table, std::size_t axis, const Groups& groups,
                                                     const Cell& fill, Step step)
        {
            assert(axis < Rank);
            auto ext = table.extents();
            ext[axis] = groups.group_count();
            marginal_table<Cell, Rank> out(ext, fill);
            for (std::size_t f = 0; f < table.size(); ++f) {
                auto i = multi(table.extents(), f);
                const auto& x = table.cells()[f];
                i[axis] = groups.group_of(i[axis]);
                if (!step(out[i], x))
                    break;
            }
            return out;
        }

        template <typename Cells, std::size_t... Keep>
        constexpr std::array<std::size_t, sizeof...(Keep)> kept(const Cells& cells) noexcept
        {
            static_assert(((Keep < Cells::rank) && ...), "snicholls::marginal: a kept axis is past the last axis");
            static_assert(increasing<Keep...>(), "snicholls::marginal: kept axes must be strictly increasing");
            return {cells.extents()[Keep]...};
        }

        template <typename Cells, typename ValueFn>
        using value_t = std::remove_cvref_t<decltype(call(std::declval<ValueFn&>(), std::declval<const Cells&>().begin()))>;
    } // namespace detail::outer

    /// \brief Fold `value(a, b, ...)` (or `value(cell)`) of every cell into a table over the axes `Keep...`, each cell starting at
    /// `init`.
    /// \ingroup core
    /// \tparam Keep    The axes kept, strictly increasing; none for the grand total.
    /// \param cells    An `outer_product` or its `where`.
    /// \param value    The cell's value: of its elements spread, or of the cell.
    /// \param init     Every table cell's start (the zero of the sum).
    /// \param op       `op(acc, value)`, returning the new accumulator, or `result<V, E>` to fail.
    /// \return The table; `result<table, E>` when `op` returns `result<V, E>`, the first error ending the fold.
    /// \throws std::bad_alloc, and what `value` and `op` throw.
    template <std::size_t... Keep, typename Cells, typename ValueFn, typename V, typename Op>
    [[nodiscard]] constexpr auto marginal(const Cells& cells, ValueFn value, V init, Op op)
    {
        using E = detail::outer::error_t<Op, V, detail::outer::value_t<Cells, ValueFn>>;
        std::optional<E> failed;
        marginal_table<V, sizeof...(Keep)> out(detail::outer::kept<Cells, Keep...>(cells), init);
        detail::outer::marginal<Keep...>(cells, value, out,
                                         [&](V& acc, auto&& x) { return detail::outer::fold(acc, op, std::forward<decltype(x)>(x), failed); });
        return detail::outer::finish(std::move(out), failed);
    }

    /// \brief Fold `value(a, b, ...)` (or `value(cell)`) of every cell into a table over the axes `Keep...`, each cell seeded by its
    /// first value: empty where no cell falls, so "nothing" is not confused with zero, and no zero is needed.
    /// \ingroup core
    /// \tparam Keep    The axes kept, strictly increasing; none for the grand total.
    /// \param cells    An `outer_product` or its `where`.
    /// \param value    The cell's value: of its elements spread, or of the cell.
    /// \param op       `op(acc, value)`, returning the new accumulator, or `result<V, E>` to fail.
    /// \return A table of `std::optional<V>`; `result<table, E>` when `op` returns `result<V, E>`.
    /// \throws std::bad_alloc, and what `value` and `op` throw.
    template <std::size_t... Keep, typename Cells, typename ValueFn, typename Op>
    [[nodiscard]] constexpr auto marginal(const Cells& cells, ValueFn value, Op op)
    {
        using V = detail::outer::value_t<Cells, ValueFn>;
        using E = detail::outer::error_t<Op, V, V>;
        std::optional<E> failed;
        marginal_table<std::optional<V>, sizeof...(Keep)> out(detail::outer::kept<Cells, Keep...>(cells), std::nullopt);
        detail::outer::marginal<Keep...>(cells, value, out, [&](std::optional<V>& acc, auto&& x) {
            return detail::outer::seed_fold(acc, op, std::forward<decltype(x)>(x), failed);
        });
        return detail::outer::finish(std::move(out), failed);
    }

    /// \brief Subtotals: a table's axis `axis` of members becomes an axis of their groups, each group cell starting
    /// at `init` and folding its members' cells with `op`.
    /// \ingroup core
    /// \param table  A `marginal` table whose axis `axis` indexes the grouping's members.
    /// \param axis   The axis, `< Rank`.
    /// \param groups The grouping: `group_count()` and `group_of(member)`, such as `grouped_axis`.
    /// \param init   Every group cell's start.
    /// \param op     `op(acc, cell)`, or returning `result<V, E>` to fail.
    /// \return The table of groups; `result<table, E>` when `op` returns `result<V, E>`.
    /// \throws std::bad_alloc, and what `op` throws.
    template <typename V, std::size_t Rank, member_grouping Groups, typename Op>
    [[nodiscard]] constexpr auto group_totals(const marginal_table<V, Rank>& table, std::size_t axis, const Groups& groups,
                                              V init, Op op)
    {
        std::optional<detail::outer::error_t<Op, V, const V&>> failed;
        auto out = detail::outer::regroup<V, Rank>(table, axis, groups, init,
                                                   [&](V& acc, const V& x) { return detail::outer::fold(acc, op, x, failed); });
        return detail::outer::finish(std::move(out), failed);
    }

    /// \brief Subtotals of a seeded table: empty member cells are skipped, and a group with no value stays empty.
    /// \ingroup core
    /// \param table  A seeded `marginal` table whose axis `axis` indexes the grouping's members.
    /// \param axis   The axis, `< Rank`.
    /// \param groups The grouping: `group_count()` and `group_of(member)`, such as `grouped_axis`.
    /// \param op     `op(acc, cell)`, or returning `result<V, E>` to fail.
    /// \return The table of groups; `result<table, E>` when `op` returns `result<V, E>`.
    /// \throws std::bad_alloc, and what `op` throws.
    template <typename V, std::size_t Rank, member_grouping Groups, typename Op>
    [[nodiscard]] constexpr auto group_totals(const marginal_table<std::optional<V>, Rank>& table, std::size_t axis,
                                              const Groups& groups, Op op)
    {
        std::optional<detail::outer::error_t<Op, V, const V&>> failed;
        auto out = detail::outer::regroup<std::optional<V>, Rank>(
            table, axis, groups, std::optional<V>{}, [&](std::optional<V>& acc, const std::optional<V>& x) {
                return !x || detail::outer::seed_fold(acc, op, *x, failed);
            });
        return detail::outer::finish(std::move(out), failed);
    }

} // namespace snicholls

#endif
