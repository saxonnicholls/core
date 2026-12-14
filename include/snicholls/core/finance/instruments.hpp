//
//  instruments.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `finance::instruments`: what a portfolio holds, as kinds of a typed tree, and how each is valued and summed.
/// \ingroup core
///
/// **Overview.** A portfolio is a tree: the portfolio, its security currencies, the instruments held in each, and
/// the derivatives written on each instrument. This header names the kinds of that tree, gives each its row, and
/// states three rules: what a row takes from the row it hangs from, how a row is valued, and what a parent adds up.
///
/// \snippet finance/instruments_demo.cpp instruments
///
/// **The shape** (`portfolio_shape`, a `meta::tree_schema`):
///
///     portfolio                                    the root, in the portfolio's currency
///       currency                                   a security currency, with its rate to the portfolio's
///         cash
///         equity          option, future, warrant, cfd                 shares, ETFs, ADRs
///         fund                                                          units of a fund that is not listed
///         market_index    option, future (and an option on it)          held at no quantity: a reference
///         bond            option, future (and an option on it)
///         reference_rate  future (and an option on it), swap_on (and an option on it: a swaption)
///         credit          swap_on                                       a name or an index: a default swap
///         fx_pair         forward_on, option, swap_on
///         commodity       option, future (and an option on it)
///         crypto          perpetual, future, option                     coins and tokens
///
/// A derivative is a kind made from its underlying's kind, so `option<equity>`, `option<market_index>` and
/// `option<future<commodity>>` are three kinds from one template, and each hangs only from what it is written on.
/// An instrument that is only a reference (an index, a rate, a currency pair) is in the tree at quantity 0: it has
/// a price, which its derivatives take, and no value of its own.
///
/// **The columns.** Every position has: `quantity`, `cost`, `price`, `multiplier` and `accrued`, which are set
/// (cost and price in the price's own units; `multiplier` is the contract size, 100 for an option on shares, 0.01
/// for a bond quoted per 100 of face; `accrued` is per unit, in price units: a bond's accrued interest, a
/// perpetual's funding); `fx`, taken from its currency; `below_value` and `below_pnl`, what hangs from it adds up
/// to; `local_value` and `local_pnl`, itself and what hangs from it in its own currency; `value` and `pnl`, the
/// same in the portfolio's currency. A derivative also has `underlying_price` (taken), `strike`, `expiry`, `call`.
///
/// **The rules** (`instrument_rules`). `down(parent, child)` copies what a child takes: the rate from a currency,
/// the rate and the price from an underlying. `derive(row)` values a row: quantity x multiplier x (price +
/// accrued), and its profit quantity x multiplier x (price + accrued - cost); a future, a forward, a swap, a
/// perpetual and a CFD are worth their profit, since nothing is paid for them but margin. `up(parent, was, is)`
/// moves a parent by the difference a child's change made. `sums(row)` names the columns `up` adds to. Sums in
/// a security's currency go as far as its currency and stop, because adding two currencies means nothing; sums in
/// the portfolio's currency go on to the root.
///
/// A container that applies these as rows change (ts-moveables' `concurrent_tree`) keeps every level current. They
/// are plain `constexpr` functions, so a table, a batch or a test applies them by hand.
///
/// **More columns, or other levels above** (`core_rows`, `instruments_of`, `currency_subtree_of`,
/// `portfolio_shape_of`). The shape is written once, over a rows policy that names the row of each level. A caller
/// that needs more columns (realised profit, fees, sensitivities) writes rows that inherit from `holding` and
/// `derivative` and a policy that names them: its rows are positions, by their `kind_type`, and the rules apply to
/// them unchanged. A caller with levels of its own above the currency puts `currency_subtree_of<Rows>` under them.
/// A set of rules that inherits from `instrument_rules` adds what its columns need.
///
/// \snippet finance/instruments_demo.cpp instruments_rows
///
/// **Relationships.** `meta/type_tree.hpp` (the shape); `finance/option_pricing.hpp`, `finance/black76.hpp`,
/// `finance/bond.hpp`, `finance/swap.hpp` (the models whose answers are set here as prices). Group: \ref core.
///
/// **Guarantees.** Every row is trivially copyable, compares with `==`, and is all zeros and ones when
/// default-constructed. Every rule is `constexpr` and `noexcept`. `derive` of a default row leaves it unchanged.
///
/// **Errors.** None.
///
/// **Performance.** A few multiplications and additions a rule. A holding is 96 bytes, a derivative 120.
///
/// **Tests and demos.** `tests/finance/instruments_test.cpp`, `demos/finance/instruments_demo.cpp`.
///
/// **Dependencies.** `meta/type_tree.hpp`; `<concepts>`, `<cstdint>`, `<tuple>`, `<type_traits>`.
///
/// **Known issues.** Values positions from prices that are set; it prices nothing. Realised profit, and cost in the
/// portfolio's currency (profit from the exchange rate apart from the price), are not columns. Codes (ISIN, ticker)
/// are not in these rows: a row copied on every tick should not carry text. Sums are `double`, moved by
/// differences, and carry the rounding of each. `market_index`, `forward_on` and `swap_on` are named so because
/// `index`, `forward` and `swap` are names of the C and C++ libraries.
///
/// **Status.** New in 0.31.0. The rows policy, and positions by `kind_type`, in 0.34.0.

#ifndef snicholls_core_finance_instruments_hpp
#define snicholls_core_finance_instruments_hpp

#include <snicholls/core/meta/type_tree.hpp>

#include <concepts>
#include <cstdint>
#include <tuple>
#include <type_traits>

namespace snicholls::finance::instruments {

    /// \brief The root: everything, in the portfolio's currency.
    /// \ingroup core
    struct portfolio {
        double value = 0;                  ///< What everything is worth, in the portfolio's currency. Summed.
        double pnl = 0;                    ///< The profit of everything, in the portfolio's currency. Summed.
        double benchmark_return = 0;       ///< Set: the benchmark's return over the same period.
        double performance = 0;            ///< Derived: profit over what was put in.
        double relative_performance = 0;   ///< Derived: `performance` less the benchmark's.
        /// \brief Rows are equal when every column is.
        /// \return Whether they are.
        [[nodiscard]] constexpr bool operator==(const portfolio&) const noexcept = default;
    };

    /// \brief A security currency: what is held in it, in it and in the portfolio's currency.
    /// \ingroup core
    struct currency {
        double fx = 1;            ///< Set: units of the portfolio's currency for one of this.
        double local_value = 0;   ///< What is held in this currency, in this currency. Summed; goes no further.
        double local_pnl = 0;     ///< Its profit, in this currency. Summed; goes no further.
        double value = 0;         ///< The same in the portfolio's currency. Summed, and carried to the portfolio.
        double pnl = 0;           ///< Its profit in the portfolio's currency. Summed, and carried to the portfolio.
        /// \brief Rows are equal when every column is.
        /// \return Whether they are.
        [[nodiscard]] constexpr bool operator==(const currency&) const noexcept = default;
    };

    /// \brief Something held for itself: a share, a bond, a coin, or a reference held at no quantity.
    /// \ingroup core
    /// \tparam Kind A tag from `kinds`: it makes `equity` and `bond` two kinds with the same columns.
    template <typename Kind>
    struct holding {
        /// \brief The tag that names this kind of holding.
        using kind_type = Kind;
        double quantity = 0;      ///< Set: how many; negative when short.
        double cost = 0;          ///< Set: what one was paid for, in price units.
        double price = 0;         ///< Set: what one is worth now, in price units.
        double multiplier = 1;    ///< Set: the contract size, or the value of one price unit.
        double accrued = 0;       ///< Set: accrued per unit, in price units (a bond's interest, a dividend due).
        double fx = 1;            ///< Taken from its currency.
        double below_value = 0;   ///< What hangs from it is worth, in its currency. Summed.
        double below_pnl = 0;     ///< The profit of what hangs from it, in its currency. Summed.
        double local_value = 0;   ///< Derived: itself and what hangs from it, in its currency.
        double local_pnl = 0;     ///< Derived: the profit of the same, in its currency.
        double value = 0;         ///< Derived: `local_value` in the portfolio's currency.
        double pnl = 0;           ///< Derived: `local_pnl` in the portfolio's currency.
        /// \brief Rows are equal when every column is.
        /// \return Whether they are.
        [[nodiscard]] constexpr bool operator==(const holding&) const noexcept = default;
    };

    /// \brief Something written on something else: an option, a future, a swap.
    /// \ingroup core
    /// \tparam Underlying The kind it hangs from.
    /// \tparam Kind       A tag from `kinds`: what sort of derivative.
    template <typename Underlying, typename Kind>
    struct derivative {
        /// \brief The tag that names this kind of derivative.
        using kind_type = Kind;
        /// \brief The kind this is written on.
        using underlying_type = Underlying;
        double quantity = 0;           ///< Set: how many contracts; negative when short.
        double cost = 0;               ///< Set: the premium paid, or the entry price for what is held on margin.
        double price = 0;              ///< Set: what one is worth now, in price units.
        double multiplier = 1;         ///< Set: the contract size.
        double accrued = 0;            ///< Set: accrued per unit, in price units (a perpetual's funding).
        double fx = 1;                 ///< Taken from its underlying, which took it from its currency.
        double below_value = 0;        ///< What hangs from it is worth, in its currency. Summed.
        double below_pnl = 0;          ///< The profit of what hangs from it, in its currency. Summed.
        double local_value = 0;        ///< Derived: itself and what hangs from it, in its currency.
        double local_pnl = 0;          ///< Derived: the profit of the same, in its currency.
        double value = 0;              ///< Derived: `local_value` in the portfolio's currency.
        double pnl = 0;                ///< Derived: `local_pnl` in the portfolio's currency.
        double underlying_price = 0;   ///< Taken from its underlying.
        double strike = 0;             ///< Set: the strike, where there is one.
        std::int32_t expiry = 0;       ///< Set: the expiry as yyyymmdd; 0 for none (a perpetual, a CFD).
        bool call = true;              ///< Set: a call, or a put.
        /// \brief Rows are equal when every column is.
        /// \return Whether they are.
        [[nodiscard]] constexpr bool operator==(const derivative&) const noexcept = default;
    };

    /// \brief The tags that tell one holding or one derivative from another.
    /// \ingroup core
    namespace kinds {
        struct cash {};        ///< Money in a currency.
        struct equity {};      ///< A share, an ETF, an ADR.
        struct fund {};        ///< Units of a fund that is not listed.
        struct index {};       ///< A market index.
        struct bond {};        ///< A bond, a bill, a note.
        struct rate {};        ///< A reference interest rate.
        struct credit {};      ///< A credit name or index.
        struct fx_pair {};     ///< A pair of currencies.
        struct commodity {};   ///< A commodity.
        struct crypto {};      ///< A coin or a token.
        struct option {};      ///< An option.
        struct future {};      ///< A future.
        struct forward {};     ///< A forward.
        struct swap {};        ///< A swap.
        struct warrant {};     ///< A warrant.
        struct cfd {};         ///< A contract for difference.
        struct perpetual {};   ///< A perpetual future.
    } // namespace kinds

    using cash = holding<kinds::cash>;                 ///< Money in a currency: quantity at a price of 1.
    using equity = holding<kinds::equity>;             ///< A share, an ETF, an ADR.
    using fund = holding<kinds::fund>;                 ///< Units of a fund that is not listed.
    using market_index = holding<kinds::index>;        ///< A market index: a reference, held at no quantity.
    using bond = holding<kinds::bond>;                 ///< A bond: `multiplier` 0.01 for a price per 100 of face.
    using reference_rate = holding<kinds::rate>;       ///< A reference interest rate, held at no quantity.
    using credit = holding<kinds::credit>;             ///< A credit name or index, held at no quantity.
    using fx_pair = holding<kinds::fx_pair>;           ///< A pair of currencies, held at no quantity.
    using commodity = holding<kinds::commodity>;       ///< A commodity, or its reference price.
    using crypto = holding<kinds::crypto>;             ///< A coin or a token.

    /// \brief An option on `Underlying`.
    /// \tparam Underlying What it is written on.
    template <typename Underlying>
    using option = derivative<Underlying, kinds::option>;
    /// \brief A future on `Underlying`: worth its profit.
    /// \tparam Underlying What it is written on.
    template <typename Underlying>
    using future = derivative<Underlying, kinds::future>;
    /// \brief A forward on `Underlying`: worth its profit.
    /// \tparam Underlying What it is written on.
    template <typename Underlying>
    using forward_on = derivative<Underlying, kinds::forward>;
    /// \brief A swap on `Underlying`: worth its profit.
    /// \tparam Underlying What it is written on.
    template <typename Underlying>
    using swap_on = derivative<Underlying, kinds::swap>;
    /// \brief A warrant on `Underlying`.
    /// \tparam Underlying What it is written on.
    template <typename Underlying>
    using warrant = derivative<Underlying, kinds::warrant>;
    /// \brief A contract for difference on `Underlying`: worth its profit.
    /// \tparam Underlying What it is written on.
    template <typename Underlying>
    using cfd = derivative<Underlying, kinds::cfd>;
    /// \brief A perpetual future on `Underlying`: worth its profit.
    /// \tparam Underlying What it is written on.
    template <typename Underlying>
    using perpetual = derivative<Underlying, kinds::perpetual>;

    /// \cond
    namespace detail {

        template <typename T>
        struct kind_of : std::type_identity<void> {};
        template <typename T>
            requires requires { typename T::kind_type; }
        struct kind_of<T> : std::type_identity<typename T::kind_type> {};

        template <typename T>
        struct underlying_of : std::type_identity<void> {};
        template <typename T>
            requires requires { typename T::underlying_type; }
        struct underlying_of<T> : std::type_identity<typename T::underlying_type> {};

        template <typename Kind>
        inline constexpr bool on_margin_v = false;
        template <>
        inline constexpr bool on_margin_v<kinds::future> = true;
        template <>
        inline constexpr bool on_margin_v<kinds::forward> = true;
        template <>
        inline constexpr bool on_margin_v<kinds::swap> = true;
        template <>
        inline constexpr bool on_margin_v<kinds::cfd> = true;
        template <>
        inline constexpr bool on_margin_v<kinds::perpetual> = true;

    } // namespace detail
    /// \endcond

    /// \brief The tag of a row's kind (`kinds::equity`, `kinds::option`): its `kind_type`, or `void` if it has none.
    /// \tparam T Any type.
    template <typename T>
    using kind_of_t = typename detail::kind_of<T>::type;

    /// \brief Whether `T` is a `holding`, or a row that inherits from one and adds columns.
    /// \tparam T Any type. It is one when it is, or publicly inherits from, `holding<T::kind_type>`.
    template <typename T>
    inline constexpr bool is_holding_v = std::derived_from<T, holding<kind_of_t<T>>>;

    /// \brief Whether `T` is a `derivative`, or a row that inherits from one and adds columns.
    /// \tparam T Any type. It is one when it is, or publicly inherits from,
    ///           `derivative<T::underlying_type, T::kind_type>`.
    template <typename T>
    inline constexpr bool is_derivative_v = std::derived_from<T, derivative<typename detail::underlying_of<T>::type, kind_of_t<T>>>;

    /// \brief A row with the columns every position has: a `holding` or a `derivative`, or a row that inherits from
    /// one of them and adds columns of its own.
    /// \ingroup core
    /// \tparam T Any type.
    template <typename T>
    concept position = is_holding_v<T> || is_derivative_v<T>;

    /// \brief Whether a kind is worth its profit (`price - cost`) and not its price: what is held on margin.
    /// \tparam T A position's type. True for a future, a forward, a swap, a CFD and a perpetual, by its `kind_type`.
    template <typename T>
    inline constexpr bool valued_at_profit_v = is_derivative_v<T> && detail::on_margin_v<kind_of_t<T>>;

    /// \brief What a row takes from its parent, how it is valued, and what its parent adds up.
    /// \ingroup core
    struct instrument_rules {
        /// \brief A position takes its currency's rate.
        /// \tparam P A position.
        /// \param c The currency it hangs from.
        /// \param p The position; its `fx` is set.
        template <position P>
        constexpr void down(const currency& c, P& p) const noexcept
        {
            p.fx = c.fx;
        }

        /// \brief A derivative takes its underlying's rate and price.
        /// \tparam U The underlying's type.
        /// \tparam D The derivative's type.
        /// \param underlying What it hangs from.
        /// \param d          The derivative; its `fx` and `underlying_price` are set.
        template <position U, position D>
            requires is_derivative_v<D>
        constexpr void down(const U& underlying, D& d) const noexcept
        {
            d.fx = underlying.fx;
            d.underlying_price = underlying.price;
        }

        /// \brief Values a position: from what was set, what it took, and what hangs from it.
        /// \tparam P A position.
        /// \param p The position; its `local_value`, `local_pnl`, `value` and `pnl` are set.
        template <position P>
        constexpr void derive(P& p) const noexcept
        {
            const double size = p.quantity * p.multiplier;
            const double profit = size * (p.price + p.accrued - p.cost);
            const double worth = valued_at_profit_v<P> ? profit : size * (p.price + p.accrued);
            p.local_value = worth + p.below_value;
            p.local_pnl = profit + p.below_pnl;
            p.value = p.local_value * p.fx;
            p.pnl = p.local_pnl * p.fx;
        }

        /// \brief A portfolio's performance: profit over what was put in, and that against its benchmark.
        /// \param p The portfolio; its `performance` and `relative_performance` are set.
        constexpr void derive(portfolio& p) const noexcept
        {
            const double put_in = p.value - p.pnl;
            p.performance = put_in != 0 ? p.pnl / put_in : 0;
            p.relative_performance = p.performance - p.benchmark_return;
        }

        /// \brief Moves a position by the difference a derivative on it made, in their currency.
        /// \tparam P The parent's type.
        /// \tparam D The child's type.
        /// \param parent What the child hangs from; its `below_value` and `below_pnl` move.
        /// \param was    The child before its change.
        /// \param is     The child after it.
        template <position P, position D>
        constexpr void up(P& parent, const D& was, const D& is) const noexcept
        {
            parent.below_value += is.local_value - was.local_value;
            parent.below_pnl += is.local_pnl - was.local_pnl;
        }

        /// \brief Moves a currency by the difference a position in it made: in the currency, and in the portfolio's.
        /// \tparam P The position's type.
        /// \param c   The currency.
        /// \param was The position before its change.
        /// \param is  The position after it.
        template <position P>
        constexpr void up(currency& c, const P& was, const P& is) const noexcept
        {
            c.local_value += is.local_value - was.local_value;
            c.local_pnl += is.local_pnl - was.local_pnl;
            c.value += is.value - was.value;
            c.pnl += is.pnl - was.pnl;
        }

        /// \brief Moves the portfolio by the difference a currency made, in the portfolio's currency only.
        /// \param p   The portfolio.
        /// \param was The currency before its change.
        /// \param is  The currency after it.
        constexpr void up(portfolio& p, const currency& was, const currency& is) const noexcept
        {
            p.value += is.value - was.value;
            p.pnl += is.pnl - was.pnl;
        }

        /// \brief The columns `up` adds to in a position.
        /// \tparam P A position.
        /// \return Pointers to `below_value` and `below_pnl`.
        template <position P>
        [[nodiscard]] constexpr auto sums(const P&) const noexcept
        {
            return std::tuple{&P::below_value, &P::below_pnl};
        }

        /// \brief The columns `up` adds to in a currency.
        /// \return Pointers to `local_value`, `local_pnl`, `value` and `pnl`.
        [[nodiscard]] constexpr auto sums(const currency&) const noexcept
        {
            return std::tuple{&currency::local_value, &currency::local_pnl, &currency::value, &currency::pnl};
        }

        /// \brief The columns `up` adds to in a portfolio.
        /// \return Pointers to `value` and `pnl`.
        [[nodiscard]] constexpr auto sums(const portfolio&) const noexcept
        {
            return std::tuple{&portfolio::value, &portfolio::pnl};
        }
    };

    /// \brief The rows of this header, as a rows policy: what `portfolio_shape` is built over.
    /// \ingroup core
    ///
    /// A rows policy names the row of each level: `portfolio`, `currency`, `holding<Kind>` and
    /// `derivative<Underlying, Kind>`. A caller that wants more columns writes its own policy, whose `holding` and
    /// `derivative` inherit from this header's, and takes the same shape and the same rules over its rows.
    struct core_rows {
        /// \brief The root's row.
        using portfolio = instruments::portfolio;
        /// \brief A security currency's row.
        using currency = instruments::currency;
        /// \brief The row of something held for itself.
        /// \tparam Kind A tag from `kinds`.
        template <typename Kind>
        using holding = instruments::holding<Kind>;
        /// \brief The row of something written on something else.
        /// \tparam Underlying The row it hangs from.
        /// \tparam Kind       A tag from `kinds`.
        template <typename Underlying, typename Kind>
        using derivative = instruments::derivative<Underlying, Kind>;
    };

    /// \brief The instruments over a rows policy: each kind's row, and the tree below a currency.
    /// \ingroup core
    /// \tparam Rows A rows policy: `core_rows`, or a caller's with the same four names.
    ///
    /// `instruments_of<core_rows>::equity` is `equity`; over a caller's policy it is the caller's row for a share.
    template <typename Rows>
    struct instruments_of {
        /// \brief The root's row.
        using portfolio = typename Rows::portfolio;
        /// \brief A security currency's row.
        using currency = typename Rows::currency;
        /// \brief The policy's row for a holding of `Kind`.
        /// \tparam Kind A tag from `kinds`.
        template <typename Kind>
        using holding = typename Rows::template holding<Kind>;
        /// \brief The policy's row for a derivative of `Kind` on `Underlying`.
        /// \tparam Underlying The row it hangs from.
        /// \tparam Kind       A tag from `kinds`.
        template <typename Underlying, typename Kind>
        using derivative = typename Rows::template derivative<Underlying, Kind>;

        /// \brief Money in a currency.
        using cash = holding<kinds::cash>;
        /// \brief A share, an ETF, an ADR.
        using equity = holding<kinds::equity>;
        /// \brief Units of a fund that is not listed.
        using fund = holding<kinds::fund>;
        /// \brief A market index.
        using market_index = holding<kinds::index>;
        /// \brief A bond.
        using bond = holding<kinds::bond>;
        /// \brief A reference interest rate.
        using reference_rate = holding<kinds::rate>;
        /// \brief A credit name or index.
        using credit = holding<kinds::credit>;
        /// \brief A pair of currencies.
        using fx_pair = holding<kinds::fx_pair>;
        /// \brief A commodity.
        using commodity = holding<kinds::commodity>;
        /// \brief A coin or a token.
        using crypto = holding<kinds::crypto>;

        /// \brief An option on `Underlying`.
        /// \tparam Underlying What it is written on.
        template <typename Underlying>
        using option = derivative<Underlying, kinds::option>;
        /// \brief A future on `Underlying`.
        /// \tparam Underlying What it is written on.
        template <typename Underlying>
        using future = derivative<Underlying, kinds::future>;
        /// \brief A forward on `Underlying`.
        /// \tparam Underlying What it is written on.
        template <typename Underlying>
        using forward_on = derivative<Underlying, kinds::forward>;
        /// \brief A swap on `Underlying`.
        /// \tparam Underlying What it is written on.
        template <typename Underlying>
        using swap_on = derivative<Underlying, kinds::swap>;
        /// \brief A warrant on `Underlying`.
        /// \tparam Underlying What it is written on.
        template <typename Underlying>
        using warrant = derivative<Underlying, kinds::warrant>;
        /// \brief A contract for difference on `Underlying`.
        /// \tparam Underlying What it is written on.
        template <typename Underlying>
        using cfd = derivative<Underlying, kinds::cfd>;
        /// \brief A perpetual future on `Underlying`.
        /// \tparam Underlying What it is written on.
        template <typename Underlying>
        using perpetual = derivative<Underlying, kinds::perpetual>;

        /// \brief A currency and everything that hangs from it, as a `meta::node`: the tree of the file
        /// description below the root, written once.
        using currency_subtree = meta::node<
            currency,
            cash,
            meta::node<equity, option<equity>, future<equity>, warrant<equity>, cfd<equity>>,
            fund,
            meta::node<market_index, option<market_index>, meta::node<future<market_index>, option<future<market_index>>>>,
            meta::node<bond, option<bond>, meta::node<future<bond>, option<future<bond>>>>,
            meta::node<reference_rate, meta::node<future<reference_rate>, option<future<reference_rate>>>,
                       meta::node<swap_on<reference_rate>, option<swap_on<reference_rate>>>>,
            meta::node<credit, swap_on<credit>>,
            meta::node<fx_pair, forward_on<fx_pair>, option<fx_pair>, swap_on<fx_pair>>,
            meta::node<commodity, option<commodity>, meta::node<future<commodity>, option<future<commodity>>>>,
            meta::node<crypto, perpetual<crypto>, future<crypto>, option<crypto>>>;
    };

    /// \brief A currency and everything that hangs from it, over a rows policy: a `meta::node` to put under a root
    /// of the caller's, `meta::tree_of<firm, meta::node<book, currency_subtree_of<Rows>>>`.
    /// \ingroup core
    /// \tparam Rows A rows policy.
    template <typename Rows>
    using currency_subtree_of = typename instruments_of<Rows>::currency_subtree;

    /// \brief The shape of a portfolio over a rows policy: the policy's `portfolio`, and its currencies below it.
    /// \ingroup core
    /// \tparam Rows A rows policy.
    template <typename Rows>
    using portfolio_shape_of = meta::tree_of<typename Rows::portfolio, currency_subtree_of<Rows>>;

    /// \brief The shape of a portfolio: what hangs from what. See the file description for the tree.
    /// \ingroup core
    using portfolio_shape = portfolio_shape_of<core_rows>;

} // namespace snicholls::finance::instruments

#endif // snicholls_core_finance_instruments_hpp
