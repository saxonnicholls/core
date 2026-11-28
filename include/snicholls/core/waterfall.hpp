//
//  waterfall.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::wf`: a waterfall, preferences tried in order, each behind a guard and its caps, a need that
/// spills down past partial fills and failures, a stop rule and a policy for when the tiers run out.
/// \ingroup core
///
/// \overview
/// "Try the first preference; if it fails, try the second; if all fail, do this." A preference may have
/// preconditions, may take only part of the need (buy 100 USDC, the first broker has 10), and may cost more or less
/// than the next. A **waterfall** is that pattern written once:
///
/// - an ordered list of **tiers**, `tier("name")`, each with
///   - `.when(guard)`: may it be tried, and if not, why. A guard returns `bool` or `result<void, R>` (R a string or
///     anything a `std::string` is made from) and combines with `&&`, `||` and `!`: fsm's guard algebra
///     (`fsm/guards.hpp`), not a second one. `named("label", f)` gives a `bool` guard its reason;
///   - `.cap(f...)`: how much it can take, the least of several caps and the remaining need; the cap that bound is
///     named in the outcome (`named("peg band", f)`, or its position);
///   - `.cost(f)`: a `finance::ratio` (or an integer) for `order_by(cost, then_written_order)` and `blended(cost)`;
///   - `.min_fill(q)`: not worth trying below `q`;
///   - `.take(action)`: `(const Q& asked, Ctx&) -> result<fill<Q, Detail>, E>`; a fill below what was asked is a
///     partial and the rest spills down; an error is a failure and the whole remainder spills down;
///   - `.retry(policy, attempts, wait)`: up to `attempts` calls while the action fails; `policy` is core's
///     `backoff_policy` (or any value the caller's `wait` reads), and `wait(policy, attempt)` is the caller's own
///     sleep, so the clock and the randomness stay with the caller;
///   - `.undo(f)`: `(const fill<Q, Detail>&, Ctx&) -> result<void, E>`, for `all_or_nothing`;
///   - `.take(waterfall(...))`: a tier can be a waterfall ("the CEXs, cheapest first" is one tier of the outer one);
/// - an **order**: the written order, or `order_by(cost, then_written_order)` (cheapest first, ties by preference);
/// - a **stop rule**: `until(filled)` (the default), `until(first_success)` (a yes/no waterfall: the first tier that
///   gives anything ends it) or `until(every_tier)` (guards and caps of every tier are evaluated and recorded even
///   after the need is met, so the outcome says why each tier was or was not usable);
/// - an **exhausted policy**, `otherwise(...)`: `accept_partial` (the default), `fail_with(e)`, `at_least(q)`,
///   `all_or_nothing` (undo each fill in reverse, reporting an undo that fails) or `fallback(f)` (a last resort that
///   is not a tier, such as queueing the rest for later).
///
/// One definition, two uses:
/// - `w(need, ctx)` **runs** it: guards, caps and costs read `ctx`, the actions are called, and after each partial
///   or failure the rest is **re-planned**: the remaining tiers' guards, caps and costs are read again, so a broker
///   that fills less than it quoted, or an action that moves a price, does not leave the order stale;
/// - `w.plan(need, quotes)` **plans** it: the same guards, caps and costs over the caller's quotes, each tier
///   assumed to fill all it is asked, no action called. Pure, and `constexpr` for the tuple form.
///
/// What comes back is a `waterfall_outcome`: `requested`, `filled`, `remaining`, `complete()`, the `status` the
/// policy gave, and `steps`, one per tier (the leaves of a nested waterfall each have their own) in the order tried:
/// `taken`, `partial`, `failed`, `refused` (with the guard's reason), `empty` (with the cap that was zero), `violation`
/// or `not_reached`. Then the sums every caller writes by hand: `blended(cost)` exact through `finance::ratio`,
/// `from("name")`, `excluded()`, `shortfall_reason()`. It prints itself, one line a step (`print(std::ostream&)`, the
/// house `printable`, so `acout{} << out` and `print_to` print it too).
///
/// How to read an outcome: `status` first (did the policy accept it: `ok()`); then `steps` in the order tried, one
/// line each: a `taken` or `partial` step says what it gave of what it was asked and which cap bound
/// (`binding_cap`, or `cap_index` 0 when the need itself did); `refused` and `empty` say why in `reason`; `failed`
/// holds the action's `error` and its `attempts`; `undo` says what `all_or_nothing` did to the fill; `not_reached`
/// steps were never asked. `shortfall_reason()` is that, in one sentence, for a log.
///
/// Use it for any ordered fallback with partial outcomes: sourcing liquidity, routing a payment across providers,
/// drawing on credit lines, filling an order across venues. Do not use it for a choice over types (`first_match`), a
/// scheduler, or a single retry loop (that is one tier's `.retry`, or `backoff.hpp` alone).
///
/// \relations
/// - `fsm/guards.hpp`: the guard algebra of `when` (`&&`, `||`, `!`, `wrap`), shared with the state machine.
/// - `backoff.hpp`: the `backoff_policy` that `retry` passes to the caller's `wait` (not included: any policy works).
/// - `result.hpp` (actions, undos and guards return `result`) and `traced.hpp` (an `E` may be a `traced<E>`).
/// - `finance/ratio.hpp`: costs and the exact blended cost.
/// - `money/money.hpp` and `uint256.hpp`: the quantities, recognised by shape, so neither is included.
/// - `acout.hpp`: prints an outcome through its `print` member (not included).
/// - ts-moveables runs a waterfall asynchronously; the products above core write the tiers.
///
/// Group: \ref core.
///
/// \impls
/// Two forms, one vocabulary and one engine:
/// - `waterfall(tier(...), tier(...), ...)`: the tiers as a `std::tuple`, heterogeneous, every guard, cap and action
///   inlined, the steps a `std::array`; `plan` is `constexpr`. For a waterfall fixed in code.
/// - `waterfall(std::vector<any_tier<Q, Ctx, Detail, E>>{...})`: type-erased tiers (one virtual call per operation,
///   a `std::shared_ptr` per tier), the steps a `std::vector`. For the order and the tiers set by configuration.
///   An `any_tier` holds any tier, a nested waterfall of either form included.
///
/// \contracts
/// - **Exact quantities.** `Q` is a `wf::quantity`: an integer, `uint256`, `money`, `money_of<T>`, or a type with
///   `+`, `-`, `<` and a zero `Q{}` (or its own `quantity_traits`). Never a floating-point type: `double` is a
///   compile error.
/// - **Invalid needs are refused before any tier is tried:** a need that is zero or negative ends at
///   `outcome_status::invalid_need`.
/// - **A fill above what was asked is a contract violation**, reported (the step is `violation`, with what the
///   action said it got; the outcome is `outcome_status::violation`), never clamped. It is not counted in `filled`,
///   the waterfall stops there, and no exhausted policy runs: the caller decides. A `money` fill in another asset is
///   the same violation.
/// - **Ordering is declared:** by default the written order; `order_by(cost, then_written_order)` is cheapest first,
///   ties broken by the written order. A tier without `.cost` costs zero.
/// - **Re-planning:** each tier is chosen when it is reached, from the tiers not yet tried, with their costs read at
///   that moment; its guard and caps are read then too. Where nothing changes between steps (a plan always), this is
///   exactly sort-then-fill.
/// - `plan` calls no action, no undo and no fallback; its outcome carries no details and no errors
///   (`no_detail`, `no_error`) and says what the policy would decide.
/// - `run` calls each action in order, once per attempt; exceptions from the caller's callables propagate (the
///   outcome is then not returned). No allocation in the tuple form except the outcome's text (refusal reasons,
///   which a short reason keeps in the string's own buffer); no I/O, no threads, no clock.
/// - Thread safety: a waterfall is immutable once built; `plan` and `run` may be called from several threads at
///   once as far as the caller's callables and contexts allow. An `any_tier` shares its tier between copies, read-only.
/// - Names are views: a tier's name (and a cap's or guard's label) must outlive the waterfall and every outcome made
///   from it. String literals do.
/// - Complexity: O(N^2) cost evaluations for N top-level tiers under `order_by(cost, ...)` (each step re-plans), O(N)
///   in the written order; one guard and one evaluation of each cap per tier reached.
///
/// \errors
/// Nothing is thrown by the waterfall itself. Failures are values: a tier's error in its step, the policy's
/// verdict in `status`, `fail_with`'s error (or a fallback's) in `error`, a failed undo in its step's `undo_error`.
///
/// \examples
/// The stablecoin ladder: buy 100 USDC; the first broker quotes 100 and fills 10, and the rest walks the ladder.
/// \snippet waterfall_demo.cpp ladder
/// A plan of a fixed ladder, checked by the compiler:
/// \snippet waterfall_demo.cpp plan
/// Tiers from configuration:
/// \snippet waterfall_demo.cpp configured
///
/// \perf
/// `benchmarks/waterfall_benchmark.cpp`, five tiers, cheapest first, against the same greedy fill written by hand
/// (sort by cost then preference, take the least of caps and need), after a fairness check. Release, Apple clang 17,
/// macOS x86-64 (Xeon W-3245), 2026-11-28, 4,096 scenarios, on a loaded machine (load 75-115, so a record, not a
/// quote): `plan` 935 us against 150 us by hand (about 0.23 us against 0.04 us a waterfall), `run` 993 us against
/// 159 us, the run-time list 3.7 ms. The difference is the outcome: a step per tier with its name, status, cost,
/// reason and detail, the order re-planned at every step, and the steps sorted into the order tried. A waterfall
/// whose actions call a venue is dominated by the venue.
///
/// Compile cost of a translation unit that includes only this header (`clang++ -std=c++20 -fsyntax-only`, Apple
/// clang 17, the same machine and date, load about 35, three runs each): 0.29.0's first form, which included the state
/// machine, acout, backoff, money and uint256, 110,914 preprocessed lines and 2.5-3.0 s; this form 80,428 lines and
/// 1.65-1.87 s.
///
/// \testing
/// `tests/waterfall_test.cpp`, `demos/waterfall_demo.cpp`.
///
/// \deps
/// `<array>`, `<concepts>`, `<cstddef>`, `<cstdint>`, `<limits>`, `<memory>` (`any_tier`), `<optional>`, `<ostream>`
/// (printing), `<sstream>` (`shortfall_reason`), `<string>`, `<string_view>`, `<tuple>`, `<type_traits>`, `<utility>`,
/// `<vector>` (the run-time list, `excluded`); `finance/ratio.hpp`, `fsm/guards.hpp`, `meta/enums.hpp` (statuses
/// printed by name), `result.hpp`. Neither `fsm/state_machine.hpp`, `acout.hpp`, `backoff.hpp`, `money/money.hpp`
/// nor `uint256.hpp` comes in: a test or a program includes what it uses. What remains heavy is `result.hpp`
/// (`<format>`, `<expected>`) and `finance/ratio.hpp` (through `checked.hpp`, `<charconv>` and `<algorithm>`): together
/// about 68,000 of the 80,000 preprocessed lines below; both are needed (actions return `result`, costs are exact).
///
/// \gotchas
/// - A quantity type of the caller's own needs `+`, `-`, `<` and `Q{}`, or the shape of `money`, or its own
///   `quantity_traits` (with `units` for `blended`). An outcome prints values through a `print(std::ostream&)`
///   member, an enumeration's name, or `operator<<`.
/// - The guard operators are fsm's: they are found with `using namespace snicholls::wf;` (or `snicholls::fsm`).
///   Written qualified without either, `a && b` of two lambdas is the built-in `&&` of their conversions, a compile
///   error.
/// - `wf::fill` and `snicholls::fill` (`algorithm.hpp`) are different things; with both namespaces open, write
///   `wf::fill`.
/// - A nested waterfall's own exhausted policy does not run: the outer one decides. Its stop rule and order do.
///   A leaf's `group` is its immediate parent's name only.
/// - `every_tier` evaluates guards and caps after the need is met, but calls no action with nothing left to ask.
///
/// \status
/// Experimental, new in 0.29.0. The name may change (`waterfall`, or `fallback_chain`); it is all in this header.

#ifndef snicholls_core_waterfall_hpp
#define snicholls_core_waterfall_hpp

#include <snicholls/core/containers/inplace_string.hpp>
#include <snicholls/core/finance/ratio.hpp>
#include <snicholls/core/fsm/guards.hpp>
#include <snicholls/core/meta/enums.hpp>
#include <snicholls/core/result.hpp>

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace snicholls::wf {

    using fsm::operator&&;
    using fsm::operator||;
    using fsm::operator!;

    // ---- the vocabulary ---------------------------------------------------------------------------------------

    /// \brief The detail of a fill when the actions report none, and of every step of a plan.
    /// \ingroup core
    struct no_detail {
        /// \brief All equal.
        /// \return `true`.
        friend constexpr bool operator==(no_detail, no_detail) noexcept = default;
    };

    /// \brief The error of a waterfall whose tiers cannot fail, and of every step of a plan.
    /// \ingroup core
    struct no_error {
        /// \brief All equal.
        /// \return `true`.
        friend constexpr bool operator==(no_error, no_error) noexcept = default;
        /// \brief Prints `no error`.
        /// \param os The stream.
        void print(std::ostream& os) const { os << "no error"; }
    };

    /// \brief What an action actually obtained: the quantity (perhaps less than asked) and the caller's detail.
    /// \ingroup core
    /// \tparam Q      The quantity.
    /// \tparam Detail Anything the caller wants back: a price, an order id, a fee.
    template <class Q, class Detail = no_detail>
    struct fill {
        /// \brief The quantity obtained.
        Q quantity{};
        /// \brief The caller's detail.
        Detail detail{};
    };

    /// \brief What happened at one tier.
    /// \ingroup core
    enum class step_status : std::uint8_t {
        not_reached,   ///< the need was met (or the stop rule ended it) before this tier
        taken,         ///< filled all it was asked
        partial,       ///< filled less than it was asked; the rest spilled down
        failed,        ///< its action returned an error (after its retries); the whole remainder spilled down
        refused,       ///< its guard refused, with the reason
        empty,         ///< a cap (or the minimum fill) left it nothing to take; the cap is named
        violation,     ///< its action reported more than it was asked, or another kind (asset): a contract violation
    };

    /// \brief What became of a fill under `all_or_nothing`.
    /// \ingroup core
    enum class undo_status : std::uint8_t {
        none,          ///< nothing was undone
        undone,        ///< undone
        failed,        ///< the undo returned an error (`undo_error`)
        unavailable,   ///< the tier has no `.undo`
    };

    /// \brief The verdict on a whole waterfall.
    /// \ingroup core
    enum class outcome_status : std::uint8_t {
        complete,       ///< the need was met
        partial,        ///< less than the need, accepted (`accept_partial`, or `at_least` met)
        failed,         ///< less than the need, refused by the policy (`fail_with`, `at_least`, a failed fallback)
        undone,         ///< `all_or_nothing`: incomplete, and every fill was undone
        undo_failed,    ///< `all_or_nothing`: incomplete, and at least one fill could not be undone
        fallen_back,    ///< `fallback`: incomplete, and the last resort took the rest
        invalid_need,   ///< the need was zero or negative; no tier was tried
        violation,      ///< a tier broke the action contract; the waterfall stopped there
    };

    /// \brief How the tiers are ordered.
    /// \ingroup core
    enum class order_rule : std::uint8_t {
        written,         ///< as written
        cheapest_first,  ///< by `.cost`, ties by the written order
    };

    /// \brief When the waterfall stops.
    /// \ingroup core
    enum class stop_rule : std::uint8_t {
        until_filled,    ///< when the need is met
        first_success,   ///< at the first tier that gives anything: a yes/no waterfall
        every_tier,      ///< never early: every tier's guard and caps are evaluated and recorded
    };

    /// \brief `until(filled)`: stop when the need is met (the default).
    /// \ingroup core
    inline constexpr stop_rule filled = stop_rule::until_filled;
    /// \brief `until(first_success)`: stop at the first tier that gives anything.
    /// \ingroup core
    inline constexpr stop_rule first_success = stop_rule::first_success;
    /// \brief `until(every_tier)`: evaluate every tier.
    /// \ingroup core
    inline constexpr stop_rule every_tier = stop_rule::every_tier;

    /// \brief The key of `order_by(cost, ...)` and `blended(cost)`: each tier's `.cost`.
    /// \ingroup core
    struct cost_key {};
    /// \brief Each tier's `.cost`.
    /// \ingroup core
    inline constexpr cost_key cost{};
    /// \brief The tie-break of `order_by`: the written order.
    /// \ingroup core
    struct then_written_order_t {};
    /// \brief Ties broken by the written order.
    /// \ingroup core
    inline constexpr then_written_order_t then_written_order{};

    /// \brief A callable with a label: a guard's reason when it refuses, a cap's name when it binds.
    /// \ingroup core
    /// \tparam F The callable.
    template <class F>
    struct named_t {
        /// \brief The label.
        std::string_view label;
        /// \brief The callable.
        F f;
        /// \brief Calls `f`.
        /// \tparam A The arguments' types.
        /// \param a The arguments.
        /// \return What `f` returns.
        template <class... A>
        constexpr decltype(auto) operator()(A&&... a) const
        {
            return f(std::forward<A>(a)...);
        }
    };

    /// \brief `named("peg band", f)`: a guard or cap with a label.
    /// \ingroup core
    /// \tparam F The callable.
    /// \param label The label; must outlive the waterfall.
    /// \param f     The callable.
    /// \return The labelled callable.
    template <class F>
    [[nodiscard]] constexpr named_t<F> named(std::string_view label, F f)
    {
        return {label, std::move(f)};
    }

    /// \brief The step count of an outcome whose steps are a `std::vector` (the run-time list).
    /// \ingroup core
    inline constexpr std::size_t dynamic_steps = static_cast<std::size_t>(-1);

    // ---- quantities ---------------------------------------------------------------------------------------------

    namespace detail {
        inline constexpr std::uint64_t max_units = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());

        template <std::signed_integral I>
        constexpr std::optional<std::int64_t> units_of(I v) noexcept
        {
            return static_cast<std::int64_t>(v);
        }
        template <std::unsigned_integral I>
        constexpr std::optional<std::int64_t> units_of(I v) noexcept
        {
            if (static_cast<std::uint64_t>(v) > max_units)
                return std::nullopt;
            return static_cast<std::int64_t>(v);
        }
        template <class W>
            requires requires(const W& w) { { w.to_uint64() } -> std::same_as<std::optional<std::uint64_t>>; }
        constexpr std::optional<std::int64_t> units_of(const W& v, bool negative = false) noexcept
        {
            const auto u = v.to_uint64();
            if (!u || *u > max_units)
                return std::nullopt;
            return negative ? -static_cast<std::int64_t>(*u) : static_cast<std::int64_t>(*u);
        }

        template <class Q>
        concept arithmetic_quantity = !std::is_floating_point_v<Q> && !std::same_as<Q, bool> &&
            std::default_initializable<Q> && requires(const Q& a) {
                { a < a } -> std::convertible_to<bool>;
                { a - a } -> std::convertible_to<Q>;
                { a + a } -> std::convertible_to<Q>;
            };
    } // namespace detail

    /// \brief How the waterfall does arithmetic on a quantity. Specialise it for a type of your own.
    /// \ingroup core
    ///
    /// Defined for integers, `uint256` and any type with `+`, `-`, `<` and a zero `Q{}`; for `money` and
    /// `money_of<T>` below. Undefined, and so not a `quantity`, for floating-point types.
    /// \tparam Q The quantity.
    template <class Q>
    struct quantity_traits {};

    /// \brief A quantity with `+`, `-`, `<` and `Q{}` as zero: integers, `uint256`.
    /// \ingroup core
    /// \tparam Q The quantity.
    template <detail::arithmetic_quantity Q>
    struct quantity_traits<Q> {
        /// \brief Zero.
        /// \return `Q{}`.
        static constexpr Q zero(const Q&) noexcept { return Q{}; }
        /// \brief Whether two quantities may be added (always, here).
        /// \return `true`.
        static constexpr bool same_kind(const Q&, const Q&) noexcept { return true; }
        /// \brief `a < b`.
        /// \param a One.
        /// \param b The other.
        /// \return `a < b`.
        static constexpr bool less(const Q& a, const Q& b) noexcept { return a < b; }
        /// \brief `a - b`, `b <= a`.
        /// \param a One.
        /// \param b The other.
        /// \return `a - b`.
        static constexpr Q minus(const Q& a, const Q& b) noexcept { return static_cast<Q>(a - b); }
        /// \brief `a + b`, never beyond a need.
        /// \param a One.
        /// \param b The other.
        /// \return `a + b`.
        static constexpr Q plus(const Q& a, const Q& b) noexcept { return static_cast<Q>(a + b); }
        /// \brief Whether it is a valid need: above zero.
        /// \param q The quantity.
        /// \return `Q{} < q`.
        static constexpr bool positive(const Q& q) noexcept { return Q{} < q; }
        /// \brief The quantity as a signed 64-bit count, for `blended`.
        /// \param q The quantity.
        /// \return The count, or `std::nullopt` when it does not fit.
        static constexpr std::optional<std::int64_t> units(const Q& q) noexcept { return detail::units_of(q); }
    };

    namespace detail {
        // money and money_of<T>: a sign and a magnitude of one asset, with checked add and subtract found by ADL.
        template <class Q>
        concept signed_magnitude = !arithmetic_quantity<Q> && std::default_initializable<Q> && requires(const Q& a) {
            { *add(a, a) } -> std::convertible_to<Q>;
            { *subtract(a, a) } -> std::convertible_to<Q>;
            { a.is_zero() } -> std::same_as<bool>;
            { a.is_negative() } -> std::same_as<bool>;
            { a.asset_of() == a.asset_of() } -> std::convertible_to<bool>;
            units_of(a.magnitude());
        };
    } // namespace detail

    /// \brief `money` and `money_of<T>`: exact amounts of one asset; another asset is a different kind.
    /// \ingroup core
    ///
    /// Found by shape, so this header does not include `money/money.hpp`: a sign and a magnitude, `is_zero()`,
    /// `is_negative()`, `asset_of()`, and the checked `add` and `subtract` found by ADL.
    /// \tparam Q The amount type.
    template <detail::signed_magnitude Q>
    struct quantity_traits<Q> {
        /// \brief Zero of the same asset.
        /// \param like An amount of the asset.
        /// \return Zero.
        static constexpr Q zero(const Q& like) noexcept { return *subtract(like, like); }
        /// \brief The same asset.
        /// \param a One.
        /// \param b The other.
        /// \return Whether the assets agree.
        static constexpr bool same_kind(const Q& a, const Q& b) noexcept { return a.asset_of() == b.asset_of(); }
        /// \brief `a < b`, of one asset.
        /// \param a One.
        /// \param b The other.
        /// \return `a < b`.
        static constexpr bool less(const Q& a, const Q& b) noexcept
        {
            const auto d = subtract(b, a);
            return d && !d->is_zero() && !d->is_negative();
        }
        /// \brief `a - b`, of one asset.
        /// \param a One.
        /// \param b The other.
        /// \return `a - b`.
        static constexpr Q minus(const Q& a, const Q& b) noexcept { return *subtract(a, b); }
        /// \brief `a + b`, of one asset.
        /// \param a One.
        /// \param b The other.
        /// \return `a + b`.
        static constexpr Q plus(const Q& a, const Q& b) noexcept { return *add(a, b); }
        /// \brief Above zero.
        /// \param q The amount.
        /// \return Whether `q > 0`.
        static constexpr bool positive(const Q& q) noexcept { return !q.is_zero() && !q.is_negative(); }
        /// \brief Minor units as a count.
        /// \param q The amount.
        /// \return The count, or `std::nullopt` when it does not fit.
        static constexpr std::optional<std::int64_t> units(const Q& q) noexcept
        {
            return detail::units_of(q.magnitude(), q.is_negative());
        }
    };

    /// \brief An exact quantity the waterfall can move: one with `quantity_traits`, never floating point.
    /// \ingroup core
    template <class Q>
    concept quantity = !std::is_floating_point_v<Q> && std::default_initializable<Q> && requires(const Q& a) {
        { quantity_traits<Q>::zero(a) } -> std::same_as<Q>;
        { quantity_traits<Q>::less(a, a) } -> std::same_as<bool>;
        { quantity_traits<Q>::minus(a, a) } -> std::same_as<Q>;
        { quantity_traits<Q>::plus(a, a) } -> std::same_as<Q>;
        { quantity_traits<Q>::positive(a) } -> std::same_as<bool>;
        { quantity_traits<Q>::same_kind(a, a) } -> std::same_as<bool>;
    };

    // ---- what comes back ------------------------------------------------------------------------------------------

    /// \brief A step's reason, stored in the step: up to 96 characters, a longer one truncated. Not a `std::string`, so
    /// a plan's steps are evaluated and destroyed by the compiler (GCC cannot destroy an array of strings in constant
    /// evaluation), and a step allocates nothing.
    /// \ingroup core
    using reason_type = inplace_string<96>;

    namespace detail {
        /// \brief `text` as a step's reason, truncated to its capacity.
        [[nodiscard]] constexpr reason_type reason_of(std::string_view text) noexcept
        {
            return reason_type::make(text.substr(0, reason_type::capacity())).unwrap();
        }
    } // namespace detail

    /// \brief One tier's record in an outcome.
    /// \ingroup core
    /// \tparam Q      The quantity.
    /// \tparam Detail The fills' detail.
    /// \tparam E      The tiers' error.
    template <class Q, class Detail = no_detail, class E = no_error>
    struct step {
        /// \brief The tier's name.
        std::string_view name;
        /// \brief The nested waterfall it belongs to, empty at the top level.
        std::string_view group;
        /// \brief What happened.
        step_status status = step_status::not_reached;
        /// \brief What it was asked: the least of its caps and the remaining need.
        Q asked{};
        /// \brief What it gave (for a violation, what the action claimed).
        Q got{};
        /// \brief Its `.cost` when it was reached.
        finance::ratio cost{};
        /// \brief Why: the guard's reason, the cap that was zero, the violation.
        reason_type reason;
        /// \brief The cap that bound (named, or empty), when `cap_index` is not 0.
        std::string_view binding_cap;
        /// \brief Which cap bound: 0 for the need itself, 1 for the first cap written, ...
        std::size_t cap_index = 0;
        /// \brief The fill's detail, when it gave anything.
        std::optional<Detail> detail;
        /// \brief The action's error, when it failed.
        std::optional<E> error;
        /// \brief How many times the action was called.
        std::uint32_t attempts = 0;
        /// \brief What became of the fill under `all_or_nothing`.
        undo_status undo = undo_status::none;
        /// \brief The undo's error.
        std::optional<E> undo_error;
        /// \brief The order it was reached in (`npos` when not reached).
        std::size_t sequence = npos;
        /// \brief Its position among the leaves as written.
        std::size_t leaf = 0;

        /// \brief "Not reached".
        static constexpr std::size_t npos = static_cast<std::size_t>(-1);

        /// \brief Whether its fill counts towards the total: taken or partial, and not undone.
        /// \return Whether it does.
        [[nodiscard]] constexpr bool counts() const noexcept
        {
            return (status == step_status::taken || status == step_status::partial) && undo != undo_status::undone;
        }

        /// \brief One line: name, status, quantities, cost and the reason.
        /// \param os The stream.
        void print(std::ostream& os) const;
    };

    /// \brief What a waterfall did (`run`) or would do (`plan`).
    /// \ingroup core
    /// \tparam Q      The quantity.
    /// \tparam Detail The fills' detail.
    /// \tparam E      The tiers' error.
    /// \tparam Leaves The number of steps when it is fixed (the tuple form), else `dynamic_steps`.
    template <class Q, class Detail = no_detail, class E = no_error, std::size_t Leaves = dynamic_steps>
    struct waterfall_outcome {
        /// \brief One step.
        using step_type = step<Q, Detail, E>;
        /// \brief The steps: an array for the tuple form, a vector for the run-time list.
        using steps_type = std::conditional_t<Leaves == dynamic_steps, std::vector<step_type>,
                                              std::array<step_type, Leaves == dynamic_steps ? 1 : Leaves>>;

        /// \brief The need.
        Q requested{};
        /// \brief What was obtained (and not undone).
        Q filled{};
        /// \brief `requested - filled`.
        Q remaining{};
        /// \brief One per leaf tier, in the order tried; the tiers not reached last, as written.
        steps_type steps{};
        /// \brief The verdict.
        outcome_status status = outcome_status::complete;
        /// \brief `fail_with`'s error, or a failed fallback's.
        std::optional<E> error;
        /// \brief The fallback's record, when one ran.
        std::optional<step_type> last_resort;

        /// \brief Whether the need was met.
        /// \return `remaining` is zero.
        [[nodiscard]] constexpr bool complete() const noexcept
        {
            return !quantity_traits<Q>::less(quantity_traits<Q>::zero(requested), remaining);
        }
        /// \brief Whether the policy accepted the outcome: complete, an accepted partial, or a fallback.
        /// \return Whether it did.
        [[nodiscard]] constexpr bool ok() const noexcept
        {
            return status == outcome_status::complete || status == outcome_status::partial ||
                status == outcome_status::fallen_back;
        }

        /// \brief The quantity-weighted cost of what was filled: `sum(got * price) / sum(got)`, exact.
        /// \tparam F `(const step_type&) -> finance::ratio`, such as a price in the detail.
        /// \param price_of The price of a step.
        /// \return The blended price, or `std::nullopt` when nothing was filled or it does not fit 64 bits.
        template <class F>
            requires std::invocable<const F&, const step_type&>
        [[nodiscard]] constexpr std::optional<finance::ratio> blended(const F& price_of) const
        {
            std::optional<finance::ratio> num = finance::ratio{}, den = finance::ratio{};
            for (const auto& s : steps) {
                if (!s.counts() || !num || !den)
                    continue;
                const auto u = quantity_traits<Q>::units(s.got);
                if (!u)
                    return std::nullopt;
                const auto part = finance::multiply(finance::ratio{*u, 1}, price_of(s));
                num = part ? finance::add(*num, *part) : std::nullopt;
                den = finance::add(*den, finance::ratio{*u, 1});
            }
            if (!num || !den || den->is_zero())
                return std::nullopt;
            return finance::multiply(*num, *den->inverse());
        }
        /// \brief `blended(cost)`: the quantity-weighted `.cost` of what was filled.
        /// \return The blended cost, or `std::nullopt` when nothing was filled or it does not fit 64 bits.
        [[nodiscard]] constexpr std::optional<finance::ratio> blended(cost_key) const
        {
            return blended([](const step_type& s) { return s.cost; });
        }

        /// \brief The step of a tier.
        /// \param name The tier's name.
        /// \return The step, or `nullptr`.
        [[nodiscard]] constexpr const step_type* find(std::string_view name) const noexcept
        {
            for (const auto& s : steps)
                if (s.name == name)
                    return &s;
            return nullptr;
        }
        /// \brief What a tier, or a nested waterfall by its name, gave (and kept).
        /// \param name The tier's or the group's name.
        /// \return The quantity.
        [[nodiscard]] constexpr Q from(std::string_view name) const
        {
            Q total = quantity_traits<Q>::zero(requested);
            for (const auto& s : steps)
                if (s.counts() && (s.name == name || s.group == name))
                    total = quantity_traits<Q>::plus(total, s.got);
            return total;
        }
        /// \brief The tiers that could not be used: refused by a guard, or left empty by a cap.
        /// \return Pointers into `steps`, in the order tried.
        [[nodiscard]] constexpr std::vector<const step_type*> excluded() const
        {
            std::vector<const step_type*> out;
            for (const auto& s : steps)
                if (s.status == step_status::refused || s.status == step_status::empty)
                    out.push_back(&s);
            return out;
        }
        /// \brief Why the need was not met, in words: empty when it was.
        /// \return "short by 30 of 100: deposit refused (product closed); okx failed (timeout)", and so on.
        [[nodiscard]] std::string shortfall_reason() const;

        /// \brief The whole record: a line for the totals and the verdict, then one line a step.
        /// \param os The stream.
        void print(std::ostream& os) const;
    };

    // ---- the policies ---------------------------------------------------------------------------------------------

    /// \brief `otherwise(accept_partial)`: return what was got (the default).
    /// \ingroup core
    struct accept_partial_t {};
    /// \brief Return what was got.
    /// \ingroup core
    inline constexpr accept_partial_t accept_partial{};

    /// \brief `otherwise(fail_with(e))`: an error when the need is not met.
    /// \ingroup core
    /// \tparam E The error.
    template <class E>
    struct fail_with_t {
        /// \brief The error.
        E error;
    };
    /// \brief An error when the need is not met.
    /// \ingroup core
    /// \tparam E The error, convertible to the tiers' error.
    /// \param e The error.
    /// \return The policy.
    template <class E>
    [[nodiscard]] constexpr fail_with_t<E> fail_with(E e)
    {
        return {std::move(e)};
    }

    /// \brief `otherwise(at_least(q))`: accepted when at least `q` was filled, failed below.
    /// \ingroup core
    /// \tparam Q The quantity.
    template <class Q>
    struct at_least_t {
        /// \brief The least acceptable fill.
        Q minimum;
    };
    /// \brief Accepted when at least `q` was filled.
    /// \ingroup core
    /// \tparam Q The quantity.
    /// \param q The least acceptable fill.
    /// \return The policy.
    template <class Q>
    [[nodiscard]] constexpr at_least_t<Q> at_least(Q q)
    {
        return {std::move(q)};
    }

    /// \brief `otherwise(all_or_nothing)`: when the need is not met, undo every fill in reverse order.
    /// \ingroup core
    struct all_or_nothing_t {};
    /// \brief Undo every fill in reverse when the need is not met.
    /// \ingroup core
    inline constexpr all_or_nothing_t all_or_nothing{};

    /// \brief `otherwise(fallback(f))`: a last resort for the remainder, `(const Q&, Ctx&) -> result<fill<Q, Detail>, E>`.
    /// \ingroup core
    /// \tparam F The callable.
    template <class F>
    struct fallback_t {
        /// \brief The last resort.
        F last_resort;
    };
    /// \brief A last resort for the remainder.
    /// \ingroup core
    /// \tparam F `(const Q& remaining, Ctx&) -> result<fill<Q, Detail>, E>`.
    /// \param f The last resort.
    /// \return The policy.
    template <class F>
    [[nodiscard]] constexpr fallback_t<F> fallback(F f)
    {
        return {std::move(f)};
    }

    /// \brief `.retry(policy, attempts, wait)`: up to `attempts` calls, `wait(policy, attempt)` between them.
    /// \ingroup core
    /// \tparam P The backoff policy: core's `backoff_policy` (`backoff.hpp`), or the caller's own.
    /// \tparam W `(const P&, std::uint32_t attempt)`: the caller's sleep.
    template <class P, class W>
    struct retry_t {
        /// \brief The backoff policy, for `wait` to read.
        P policy;
        /// \brief The most calls, the first included.
        std::uint32_t attempts;
        /// \brief The caller's sleep, called before each retry with its 0-based number.
        W wait;
    };

    template <class Guard, class Caps, class Cost, class Body, class Undo, class Min, class Retry>
    struct tier_t;
    template <class Policy, class Tiers>
    class basic_waterfall;
    template <class Q, class Ctx, class Detail, class E>
    class any_tier;

    // ---- the engine -----------------------------------------------------------------------------------------------

    namespace detail {
        struct always {};
        struct no_cost {};
        struct no_body {};
        struct no_undo {};
        struct no_min {};
        struct no_retry {};

        template <class>
        inline constexpr bool always_false = false;

        template <class T>
        inline constexpr bool is_tier_v = false;
        template <class G, class Cs, class Co, class B, class U, class M, class R>
        inline constexpr bool is_tier_v<tier_t<G, Cs, Co, B, U, M, R>> = true;

        template <class T>
        inline constexpr bool is_waterfall_v = false;
        template <class P, class Ts>
        inline constexpr bool is_waterfall_v<basic_waterfall<P, Ts>> = true;

        template <class T>
        concept group_tier = is_tier_v<T> && is_waterfall_v<typename T::body_type>;
        template <class T>
        concept leaf_tier = is_tier_v<T> && !is_waterfall_v<typename T::body_type>;

        // The steps a tier contributes, known at compile time for the tuple form.
        template <class Body>
        inline constexpr std::size_t body_leaves_v = 1;
        template <class Tier>
        inline constexpr std::size_t leaf_count_v = body_leaves_v<typename Tier::body_type>;
        template <class P, class... Ts>
        inline constexpr std::size_t body_leaves_v<basic_waterfall<P, std::tuple<Ts...>>> = (leaf_count_v<Ts> + ... + 0);
        template <class P, class T>
        inline constexpr std::size_t body_leaves_v<basic_waterfall<P, std::vector<T>>> = dynamic_steps;

        // The detail and error of a run: the first leaf's action decides.
        template <class R>
        struct fill_types {
            static_assert(always_false<R>, "snicholls::wf: an action returns result<wf::fill<Q, Detail>, E>");
        };
        template <class Q, class D, class E>
        struct fill_types<result<fill<Q, D>, E>> {
            using detail = D;
            using error = E;
        };
        template <class Q, class Ctx, class Tier>
        struct tier_types;
        template <class Q, class Ctx, class Body>
        struct body_types : fill_types<std::remove_cvref_t<std::invoke_result_t<const Body&, const Q&, Ctx&>>> {};
        template <class Q, class Ctx>
        struct body_types<Q, Ctx, no_body> {
            static_assert(always_false<Q>, "snicholls::wf: a tier that runs needs .take(action)");
        };
        template <class Q, class Ctx, class P, class T0, class... Ts>
        struct body_types<Q, Ctx, basic_waterfall<P, std::tuple<T0, Ts...>>> : tier_types<Q, Ctx, T0> {};
        template <class Q, class Ctx, class P, class T>
        struct body_types<Q, Ctx, basic_waterfall<P, std::vector<T>>> : body_types<Q, Ctx, std::vector<T>> {};
        template <class Q, class Ctx, class Q2, class C2, class D, class E>
        struct body_types<Q, Ctx, std::vector<any_tier<Q2, C2, D, E>>> {
            using detail = D;
            using error = E;
        };
        template <class Q, class Ctx, class Tier>
        struct tier_types : body_types<Q, Ctx, typename Tier::body_type> {};

        template <class Tiers, class Q, class Ctx>
        struct run_outcome;
        template <class Tiers, class Q>
        struct plan_outcome;
        template <class... Ts>
        inline constexpr std::size_t steps_of = (leaf_count_v<Ts> + ... + 0);
        template <class... Ts>
        inline constexpr bool fixed_steps = ((leaf_count_v<Ts> != dynamic_steps) && ...);
        template <class T0, class... Ts, class Q, class Ctx>
        struct run_outcome<std::tuple<T0, Ts...>, Q, Ctx> {
            static_assert(fixed_steps<T0, Ts...>, "snicholls::wf: a run-time list nests only inside an any_tier, not in the tuple form");
            using type = waterfall_outcome<Q, typename tier_types<Q, Ctx, T0>::detail, typename tier_types<Q, Ctx, T0>::error,
                                           steps_of<T0, Ts...>>;
        };
        template <class... Ts, class Q>
        struct plan_outcome<std::tuple<Ts...>, Q> {
            static_assert(fixed_steps<Ts...>, "snicholls::wf: a run-time list nests only inside an any_tier, not in the tuple form");
            using type = waterfall_outcome<Q, no_detail, no_error, steps_of<Ts...>>;
        };
        template <class Q2, class C2, class D, class E, class Q, class Ctx>
        struct run_outcome<std::vector<any_tier<Q2, C2, D, E>>, Q, Ctx> {
            using type = waterfall_outcome<Q, D, E>;
        };
        template <class Q2, class C2, class D, class E, class Q>
        struct plan_outcome<std::vector<any_tier<Q2, C2, D, E>>, Q> {
            using type = waterfall_outcome<Q, no_detail, no_error>;
        };

        template <class Ctx>
        struct run_mode {
            Ctx& ctx;
            constexpr const Ctx& view() const noexcept { return ctx; }
        };
        template <class V>
        struct plan_mode {
            const V& quotes;
            constexpr const V& view() const noexcept { return quotes; }
        };

        template <class Q>
        struct cap_result {
            Q value;
            std::size_t index = 0;   // 0: the need bound; k: the k-th cap; min_fill_index: below the minimum
            std::string_view name;
        };
        inline constexpr std::size_t min_fill_index = static_cast<std::size_t>(-1);

        using verdict = result<void, std::string>;

        constexpr void append_number(std::string& s, std::size_t n)
        {
            char digits[20] = {};
            std::size_t i = 0;
            do {
                digits[i++] = static_cast<char>('0' + n % 10);
                n /= 10;
            } while (n != 0);
            while (i != 0)
                s += digits[--i];
        }

        template <class Q>
        constexpr std::string empty_reason(const cap_result<Q>& c)
        {
            if (c.index == min_fill_index)
                return "below the minimum fill";
            std::string s;
            if (c.name.empty()) {
                s = "cap ";
                append_number(s, c.index);
            } else
                s = std::string(c.name);
            return s + " is zero";
        }

        template <class Q>
        constexpr bool is_zero(const Q& q)
        {
            return !quantity_traits<Q>::less(quantity_traits<Q>::zero(q), q);
        }

        constexpr finance::ratio as_ratio(const finance::ratio& r) noexcept { return r; }
        template <std::integral I>
        constexpr finance::ratio as_ratio(I n) noexcept
        {
            return finance::ratio{static_cast<std::int64_t>(n), 1};
        }

        constexpr std::string_view label_of(const auto&) noexcept { return {}; }
        template <class F>
        constexpr std::string_view label_of(const named_t<F>& f) noexcept
        {
            return f.label;
        }

        // Guards: fsm's combinators, evaluated over the context with a reason for every refusal.
        struct guards {
            static constexpr verdict to_verdict(bool held, std::string_view label)
            {
                if (held)
                    return ok();
                return err(std::string(label.empty() ? std::string_view{"guard refused"} : label));
            }
            template <class R>
            static constexpr verdict to_verdict(const result<void, R>& r, std::string_view)
            {
                if (r)
                    return ok();
                return err(std::string(std::string_view(r.unwrap_err_unchecked())));
            }

            template <class C>
            static constexpr verdict check(const always&, const C&)
            {
                return ok();
            }
            template <class G, class C>
                requires std::invocable<const G&, const C&>
            static constexpr verdict check(const G& g, const C& c)
            {
                return to_verdict(g(c), label_of(g));
            }
            template <class F, class C>
            static constexpr verdict check(const fsm::detail::wrapped<F>& w, const C& c)
            {
                return to_verdict(w.f(c), {});
            }
            template <class A, class B, class C>
            static constexpr verdict check(const fsm::detail::and_<A, B>& g, const C& c)
            {
                auto a = check(g.a, c);
                if (!a)
                    return a;
                return check(g.b, c);
            }
            template <class A, class B, class C>
            static constexpr verdict check(const fsm::detail::or_<A, B>& g, const C& c)
            {
                auto a = check(g.a, c);
                if (a)
                    return a;
                auto b = check(g.b, c);
                if (b)
                    return b;
                return err(std::move(a).unwrap_err_unchecked() + "; " + std::move(b).unwrap_err_unchecked());
            }
            template <class G, class C>
            static constexpr verdict check(const fsm::detail::not_<G>& g, const C& c)
            {
                if (!check(g.g, c))
                    return ok();
                const std::string_view label = label_of(g.g);
                return err(std::string(label.empty() ? std::string_view{"a negated guard held"} : label));
            }
        };

        template <class G>
        constexpr G conjoin(const always&, G g)
        {
            return g;
        }
        template <class G0, class G>
        constexpr fsm::detail::and_<G0, G> conjoin(const G0& g0, G g)
        {
            return {g0, std::move(g)};
        }

        template <class... T, class F>
        constexpr void with_tier(const std::tuple<T...>& tiers, std::size_t i, F&& f)
        {
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                ((I == i ? (void)f(std::get<I>(tiers)) : (void)0), ...);
            }(std::index_sequence_for<T...>{});
        }
        template <class T, class F>
        void with_tier(const std::vector<T>& tiers, std::size_t i, F&& f)
        {
            f(tiers[i]);
        }
        template <class... T>
        constexpr std::size_t tier_count(const std::tuple<T...>&) noexcept
        {
            return sizeof...(T);
        }
        template <class T>
        std::size_t tier_count(const std::vector<T>& tiers) noexcept
        {
            return tiers.size();
        }
        template <class... T>
        constexpr std::array<std::size_t, sizeof...(T)> index_buffer(const std::tuple<T...>&) noexcept
        {
            return {};
        }
        template <class T>
        std::vector<std::size_t> index_buffer(const std::vector<T>& tiers)
        {
            return std::vector<std::size_t>(tiers.size());
        }
        template <class S, std::size_t N>
        constexpr void size_steps(std::array<S, N>&, std::size_t) noexcept
        {
        }
        template <class S>
        void size_steps(std::vector<S>& steps, std::size_t n)
        {
            steps.resize(n);
        }

        template <class E2>
        constexpr void set_error(std::optional<no_error>&, const E2&) noexcept
        {
        }
        template <class E, class E2>
        constexpr void set_error(std::optional<E>& slot, const E2& e)
        {
            slot.emplace(e);
        }

        struct engine {
            // ---- one tier: a tier_t ----

            template <leaf_tier T>
            static constexpr std::size_t leaves(const T&) noexcept
            {
                return 1;
            }
            template <group_tier T>
            static constexpr std::size_t leaves(const T& t)
            {
                return t.body.leaves();
            }
            template <class Q, class Ctx, class D, class E>
            static std::size_t leaves(const any_tier<Q, Ctx, D, E>& t)
            {
                return t.leaves();
            }

            template <class T, class C>
                requires is_tier_v<T>
            static constexpr finance::ratio price(const T& t, const C& c)
            {
                return price_of(t.cost_fn, c);
            }
            template <class Q, class Ctx, class D, class E, class C>
            static finance::ratio price(const any_tier<Q, Ctx, D, E>& t, const C& c)
            {
                return t.price(c);
            }
            template <class C>
            static constexpr finance::ratio price_of(const no_cost&, const C&) noexcept
            {
                return {};
            }
            template <class F, class C>
            static constexpr finance::ratio price_of(const F& f, const C& c)
            {
                return as_ratio(f(c));
            }

            template <class T, class C>
                requires is_tier_v<T>
            static constexpr verdict admit(const T& t, const C& c)
            {
                return guards::check(t.guard, c);
            }
            template <class Q, class Ctx, class D, class E, class C>
            static verdict admit(const any_tier<Q, Ctx, D, E>& t, const C& c)
            {
                return t.admit(c);
            }

            template <class T, class C, class Q>
                requires is_tier_v<T>
            static constexpr cap_result<Q> capacity(const T& t, const C& c, const Q& remaining)
            {
                using QT = quantity_traits<Q>;
                cap_result<Q> out{remaining, 0, {}};
                std::size_t k = 0;
                const auto consider = [&](const auto& f) {
                    ++k;
                    Q v = static_cast<Q>(f(c));
                    if (QT::less(v, QT::zero(remaining)))
                        v = QT::zero(remaining);
                    if (QT::less(v, out.value))
                        out = cap_result<Q>{v, k, label_of(f)};
                };
                std::apply([&](const auto&... f) { (consider(f), ...); }, t.caps);
                apply_min(t.min_quantity, out);
                return out;
            }
            template <class Q, class Ctx, class D, class E, class C>
            static cap_result<Q> capacity(const any_tier<Q, Ctx, D, E>& t, const C& c, const Q& remaining)
            {
                return t.capacity(c, remaining);
            }
            template <class Q>
            static constexpr void apply_min(const no_min&, cap_result<Q>&) noexcept
            {
            }
            template <class M, class Q>
            static constexpr void apply_min(const M& minimum, cap_result<Q>& out)
            {
                if (quantity_traits<Q>::less(out.value, static_cast<Q>(minimum)))
                    out = cap_result<Q>{quantity_traits<Q>::zero(out.value), min_fill_index, {}};
            }

            template <leaf_tier T, class S>
            static constexpr void label(const T& t, S* s, std::string_view group_name, std::size_t& next)
            {
                s->name = t.name;
                s->group = group_name;
                s->leaf = next++;
            }
            template <group_tier T, class S>
            static constexpr void label(const T& t, S* s, std::string_view, std::size_t& next)
            {
                label_all(t.body.tiers(), s, t.name, next);
            }
            template <class Q, class Ctx, class D, class E, class S>
            static void label(const any_tier<Q, Ctx, D, E>& t, S* s, std::string_view group_name, std::size_t& next)
            {
                t.label(s, group_name, next);
            }
            template <class Tiers, class S>
            static constexpr void label_all(const Tiers& tiers, S* s, std::string_view group_name, std::size_t& next)
            {
                for (std::size_t i = 0; i < tier_count(tiers); ++i)
                    with_tier(tiers, i, [&](const auto& t) {
                        label(t, s, group_name, next);
                        s += leaves(t);
                    });
            }

            template <leaf_tier T, class C, class S>
            static constexpr void stamp(const T& t, const C& c, S* s)
            {
                s->cost = price(t, c);
            }
            template <group_tier T, class C, class S>
            static constexpr void stamp(const T&, const C&, S*) noexcept
            {
            }
            template <class Q, class Ctx, class D, class E, class C, class S>
            static void stamp(const any_tier<Q, Ctx, D, E>& t, const C& c, S* s)
            {
                t.stamp(c, s);
            }

            // A leaf, run: call the action (with its retries) and record what it said.
            template <leaf_tier T, class Ctx, class Q, class S>
            static constexpr Q execute(const T& t, run_mode<Ctx>& m, const Q& asked, S* s, std::size_t& seq, bool& violated)
            {
                using QT = quantity_traits<Q>;
                static_assert(!std::is_same_v<typename T::body_type, no_body>, "snicholls::wf: a tier that runs needs .take(action)");
                s->asked = asked;
                s->sequence = seq++;
                auto r = attempt(t.retry_rule, t.body, asked, m.ctx, s->attempts);
                if (!r) {
                    s->status = step_status::failed;
                    s->error.emplace(std::move(r).unwrap_err_unchecked());
                    return QT::zero(asked);
                }
                auto f = std::move(r).unwrap_unchecked();
                s->got = f.quantity;
                if (!QT::same_kind(f.quantity, asked) || QT::less(asked, f.quantity)) {
                    s->status = step_status::violation;
                    s->reason = reason_of(QT::same_kind(f.quantity, asked) ? "filled more than it was asked" : "filled another kind");
                    violated = true;
                    return QT::zero(asked);
                }
                s->detail.emplace(std::move(f.detail));
                s->status = QT::less(f.quantity, asked) ? step_status::partial : step_status::taken;
                return f.quantity;
            }
            // A leaf, planned: it would fill all it is asked.
            template <leaf_tier T, class V, class Q, class S>
            static constexpr Q execute(const T&, plan_mode<V>&, const Q& asked, S* s, std::size_t& seq, bool&)
            {
                s->asked = asked;
                s->got = asked;
                s->status = step_status::taken;
                s->sequence = seq++;
                return asked;
            }
            // A nested waterfall, either way: its own order and stop rule, over its own leaves.
            template <group_tier T, class M, class Q, class S>
            static constexpr Q execute(const T& t, M& m, const Q& asked, S* s, std::size_t& seq, bool& violated)
            {
                return flow(t.body.tiers(), t.body.order(), t.body.stop(), asked, m, s, seq, violated);
            }
            template <class Q, class Ctx, class D, class E, class M, class S>
            static Q execute(const any_tier<Q, Ctx, D, E>& t, M& m, const Q& asked, S* s, std::size_t& seq, bool& violated)
            {
                return t.execute(m, asked, s, seq, violated);
            }

            // every_tier after the need is met: a nested waterfall's own guards and caps are recorded too.
            template <leaf_tier T, class M, class Q, class S>
            static constexpr void inspect(const T&, M&, const Q&, S*, std::size_t&) noexcept
            {
            }
            template <group_tier T, class M, class Q, class S>
            static constexpr void inspect(const T& t, M& m, const Q& need, S* s, std::size_t& seq)
            {
                bool violated = false;
                (void)flow(t.body.tiers(), t.body.order(), stop_rule::every_tier, need, m, s, seq, violated, true);
            }
            template <class Q, class Ctx, class D, class E, class M, class S>
            static void inspect(const any_tier<Q, Ctx, D, E>& t, M& m, const Q& need, S* s, std::size_t& seq)
            {
                t.inspect(m, need, s, seq);
            }

            template <class A, class Q, class Ctx>
            static constexpr auto attempt(const no_retry&, const A& action, const Q& asked, Ctx& ctx, std::uint32_t& calls)
            {
                calls = 1;
                return action(asked, ctx);
            }
            template <class P, class W, class A, class Q, class Ctx>
            static constexpr auto attempt(const retry_t<P, W>& r, const A& action, const Q& asked, Ctx& ctx, std::uint32_t& calls)
            {
                auto out = action(asked, ctx);
                calls = 1;
                for (std::uint32_t k = 0; !out && calls < r.attempts; ++k, ++calls) {
                    r.wait(r.policy, k);
                    out = action(asked, ctx);
                }
                return out;
            }

            // Undo one leaf's fill, found by its position among the leaves as written.
            template <leaf_tier T, class S, class Ctx>
            static constexpr void undo_leaf(const T& t, std::size_t, S& s, Ctx& ctx)
            {
                undo_with(t.undo_fn, s, ctx);
            }
            template <group_tier T, class S, class Ctx>
            static constexpr void undo_leaf(const T& t, std::size_t k, S& s, Ctx& ctx)
            {
                rollback(t.body.tiers(), k, s, ctx);
            }
            template <class Q, class C2, class D, class E, class S, class Ctx>
            static void undo_leaf(const any_tier<Q, C2, D, E>& t, std::size_t k, S& s, Ctx& ctx)
            {
                t.rollback(k, s, ctx);
            }
            template <class S, class Ctx>
            static constexpr void undo_with(const no_undo&, S& s, Ctx&) noexcept
            {
                s.undo = undo_status::unavailable;
            }
            template <class U, class S, class Ctx>
            static constexpr void undo_with(const U& undo, S& s, Ctx& ctx)
            {
                using Q = std::remove_cvref_t<decltype(s.got)>;
                using D = typename std::remove_cvref_t<decltype(s.detail)>::value_type;
                auto r = undo(fill<Q, D>{s.got, *s.detail}, ctx);
                if (r)
                    s.undo = undo_status::undone;
                else {
                    s.undo = undo_status::failed;
                    s.undo_error.emplace(std::move(r).unwrap_err_unchecked());
                }
            }
            template <class Tiers, class S, class Ctx>
            static constexpr void rollback(const Tiers& tiers, std::size_t leaf_index, S& s, Ctx& ctx)
            {
                std::size_t at = 0;
                for (std::size_t i = 0; i < tier_count(tiers); ++i)
                    with_tier(tiers, i, [&](const auto& t) {
                        const std::size_t width = leaves(t);
                        if (leaf_index >= at && leaf_index < at + width)
                            undo_leaf(t, leaf_index - at, s, ctx);
                        at += width;
                    });
            }

            template <class S>
            static constexpr void mark(S* s, std::size_t width, step_status status, std::string_view reason, std::size_t& seq)
            {
                for (std::size_t j = 0; j < width; ++j) {
                    s[j].status = status;
                    s[j].reason = reason_of(reason);
                    s[j].sequence = seq++;
                }
            }

            // ---- the waterfall: choose, guard, cap, take; re-planned at every step ----

            template <class Tiers, class Q, class M, class S>
            static constexpr Q flow(const Tiers& tiers, order_rule order, stop_rule stop, const Q& need, M& m, S* steps,
                                    std::size_t& seq, bool& violated, bool audit = false)
            {
                using QT = quantity_traits<Q>;
                const std::size_t n = tier_count(tiers);
                auto offset = index_buffer(tiers);
                auto tried = index_buffer(tiers);
                for (std::size_t i = 0, at = 0; i < n; ++i)
                    with_tier(tiers, i, [&](const auto& t) {
                        offset[i] = at;
                        at += leaves(t);
                    });
                Q remaining = need;
                bool succeeded = false;
                for (std::size_t round = 0; round < n && !violated; ++round) {
                    const bool done = audit || is_zero(remaining) || (stop == stop_rule::first_success && succeeded);
                    if (done && stop != stop_rule::every_tier)
                        break;
                    std::size_t best = n;
                    finance::ratio best_price{};
                    for (std::size_t i = 0; i < n; ++i) {
                        if (tried[i] != 0)
                            continue;
                        if (order == order_rule::written) {
                            best = i;
                            break;
                        }
                        finance::ratio p{};
                        with_tier(tiers, i, [&](const auto& t) { p = price(t, m.view()); });
                        if (best == n || p < best_price) {
                            best = i;
                            best_price = p;
                        }
                    }
                    tried[best] = 1;
                    S* s = steps + offset[best];
                    with_tier(tiers, best, [&](const auto& t) {
                        const std::size_t width = leaves(t);
                        stamp(t, m.view(), s);
                        auto v = admit(t, m.view());
                        if (!v) {
                            mark(s, width, step_status::refused, v.unwrap_err_unchecked(), seq);
                            return;
                        }
                        const auto cap = capacity(t, m.view(), done ? need : remaining);
                        if (is_zero(cap.value)) {
                            mark(s, width, step_status::empty, empty_reason(cap), seq);
                            for (std::size_t j = 0; j < width; ++j) {
                                s[j].binding_cap = cap.name;
                                s[j].cap_index = cap.index;
                            }
                            return;
                        }
                        if (done) {   // every_tier after the need is met: usable, but nothing left to ask
                            inspect(t, m, cap.value, s, seq);
                            return;
                        }
                        const Q got = execute(t, m, cap.value, s, seq, violated);
                        if (width == 1) {
                            s->binding_cap = cap.name;
                            s->cap_index = cap.index;
                        }
                        remaining = QT::minus(remaining, got);
                        succeeded = succeeded || !is_zero(got);
                    });
                }
                return QT::minus(need, remaining);
            }

            // ---- the exhausted policies ----

            template <class O, class Tiers, class M>
            static constexpr void settle(const accept_partial_t&, O& out, const Tiers&, M&)
            {
                out.status = out.complete() ? outcome_status::complete : outcome_status::partial;
            }
            template <class E, class O, class Tiers, class M>
            static constexpr void settle(const fail_with_t<E>& p, O& out, const Tiers&, M&)
            {
                out.status = out.complete() ? outcome_status::complete : outcome_status::failed;
                if (!out.complete())
                    set_error(out.error, p.error);
            }
            template <class Q2, class O, class Tiers, class M>
            static constexpr void settle(const at_least_t<Q2>& p, O& out, const Tiers&, M&)
            {
                using Q = std::remove_cvref_t<decltype(out.filled)>;
                out.status = out.complete() ? outcome_status::complete
                    : !quantity_traits<Q>::less(out.filled, static_cast<Q>(p.minimum)) ? outcome_status::partial
                                                                                         : outcome_status::failed;
            }
            template <class O, class Tiers, class Ctx>
            static constexpr void settle(const all_or_nothing_t&, O& out, const Tiers& tiers, run_mode<Ctx>& m)
            {
                using Q = std::remove_cvref_t<decltype(out.filled)>;
                if (out.complete()) {
                    out.status = outcome_status::complete;
                    return;
                }
                bool all_undone = true;
                for (std::size_t i = out.steps.size(); i-- != 0;) {
                    auto& s = out.steps[i];
                    if (!s.counts())
                        continue;
                    rollback(tiers, s.leaf, s, m.ctx);
                    if (s.undo == undo_status::undone)
                        out.filled = quantity_traits<Q>::minus(out.filled, s.got);
                    else
                        all_undone = false;
                }
                out.remaining = quantity_traits<Q>::minus(out.requested, out.filled);
                out.status = all_undone ? outcome_status::undone : outcome_status::undo_failed;
            }
            template <class O, class Tiers, class V>
            static constexpr void settle(const all_or_nothing_t&, O& out, const Tiers&, plan_mode<V>&)
            {
                using Q = std::remove_cvref_t<decltype(out.filled)>;
                if (out.complete()) {
                    out.status = outcome_status::complete;
                    return;
                }
                for (auto& s : out.steps)
                    if (s.counts())
                        s.undo = undo_status::undone;   // what would be done; nothing is called
                out.filled = quantity_traits<Q>::zero(out.requested);
                out.remaining = out.requested;
                out.status = outcome_status::undone;
            }
            template <class F, class O, class Tiers, class Ctx>
            static constexpr void settle(const fallback_t<F>& p, O& out, const Tiers&, run_mode<Ctx>& m)
            {
                using Q = std::remove_cvref_t<decltype(out.filled)>;
                using QT = quantity_traits<Q>;
                if (out.complete()) {
                    out.status = outcome_status::complete;
                    return;
                }
                auto& s = out.last_resort.emplace();
                s.name = "fallback";
                s.asked = out.remaining;
                s.got = QT::zero(out.remaining);
                s.attempts = 1;
                auto r = p.last_resort(out.remaining, m.ctx);
                if (!r) {
                    s.status = step_status::failed;
                    s.error.emplace(r.unwrap_err_unchecked());
                    out.error.emplace(std::move(r).unwrap_err_unchecked());
                    out.status = outcome_status::failed;
                    return;
                }
                auto f = std::move(r).unwrap_unchecked();
                s.got = f.quantity;
                if (!QT::same_kind(f.quantity, out.remaining) || QT::less(out.remaining, f.quantity)) {
                    s.status = step_status::violation;
                    s.reason = reason_of("filled more than it was asked");
                    out.status = outcome_status::violation;
                    return;
                }
                s.status = QT::less(f.quantity, out.remaining) ? step_status::partial : step_status::taken;
                s.detail.emplace(std::move(f.detail));
                out.remaining = QT::minus(out.remaining, f.quantity);
                out.filled = QT::minus(out.requested, out.remaining);
                out.status = outcome_status::fallen_back;
            }
            template <class F, class O, class Tiers, class V>
            static constexpr void settle(const fallback_t<F>&, O& out, const Tiers&, plan_mode<V>&)
            {
                out.status = out.complete() ? outcome_status::complete : outcome_status::fallen_back;
            }

            template <class S>
            static constexpr bool before(const S& a, const S& b) noexcept
            {
                return a.sequence != b.sequence ? a.sequence < b.sequence : a.leaf < b.leaf;
            }

            template <class W, class Q, class M, class O>
            static constexpr O top(const W& w, const Q& need, M& m, O out)
            {
                static_assert(quantity<Q>, "snicholls::wf: Q must be an exact quantity: an integer, uint256, money, "
                                           "money_of<T>, or a type with wf::quantity_traits; never floating point");
                using QT = quantity_traits<Q>;
                size_steps(out.steps, w.leaves());
                out.requested = need;
                out.filled = QT::zero(need);
                out.remaining = need;
                std::size_t next = 0;
                label_all(w.tiers(), out.steps.data(), {}, next);
                for (auto& s : out.steps)
                    s.asked = s.got = QT::zero(need);
                if (!QT::positive(need)) {
                    out.status = outcome_status::invalid_need;
                    return out;
                }
                std::size_t seq = 0;
                bool violated = false;
                out.filled = flow(w.tiers(), w.order(), w.stop(), need, m, out.steps.data(), seq, violated);
                out.remaining = QT::minus(need, out.filled);
                for (std::size_t i = 1; i < out.steps.size(); ++i)   // into the order tried; a few steps, so by insertion
                    for (std::size_t j = i; j > 0 && before(out.steps[j], out.steps[j - 1]); --j)
                        std::swap(out.steps[j], out.steps[j - 1]);
                if (violated) {
                    out.status = outcome_status::violation;
                    return out;
                }
                settle(w.policy(), out, w.tiers(), m);
                return out;
            }
        };
    } // namespace detail

    // ---- a tier ---------------------------------------------------------------------------------------------------

    /// \brief One preference: a name, a guard, caps, a cost, an action (or a nested waterfall), and its decorators.
    /// \ingroup core
    ///
    /// Made by `tier("name")` and the builders below, each of which returns a new tier with one part added; the
    /// parts' types are in the tier's type, so the tuple form inlines everything.
    /// \tparam Guard The guard (`when`).
    /// \tparam Caps  A `std::tuple` of the caps (`cap`).
    /// \tparam Cost  The cost (`cost`).
    /// \tparam Body  The action or the nested waterfall (`take`).
    /// \tparam Undo  The undo (`undo`).
    /// \tparam Min   The minimum fill (`min_fill`).
    /// \tparam Retry The retry rule (`retry`).
    template <class Guard, class Caps, class Cost, class Body, class Undo, class Min, class Retry>
    struct tier_t {
        /// \brief The body's type: an action, a `basic_waterfall`, or none yet.
        using body_type = Body;

        /// \brief The name; must outlive the waterfall and its outcomes.
        std::string_view name;
        /// \brief The guard.
        Guard guard;
        /// \brief The caps.
        Caps caps;
        /// \brief The cost.
        Cost cost_fn;
        /// \brief The action or nested waterfall.
        Body body;
        /// \brief The undo.
        Undo undo_fn;
        /// \brief The minimum fill.
        Min min_quantity;
        /// \brief The retry rule.
        Retry retry_rule;

        /// \brief `.when(g)`: tried only if `g` holds over the context; a second `when` is `&&` with the first.
        /// \tparam G A guard: `(const Ctx&) -> bool` or `-> result<void, R>`, `named(...)`, or `&&`, `||`, `!` of them.
        /// \param g The guard.
        /// \return The tier with the guard.
        template <class G>
        [[nodiscard]] constexpr auto when(G g) const
        {
            auto both = detail::conjoin(guard, std::move(g));
            return tier_t<decltype(both), Caps, Cost, Body, Undo, Min, Retry>{name, both, caps, cost_fn, body, undo_fn, min_quantity, retry_rule};
        }
        /// \brief `.cap(f...)`: the most it can take, the least of these and the remaining need.
        /// \tparam F `(const Ctx&) -> Q`, or `named(...)` of one.
        /// \param f The caps, in addition to any already given.
        /// \return The tier with the caps.
        template <class... F>
        [[nodiscard]] constexpr auto cap(F... f) const
        {
            auto all = std::tuple_cat(caps, std::tuple<F...>{std::move(f)...});
            return tier_t<Guard, decltype(all), Cost, Body, Undo, Min, Retry>{name, guard, all, cost_fn, body, undo_fn, min_quantity, retry_rule};
        }
        /// \brief `.cost(f)`: its cost, for `order_by(cost, ...)` and `blended(cost)`.
        /// \tparam F `(const Ctx&) -> finance::ratio` or an integer.
        /// \param f The cost.
        /// \return The tier with the cost.
        template <class F>
        [[nodiscard]] constexpr auto cost(F f) const
        {
            return tier_t<Guard, Caps, F, Body, Undo, Min, Retry>{name, guard, caps, std::move(f), body, undo_fn, min_quantity, retry_rule};
        }
        /// \brief `.take(action)`: `(const Q& asked, Ctx&) -> result<fill<Q, Detail>, E>`, or a nested waterfall.
        /// \tparam A The action, or a `basic_waterfall`.
        /// \param a The action.
        /// \return The tier with the action.
        template <class A>
        [[nodiscard]] constexpr auto take(A a) const
        {
            return tier_t<Guard, Caps, Cost, A, Undo, Min, Retry>{name, guard, caps, cost_fn, std::move(a), undo_fn, min_quantity, retry_rule};
        }
        /// \brief `.undo(f)`: `(const fill<Q, Detail>&, Ctx&) -> result<void, E>`, for `all_or_nothing`.
        /// \tparam F The undo.
        /// \param f The undo.
        /// \return The tier with the undo.
        template <class F>
        [[nodiscard]] constexpr auto undo(F f) const
        {
            return tier_t<Guard, Caps, Cost, Body, F, Min, Retry>{name, guard, caps, cost_fn, body, std::move(f), min_quantity, retry_rule};
        }
        /// \brief `.min_fill(q)`: not worth trying for less than `q`; below it the tier is `empty`.
        /// \tparam M The quantity, convertible to Q.
        /// \param q The minimum.
        /// \return The tier with the minimum.
        template <class M>
        [[nodiscard]] constexpr auto min_fill(M q) const
        {
            return tier_t<Guard, Caps, Cost, Body, Undo, M, Retry>{name, guard, caps, cost_fn, body, undo_fn, std::move(q), retry_rule};
        }
        /// \brief `.retry(policy, attempts, wait)`: up to `attempts` calls while the action fails.
        /// \tparam P The backoff policy, core's `backoff_policy` (`backoff.hpp`) or any other.
        /// \tparam W `(const P&, std::uint32_t retry)`: the caller's sleep, e.g. for `backoff_delay`.
        /// \param policy   The backoff policy, passed to `wait`.
        /// \param attempts The most calls, the first included.
        /// \param wait     Called before each retry with its 0-based number.
        /// \return The tier with the retry rule.
        template <class P, class W>
        [[nodiscard]] constexpr auto retry(P policy, std::uint32_t attempts, W wait) const
        {
            return tier_t<Guard, Caps, Cost, Body, Undo, Min, retry_t<P, W>>{name, guard, caps, cost_fn, body, undo_fn, min_quantity,
                                                                          retry_t<P, W>{std::move(policy), attempts, std::move(wait)}};
        }
    };

    /// \brief A new tier, with a name and nothing else yet.
    /// \ingroup core
    /// \param name The name; must outlive the waterfall and its outcomes.
    /// \return The tier.
    [[nodiscard]] constexpr auto tier(std::string_view name)
    {
        return tier_t<detail::always, std::tuple<>, detail::no_cost, detail::no_body, detail::no_undo, detail::no_min,
                      detail::no_retry>{name, {}, {}, {}, {}, {}, {}, {}};
    }

    // ---- the waterfall --------------------------------------------------------------------------------------------

    /// \brief The tiers, their order, the stop rule and the exhausted policy.
    /// \ingroup core
    /// \tparam Policy The exhausted policy.
    /// \tparam Tiers  `std::tuple<tier_t...>` (fixed in code) or `std::vector<any_tier<...>>` (configured).
    template <class Policy, class Tiers>
    class basic_waterfall {
    public:
        /// \brief The waterfall over `tiers`.
        /// \param tiers  The tiers.
        /// \param order  Their order.
        /// \param stop   The stop rule.
        /// \param policy The exhausted policy.
        constexpr basic_waterfall(Tiers tiers, order_rule order, stop_rule stop, Policy policy)
            : tiers_(std::move(tiers)), order_(order), stop_(stop), policy_(std::move(policy))
        {
        }

        /// \brief `order_by(cost, then_written_order)`: cheapest first, ties by the written order.
        /// \return The waterfall, reordered.
        [[nodiscard]] constexpr basic_waterfall order_by(cost_key, then_written_order_t) const
        {
            return {tiers_, order_rule::cheapest_first, stop_, policy_};
        }
        /// \brief `until(filled)`, `until(first_success)` or `until(every_tier)`.
        /// \param rule The stop rule.
        /// \return The waterfall with it.
        [[nodiscard]] constexpr basic_waterfall until(stop_rule rule) const { return {tiers_, order_, rule, policy_}; }
        /// \brief `otherwise(accept_partial)`, `fail_with(e)`, `at_least(q)`, `all_or_nothing` or `fallback(f)`.
        /// \tparam P The policy.
        /// \param policy The policy.
        /// \return The waterfall with it.
        template <class P>
        [[nodiscard]] constexpr basic_waterfall<P, Tiers> otherwise(P policy) const
        {
            return {tiers_, order_, stop_, std::move(policy)};
        }

        /// \brief Runs it: guards, caps and costs over `ctx`, the actions called, re-planned at every step.
        /// \tparam Q   The quantity.
        /// \tparam Ctx The context.
        /// \param need The need.
        /// \param ctx  The context, passed to every callable (`const` to guards, caps and costs).
        /// \return What happened.
        template <class Q, class Ctx>
        [[nodiscard]] constexpr auto operator()(const Q& need, Ctx& ctx) const
        {
            using out_t = typename detail::run_outcome<Tiers, Q, Ctx>::type;
            detail::run_mode<Ctx> m{ctx};
            return detail::engine::top(*this, need, m, out_t{});
        }
        /// \brief Plans it: the same guards, caps and costs over `quotes`, every tier filling what it is asked; no
        /// action called. `constexpr` for the tuple form.
        /// \tparam Q The quantity.
        /// \tparam V The quotes.
        /// \param need   The need.
        /// \param quotes The caller's data, passed to guards, caps and costs.
        /// \return What would happen.
        template <class Q, class V>
        [[nodiscard]] constexpr auto plan(const Q& need, const V& quotes) const
        {
            using out_t = typename detail::plan_outcome<Tiers, Q>::type;
            detail::plan_mode<V> m{quotes};
            return detail::engine::top(*this, need, m, out_t{});
        }

        /// \brief The tiers.
        /// \return They.
        [[nodiscard]] constexpr const Tiers& tiers() const noexcept { return tiers_; }
        /// \brief The order.
        /// \return It.
        [[nodiscard]] constexpr order_rule order() const noexcept { return order_; }
        /// \brief The stop rule.
        /// \return It.
        [[nodiscard]] constexpr stop_rule stop() const noexcept { return stop_; }
        /// \brief The exhausted policy.
        /// \return It.
        [[nodiscard]] constexpr const Policy& policy() const noexcept { return policy_; }
        /// \brief The number of steps an outcome has: the leaves, nested waterfalls' included.
        /// \return It.
        [[nodiscard]] constexpr std::size_t leaves() const
        {
            std::size_t n = 0;
            for (std::size_t i = 0; i < detail::tier_count(tiers_); ++i)
                detail::with_tier(tiers_, i, [&](const auto& t) { n += detail::engine::leaves(t); });
            return n;
        }

    private:
        Tiers tiers_;
        order_rule order_;
        stop_rule stop_;
        Policy policy_;
    };

    /// \brief A waterfall over tiers fixed in code: zero overhead, `constexpr` plans.
    /// \ingroup core
    /// \tparam T The tiers, each made by `tier(...)`.
    /// \param tiers The tiers, in order of preference.
    /// \return The waterfall: written order, `until(filled)`, `otherwise(accept_partial)`.
    template <class... T>
        requires(sizeof...(T) > 0 && (detail::is_tier_v<T> && ...))
    [[nodiscard]] constexpr basic_waterfall<accept_partial_t, std::tuple<T...>> waterfall(T... tiers)
    {
        return {std::tuple<T...>{std::move(tiers)...}, order_rule::written, stop_rule::until_filled, accept_partial};
    }

    // ---- the run-time list ----------------------------------------------------------------------------------------

    namespace detail {
        // The type erasure behind any_tier: one virtual call per operation of the engine.
        template <class Q, class Ctx, class Detail, class E>
        struct erased_tier {
            using run_step = step<Q, Detail, E>;
            using plan_step = step<Q, no_detail, no_error>;
            using run_m = run_mode<Ctx>;
            using plan_m = plan_mode<Ctx>;

            struct concept_t {
                virtual ~concept_t() = default;
                virtual std::string_view name() const = 0;
                virtual std::size_t leaves() const = 0;
                virtual finance::ratio price(const Ctx&) const = 0;
                virtual verdict admit(const Ctx&) const = 0;
                virtual cap_result<Q> capacity(const Ctx&, const Q&) const = 0;
                virtual void label(run_step*, std::string_view, std::size_t&) const = 0;
                virtual void label(plan_step*, std::string_view, std::size_t&) const = 0;
                virtual void stamp(const Ctx&, run_step*) const = 0;
                virtual void stamp(const Ctx&, plan_step*) const = 0;
                virtual Q execute(run_m&, const Q&, run_step*, std::size_t&, bool&) const = 0;
                virtual Q execute(plan_m&, const Q&, plan_step*, std::size_t&, bool&) const = 0;
                virtual void inspect(run_m&, const Q&, run_step*, std::size_t&) const = 0;
                virtual void inspect(plan_m&, const Q&, plan_step*, std::size_t&) const = 0;
                virtual void rollback(std::size_t, run_step&, Ctx&) const = 0;
            };
            template <class T>
            struct model final : concept_t {
                T t;
                explicit model(T tier) : t(std::move(tier)) {}
                using E_ = engine;
                std::string_view name() const override { return t.name; }
                std::size_t leaves() const override { return E_::leaves(t); }
                finance::ratio price(const Ctx& c) const override { return E_::price(t, c); }
                verdict admit(const Ctx& c) const override { return E_::admit(t, c); }
                cap_result<Q> capacity(const Ctx& c, const Q& r) const override { return E_::capacity(t, c, r); }
                void label(run_step* s, std::string_view g, std::size_t& n) const override { E_::label(t, s, g, n); }
                void label(plan_step* s, std::string_view g, std::size_t& n) const override { E_::label(t, s, g, n); }
                void stamp(const Ctx& c, run_step* s) const override { E_::stamp(t, c, s); }
                void stamp(const Ctx& c, plan_step* s) const override { E_::stamp(t, c, s); }
                Q execute(run_m& m, const Q& q, run_step* s, std::size_t& seq, bool& v) const override
                {
                    return E_::execute(t, m, q, s, seq, v);
                }
                Q execute(plan_m& m, const Q& q, plan_step* s, std::size_t& seq, bool& v) const override
                {
                    return E_::execute(t, m, q, s, seq, v);
                }
                void inspect(run_m& m, const Q& q, run_step* s, std::size_t& seq) const override { E_::inspect(t, m, q, s, seq); }
                void inspect(plan_m& m, const Q& q, plan_step* s, std::size_t& seq) const override { E_::inspect(t, m, q, s, seq); }
                void rollback(std::size_t k, run_step& s, Ctx& c) const override { E_::undo_leaf(t, k, s, c); }
            };
        };
    } // namespace detail

    /// \brief Any tier, type-erased, for a waterfall whose tiers and order come from configuration.
    /// \ingroup core
    ///
    /// Holds a tier made by `tier(...)` (a nested waterfall of either form included) behind a `std::shared_ptr`, so
    /// copies share it. Every operation is one virtual call.
    /// \tparam Q      The quantity.
    /// \tparam Ctx    The context of `run` and of `plan`.
    /// \tparam Detail The fills' detail.
    /// \tparam E      The tiers' error.
    template <class Q, class Ctx, class Detail = no_detail, class E = no_error>
    class any_tier {
        using erased = detail::erased_tier<Q, Ctx, Detail, E>;
        using run_step = typename erased::run_step;
        using run_m = typename erased::run_m;
        using concept_t = typename erased::concept_t;
        template <class T>
        using model = typename erased::template model<T>;

        std::shared_ptr<const concept_t> self_;

    public:
        /// \brief Erases `tier`.
        /// \tparam T A tier made by `tier(...)`.
        /// \param tier The tier.
        template <class T>
            requires detail::is_tier_v<T>
        any_tier(T tier) : self_(std::make_shared<const model<T>>(std::move(tier)))   // NOLINT: implicit by design
        {
        }

        /// \brief The tier's name.
        /// \return It.
        [[nodiscard]] std::string_view name() const { return self_->name(); }

        /// \cond SNICHOLLS_INTERNAL
        std::size_t leaves() const { return self_->leaves(); }
        finance::ratio price(const Ctx& c) const { return self_->price(c); }
        detail::verdict admit(const Ctx& c) const { return self_->admit(c); }
        detail::cap_result<Q> capacity(const Ctx& c, const Q& r) const { return self_->capacity(c, r); }
        template <class S>
        void label(S* s, std::string_view g, std::size_t& n) const { self_->label(s, g, n); }
        template <class S>
        void stamp(const Ctx& c, S* s) const { self_->stamp(c, s); }
        template <class M, class S>
        Q execute(M& m, const Q& q, S* s, std::size_t& seq, bool& v) const { return self_->execute(m, q, s, seq, v); }
        template <class M, class S>
        void inspect(M& m, const Q& q, S* s, std::size_t& seq) const { self_->inspect(m, q, s, seq); }
        void rollback(std::size_t k, run_step& s, Ctx& c) const { self_->rollback(k, s, c); }
        /// \endcond
    };

    /// \brief A waterfall over a run-time list of tiers.
    /// \ingroup core
    /// \tparam Q      The quantity.
    /// \tparam Ctx    The context.
    /// \tparam Detail The fills' detail.
    /// \tparam E      The tiers' error.
    /// \param tiers The tiers, in order of preference.
    /// \return The waterfall: written order, `until(filled)`, `otherwise(accept_partial)`.
    template <class Q, class Ctx, class Detail, class E>
    [[nodiscard]] basic_waterfall<accept_partial_t, std::vector<any_tier<Q, Ctx, Detail, E>>>
    waterfall(std::vector<any_tier<Q, Ctx, Detail, E>> tiers)
    {
        return {std::move(tiers), order_rule::written, stop_rule::until_filled, accept_partial};
    }

    // ---- printing -------------------------------------------------------------------------------------------------

    namespace detail {
        inline void print_ratio(std::ostream& os, const finance::ratio& r)
        {
            os << r.numerator();
            if (r.denominator() != 1)
                os << '/' << r.denominator();
        }
        // Anything the outcome prints: a print(std::ostream&) member (the house printable), money_of through its
        // money, an enumeration by name, or operator<<.
        template <class T>
        concept has_print = requires(const T& t, std::ostream& os) { t.print(os); };
        template <class T>
            requires has_print<T>
        void put(std::ostream& os, const T& v)
        {
            v.print(os);
        }
        template <class T>
            requires(!has_print<T> && requires(const T& t) { t.to_money(); })
        void put(std::ostream& os, const T& v)
        {
            put(os, v.to_money());
        }
        template <class T>
            requires std::is_enum_v<T>
        void put(std::ostream& os, T v)
        {
            os << enum_name(v);
        }
        template <class T>
            requires(!has_print<T> && !std::is_enum_v<T> && !requires(const T& t) { t.to_money(); } &&
                     requires(std::ostream& os, const T& t) { os << t; })
        void put(std::ostream& os, const T& v)
        {
            os << v;
        }
        template <class Q>
        void print_quantity(std::ostream& os, const Q& q)
        {
            put(os, q);
        }
        inline void print_detail(std::ostream&, const no_detail&) {}
        template <class D>
        void print_detail(std::ostream& os, const D& d)
        {
            os << " [";
            put(os, d);
            os << ']';
        }
    } // namespace detail

    template <class Q, class Detail, class E>
    void step<Q, Detail, E>::print(std::ostream& os) const
    {
        if (!group.empty())
            os << group << '/';
        os << name << ": ";
        wf::detail::put(os, status);
        switch (status) {
        case step_status::taken:
        case step_status::partial:
            os << ' ';
            wf::detail::print_quantity(os, got);
            os << " of ";
            wf::detail::print_quantity(os, asked);
            if (!cost.is_zero()) {
                os << " at ";
                wf::detail::print_ratio(os, cost);
            }
            if (cap_index != 0) {
                os << ", capped by ";
                if (binding_cap.empty())
                    os << "cap " << cap_index;
                else
                    os << binding_cap;
            }
            if (detail)
                wf::detail::print_detail(os, *detail);
            break;
        case step_status::failed:
            os << " (";
            if (error)
                wf::detail::put(os, *error);
            os << ", " << attempts << (attempts == 1 ? " attempt)" : " attempts)");
            break;
        case step_status::violation:
            os << ' ';
            wf::detail::print_quantity(os, got);
            os << " of ";
            wf::detail::print_quantity(os, asked);
            os << " (" << reason.view() << ')';
            break;
        case step_status::refused:
        case step_status::empty:
            os << " (" << reason.view() << ')';
            break;
        case step_status::not_reached:
            break;
        }
        if (undo != undo_status::none) {
            os << ", undo ";
            wf::detail::put(os, undo);
            if (undo_error) {
                os << " (";
                wf::detail::put(os, *undo_error);
                os << ')';
            }
        }
    }

    template <class Q, class Detail, class E, std::size_t Leaves>
    void waterfall_outcome<Q, Detail, E, Leaves>::print(std::ostream& os) const
    {
        os << "waterfall ";
        wf::detail::put(os, status);
        os << ": ";
        wf::detail::print_quantity(os, filled);
        os << " of ";
        wf::detail::print_quantity(os, requested);
        os << " filled, ";
        wf::detail::print_quantity(os, remaining);
        os << " remaining";
        if (const auto b = blended(cost); b && !b->is_zero()) {
            os << ", blended cost ";
            detail::print_ratio(os, *b);
        }
        if (error) {
            os << ", error ";
            wf::detail::put(os, *error);
        }
        std::size_t i = 0;
        for (const auto& s : steps) {
            os << "\n  " << ++i << ". ";
            s.print(os);
        }
        if (last_resort) {
            os << "\n  last resort: ";
            last_resort->print(os);
        }
    }

    template <class Q, class Detail, class E, std::size_t Leaves>
    std::string waterfall_outcome<Q, Detail, E, Leaves>::shortfall_reason() const
    {
        std::ostringstream os;
        if (status == outcome_status::invalid_need) {
            os << "the need is not a positive quantity";
            return std::move(os).str();
        }
        if (status == outcome_status::violation) {
            for (const auto& s : steps)
                if (s.status == step_status::violation)
                    os << s.name << ' ' << s.reason.view();
            if (last_resort && last_resort->status == step_status::violation)
                os << "the last resort " << last_resort->reason.view();
            return std::move(os).str();
        }
        if (complete())
            return {};
        os << "short by ";
        wf::detail::print_quantity(os, remaining);
        os << " of ";
        wf::detail::print_quantity(os, requested);
        const char* sep = ": ";
        for (const auto& s : steps) {
            if (s.status == step_status::taken && s.undo != undo_status::undone)
                continue;
            os << sep << s.name << ' ';
            sep = "; ";
            wf::detail::put(os, s.status);
            if (s.status == step_status::partial) {
                os << " (";
                wf::detail::print_quantity(os, s.got);
                os << " of ";
                wf::detail::print_quantity(os, s.asked);
                os << ')';
            } else if (s.status == step_status::failed && s.error) {
                os << " (";
                wf::detail::put(os, *s.error);
                os << ')';
            } else if (!s.reason.empty())
                os << " (" << s.reason.view() << ')';
            if (s.undo == undo_status::undone)
                os << ", undone";
        }
        if (error) {
            os << sep;
            wf::detail::put(os, *error);
        }
        return std::move(os).str();
    }

} // namespace snicholls::wf

#endif // snicholls_core_waterfall_hpp
