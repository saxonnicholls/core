//
//  option_pricing.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief Vanilla options priced by the compiler: Black-Scholes-Merton and its greeks in closed form, a CRR tree for American exercise, generic over `math::scalar`.
/// \ingroup core
///
/// **Overview.** A `vanilla_option` is a call or a put on an underlying paying a continuous yield `q` (a dividend
/// yield, a foreign rate, a futures' `r`): spot, strike, years to expiry, rate, yield and volatility, all in one
/// number type. `black_scholes` prices the European option in closed form; `black_scholes_greeks` gives delta,
/// gamma, vega, vanna, volga, theta and rho as a `finance::greeks` (so a book's greeks add, and `explain` takes
/// them). `binomial<Steps>` prices it on a CRR tree solved by `stochastic::lattice_envelope`, European or
/// American, with delta and gamma off the tree and the early-exercise boundary as a spot price per step;
/// `binomial(o, steps)` is the same tree with its steps chosen at run time (rolled back in the caller's workspace, or
/// its own), and `binomial_averaged` the mean of the N- and N+1-step trees, the reference value. Every
/// function is `constexpr` in the option's number type through `math::op`, so a price, a greek or an
/// exercise boundary is a `static_assert`, and in `math::dual` the price carries its own exact derivatives.
///
/// Beside the struct form, `black_scholes<kind>(s, k, t, r, q, vol)` is the flat closed form (tier A of
/// `math/scalar.hpp`): every argument its own type, the kind a template argument, so it compiles for `double`, for
/// duals and for symbolic values. The struct form calls it, so a `double` price is the same to the bit either way.
/// Garman-Kohlhagen (an FX option) is `black_scholes` with the yield set to the foreign rate.
///
/// \snippet finance/option_pricing_demo.cpp flat
///
/// \snippet finance/option_pricing_demo.cpp black_scholes
///
/// \snippet finance/option_pricing_demo.cpp binomial
///
/// \snippet finance/option_pricing_demo.cpp runtime
///
/// Use these for the quick, exact-to-the-model figure: a showcase, a test oracle, a risk check. Volatility
/// surfaces, discrete dividends, calibration and exotic payoffs belong in the libraries above core.
///
/// **Relationships.** `stochastic/snell.hpp` (`lattice_envelope`), `finance/attribution.hpp` (`greeks`, `explain`),
/// `math/scalar.hpp` (`op::normal_cdf`, `op::exp`, ...), `math/autodiff.hpp` (greeks by dual), `finance/black76.hpp`
/// (the same model on a forward). Group: \ref core.
///
/// **Guarantees.** `constexpr`, no allocation. Black-Scholes is O(1): two logarithm-and-exponential evaluations and
/// two normal distribution functions. `binomial<Steps>` is O(Steps^2) time in O(Steps) `std::array` state, its
/// loops bounded by `Steps`. The run-time tree is O(steps^2) time in the caller's `steps + 1` values; only its
/// convenience overloads allocate (one `std::vector`). The greeks are those of the closed form, in the units of the inputs: vega per unit of
/// volatility, rho per unit of rate, theta per year of calendar time (`dV/dt`, the value lost as the option
/// ages, so `-dV/d(expiry)`).
///
/// **Errors.** None; \pre `spot`, `strike`, `vol` and `expiry` are positive. Outside that the arithmetic returns
/// infinities or NaN rather than throwing.
///
/// **Performance.** `benchmarks/finance/option_pricing_benchmark.cpp`, per option over 4,096 random options
/// against the same arithmetic by hand: `black_scholes` 63 ns (hand 72 ns), `black_scholes_greeks` 84 ns (84 ns),
/// `binomial<64>` American with its boundary 6.1 us (5.3 us) (Intel Xeon W-3245, macOS 26, Apple clang 17, Release, 2026-11-26).
/// Through `math::op` (0.29.0) the fairness check still finds every result identical to the bit, and the times are
/// unchanged within noise: `black_scholes` 99 ns (hand 108 ns) on the same machine under load, 2026-11-28.
///
/// **Tests and demos.** `tests/finance/option_pricing_test.cpp` (Hull's examples, put-call parity, the greeks against
/// central differences, the tree's convergence to the closed form, American against European, the run-time tree
/// equal to the fixed one and the averaged tree's convergence),
/// `demos/finance/option_pricing_demo.cpp`.
///
/// **Dependencies.** `<array>`, `<cassert>`, `<cstddef>`, `<cstdint>`, `<limits>`, `<span>`, `<type_traits>`, `<utility>`, `<vector>`, `finance/attribution.hpp`, `finance/option_kind.hpp`,
/// `math/scalar.hpp`, `stochastic/snell.hpp`.
///
/// **Known issues.** A CRR tree's error oscillates with the parity of `Steps` and falls as `1/Steps`; average two
/// adjacent step counts for a smoother figure. With `float`, the closed form is good to about six figures and the
/// greeks' cancellation-prone ones (theta, vanna) to fewer; prefer `double` for risk.
///
/// **Status.** New in 0.27.0, experimental; generic over `math::scalar`, with the flat form, since 0.29.0; the
/// run-time tree (`binomial(o, steps)`, `binomial_averaged`) new in 0.37.0.

#ifndef snicholls_core_finance_option_pricing_hpp
#define snicholls_core_finance_option_pricing_hpp

#include <snicholls/core/finance/attribution.hpp>
#include <snicholls/core/finance/option_kind.hpp>
#include <snicholls/core/math/scalar.hpp>
#include <snicholls/core/stochastic/snell.hpp>

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace snicholls::finance {

    /// \brief A vanilla option and its market: the inputs of Black-Scholes-Merton.
    /// \ingroup core
    /// \tparam T The number type everything is computed in: `double`, `float`, a `math::dual`.
    template <math::scalar T = double>
    struct vanilla_option {
        option_kind kind = option_kind::call;   ///< Call or put.
        T spot{};     ///< The underlying's price.
        T strike{};   ///< The strike.
        T expiry{};   ///< Years to expiry.
        T rate{};     ///< The continuously compounded risk-free rate.
        T yield{};    ///< The continuous dividend yield (or foreign rate); zero for a non-dividend stock.
        T vol{};      ///< The volatility, per square root of a year.

        /// \brief `+1` for a call, `-1` for a put: the sign that turns one formula into the other.
        /// \return The sign.
        [[nodiscard]] constexpr T sign() const noexcept { return kind == option_kind::call ? T(1) : T(-1); }

        /// \brief What exercising now pays.
        /// \param s The underlying's price.
        /// \return `max(s - K, 0)` for a call, `max(K - s, 0)` for a put.
        [[nodiscard]] constexpr T intrinsic(T s) const noexcept
        {
            return math::op::positive_part(sign() * (s - strike));
        }
    };

    namespace detail {
        // d1, d2 and the two discount factors, shared by the price and every greek
        template <math::scalar T>
        struct bsm_terms {
            T d1, d2, sd, qdf, rdf;
        };
        template <math::scalar T>
        constexpr bsm_terms<T> bsm(const vanilla_option<T>& o) noexcept
        {
            namespace op = math::op;
            const T sd = o.vol * op::sqrt(o.expiry);
            const T d1 = (op::log(o.spot / o.strike) + (o.rate - o.yield + o.vol * o.vol / op::lit<2.0>(o.vol)) * o.expiry) / sd;
            return {d1, d1 - sd, sd, op::exp(-o.yield * o.expiry), op::exp(-o.rate * o.expiry)};
        }
    } // namespace detail

    /// \brief The Black-Scholes-Merton price of a European option, flat: every input its own type, the kind in the type.
    /// \ingroup core
    /// \tparam Kind Call or put.
    /// \param s The spot. \param k The strike. \param t Years to expiry. \param r The continuous rate.
    /// \param q The continuous yield. \param vol The volatility; \pre positive spot, strike, volatility and expiry.
    /// \return `w (S e^{-qT} N(w d1) - K e^{-rT} N(w d2))`, in the type the arguments combine to.
    template <option_kind Kind, typename S, typename K, typename Tm, typename R, typename Q, typename V>
    [[nodiscard]] constexpr auto black_scholes(const S& s, const K& k, const Tm& t, const R& r, const Q& q, const V& vol) noexcept
    {
        namespace op = math::op;
        const auto sd = op::eval(vol * op::sqrt(t));
        const auto d1 = op::eval((op::log(s / k) + (r - q + vol * vol / op::lit<2.0>(vol)) * t) / sd);
        const auto d2 = op::eval(d1 - sd);
        const auto w = op::eval(op::lit<Kind == option_kind::call ? 1.0 : -1.0>(s));
        return op::eval(w * (s * op::exp(-q * t) * op::normal_cdf(w * d1) - k * op::exp(-r * t) * op::normal_cdf(w * d2)));
    }

    /// \brief The Black-Scholes-Merton price of a European option.
    /// \ingroup core
    /// \tparam T The number type.
    /// \param o The option; \pre positive spot, strike, volatility and expiry.
    /// \return `w (S e^{-qT} N(w d1) - K e^{-rT} N(w d2))`, `w` +1 for a call and -1 for a put: the flat form's.
    template <math::scalar T>
    [[nodiscard]] constexpr T black_scholes(const vanilla_option<T>& o) noexcept
    {
        return o.kind == option_kind::call ? black_scholes<option_kind::call>(o.spot, o.strike, o.expiry, o.rate, o.yield, o.vol)
                                           : black_scholes<option_kind::put>(o.spot, o.strike, o.expiry, o.rate, o.yield, o.vol);
    }

    /// \brief The Black-Scholes-Merton greeks of a European option, in closed form.
    /// \ingroup core
    /// \tparam T The floating type.
    /// \param o The option; \pre positive spot, strike, volatility and expiry.
    /// \return delta, gamma, vega, vanna, volga, theta (per year of calendar time) and rho, per unit of the option.
    template <math::scalar T>
    [[nodiscard]] constexpr greeks<T> black_scholes_greeks(const vanilla_option<T>& o) noexcept
    {
        namespace op = math::op;
        const auto b = detail::bsm(o);
        const T w = o.sign(), density = op::normal_pdf(b.d1), nd1 = op::normal_cdf(w * b.d1), nd2 = op::normal_cdf(w * b.d2);
        const T vega = o.spot * b.qdf * density * op::sqrt(o.expiry);
        return {.delta = w * b.qdf * nd1,
                .gamma = b.qdf * density / (o.spot * b.sd),
                .vega = vega,
                .vanna = -b.qdf * density * b.d2 / o.vol,
                .volga = vega * b.d1 * b.d2 / o.vol,
                .theta = -o.spot * b.qdf * density * o.vol / (op::lit<2.0>(o.vol) * op::sqrt(o.expiry)) - w * o.rate * o.strike * b.rdf * nd2
                         + w * o.yield * o.spot * b.qdf * nd1,
                .rho = w * o.strike * o.expiry * b.rdf * nd2};
    }

    namespace detail {
        /// The Cox-Ross-Rubinstein tree's constants for `steps` steps: shared by `binomial<Steps>` and the run-time tree.
        template <math::scalar T>
        struct crr_setup {
            T dt, jump, up, down, p, discount;
        };
        template <math::scalar T>
        constexpr crr_setup<T> crr(const vanilla_option<T>& o, std::size_t steps) noexcept
        {
            namespace op = math::op;
            const T dt = o.expiry / T(static_cast<double>(steps)), jump = o.vol * op::sqrt(dt);
            const T up = op::exp(jump), down = op::exp(-jump);
            return {dt, jump, up, down, (op::exp((o.rate - o.yield) * dt) - down) / (up - down), op::exp(-o.rate * dt)};
        }
        /// Delta from the first step's two nodes and gamma from the second step's three (zero when `steps < 2`).
        template <math::scalar T>
        constexpr std::pair<T, T> tree_greeks(const T (&v1)[2], const T (&s1)[2], const T (&v2)[3], const T (&s2)[3], std::size_t steps) noexcept
        {
            const T delta = (v1[1] - v1[0]) / (s1[1] - s1[0]);
            if (steps < 2) return {delta, T(0)};
            const T upper = (v2[2] - v2[1]) / (s2[2] - s2[1]), lower = (v2[1] - v2[0]) / (s2[1] - s2[0]);
            return {delta, (upper - lower) / ((s2[2] - s2[0]) / T(2))};
        }
    } // namespace detail

    /// \brief An option priced on a binomial tree: the value, delta and gamma off the tree, and the early-exercise boundary.
    /// \ingroup core
    /// \tparam Steps The tree's steps.
    /// \tparam T     The number type.
    template <std::size_t Steps, math::scalar T = double>
    struct binomial_price {
        T value{};   ///< The option's value today.
        T delta{};   ///< `(V_u - V_d) / (S_u - S_d)` at the first step.
        T gamma{};   ///< The change in delta across the second step's nodes, over half their spot range; zero with fewer than two steps.
        /// \brief Per step `t < Steps` (at `t * expiry / Steps` years), the critical spot: the highest at which a put is
        /// exercised, the lowest for a call; zero where no node exercises (always for a European option).
        std::array<T, Steps> boundary{};
    };

    /// \brief An option priced on a Cox-Ross-Rubinstein tree, European or American, solved by `stochastic::lattice_envelope`.
    /// \ingroup core
    /// \tparam Steps The tree's steps; the error falls as `1/Steps`.
    /// \tparam T     The number type.
    /// \param o     The option; \pre positive spot, strike, volatility and expiry, and `Steps >= 1`.
    /// \param style European or American.
    /// \return The value, the tree's delta and gamma, and the early-exercise boundary.
    template <std::size_t Steps, math::scalar T>
    [[nodiscard]] constexpr binomial_price<Steps, T> binomial(const vanilla_option<T>& o, exercise_style style = exercise_style::american) noexcept
    {
        static_assert(Steps >= 1, "snicholls::finance::binomial: a tree needs at least one step");
        namespace op = math::op;
        const auto c = detail::crr(o, Steps);
        const T jump = c.jump, p = c.p;
        std::array<T, 2 * Steps + 1> level{};   // level[k] = spot * up^(k - Steps); node j of step t is level Steps + 2j - t
        for (std::size_t k = 0; k <= 2 * Steps; ++k)
            level[k] = o.spot * op::exp(jump * (static_cast<T>(k) - static_cast<T>(Steps)));
        const auto spot_at = [&](std::size_t t, std::size_t j) { return level[Steps + 2 * j - t]; };
        const bool american = style == exercise_style::american;
        const T w = o.sign(), strike = o.strike;   // by value: the payoff is the inner loop
        const auto g = [&level, w, strike, american](std::size_t t, std::size_t j) {
            return american || t == Steps ? op::positive_part(w * (level[Steps + 2 * j - t] - strike)) : std::numeric_limits<T>::lowest();
        };
        const auto tree = stochastic::lattice_envelope<Steps>(std::array<T, 2>{1 - p, p}, g, c.discount);

        binomial_price<Steps, T> out{};
        out.value = tree.value;
        const T v1[2]{tree.head[1][0], tree.head[1][1]}, s1[2]{spot_at(1, 0), spot_at(1, 1)};
        T v2[3]{}, s2[3]{};
        if constexpr (Steps >= 2)
            for (std::size_t j = 0; j < 3; ++j) v2[j] = tree.head[2][j], s2[j] = spot_at(2, j);
        const auto [delta, gamma] = detail::tree_greeks(v1, s1, v2, s2, Steps);
        out.delta = delta;
        out.gamma = gamma;
        for (std::size_t t = 0; t < Steps; ++t)
            out.boundary[t] = !tree.exercises(t) ? T(0)
                              : o.kind == option_kind::put ? spot_at(t, tree.last_exercise[t])
                                                           : spot_at(t, tree.first_exercise[t]);
        return out;
    }

    /// \brief An option priced on a binomial tree whose steps are chosen at run time: the value, delta and gamma.
    /// \ingroup core
    /// \tparam T The number type.
    template <math::scalar T>
    struct binomial_run {
        T value{};   ///< The option's value today.
        T delta{};   ///< `(V_u - V_d) / (S_u - S_d)` at the first step.
        T gamma{};   ///< The change in delta across the second step's nodes, over half their spot range; zero with one step.
    };

    /// \brief An option on a Cox-Ross-Rubinstein tree with `work.size() - 1` steps, in the caller's workspace.
    ///
    /// The same tree as `binomial<Steps>` (the same constants, node prices and delta and gamma), with the steps chosen
    /// at run time: rolled back in place over `work`, so nothing is allocated. A node's price is the one before it
    /// times up/down, restarted from `spot e^(jump (2j - t))` wherever the previous one is below the smallest normal
    /// number, so a `float` tree of 20,000 steps keeps its deep nodes; a European tree needs node prices only at
    /// expiry. Node prices carried by multiplication differ from `binomial<Steps>`'s in the last bits, so where a node
    /// sits exactly on the strike (spot equal to strike at an even step) the two trees' derivatives in a dual can be
    /// the kink's two one-sided derivatives.
    /// \ingroup core
    /// \tparam T The number type.
    /// \param o     The option; \pre positive spot, strike, volatility and expiry.
    /// \param work  The workspace, `steps + 1` values; \pre at least two (one step). Fewer: an empty result.
    /// \param style European or American.
    /// \return The value, delta and gamma.
    template <math::scalar T>
    [[nodiscard]] constexpr binomial_run<T> binomial(const vanilla_option<T>& o, std::type_identity_t<std::span<T>> work,
                                                     exercise_style style = exercise_style::american) noexcept
    {
        namespace op = math::op;
        assert(work.size() >= 2 && "snicholls::finance::binomial: the workspace holds steps + 1 >= 2 values");
        if (work.size() < 2) return {};
        const std::size_t steps = work.size() - 1;
        const auto c = detail::crr(o, steps);
        const T w = o.sign(), up_over_down = c.up / c.down;
        const bool american = style == exercise_style::american;
        // the node j of step t: spot e^(jump (2j - t)), carried along a level by multiplication
        const auto node = [&](std::size_t t, std::size_t j) {
            return o.spot * op::exp(c.jump * (T(2.0 * static_cast<double>(j)) - T(static_cast<double>(t))));
        };
        // below the smallest normal number a product loses its precision (a float at e^-90): restart from exp there
        T smallest{};
        if constexpr (std::is_floating_point_v<T>) smallest = std::numeric_limits<T>::min();
        else smallest = T(std::numeric_limits<double>::min());
        const auto next = [&](T previous, std::size_t t, std::size_t j) { return previous < smallest ? node(t, j) : previous * up_over_down; };
        T s = node(steps, 0);
        for (std::size_t j = 0; j <= steps; ++j) {
            if (j > 0) s = next(s, steps, j);
            work[j] = op::positive_part(w * (s - o.strike));
        }
        T v1[2]{}, s1[2]{}, v2[3]{}, s2[3]{};   // the first and second steps' values and node prices
        const auto capture = [&](std::size_t t) {
            if (t == 1) for (std::size_t j = 0; j < 2; ++j) v1[j] = work[j], s1[j] = node(1, j);
            if (t == 2) for (std::size_t j = 0; j < 3; ++j) v2[j] = work[j], s2[j] = node(2, j);
        };
        capture(steps);
        for (std::size_t step = steps; step-- > 0;) {
            if (american) s = node(step, 0);
            for (std::size_t j = 0; j <= step; ++j) {
                T v = c.discount * (c.p * work[j + 1] + (T(1) - c.p) * work[j]);
                if (american) {
                    if (j > 0) s = next(s, step, j);
                    const T exercise = op::positive_part(w * (s - o.strike));
                    if (exercise > v) v = exercise;
                }
                work[j] = v;
            }
            capture(step);
        }
        binomial_run<T> out{};
        out.value = work[0];
        const auto [delta, gamma] = detail::tree_greeks(v1, s1, v2, s2, steps);
        out.delta = delta;
        out.gamma = gamma;
        return out;
    }

    /// \brief An option on a Cox-Ross-Rubinstein tree with `steps` steps chosen at run time (its own workspace).
    /// \ingroup core
    /// \tparam T The number type.
    /// \param o     The option; \pre positive spot, strike, volatility and expiry.
    /// \param steps The tree's steps; \pre at least one and below `SIZE_MAX - 1`. Otherwise: an empty result.
    /// \param style European or American.
    /// \return The value, delta and gamma.
    template <math::scalar T>
    [[nodiscard]] constexpr binomial_run<T> binomial(const vanilla_option<T>& o, std::size_t steps, exercise_style style = exercise_style::american)
    {
        if (steps < 1 || steps >= std::numeric_limits<std::size_t>::max() - 1) return {};
        std::vector<T> work(steps + 1);
        return binomial(o, std::span<T>(work), style);
    }

    /// \brief The average of the trees with `steps` and `steps + 1` steps: the odd/even oscillation cancels (a reference).
    /// \ingroup core
    /// \tparam T The number type.
    /// \param o     The option; \pre positive spot, strike, volatility and expiry.
    /// \param steps The smaller tree's steps; \pre at least one and below `SIZE_MAX - 1`. Otherwise: zero.
    /// \param style European or American.
    /// \return The averaged value.
    template <math::scalar T>
    [[nodiscard]] constexpr T binomial_averaged(const vanilla_option<T>& o, std::size_t steps, exercise_style style = exercise_style::american)
    {
        if (steps < 1 || steps >= std::numeric_limits<std::size_t>::max() - 1) return T(0);
        std::vector<T> work(steps + 2);
        const T a = binomial(o, std::span<T>(work.data(), steps + 1), style).value;
        const T b = binomial(o, std::span<T>(work.data(), steps + 2), style).value;
        return (a + b) / T(2);
    }

} // namespace snicholls::finance

#endif /* snicholls_core_finance_option_pricing_hpp */
