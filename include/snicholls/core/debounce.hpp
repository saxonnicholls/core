//
//  debounce.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `debouncer<Duration>` and `throttler<Duration>`: lodash's `debounce` and `throttle` as pure state machines
///        over the caller's time. No timers, no threads, no clock read.
/// \ingroup core
///
/// **Overview.** A burst of events (quotes on a book, keystrokes in a search box, file-change notifications) should
/// cause one action, or at most one per interval. lodash does it with timers; core has none, so each is a value the
/// caller drives with its own time, as `backoff_policy` is:
///
/// - `call(now)` records an event and says whether to act at once (the leading edge).
/// - `should_fire(now)`, polled from the caller's loop or timer, says whether to act now (the trailing edge, or a
///   `max_wait` deadline reached in a burst that never pauses).
/// - `deadline()` says when the next `should_fire` can be true, so the caller sleeps exactly that long.
///
/// | type            | acts                                                                       | lodash                 |
/// | --------------- | -------------------------------------------------------------------------- | ---------------------- |
/// | `debouncer`     | `wait` after the last event of a burst (and on its first, with `leading`); at least every `max_wait` in a burst, if set | `debounce(f, wait, {leading, trailing, maxWait})` |
/// | `throttler`     | on the first event, then at most once per `wait` while events continue, and once after the last | `throttle(f, wait, {leading, trailing})` |
///
/// `throttler` is lodash's own definition: a `debouncer` with `leading`, `trailing` and `max_wait = wait`.
///
/// \snippet debounce_demo.cpp debounce
///
/// **Relationships.** `backoff.hpp` (the same contract: the caller owns the clock and the sleep),
/// `time/utc.hpp` (a `utc<D>`'s `time_since_epoch()` is a `Duration`), `fsm/` for a lifecycle with more states.
/// Group: \ref core.
///
/// **Implementations / variants.** `debouncer<Duration>` and `throttler<Duration>`; `Duration` any
/// `std::chrono::duration`, read as time since an epoch of the caller's (`steady_clock::now().time_since_epoch()`,
/// a replayed tick's time), or any type with `+`, `-` and `>=` (a tick count as an integer).
///
/// **Guarantees.** `constexpr`, `noexcept` (for a duration whose arithmetic is), allocation-free; every call O(1).
/// Trivially copyable: a few durations and flags, so a state can be stored, sent to a worker or kept per key. Not
/// synchronised: one owner calls it, like any value. Time must not go backwards; a `now` earlier than the last is
/// treated as no time passing.
///
/// **Errors.** None.
///
/// **Examples.** \snippet debounce_demo.cpp throttle
///
/// **Performance.** Not benchmarked: a comparison or two of durations per call.
///
/// **Tests and demos.** `tests/debounce_test.cpp`, `demos/debounce_demo.cpp`.
///
/// **Dependencies.** `<optional>` only: `Duration` is the caller's type, so the header does not include `<chrono>`
/// (about 56,000 preprocessed lines with libc++, against 9,000).
///
/// **Known issues and gotchas.** Nothing happens between calls: a trailing edge is seen only when the caller polls
/// `should_fire` at or after `deadline()`, so it fires late by however late the poll is; an owed action never polled
/// for is returned by the next `call` instead of being lost. lodash's `flush` is
/// `flush()` here and returns whether an action was owed; `cancel()` forgets the burst.
///
/// **Status.** Experimental, new in 0.29.0.

#ifndef snicholls_core_debounce_hpp
#define snicholls_core_debounce_hpp

#include <optional>

namespace snicholls {

    /// \brief lodash's `debounce` as a state machine over the caller's time.
    /// \ingroup core
    /// \tparam Duration A `std::chrono::duration` (or an integer tick count): the time since the caller's epoch.
    template <class Duration>
    class debouncer {
    public:
        /// \brief How the debouncer acts.
        struct options {
            bool leading = false;                ///< act on the first event of a burst
            bool trailing = true;                ///< act `wait` after the last event of a burst
            std::optional<Duration> max_wait{};  ///< in a burst, act at least this often (needs `trailing`)
        };

        /// \brief A debouncer that waits `wait` after the last event, with lodash's defaults (trailing edge only).
        /// \param wait The quiet time that ends a burst.
        constexpr explicit debouncer(Duration wait) noexcept : debouncer(wait, options{}) {}

        /// \brief A debouncer with options.
        /// \param wait The quiet time that ends a burst.
        /// \param opts The edges and the longest wait.
        constexpr debouncer(Duration wait, options opts) noexcept : wait_(wait), options_(opts) {}

        /// \brief An event at `now`.
        /// \param now The time of the event.
        /// \return `true` when the caller should act now: the first event of a burst, with `leading`, or an earlier
        /// burst that ended unpolled with an action owed (that action, late).
        constexpr bool call(Duration now) noexcept
        {
            const bool late = active_ && now - last_call_ >= wait_ && end_burst();
            last_call_ = now;
            if (!active_) {
                active_ = true;
                last_fire_ = now;
                const bool fire = options_.leading || late;
                owed_ = !options_.leading;
                return fire;
            }
            owed_ = true;
            return false;
        }

        /// \brief Whether to act now, polled by the caller.
        /// \param now The time.
        /// \return `true` once at the trailing edge of a burst in which an action is owed, and once each `max_wait` in
        /// a burst that has not paused.
        constexpr bool should_fire(Duration now) noexcept
        {
            if (!active_)
                return false;
            if (now - last_call_ >= wait_)
                return end_burst();
            if (options_.max_wait && options_.trailing && owed_ && now - last_fire_ >= *options_.max_wait) {
                owed_ = false;
                last_fire_ = now;
                return true;
            }
            return false;
        }

        /// \brief When `should_fire` can next be true.
        /// \return The time, or `std::nullopt` when no burst is in progress.
        [[nodiscard]] constexpr std::optional<Duration> deadline() const noexcept
        {
            if (!active_)
                return std::nullopt;
            Duration at = last_call_ + wait_;
            if (options_.max_wait && options_.trailing && owed_ && last_fire_ + *options_.max_wait < at)
                at = last_fire_ + *options_.max_wait;
            return at;
        }

        /// \brief Whether an action is owed at the end of the burst (lodash's `pending`).
        /// \return `true` when a trailing action would follow.
        [[nodiscard]] constexpr bool pending() const noexcept { return active_ && options_.trailing && owed_; }

        /// \brief Forget the burst: nothing is owed and the next event starts a new one (lodash's `cancel`).
        constexpr void cancel() noexcept
        {
            active_ = false;
            owed_ = false;
        }

        /// \brief End the burst now (lodash's `flush`).
        /// \return `true` when an action was owed, which the caller should take now.
        constexpr bool flush() noexcept { return active_ && end_burst(); }

        /// \brief The quiet time that ends a burst.
        /// \return It.
        [[nodiscard]] constexpr Duration wait() const noexcept { return wait_; }

    private:
        constexpr bool end_burst() noexcept
        {
            const bool fire = options_.trailing && owed_;
            active_ = false;
            owed_ = false;
            return fire;
        }

        Duration wait_;
        options options_;
        Duration last_call_{};
        Duration last_fire_{};
        bool active_ = false;
        bool owed_ = false;
    };

    /// \brief lodash's `throttle` as a state machine over the caller's time: at most one action per `wait`.
    /// \ingroup core
    /// \tparam Duration A `std::chrono::duration` (or an integer tick count): the time since the caller's epoch.
    template <class Duration>
    class throttler {
    public:
        /// \brief A throttler acting at most once per `wait`.
        /// \param wait     The interval.
        /// \param leading  Act on the first event (lodash's default, `true`).
        /// \param trailing Act once after the last event of a burst when one is owed (lodash's default, `true`).
        constexpr explicit throttler(Duration wait, bool leading = true, bool trailing = true) noexcept
            : inner_(wait, typename debouncer<Duration>::options{leading, trailing, wait})
        {
        }

        /// \brief An event at `now`.
        /// \param now The time of the event.
        /// \return `true` when the caller should act now.
        constexpr bool call(Duration now) noexcept { return inner_.call(now); }

        /// \brief Whether to act now, polled by the caller.
        /// \param now The time.
        /// \return `true` when an owed action is due.
        constexpr bool should_fire(Duration now) noexcept { return inner_.should_fire(now); }

        /// \brief When `should_fire` can next be true.
        /// \return The time, or `std::nullopt` when nothing is in progress.
        [[nodiscard]] constexpr std::optional<Duration> deadline() const noexcept { return inner_.deadline(); }

        /// \brief Whether an action is owed.
        /// \return `true` when one is.
        [[nodiscard]] constexpr bool pending() const noexcept { return inner_.pending(); }

        /// \brief Forget what is owed.
        constexpr void cancel() noexcept { inner_.cancel(); }

        /// \brief End the burst now.
        /// \return `true` when an action was owed.
        constexpr bool flush() noexcept { return inner_.flush(); }

    private:
        debouncer<Duration> inner_;
    };

} // namespace snicholls

#endif // snicholls_core_debounce_hpp
