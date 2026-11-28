//
//  debounce_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/debounce.hpp>: debouncer and throttler against lodash's timelines (leading, trailing,
//  maxWait), cancel and flush, deadlines, and the layout, at compile time.
//

#include <snicholls/core/debounce.hpp>

#include <gtest/gtest.h>

#include <chrono>
#include <optional>
#include <type_traits>
#include <vector>

namespace {
using namespace std::chrono_literals;
using ms = std::chrono::milliseconds;
using snicholls::debouncer;
using snicholls::throttler;

static_assert(std::is_trivially_copyable_v<debouncer<ms>> && std::is_trivially_copyable_v<throttler<ms>>);
static_assert(noexcept(std::declval<debouncer<ms>&>().call(ms{})) && noexcept(std::declval<debouncer<ms>&>().should_fire(ms{})));

// The trailing edge: one action, wait after the last event.
constexpr bool trailing_only()
{
    debouncer<ms> d(100ms);
    bool ok = !d.call(0ms) && !d.call(50ms) && !d.call(90ms) && d.pending();
    ok = ok && d.deadline() == std::optional<ms>(190ms);
    ok = ok && !d.should_fire(150ms) && d.should_fire(190ms) && !d.should_fire(300ms) && !d.pending();
    return ok && !d.deadline().has_value();
}
static_assert(trailing_only());

// leading and trailing: the first event acts; the trailing edge only when a second came.
constexpr bool leading_and_trailing()
{
    debouncer<ms> d(100ms, {.leading = true, .trailing = true, .max_wait = std::nullopt});
    bool ok = d.call(0ms) && !d.pending() && !d.should_fire(100ms);   // alone: nothing owed
    ok = ok && d.call(500ms) && !d.call(550ms) && d.pending() && d.should_fire(650ms);
    return ok;
}
static_assert(leading_and_trailing());

// leading only: never a trailing action.
constexpr bool leading_only()
{
    debouncer<ms> d(100ms, {.leading = true, .trailing = false, .max_wait = std::nullopt});
    return d.call(0ms) && !d.call(10ms) && !d.pending() && !d.should_fire(200ms) && d.call(300ms);
}
static_assert(leading_only());

// maxWait: a burst that never pauses still acts every max_wait.
constexpr bool max_wait()
{
    debouncer<ms> d(100ms, {.leading = false, .trailing = true, .max_wait = 250ms});
    int fired = 0;
    for (int t = 0; t <= 600; t += 50) {
        d.call(ms(t));
        if (d.should_fire(ms(t))) ++fired;
    }
    return fired == 2 && d.should_fire(700ms);   // at 250 and 500, then the trailing edge
}
static_assert(max_wait());

// cancel forgets, flush acts now.
constexpr bool cancel_and_flush()
{
    debouncer<ms> d(100ms);
    d.call(0ms);
    d.cancel();
    bool ok = !d.pending() && !d.should_fire(500ms);
    d.call(1000ms);
    ok = ok && d.flush() && !d.flush() && !d.should_fire(2000ms);
    return ok && d.wait() == 100ms;
}
static_assert(cancel_and_flush());

// An owed action the caller never polled for comes back from the next call.
constexpr bool unpolled_burst()
{
    debouncer<ms> d(100ms);
    d.call(0ms);
    return d.call(500ms) && d.pending() && d.should_fire(600ms);
}
static_assert(unpolled_burst());

// throttle: once per interval while events continue, then once after the last.
constexpr bool throttle_timeline()
{
    throttler<ms> t(100ms);
    bool ok = t.call(0ms) && !t.call(30ms) && !t.call(60ms);
    ok = ok && t.deadline() == std::optional<ms>(100ms) && t.should_fire(100ms) && !t.pending();
    ok = ok && !t.should_fire(160ms);   // the 60 ms event was served at 100 ms
    ok = ok && t.call(300ms) && !t.call(350ms) && t.pending() && t.should_fire(400ms);
    t.cancel();
    return ok && !t.flush();
}
static_assert(throttle_timeline());

constexpr bool throttle_no_leading()
{
    throttler<ms> t(100ms, false, true);
    return !t.call(0ms) && t.pending() && t.should_fire(100ms);
}
static_assert(throttle_no_leading());

// Integer ticks work as well as std::chrono durations.
constexpr bool integer_ticks()
{
    debouncer<long> d(3);
    return !d.call(10) && d.deadline() == std::optional<long>(13) && !d.should_fire(12) && d.should_fire(13);
}
static_assert(integer_ticks());

TEST(DebounceThrottle, AStreamOfQuotesAtRunTime)
{
    throttler<std::chrono::microseconds> t(std::chrono::microseconds(1000));
    std::vector<long long> actions;
    for (long long us = 0; us < 5000; us += 100) {
        const std::chrono::microseconds now(us);
        if (t.call(now) || t.should_fire(now)) actions.push_back(us);
    }
    EXPECT_EQ(actions, (std::vector<long long>{0, 1000, 2000, 3000, 4000}));
    EXPECT_TRUE(t.should_fire(std::chrono::microseconds(5000)));
}

} // namespace
