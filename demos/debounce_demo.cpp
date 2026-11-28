//
//  debounce_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/debounce.hpp>: a burst of quote updates redrawn once when it settles (debounce), and a
//  risk recalculation at most once a second while fills keep coming (throttle), on a simulated clock. Exits non-zero
//  if a result is not the one documented.
//

#include <snicholls/core/debounce.hpp>

#include <chrono>
#include <cstdio>
#include <optional>

namespace {
int failures = 0;
void check(bool ok, const char* what)
{
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}
} // namespace

int main()
{
    using namespace std::chrono_literals;
    using ms = std::chrono::milliseconds;
    std::printf("snicholls-core debounce demo\n");

    //! [debounce]
    // Redraw the book 50 ms after the last quote of a burst: the caller's loop owns the clock and the sleep.
    snicholls::debouncer<ms> redraw(50ms);
    int redraws = 0;
    for (const ms quote : {0ms, 10ms, 20ms, 30ms})   // a burst of quotes
        if (redraw.call(quote)) ++redraws;           // the leading edge is off: nothing yet
    const std::optional<ms> wake = redraw.deadline();   // sleep until 80 ms
    if (redraw.should_fire(*wake)) ++redraws;           // one redraw for the burst
    //! [debounce]
    std::printf("  %d redraw for 4 quotes, at %lld ms\n", redraws, static_cast<long long>(wake->count()));
    check(redraws == 1 && *wake == 80ms, "one redraw, 50 ms after the last quote");

    //! [throttle]
    // Recalculate risk at most once a second while fills arrive every 300 ms, and once after the last.
    snicholls::throttler<ms> risk(1000ms);
    int recalcs = 0;
    for (ms t = 0ms; t <= 3000ms; t += 100ms) {
        const bool fill = t.count() % 300 == 0;
        if ((fill && risk.call(t)) || risk.should_fire(t)) ++recalcs;   // at 0, 1000, 2000, 3000 ms
    }
    //! [throttle]
    std::printf("  %d risk recalculations over 3 s of fills\n", recalcs);
    check(recalcs == 4, "once a second");
    check(!risk.pending() && !risk.flush(), "nothing owed at the end");
    snicholls::debouncer<ms> quiet(100ms, {.leading = true, .trailing = false, .max_wait = std::nullopt});
    check(quiet.call(0ms) && !quiet.call(10ms), "leading edge only");
    quiet.cancel();
    check(quiet.wait() == 100ms && !quiet.deadline().has_value(), "cancelled");

    std::printf("%s\n", failures == 0 ? "all ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
