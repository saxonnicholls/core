//
//  guards_demo.cpp
//  snicholls-core
//
//  Demo for <snicholls/core/fsm/guards.hpp>: preconditions built from smaller ones with &&, || and !, a function
//  pointer through wrap, and holds() evaluating them. Exits non-zero if any result is not the one documented.
//

#include <snicholls/core/fsm/guards.hpp>

#include <cstdio>
#include <type_traits>

namespace {

int failures = 0;
void check(bool ok, const char* what)
{
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok)
        ++failures;
}

struct request {
    int hour;
    bool weekend;
    long amount;
};

bool within_limit(const request& r) { return r.amount <= 10'000; }

} // namespace

int main()
{
    std::printf("snicholls-core fsm guards demo\n");
    using namespace snicholls::fsm;

    //! [algebra]
    const auto open = [](const request& r) { return r.hour >= 9 && r.hour < 17; };
    const auto weekend = [](const request& r) { return r.weekend; };
    const auto can_pay = open && !weekend && wrap(&within_limit);   // a value: nothing is called yet
    const auto manual = !open || weekend;

    const request tuesday{11, false, 2'500}, saturday{11, true, 2'500}, large{11, false, 50'000};
    const bool paid = holds(can_pay, tuesday);   // every leaf called with the same request, short-circuiting
    //! [algebra]
    check(paid, "a Tuesday payment within the limit");
    check(!holds(can_pay, saturday) && holds(manual, saturday), "Saturday goes to the manual queue");
    check(!holds(can_pay, large) && !holds(manual, large), "a large one is refused, but not manual");
    static_assert(guard_or_action<std::remove_cvref_t<decltype(can_pay)>> && !guard_or_action<int>);

    std::printf(failures == 0 ? "fsm guards demo: ok\n" : "fsm guards demo: FAILED\n");
    return failures == 0 ? 0 : 1;
}
