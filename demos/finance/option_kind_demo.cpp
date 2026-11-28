//
//  option_kind_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/finance/option_kind.hpp>: the kind as a value and as a template argument. Exits non-zero if
//  any figure is not the one documented.
//

#include <snicholls/core/finance/option_kind.hpp>

#include <cstdio>

namespace {

namespace finance = snicholls::finance;

//! [option_kind]
// As a template argument the kind changes the formula; as a value a struct form chooses between the two
template <finance::option_kind Kind>
constexpr double payoff(double s, double k) { return Kind == finance::option_kind::call ? (s > k ? s - k : 0.0) : (k > s ? k - s : 0.0); }
constexpr double payoff(finance::option_kind kind, double s, double k)
{
    return kind == finance::option_kind::call ? payoff<finance::option_kind::call>(s, k) : payoff<finance::option_kind::put>(s, k);
}
static_assert(payoff(finance::option_kind::call, 110, 100) == 10 && payoff(finance::option_kind::put, 110, 100) == 0);
constexpr finance::exercise_style style = finance::exercise_style::american;
//! [option_kind]

} // namespace

int main()
{
    std::printf("snicholls-core option kind demo\n");
    const bool ok = payoff(finance::option_kind::put, 90, 100) == 10 && style != finance::exercise_style::european;
    std::printf("  a put at 90 struck 100 pays %g; American style\n", payoff(finance::option_kind::put, 90, 100));
    std::printf(ok ? "option kind demo: ok\n" : "option kind demo: FAILED\n");
    return ok ? 0 : 1;
}
