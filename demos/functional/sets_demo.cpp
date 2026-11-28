//
//  sets_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/functional/sets.hpp>: lodash's difference, intersection, union and xor over the venues
//  and orders of a book, at compile time. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/functional/sets.hpp>

#include <algorithm>
#include <array>
#include <cstdio>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what)
{
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

// The elements of an inplace_vector against an array, in order.
template <class V, class A>
constexpr bool same(const V& v, const A& a)
{
    return std::equal(v.begin(), v.end(), a.begin(), a.end());
}

struct order {
    int id;
    char side;
};
} // namespace

int main()
{
    namespace fn = snicholls::fn;
    std::printf("snicholls-core functional/sets demo\n");

    //! [sets]
    constexpr std::array quoting{'L', 'E', 'C', 'T'};    // venues quoting now
    constexpr std::array allowed{'E', 'L', 'N'};         // venues the desk may use
    static_assert(same(fn::intersection(quoting, allowed), std::array{'L', 'E'}));           // in the order of `quoting`
    static_assert(same(fn::difference(quoting, allowed), std::array{'C', 'T'}));             // quoting, not allowed
    static_assert(same(fn::union_of(quoting, allowed), std::array{'L', 'E', 'C', 'T', 'N'})); // every venue once
    static_assert(same(fn::symmetric_difference(quoting, allowed), std::array{'C', 'T', 'N'}));
    //! [sets]
    check(fn::union_of(quoting, allowed).size() == 5, "five venues in all");

    //! [by_key]
    // Orders still live: the book less the cancelled, compared by id (lodash's differenceBy).
    constexpr std::array book{order{1, 'B'}, order{2, 'S'}, order{3, 'B'}};
    constexpr std::array cancelled{order{2, 'S'}};
    constexpr auto live = fn::difference_on(&order::id, book, cancelled);
    static_assert(live.size() == 2 && live[1].id == 3);
    // By an equality (lodash's With): one order per side.
    constexpr auto one_per_side = fn::union_by([](const order& a, const order& b) { return a.side == b.side; }, book, cancelled);
    static_assert(one_per_side.size() == 2);
    //! [by_key]
    check(live[0].id == 1, "order 1 is live");

    // The second list of difference and intersection may be any range, known only at run time.
    const std::vector<char> down{'E'};
    check(same(fn::difference(quoting, down), std::array{'L', 'C', 'T'}), "difference against a run-time vector");
    check(fn::intersection_on([](char c) { return c; }, quoting, down).size() == 1, "intersection_on");
    check(fn::symmetric_difference_on([](char c) { return c; }, quoting, allowed).size() == 3, "symmetric_difference_on");
    check(fn::difference_by([](char a, char b) { return a == b; }, quoting, allowed).size() == 2, "difference_by");
    check(fn::intersection_by([](char a, char b) { return a == b; }, quoting, allowed).size() == 2, "intersection_by");
    check(fn::union_on([](char c) { return c; }, quoting, allowed).size() == 5, "union_on");
    check(fn::symmetric_difference_by([](char a, char b) { return a == b; }, quoting, allowed).size() == 3, "symmetric_difference_by");

    std::printf("%s\n", failures == 0 ? "all ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
