// Temporary (fix/msvc only): the sizes MSVC gives the layouts the tests assert.
#include <snicholls/core/fsm/state_machine.hpp>
#include <snicholls/core/functional/bind.hpp>
#include <snicholls/core/functional/combinators.hpp>
#include <cstdio>
namespace fn = snicholls::fn;
using namespace snicholls::fsm;
using namespace snicholls::fn::placeholders;
struct e1 {};
struct e2 {};
struct minimal {
    constexpr auto operator()() const noexcept { return make_transition_table(*"a"_s + event<e1> = "b"_s, "b"_s + event<e2> = X); }
};
constexpr auto inc = [](int x) { return x + 1; };
constexpr auto dbl = [](int x) { return x * 2; };
constexpr auto neg = [](int x) noexcept { return -x; };
constexpr auto nothrow_sub = [](int a, int b) noexcept { return a - b; };
struct E1 {}; struct E2 {};
struct __declspec(empty_bases) two_empty : E1, E2 { int v; };
struct one_member { [[msvc::no_unique_address]] E1 a; int v; };
struct one_member_after { int v; [[msvc::no_unique_address]] E1 a; };
int main()
{
    std::printf("sm<minimal> %zu\n", sizeof(sm<minimal>));
    std::printf("bind(nothrow_sub,_1,2) %zu\n", sizeof(fn::bind(nothrow_sub, _1, 2)));
    std::printf("compose(inc,dbl) %zu  compose(inc,dbl,neg) %zu\n", sizeof(fn::compose(inc, dbl)), sizeof(fn::compose(inc, dbl, neg)));
    std::printf("two_empty %zu  one_member %zu  one_member_after %zu\n", sizeof(two_empty), sizeof(one_member), sizeof(one_member_after));
}
// Candidate layouts for MSVC
namespace probe {
struct L { int operator()(int a, int b) const noexcept { return a - b; } };
struct A {};
template <class T> struct nested : T {};
template <class T> struct __declspec(empty_bases) nested_eb : T {};
struct holder { int value; };
struct __declspec(empty_bases) v1 : nested<L>, nested<A>, holder {};
struct __declspec(empty_bases) v2 : L, A, holder {};
struct v3 { [[msvc::no_unique_address]] L a; [[msvc::no_unique_address]] A b; int v; };
struct __declspec(empty_bases) v4 : nested_eb<L>, nested_eb<A>, holder {};
struct __declspec(empty_bases) v5 : holder, nested<L>, nested<A> {};
template <class T> struct mem { [[msvc::no_unique_address]] T value; };
struct v6 { [[msvc::no_unique_address]] mem<L> a; [[msvc::no_unique_address]] mem<A> b; mem<int> c; };
struct __declspec(empty_bases) v7 : mem<L>, mem<A>, mem<int> {};
} // namespace probe
struct report {
    report()
    {
        std::printf("v1 nested bases %zu, v2 flat bases %zu, v3 nua members %zu, v4 nested empty_bases %zu, v5 holder first %zu, v6 nua mem %zu, v7 mem bases %zu\n",
                    sizeof(probe::v1), sizeof(probe::v2), sizeof(probe::v3), sizeof(probe::v4), sizeof(probe::v5), sizeof(probe::v6), sizeof(probe::v7));
        std::printf("is_empty nested<L> %d, mem<L> %d\n", (int)std::is_empty_v<probe::nested<probe::L>>, (int)std::is_empty_v<probe::mem<probe::L>>);
    }
} report_now;
#include <snicholls/core/functional/pointwise.hpp>
namespace pw {
constexpr fn::pointwise sq{[](int x) { return x * x; }};
constexpr fn::pointwise nothrow_sq{[](int x) noexcept { return x * x; }};
constexpr auto mixed_sum = sq + nothrow_sq;
using C = decltype(mixed_sum.f);
struct report {
    report()
    {
        std::printf("noexcept: lambda %d, invoke %d, is_nothrow_invocable lambda %d, closure op %d, is_nothrow_invocable closure %d, pointwise %d\n",
                    (int)noexcept(sq.f(std::declval<int>())), (int)noexcept(std::invoke(sq.f, std::declval<int>())),
                    (int)std::is_nothrow_invocable_v<const decltype(sq.f)&, int>, (int)noexcept(mixed_sum.f(std::declval<int>())),
                    (int)std::is_nothrow_invocable_v<const C&, int>, (int)noexcept(mixed_sum(std::declval<int>())));
    }
} report_now;
} // namespace pw
namespace pw2 {
constexpr fn::pointwise nothrow_sq{[](int x) noexcept { return x * x; }};
constexpr auto nothrow_sum = nothrow_sq + nothrow_sq;
constexpr auto nothrow_gt = nothrow_sq > 1;
constexpr auto nothrow_not = !(nothrow_sq > 50);
constexpr auto nothrow_test = (nothrow_sq > 1) && !(nothrow_sq > 50);
constexpr auto k = fn::constant(1);
struct report {
    report()
    {
        std::printf("noexcept2: sum %d, gt %d, not %d, and %d, constant %d, sum(1) %d\n", (int)noexcept(nothrow_sum(std::declval<int>())),
                    (int)noexcept(nothrow_gt(std::declval<int>())), (int)noexcept(nothrow_not(std::declval<int>())),
                    (int)noexcept(nothrow_test(std::declval<int>())), (int)noexcept(k(std::declval<int>())), (int)noexcept(nothrow_sum(1)));
    }
} report_now;
} // namespace pw2
