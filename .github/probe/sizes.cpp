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
