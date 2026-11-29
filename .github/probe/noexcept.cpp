// Temporary (fix/msvc only): which pointwise call MSVC thinks can throw.
#include <snicholls/core/functional/pointwise.hpp>
#include <cstdio>
#include <utility>
namespace fn = snicholls::fn;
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
struct my_not {
    template <class T>
    constexpr auto operator()(T&& t) const noexcept(noexcept(!static_cast<T&&>(t))) -> decltype(!static_cast<T&&>(t)) { return !static_cast<T&&>(t); }
};
int main()
{
    std::printf("logical_not<> on bool %d, on bool&& %d, my_not %d, gt closure lvalue %d\n", (int)noexcept(std::logical_not<>{}(std::declval<bool>())),
                (int)noexcept(std::logical_not<>{}(std::declval<bool&&>())), (int)noexcept(my_not{}(std::declval<bool>())),
                (int)noexcept(pw2::nothrow_gt.f(std::declval<int&>())));
}
