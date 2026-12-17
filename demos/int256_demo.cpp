//
//  int256_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/int256.hpp>: the signed amounts a Uniswap v3 pool reports, the liquidity a price
//  crossing ticks picks up and drops, division as Solidity does it, and the refusals. Exits non-zero if any value
//  is not the one documented.
//

#include <snicholls/core/int256.hpp>

#include <cstdio>
#include <optional>
#include <sstream>
#include <string>

int main()
{
    std::printf("snicholls-core int256 demo\n");
    bool ok = true;
    using snicholls::int256;
    using snicholls::uint256;

    //! [signed]
    // A v3 swap reports both amounts from the pool's side: it received 5,000 USDC and paid 1.65 WETH.
    const int256 amount0 = int256::from_uint256(uint256{5'000} * uint256::pow10(6)).value();
    const int256 amount1 = -int256::from_uint256(uint256::from_decimal("1658910111032168213").value()).value();

    // What the trader receives is the magnitude of the negative side, a uint256 for mul_div and format_units.
    const uint256 received = amount1.magnitude();

    // Crossing ticks upward adds each tick's net liquidity, which is negative where a position ends.
    const int256 liquidity_net[] = {int256{400'000}, int256{-150'000}, int256{-250'000}};
    int256 active = 0;
    for (const int256& net : liquidity_net)
        active += net;

    // Division truncates toward zero, as Solidity's does; the remainder keeps the dividend's sign.
    const int256 half_down = int256{-7} / 2;   // -3, not -4
    const int256 left = int256{-7} % 2;        // -1

    // Overflow and bad input are refused, never wrapped and never thrown.
    const std::optional<int256> too_much = int256::checked_add(int256::max(), 1);
    const std::optional<int256> sdiv_overflow = int256::checked_div(int256::min(), -1);
    const std::optional<int256> parsed = int256::from_decimal("-1658910111032168213");
    //! [signed]

    std::printf("  amount0   %s\n", amount0.to_string().c_str());
    std::printf("  amount1   %s (trader receives %s WETH)\n", amount1.to_string().c_str(), received.format_units(18).c_str());
    std::printf("  active    %s after the three ticks\n", active.to_string().c_str());
    std::printf("  -7 / 2    %s remainder %s\n", half_down.to_string().c_str(), left.to_string().c_str());
    std::printf("  max + 1   %s; min / -1 %s\n", too_much ? "fits" : "refused", sdiv_overflow ? "fits" : "refused");

    ok &= amount0 == int256{5'000'000'000} && amount0.signum() == 1;
    ok &= amount1.is_negative() && received.format_units(18) == "1.658910111032168213";
    ok &= active == 0 && !active;
    ok &= half_down == -3 && left == -1;
    ok &= !too_much && !sdiv_overflow && parsed == amount1;

    // The wrapping forms behave like the EVM's
    ok &= int256::max() + 1 == int256::min() && -int256::min() == int256::min() && int256::min() / -1 == int256::min();
    ok &= (int256{-8} >> 1) == -4 && (int256{-1} >> 300) == -1 && (int256{-3} << 1) == -6;
    ok &= (int256{-1} & int256{6}) == 6 && (int256{-8} | int256{3}) == -5 && (int256{-1} ^ int256{5}) == -6;
    ok &= ~int256{0} == -1;
    int256 counter = -1;
    ok &= counter++ == -1 && counter == 0 && ++counter == 1 && counter-- == 1 && --counter == -1;

    // SafeCast: a tick's liquidityNet is an int128, a tick an int24
    ok &= int256{-150'000}.fits_bits(128) && !int256::min().fits_bits(128) && int256{-887'272}.fits_bits(24);
    ok &= int256::from_uint256(uint256::max()) == std::nullopt;

    // The checked forms, the conversions and the comparisons
    ok &= int256::checked_sub(int256::min(), 1) == std::nullopt && int256::checked_sub(5, 7) == -2;
    ok &= int256::checked_mul(int256{-3}, int256{4}) == -12 && !int256::checked_mul(int256::min(), -1);
    ok &= int256::checked_mod(int256{-7}, 2) == -1 && !int256::checked_mod(1, 0);
    ok &= int256{-42}.to_int64() == -42 && !int256::max().to_int64();
    ok &= int256{-42}.to_uint256() == std::nullopt && int256{42}.to_uint256() == uint256{42};
    ok &= int256::from_bits(uint256::max()) == -1 && int256{-1}.bits() == uint256::max();
    ok &= int256{-3}.to_double() == -3.0 && int256::from_double(-2.9) == -2;
    ok &= int256{-1} < int256{0} && int256::min() < int256::max() && int256{0}.signum() == 0 && int256{-5}.signum() == -1;

    // An int256 prints itself in decimal: print(std::ostream&) const, a snicholls::printable
    std::ostringstream shown;
    amount1.print(shown);
    ok &= shown.str() == "-1658910111032168213";

    std::printf(ok ? "int256 demo: ok\n" : "int256 demo: FAILED\n");
    return ok ? 0 : 1;
}
