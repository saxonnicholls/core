//
//  uint256_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/uint256.hpp>: token amounts in base units, the
//  arithmetic a ledger does on them, the human rendering at the leaf, and the
//  refusals that replace the exceptions. Exits non-zero if any value is not the
//  one documented. The AMM section is Uniswap's arithmetic: mul_div, isqrt, and to_double for a model.
//

#include <snicholls/core/uint256.hpp>

#include <array>
#include <cstdio>
#include <optional>
#include <sstream>
#include <string>
#include <utility>

int main()
{
    std::printf("snicholls-core uint256 demo\n");
    bool ok = true;
    using snicholls::uint256;

    //! [amounts]
    // 10,000 USDT on an 18-decimal chain is 1e22 base units: no uint64 holds it, and that
    // is the deposit that once overflowed std::stoull after the bill had been issued.
    const std::optional<uint256> deposit = uint256::from_decimal("10000000000000000000000");
    const std::optional<uint256> fee = uint256::from_decimal("2500000000000000000");   // 2.5 tokens
    const uint256 one_token = uint256::pow10(18);

    // The ledger works in base units, exactly.
    const uint256 net = *deposit - *fee;
    const auto [whole, fraction] = net.divmod(one_token);

    // Human units only at the leaf, from the amount and its decimals together.
    const std::string human = net.format_units(18);   // 9997.500000000000000000, exactly

    // USDT has 6 decimals, and Binance quotes eight places: parse_units takes both, and rounds nothing.
    const std::optional<uint256> withdrawal = uint256::parse_units("250.12000000", 6);   // 250,120,000 base units

    // The ABI word for the call that moves it.
    const std::string word = net.to_abi_word();   // 64 hex digits, zero-padded

    // Overflow and bad input are refused, never wrapped and never thrown.
    const std::optional<uint256> too_much = uint256::checked_mul(uint256::max(), 2);
    const std::optional<uint256> not_a_number = uint256::from_decimal("10,000");
    //! [amounts]

    std::printf("  deposit   %s base units\n", deposit->to_string().c_str());
    std::printf("  net       %s = %s tokens\n", net.to_string().c_str(), human.c_str());
    std::printf("  abi word  %s\n", word.c_str());
    std::printf("  hex       %s\n", net.to_hex().c_str());
    std::printf("  max * 2   %s\n", too_much ? "fits" : "refused");
    std::printf("  \"10,000\"  %s\n", not_a_number ? "parsed" : "refused");

    ok &= deposit.has_value() && fee.has_value();
    ok &= human == "9997.500000000000000000";
    ok &= withdrawal == uint256{250'120'000} && withdrawal->format_units(6, uint256::fraction_digits::trimmed) == "250.12";
    ok &= whole == 9997 && fraction == uint256::from_decimal("500000000000000000");
    ok &= word.size() == 64 && uint256::from_hex(word) == net && uint256::from_hex(net.to_hex()) == net;
    ok &= !too_much && !not_a_number;
    ok &= net.to_string() == "9997500000000000000000";

    // Wrapping arithmetic, like the built-in unsigned types, when that is what is wanted
    const uint256 wrapped = uint256::max() + 1;
    std::printf("  max + 1   %s (wraps)\n", wrapped.to_string().c_str());
    ok &= wrapped.is_zero();

    // A uint256 prints itself in decimal: print(std::ostream&) const, so acout and
    // print_operators find it without this header knowing about them.
    std::ostringstream shown;
    net.print(shown);
    ok &= shown.str() == "9997500000000000000000";

    {
        //! [amm]
        // A Uniswap v2 quote: 5,000 USDC (6 decimals) into a pool of 3,000,000 USDC and 1,000 WETH (18 decimals),
        // 0.3% fee. amount_in * 997 * reserve_out overflows nothing here, but mul_div keeps the product to 512 bits,
        // so the same line is exact for any reserves a pool can hold.
        const uint256 reserve_usdc = uint256{3'000'000} * uint256::pow10(6);
        const uint256 reserve_weth = uint256{1'000} * uint256::pow10(18);
        const uint256 in_with_fee = uint256{5'000} * uint256::pow10(6) * 997;
        const std::optional<uint256> weth_out = uint256::mul_div(in_with_fee, reserve_weth, reserve_usdc * 1000 + in_with_fee);

        // The pool's price as v3 keeps it: sqrt(reserve1 / reserve0) in Q64.96, exactly, from the Q192 ratio.
        // reserve_weth << 192 would be about 2^262 and wrap; mul_div's 512-bit product does not.
        const uint256 sqrt_price_x96 = snicholls::isqrt(uint256::mul_div(reserve_weth, uint256{1} << 192, reserve_usdc).value());

        // A v3 amount the pool receives rounds up, one it pays rounds down: liquidity * (sqrt_b - sqrt_a) / 2^96.
        const uint256 liquidity = uint256::pow10(24);
        const uint256 sqrt_b = sqrt_price_x96 + (sqrt_price_x96 >> 10);
        const std::optional<uint256> pay_in = uint256::mul_div_rounding_up(liquidity, sqrt_b - sqrt_price_x96, uint256{1} << 96);
        const std::optional<uint256> pay_out = uint256::mul_div(liquidity, sqrt_b - sqrt_price_x96, uint256{1} << 96);

        // For a model, not for the quote: the nearest double.
        const double price_for_a_chart = weth_out->to_double() / 1e18;
        //! [amm]

        std::printf("  v2 quote  5,000 USDC -> %s WETH (%.6f)\n", weth_out->format_units(18).c_str(), price_for_a_chart);
        std::printf("  sqrtPX96  %s\n", sqrt_price_x96.to_string().c_str());
        std::printf("  v3 in/out %s / %s\n", pay_in->to_string().c_str(), pay_out->to_string().c_str());
        // The values Python's integers give for the same lines
        ok &= weth_out == uint256::from_decimal("1658910111032168213");
        ok &= sqrt_price_x96 == uint256::from_decimal("1446501726624926496477173928747177");
        ok &= pay_in == uint256::from_decimal("17829510335454626089094069") && *pay_in == *pay_out + 1;
        ok &= price_for_a_chart > 1.658910 && price_for_a_chart < 1.658911;
        ok &= uint256::from_double(1e22) == uint256::pow10(22);

        // The refusals: a quotient past 2^256, a zero denominator
        ok &= !uint256::mul_div(uint256::max(), uint256::max(), 1) && !uint256::mul_div(1, 1, 0);
        ok &= uint256::mul_divmod(7, 3, 4) == std::pair{uint256{5}, uint256{1}};
    }

    {
        //! [bitmap]
        // A v3 tick bitmap word: bit i set when tick (word_start + i) * spacing is initialised. Searching upward
        // from position 70 is BitMath.leastSignificantBit of the word masked to bits 70 and up.
        const uint256 bitmap = (uint256{1} << 3) | (uint256{1} << 71) | (uint256{1} << 200);
        const uint256 at_or_above_70 = bitmap & ~((uint256{1} << 70) - 1);
        const int next = at_or_above_70.countr_zero();          // 71
        const int highest = 255 - bitmap.countl_zero();         // 200: BitMath.mostSignificantBit
        const int initialised = bitmap.popcount();              // 3

        // SafeCast and UnsafeMath: a sqrt price must fit a uint160, an amount in rounds up.
        const bool is_uint160 = ((uint256{1} << 160) - 1).fits_bits(160);
        const std::optional<uint256> amount_in = uint256::div_rounding_up(10, 3);    // 4
        const std::optional<uint256> one_eth = uint256::checked_pow(10, 18);

        // A storage slot read with eth_getStorageAt is 32 big-endian bytes.
        const std::array<unsigned char, 32> slot = one_eth->to_be_bytes();
        const std::optional<uint256> read_back = uint256::from_be_bytes(slot);
        //! [bitmap]

        std::printf("  bitmap    next %d, highest %d, %d set\n", next, highest, initialised);
        ok &= next == 71 && highest == 200 && initialised == 3;
        ok &= is_uint160 && !(uint256{1} << 160).fits_bits(160);
        ok &= amount_in == 4 && !uint256::div_rounding_up(1, 0);
        ok &= one_eth == uint256::pow10(18) && !uint256::checked_pow(10, 78);
        ok &= read_back == one_eth && slot[31] == 0x00 && slot[24] == 0x0d;   // 10^18 = 0x0de0b6b3a7640000
    }

    std::printf(ok ? "uint256 demo: ok\n" : "uint256 demo: FAILED\n");
    return ok ? 0 : 1;
}
