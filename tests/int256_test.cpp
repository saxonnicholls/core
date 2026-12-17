//
//  int256_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The arithmetic is constexpr, so the table pinned from Python's integers (wrapping to 256 bits, division
//  truncating toward zero as the EVM's SDIV and SMOD do) is checked in constant evaluation and again at run time.
//

#include <snicholls/core/int256.hpp>

#include <gtest/gtest.h>

#include <compare>
#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_set>

namespace {

using snicholls::int256;
using snicholls::uint256;

// Layout: the bits of a uint256 and nothing else
static_assert(sizeof(int256) == 32);
static_assert(std::is_trivially_copyable_v<int256> && std::is_standard_layout_v<int256>);

constexpr int256 I(std::string_view text) { return *int256::from_decimal(text); }
// The table is two's complement limbs, least significant first: text would exhaust the constant-evaluation budget
constexpr int256 L(std::uint64_t l0, std::uint64_t l1 = 0, std::uint64_t l2 = 0, std::uint64_t l3 = 0)
{
    return int256::from_bits(uint256::from_limbs(l0, l1, l2, l3));
}

// Construction, the bits, the limits
static_assert(int256{-1}.bits() == uint256::max());
static_assert(int256{-2}.bits() == uint256::max() - 1);
static_assert(int256::min().bits() == uint256{1} << 255 && int256::max().bits() == uint256::max() >> 1);
static_assert(int256::min() + int256::max() == -1);
static_assert(int256::from_bits(uint256::max()) == -1);
static_assert(int256::from_uint256(uint256::max() >> 1) == int256::max() && !int256::from_uint256(uint256{1} << 255));
static_assert(int256{5}.to_uint256() == uint256{5} && !int256{-5}.to_uint256());
static_assert(int256::min().magnitude() == uint256{1} << 255 && int256{-7}.magnitude() == 7 && int256{7}.magnitude() == 7);
static_assert(int256{-3}.signum() == -1 && int256{}.signum() == 0 && int256{3}.signum() == 1);
static_assert(int256{-3}.is_negative() && !int256{0}.is_negative() && !int256{0} && static_cast<bool>(int256{-3}));

// int64 round trips, at both ends
static_assert(int256{std::numeric_limits<std::int64_t>::min()}.to_int64() == std::numeric_limits<std::int64_t>::min());
static_assert(int256{std::numeric_limits<std::int64_t>::max()}.to_int64() == std::numeric_limits<std::int64_t>::max());
static_assert(!(int256{std::numeric_limits<std::int64_t>::max()} + 1).to_int64());
static_assert(!(int256{std::numeric_limits<std::int64_t>::min()} - 1).to_int64());
static_assert(!int256::from_bits(uint256{~std::uint64_t{0}}).to_int64());   // 2^64 - 1 is not -1

// SafeCast.toInt128 and the narrower types: [-2^(n-1), 2^(n-1) - 1]
constexpr int256 two127 = int256::from_bits(uint256{1} << 127);
static_assert((two127 - 1).fits_bits(128) && !two127.fits_bits(128));
static_assert((-two127).fits_bits(128) && !(-two127 - 1).fits_bits(128));
static_assert(int256{0}.fits_bits(1) && int256{-1}.fits_bits(1) && !int256{1}.fits_bits(1));
static_assert(int256{8'388'607}.fits_bits(24) && !int256{8'388'608}.fits_bits(24) && int256{-8'388'608}.fits_bits(24));   // int24 ticks
static_assert(int256::min().fits_bits(256) && int256::max().fits_bits(256) && !int256::min().fits_bits(255));

// Ordering is signed
static_assert(int256{-1} < int256{0} && int256::min() < int256{-1} && int256{1} < int256::max());
static_assert(int256::min() < int256::max() && (int256{-5} <=> int256{-5}) == std::strong_ordering::equal);
static_assert(int256{-2} < int256{-1} && int256{-1} > int256::min());

// Negation and not wrap like the EVM
static_assert(-int256::min() == int256::min() && -int256::max() == int256::min() + 1 && -int256{0} == 0);
static_assert(~int256{0} == -1 && ~int256{5} == -6);

struct arithmetic_case {
    int256 a, b, sum, difference, product, quotient, remainder;
    bool sum_fits, difference_fits, product_fits;
};
constexpr arithmetic_case arithmetic_cases[] = {
    {L(0x541b8ee6f0969fe1u, 0x14c7d3fd9a1ac067u, 0x8b7e20bfd2aeeaf9u, 0x49u), L(0x1u), L(0x541b8ee6f0969fe2u, 0x14c7d3fd9a1ac067u, 0x8b7e20bfd2aeeaf9u, 0x49u), L(0x541b8ee6f0969fe0u, 0x14c7d3fd9a1ac067u, 0x8b7e20bfd2aeeaf9u, 0x49u), L(0x541b8ee6f0969fe1u, 0x14c7d3fd9a1ac067u, 0x8b7e20bfd2aeeaf9u, 0x49u), L(0x541b8ee6f0969fe1u, 0x14c7d3fd9a1ac067u, 0x8b7e20bfd2aeeaf9u, 0x49u), L(0x0u), true, true, true},
    {L(0x471cb967790e8937u, 0xc6a9674829177a9cu, 0x19045ce0e2942d64u, 0xcb2e4d5e111fd3ceu), L(0xc49915f5fde9c7e9u, 0xb50f9ca5376f3052u, 0x240a97759009eb69u, 0x32bc97d5c66f555cu), L(0xbb5cf5d76f85120u, 0x7bb903ed6086aaefu, 0x3d0ef456729e18ceu, 0xfdeae533d78f292au), L(0x8283a3717b24c14eu, 0x1199caa2f1a84a49u, 0xf4f9c56b528a41fbu, 0x9871b5884ab07e71u), L(0x391e8ec0b8f3a40fu, 0x972cb5bff2a6db35u, 0xa219f92abbf1744eu, 0x446a2bf509354db2u), L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0xbb5cf5d76f85120u, 0x7bb903ed6086aaefu, 0x3d0ef456729e18ceu, 0xfdeae533d78f292au), true, true, false},
    {L(0x98626776c5352fd8u, 0xfffffff2c0c0dae8u, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x1u, 0x0u, 0x0u, 0x8000000000000000u), L(0x98626776c5352fd9u, 0xfffffff2c0c0dae8u, 0xffffffffffffffffu, 0x7fffffffffffffffu), L(0x98626776c5352fd7u, 0xfffffff2c0c0dae8u, 0xffffffffffffffffu, 0x7fffffffffffffffu), L(0x98626776c5352fd8u, 0xfffffff2c0c0dae8u, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x0u), L(0x98626776c5352fd8u, 0xfffffff2c0c0dae8u, 0xffffffffffffffffu, 0xffffffffffffffffu), false, true, false},
    {L(0x915770b4b08d02c1u, 0x9ffcc329a24dcc6au, 0xf5ca1777315797b4u, 0x9d338bec8af4867bu), L(0xc49915f5fde9c7e9u, 0xb50f9ca5376f3052u, 0x240a97759009eb69u, 0x32bc97d5c66f555cu), L(0x55f086aaae76caaau, 0x550c5fced9bcfcbdu, 0x19d4aeecc161831eu, 0xcff023c25163dbd8u), L(0xccbe5abeb2a33ad8u, 0xeaed26846ade9c17u, 0xd1bf8001a14dac4au, 0x6a76f416c485311fu), L(0x59a88d778c2488a9u, 0x5289ff752fccd28eu, 0x75edc956e28002c8u, 0x6a6119eb0b0fa368u), L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x55f086aaae76caaau, 0x550c5fced9bcfcbdu, 0x19d4aeecc161831eu, 0xcff023c25163dbd8u), true, false, false},
    {L(0x0u), L(0xf09b30460cce5b34u, 0x77eeb71d894a472bu), L(0xf09b30460cce5b34u, 0x77eeb71d894a472bu), L(0xf64cfb9f331a4ccu, 0x881148e276b5b8d4u, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x0u), L(0x0u), L(0x0u), true, true, true},
    {L(0xf425233bff64e594u, 0x4808ebb5723bdd10u, 0xf37151c4d7bea6cdu, 0x7au), L(0x471cb967790e8937u, 0xc6a9674829177a9cu, 0x19045ce0e2942d64u, 0xcb2e4d5e111fd3ceu), L(0x3b41dca378736ecbu, 0xeb252fd9b5357adu, 0xc75aea5ba52d432u, 0xcb2e4d5e111fd449u), L(0xad0869d486565c5du, 0x815f846d49246274u, 0xda6cf4e3f52a7968u, 0x34d1b2a1eee02cacu), L(0x7084a8245fa186ccu, 0xb48bc4b2497a5a94u, 0xdda49567ee7ff63du, 0x71faaf20192d01b6u), L(0x0u), L(0xf425233bff64e594u, 0x4808ebb5723bdd10u, 0xf37151c4d7bea6cdu, 0x7au), true, true, false},
    {L(0xf09b30460cce5b34u, 0x77eeb71d894a472bu), L(0xf425233bff64e594u, 0x4808ebb5723bdd10u, 0xf37151c4d7bea6cdu, 0x7au), L(0xe4c053820c3340c8u, 0xbff7a2d2fb86243cu, 0xf37151c4d7bea6cdu, 0x7au), L(0xfc760d0a0d6975a0u, 0x2fe5cb68170e6a1au, 0xc8eae3b28415933u, 0xffffffffffffff85u), L(0x769040646b323e10u, 0x13188da0eabfd93cu, 0xe356940b3efc7f18u, 0x13ff4b7137bf9f6cu), L(0x0u), L(0xf09b30460cce5b34u, 0x77eeb71d894a472bu), true, true, false},
    {L(0x0u), L(0x471cb967790e8937u, 0xc6a9674829177a9cu, 0x19045ce0e2942d64u, 0xcb2e4d5e111fd3ceu), L(0x471cb967790e8937u, 0xc6a9674829177a9cu, 0x19045ce0e2942d64u, 0xcb2e4d5e111fd3ceu), L(0xb8e3469886f176c9u, 0x395698b7d6e88563u, 0xe6fba31f1d6bd29bu, 0x34d1b2a1eee02c31u), L(0x0u), L(0x0u), L(0x0u), true, true, true},
    {L(0x1d325c79b2d0b222u, 0xea903395001fa86du), L(0x915770b4b08d02c1u, 0x9ffcc329a24dcc6au, 0xf5ca1777315797b4u, 0x9d338bec8af4867bu), L(0xae89cd2e635db4e3u, 0x8a8cf6bea26d74d7u, 0xf5ca1777315797b5u, 0x9d338bec8af4867bu), L(0x8bdaebc50243af61u, 0x4a93706b5dd1dc02u, 0xa35e888cea8684cu, 0x62cc7413750b7984u), L(0xd5e1c276ed748fa2u, 0xe9b80a607b73a080u, 0xfb2b71fb15c7912cu, 0x76d47d93fdeb8decu), L(0x0u), L(0x1d325c79b2d0b222u, 0xea903395001fa86du), true, true, false},
    {L(0xc49915f5fde9c7e9u, 0xb50f9ca5376f3052u, 0x240a97759009eb69u, 0x32bc97d5c66f555cu), L(0xf09b30460cce5b34u, 0x77eeb71d894a472bu), L(0xb534463c0ab8231du, 0x2cfe53c2c0b9777eu, 0x240a97759009eb6au, 0x32bc97d5c66f555cu), L(0xd3fde5aff11b6cb5u, 0x3d20e587ae24e926u, 0x240a97759009eb69u, 0x32bc97d5c66f555cu), L(0x4b3b886d770a6e54u, 0x7f164677e39ad8e2u, 0xf4e89dd438de5402u, 0xd653e83050d32e7fu), L(0x394d59c70292c501u, 0x6c4c9913d04f1034u), L(0x9f091a02b94468b5u, 0x76341e0f976f3645u), true, true, false},
    {L(0x0u), L(0x0u), L(0x0u), L(0x0u), L(0x0u), L(0x0u), L(0x0u), true, true, true},
    {L(0x7cfc8352021713a2u, 0xfffffffbd3ab5fedu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x7u), L(0x7cfc8352021713a9u, 0xfffffffbd3ab5fedu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x7cfc83520217139bu, 0xfffffffbd3ab5fedu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x6ae7973e0ea1896eu, 0xffffffe2c9af9f7eu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x5aff80796e034bf3u, 0xffffffff67619ffdu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0xfffffffffffffffdu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), true, true, true},
    {L(0x7cfc8352021713a2u, 0xfffffffbd3ab5fedu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu), L(0x7cfc8352021713a1u, 0xfffffffbd3ab5fedu, 0xffffffffffffffffu, 0x7fffffffffffffffu), L(0x7cfc8352021713a3u, 0xfffffffbd3ab5fedu, 0xffffffffffffffffu, 0x7fffffffffffffffu), L(0x83037cadfde8ec5eu, 0x42c54a012u), L(0x0u), L(0x7cfc8352021713a2u, 0xfffffffbd3ab5fedu, 0xffffffffffffffffu, 0xffffffffffffffffu), true, false, false},
    {L(0x0u), L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), L(0x0u), L(0x0u), L(0x0u), true, false, true},
    {L(0xfffffffffffffff0u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0xedu), L(0xddu), L(0xffffffffffffff03u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0xfffffffffffff130u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x0u), L(0xfffffffffffffff0u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), true, true, true},
    {L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu), L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0xfffffffffffffffeu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu), L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), L(0x1u, 0x0u, 0x0u, 0x8000000000000000u), L(0x1u, 0x0u, 0x0u, 0x8000000000000000u), L(0x0u), true, false, true},
    {L(0x471cb967790e8937u, 0xc6a9674829177a9cu, 0x19045ce0e2942d64u, 0xcb2e4d5e111fd3ceu), L(0xcf31645afd06c150u, 0x93cb8d52dd8e9ea9u, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x164e1dc276154a87u, 0x5a74f49b06a61946u, 0x19045ce0e2942d64u, 0xcb2e4d5e111fd3ceu), L(0x77eb550c7c07c7e7u, 0x32ddd9f54b88dbf2u, 0x19045ce0e2942d65u, 0xcb2e4d5e111fd3ceu), L(0x750ddfe25c475830u, 0xfece088bb7b83e0fu, 0x501aef54693c6754u, 0xf6dd65466e5c2a38u), L(0xea5c911e46c5e034u, 0x7cf6bee55e256cc2u), L(0xcb07331787f944f7u, 0xa018877f6f1e12a4u, 0xffffffffffffffffu, 0xffffffffffffffffu), true, true, false},
    {L(0x1d325c79b2d0b222u, 0xea903395001fa86du), L(0x0u), L(0x1d325c79b2d0b222u, 0xea903395001fa86du), L(0x1d325c79b2d0b222u, 0xea903395001fa86du), L(0x0u), L(0x0u), L(0x0u), true, true, true},
    {L(0xedu), L(0x7u), L(0xf4u), L(0xe6u), L(0x67bu), L(0x21u), L(0x6u), true, true, true},
    {L(0x0u, 0x1u), L(0x7u), L(0x7u, 0x1u), L(0xfffffffffffffff9u), L(0x0u, 0x7u), L(0x2492492492492492u), L(0x2u), true, true, true},
    {L(0x1u, 0x0u, 0x0u, 0x8000000000000000u), L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), L(0x1u), L(0x1u), L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), L(0x0u), L(0x1u, 0x0u, 0x0u, 0x8000000000000000u), false, true, false},
    {L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), L(0xf425233bff64e594u, 0x4808ebb5723bdd10u, 0xf37151c4d7bea6cdu, 0x7au), L(0xf425233bff64e594u, 0x4808ebb5723bdd10u, 0xf37151c4d7bea6cdu, 0x800000000000007au), L(0xbdadcc4009b1a6cu, 0xb7f7144a8dc422efu, 0xc8eae3b28415932u, 0x7fffffffffffff85u), L(0x0u), L(0xfef57cb9dfc32eb5u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x9d7b48e580ad165cu, 0xe1f6403da5092d54u, 0x79d88f99c9bd74c6u, 0xffffffffffffffdfu), true, false, false},
    {L(0x0u), L(0x0u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x0u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x0u, 0x1u), L(0x0u), L(0x0u), L(0x0u), true, true, true},
    {L(0xedu), L(0x1u, 0x0u, 0x0u, 0x8000000000000000u), L(0xeeu, 0x0u, 0x0u, 0x8000000000000000u), L(0xecu, 0x0u, 0x0u, 0x8000000000000000u), L(0xedu, 0x0u, 0x0u, 0x8000000000000000u), L(0x0u), L(0xedu), true, false, false},
    {L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu), L(0x541b8ee6f0969fe1u, 0x14c7d3fd9a1ac067u, 0x8b7e20bfd2aeeaf9u, 0x49u), L(0x541b8ee6f0969fe0u, 0x14c7d3fd9a1ac067u, 0x8b7e20bfd2aeeaf9u, 0x8000000000000049u), L(0xabe471190f69601eu, 0xeb382c0265e53f98u, 0x7481df402d511506u, 0x7fffffffffffffb6u), L(0xabe471190f69601fu, 0xeb382c0265e53f98u, 0x7481df402d511506u, 0x7fffffffffffffb6u), L(0x1bd8d0da8e44039u), L(0x76c047efba1a26e6u, 0x2c91b570fa2cab93u, 0xde5a142e031871ffu, 0x16u), false, true, false},
    {L(0x7u), L(0xfffffffffffffff9u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x0u), L(0xeu), L(0xffffffffffffffcfu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x0u), true, true, true},
    {L(0x98626776c5352fd8u, 0xfffffff2c0c0dae8u, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu), L(0x98626776c5352fd7u, 0xfffffff2c0c0dae8u, 0xffffffffffffffffu, 0x7fffffffffffffffu), L(0x98626776c5352fd9u, 0xfffffff2c0c0dae8u, 0xffffffffffffffffu, 0x7fffffffffffffffu), L(0x679d98893acad028u, 0xd3f3f2517u), L(0x0u), L(0x98626776c5352fd8u, 0xfffffff2c0c0dae8u, 0xffffffffffffffffu, 0xffffffffffffffffu), true, false, false},
    {L(0xfffffffffffffff0u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0xf09b30460cce5b34u, 0x77eeb71d894a472bu), L(0xf09b30460cce5b24u, 0x77eeb71d894a472bu), L(0xf64cfb9f331a4bcu, 0x881148e276b5b8d4u, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0xf64cfb9f331a4cc0u, 0x81148e276b5b8d40u, 0xfffffffffffffff8u, 0xffffffffffffffffu), L(0x0u), L(0xfffffffffffffff0u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), true, true, true},
    {L(0x0u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x7cfc8352021713a2u, 0xfffffffbd3ab5fedu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x7cfc8352021713a2u, 0xfffffffbd3ab5fecu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x83037cadfde8ec5eu, 0x42c54a011u), L(0x0u, 0x83037cadfde8ec5eu, 0x42c54a012u), L(0x0u), L(0x0u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), true, true, true},
    {L(0xfffffffffffffffeu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu), L(0x541b8ee6f0969fe1u, 0x14c7d3fd9a1ac067u, 0x8b7e20bfd2aeeaf9u, 0x49u), L(0x541b8ee6f0969fdfu, 0x14c7d3fd9a1ac067u, 0x8b7e20bfd2aeeaf9u, 0x8000000000000049u), L(0xabe471190f69601du, 0xeb382c0265e53f98u, 0x7481df402d511506u, 0x7fffffffffffffb6u), L(0x57c8e2321ed2c03eu, 0xd6705804cbca7f31u, 0xe903be805aa22a0du, 0x7fffffffffffff6cu), L(0x1bd8d0da8e44039u), L(0x76c047efba1a26e5u, 0x2c91b570fa2cab93u, 0xde5a142e031871ffu, 0x16u), false, true, false},
    {L(0x1d325c79b2d0b222u, 0xea903395001fa86du), L(0x98626776c5352fd8u, 0xfffffff2c0c0dae8u, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0xb594c3f07805e1fau, 0xea903387c0e08355u), L(0x84cff502ed9b824au, 0xea9033a23f5ecd84u), L(0x7226c6783bd48ab0u, 0xfae835f500314886u, 0x585809dcb01f6f74u, 0xfffffff3dcba0944u), L(0xffffffffee4b0db5u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x6a702444bc7fe66au, 0xd253958aeu), true, true, true},
    {L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu), L(0x915770b4b08d02c1u, 0x9ffcc329a24dcc6au, 0xf5ca1777315797b4u, 0x9d338bec8af4867bu), L(0x915770b4b08d02c0u, 0x9ffcc329a24dcc6au, 0xf5ca1777315797b4u, 0x1d338bec8af4867bu), L(0x6ea88f4b4f72fd3eu, 0x60033cd65db23395u, 0xa35e888cea8684bu, 0xe2cc7413750b7984u), L(0x6ea88f4b4f72fd3fu, 0x60033cd65db23395u, 0xa35e888cea8684bu, 0xe2cc7413750b7984u), L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x915770b4b08d02c0u, 0x9ffcc329a24dcc6au, 0xf5ca1777315797b4u, 0x1d338bec8af4867bu), true, false, false},
    {L(0x1u), L(0x915770b4b08d02c1u, 0x9ffcc329a24dcc6au, 0xf5ca1777315797b4u, 0x9d338bec8af4867bu), L(0x915770b4b08d02c2u, 0x9ffcc329a24dcc6au, 0xf5ca1777315797b4u, 0x9d338bec8af4867bu), L(0x6ea88f4b4f72fd40u, 0x60033cd65db23395u, 0xa35e888cea8684bu, 0x62cc7413750b7984u), L(0x915770b4b08d02c1u, 0x9ffcc329a24dcc6au, 0xf5ca1777315797b4u, 0x9d338bec8af4867bu), L(0x0u), L(0x1u), true, true, true},
    {L(0x915770b4b08d02c1u, 0x9ffcc329a24dcc6au, 0xf5ca1777315797b4u, 0x9d338bec8af4867bu), L(0xc49915f5fde9c7e9u, 0xb50f9ca5376f3052u, 0x240a97759009eb69u, 0x32bc97d5c66f555cu), L(0x55f086aaae76caaau, 0x550c5fced9bcfcbdu, 0x19d4aeecc161831eu, 0xcff023c25163dbd8u), L(0xccbe5abeb2a33ad8u, 0xeaed26846ade9c17u, 0xd1bf8001a14dac4au, 0x6a76f416c485311fu), L(0x59a88d778c2488a9u, 0x5289ff752fccd28eu, 0x75edc956e28002c8u, 0x6a6119eb0b0fa368u), L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x55f086aaae76caaau, 0x550c5fced9bcfcbdu, 0x19d4aeecc161831eu, 0xcff023c25163dbd8u), true, false, false},
    {L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), L(0x0u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x0u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu), L(0x0u, 0x1u, 0x0u, 0x8000000000000000u), L(0x0u), L(0x0u, 0x0u, 0x8000000000000000u), L(0x0u), false, true, false},
    {L(0x541b8ee6f0969fe1u, 0x14c7d3fd9a1ac067u, 0x8b7e20bfd2aeeaf9u, 0x49u), L(0xcf31645afd06c150u, 0x93cb8d52dd8e9ea9u, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x234cf341ed9d6131u, 0xa893615077a95f11u, 0x8b7e20bfd2aeeaf8u, 0x49u), L(0x84ea2a8bf38fde91u, 0x80fc46aabc8c21bdu, 0x8b7e20bfd2aeeaf9u, 0x49u), L(0x99005c2fd9e09750u, 0xeac45dcc161ff062u, 0x9b3a957a7f3c15eu, 0x50da3e369edaf031u), L(0x5e3344af255a46u, 0xffffffffffffff52u, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x1185a7b1c037a401u, 0x56bbb1b11f37a8b5u), true, true, false},
    {L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu), L(0x1u, 0x0u, 0x0u, 0x8000000000000000u), L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), L(0x0u), false, true, false},
    {L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu), L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0xfffffffffffffffeu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu), L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), L(0x1u, 0x0u, 0x0u, 0x8000000000000000u), L(0x1u, 0x0u, 0x0u, 0x8000000000000000u), L(0x0u), true, false, true},
    {L(0xfffffffffffffff9u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x2u), L(0xfffffffffffffffbu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0xfffffffffffffff7u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0xfffffffffffffff2u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0xfffffffffffffffdu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), true, true, true},
    {L(0x7u), L(0xfffffffffffffffeu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x5u), L(0x9u), L(0xfffffffffffffff2u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0xfffffffffffffffdu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x1u), true, true, true},
    {L(0xfffffffffffffff9u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0xfffffffffffffffeu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0xfffffffffffffff7u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0xfffffffffffffffbu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0xeu), L(0x3u), L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), true, true, true},
    {L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), L(0x2u), L(0x2u, 0x0u, 0x0u, 0x8000000000000000u), L(0xfffffffffffffffeu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu), L(0x0u), L(0x0u, 0x0u, 0x0u, 0xc000000000000000u), L(0x0u), true, false, false},
    {L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu), L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu), L(0xfffffffffffffffeu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), L(0x0u), L(0x1u), L(0x1u), L(0x0u), false, true, false},
    {L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), L(0x0u), L(0x0u), L(0x0u), L(0x1u), L(0x0u), false, true, false},
};

constexpr bool arithmetic_matches(const arithmetic_case& c)
{
    if (c.a + c.b != c.sum || c.a - c.b != c.difference || c.a * c.b != c.product)
        return false;
    if (int256::checked_add(c.a, c.b).has_value() != c.sum_fits || int256::checked_sub(c.a, c.b).has_value() != c.difference_fits ||
        int256::checked_mul(c.a, c.b).has_value() != c.product_fits)
        return false;
    if (c.sum_fits && *int256::checked_add(c.a, c.b) != c.sum)
        return false;
    if (c.difference_fits && *int256::checked_sub(c.a, c.b) != c.difference)
        return false;
    if (c.product_fits && *int256::checked_mul(c.a, c.b) != c.product)
        return false;
    if (c.b.is_zero())
        return !int256::checked_div(c.a, c.b) && !int256::checked_mod(c.a, c.b);
    if (c.a / c.b != c.quotient || c.a % c.b != c.remainder || *int256::checked_mod(c.a, c.b) != c.remainder)
        return false;
    const bool sdiv_overflow = c.a == int256::min() && c.b == -1;
    return int256::checked_div(c.a, c.b).has_value() != sdiv_overflow;
}

constexpr bool all_arithmetic_matches()
{
    for (const auto& c : arithmetic_cases)
        if (!arithmetic_matches(c))
            return false;
    return true;
}
static_assert(all_arithmetic_matches());

// Division truncates toward zero, the remainder takes the dividend's sign; min / -1 wraps, checked refuses
static_assert(int256{-7} / 2 == -3 && int256{-7} % 2 == -1 && int256{7} / -2 == -3 && int256{7} % -2 == 1);
static_assert(int256::min() / -1 == int256::min() && !int256::checked_div(int256::min(), -1));

struct shift_case {
    int256 x;
    unsigned n;
    int256 shifted;
};
constexpr shift_case shift_cases[] = {
    {L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), 0u, L(0x0u, 0x0u, 0x0u, 0x8000000000000000u)},
    {L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), 1u, L(0x0u, 0x0u, 0x0u, 0xc000000000000000u)},
    {L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), 63u, L(0x0u, 0x0u, 0x0u, 0xffffffffffffffffu)},
    {L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), 64u, L(0x0u, 0x0u, 0x8000000000000000u, 0xffffffffffffffffu)},
    {L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), 200u, L(0xff80000000000000u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), 255u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), 256u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0x0u, 0x0u, 0x0u, 0x8000000000000000u), 300u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), 0u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), 1u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), 63u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), 64u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), 200u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), 255u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), 256u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), 300u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0xfffffffffffffffeu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), 0u, L(0xfffffffffffffffeu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0xfffffffffffffffeu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), 1u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0xfffffffffffffffeu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), 63u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0xfffffffffffffffeu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), 64u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0xfffffffffffffffeu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), 200u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0xfffffffffffffffeu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), 255u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0xfffffffffffffffeu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), 256u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0xfffffffffffffffeu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu), 300u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0xffffffffffffcfc7u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xfffffffffffffeffu), 0u, L(0xffffffffffffcfc7u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xfffffffffffffeffu)},
    {L(0xffffffffffffcfc7u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xfffffffffffffeffu), 1u, L(0xffffffffffffe7e3u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffff7fu)},
    {L(0xffffffffffffcfc7u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xfffffffffffffeffu), 63u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xfffffffffffffdffu, 0xffffffffffffffffu)},
    {L(0xffffffffffffcfc7u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xfffffffffffffeffu), 64u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xfffffffffffffeffu, 0xffffffffffffffffu)},
    {L(0xffffffffffffcfc7u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xfffffffffffffeffu), 200u, L(0xfffffffffffffffeu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0xffffffffffffcfc7u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xfffffffffffffeffu), 255u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0xffffffffffffcfc7u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xfffffffffffffeffu), 256u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0xffffffffffffcfc7u, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xfffffffffffffeffu), 300u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0x7u), 0u, L(0x7u)},
    {L(0x7u), 1u, L(0x3u)},
    {L(0x7u), 63u, L(0x0u)},
    {L(0x7u), 64u, L(0x0u)},
    {L(0x7u), 200u, L(0x0u)},
    {L(0x7u), 255u, L(0x0u)},
    {L(0x7u), 256u, L(0x0u)},
    {L(0x7u), 300u, L(0x0u)},
    {L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu), 0u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu)},
    {L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu), 1u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x3fffffffffffffffu)},
    {L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu), 63u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu)},
    {L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu), 64u, L(0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu)},
    {L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu), 200u, L(0x7fffffffffffffu)},
    {L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu), 255u, L(0x0u)},
    {L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu), 256u, L(0x0u)},
    {L(0xffffffffffffffffu, 0xffffffffffffffffu, 0xffffffffffffffffu, 0x7fffffffffffffffu), 300u, L(0x0u)},
};

constexpr bool all_shifts_match()
{
    for (const auto& c : shift_cases)
        if ((c.x >> c.n) != c.shifted)
            return false;
    return true;
}
static_assert(all_shifts_match());
static_assert((int256{-3} << 1) == -6 && (int256{1} << 255) == int256::min() && (int256{1} << 256) == 0);
static_assert((int256{-1} & int256{6}) == 6 && (int256{-8} | int256{3}) == -5 && (int256{-1} ^ int256{5}) == -6);

// Text: an optional minus, digits, the whole range and nothing past it
static_assert(int256::from_decimal("-57896044618658097711785492504343953926634992332820282019728792003956564819968") == int256::min());
static_assert(int256::from_decimal("57896044618658097711785492504343953926634992332820282019728792003956564819967") == int256::max());
static_assert(!int256::from_decimal("57896044618658097711785492504343953926634992332820282019728792003956564819968"));
static_assert(!int256::from_decimal("-57896044618658097711785492504343953926634992332820282019728792003956564819969"));
static_assert(!int256::from_decimal("") && !int256::from_decimal("-") && !int256::from_decimal("+5") && !int256::from_decimal("--5"));
static_assert(int256::from_decimal("-0") == 0);

// Doubles: the magnitude rounded as uint256 does, signed; truncation toward zero back
static_assert(int256{-3}.to_double() == -3.0 && int256::min().to_double() == -0x1p255 && int256::max().to_double() == 0x1p255);
static_assert(int256::from_double(-2.9) == -2 && int256::from_double(2.9) == 2 && int256::from_double(-0.5) == 0);
static_assert(int256::from_double(-0x1p255) == int256::min() && !int256::from_double(0x1p255));
static_assert(!int256::from_double(std::numeric_limits<double>::quiet_NaN()) && !int256::from_double(-std::numeric_limits<double>::infinity()));
static_assert(int256::from_double(-1e30) == I("-1000000000000000019884624838656"));

TEST(Int256Arithmetic, MatchesPythonAtRunTime)
{
    for (const auto& c : arithmetic_cases)
        EXPECT_TRUE(arithmetic_matches(c)) << c.a.to_string() << " op " << c.b.to_string();
    for (const auto& c : shift_cases)
        EXPECT_EQ(c.x >> c.n, c.shifted) << c.x.to_string() << " >> " << c.n;
}

TEST(Int256Arithmetic, IncrementAndDecrementWrapAtTheEnds)
{
    int256 v = int256::max();
    EXPECT_EQ(v++, int256::max());
    EXPECT_EQ(v, int256::min());
    EXPECT_EQ(v--, int256::min());
    EXPECT_EQ(v, int256::max());
    EXPECT_EQ(++v, int256::min());
    EXPECT_EQ(--v, int256::max());
}

TEST(Int256Text, RoundTripsEveryTableValue)
{
    for (const auto& c : arithmetic_cases)
        for (const int256& x : {c.a, c.b, c.sum, c.product, c.quotient, c.remainder})
            EXPECT_EQ(int256::from_decimal(x.to_string()), x) << x.to_string();
    EXPECT_EQ(int256::min().to_string(), "-57896044618658097711785492504343953926634992332820282019728792003956564819968");
    EXPECT_EQ(int256{0}.to_string(), "0");
    EXPECT_EQ(int256{-42}.to_string(), "-42");
    std::ostringstream os;
    int256{-42}.print(os);
    EXPECT_EQ(os.str(), "-42");
}

TEST(Int256Hash, EqualValuesHashEqualAndKeyAnUnorderedSet)
{
    std::unordered_set<int256> seen{int256{-1}, int256{1}, int256::min(), int256::max()};
    EXPECT_EQ(seen.size(), 4u);
    EXPECT_TRUE(seen.contains(I("-1")));
    EXPECT_EQ(std::hash<int256>{}(int256{-1}), std::hash<uint256>{}(uint256::max()));
}

} // namespace
