//
//  uint256_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The arithmetic is constexpr, so the identities and the values pinned from Python's integers are
//  static_asserts; the renderings, the hash and the generated cross-checks run at run time.
//

#include <snicholls/core/uint256.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using snicholls::uint256;

// Layout: four limbs and nothing else
static_assert(sizeof(uint256) == 32);
static_assert(std::is_trivially_copyable_v<uint256> && std::is_standard_layout_v<uint256>);

constexpr uint256 two64 = uint256::from_limbs(0, 1);
constexpr uint256 two128 = uint256::from_limbs(0, 0, 1);
constexpr uint256 two255 = uint256::from_limbs(0, 0, 0, std::uint64_t{1} << 63);
constexpr uint256 all64 = uint256{~std::uint64_t{0}};

// Addition and subtraction wrap like unsigned; the checked forms say so
static_assert(all64 + 1 == two64);
static_assert(two64 - 1 == all64);
static_assert(uint256::max() + 1 == uint256{});
static_assert(uint256{} - 1 == uint256::max());
static_assert(uint256::checked_add(uint256::max() - 1, 1) == uint256::max());
static_assert(!uint256::checked_add(uint256::max(), 1));
static_assert(uint256::checked_sub(two64, 1) == all64);
static_assert(!uint256::checked_sub(0, 1));

// Multiplication: (2^128 - 1)^2 = 2^256 - 2^129 + 1, and the checked form
constexpr uint256 two128m1 = uint256::from_limbs(~std::uint64_t{0}, ~std::uint64_t{0});
static_assert(two128m1 * two128m1 == uint256::from_limbs(1, 0, ~std::uint64_t{0} - 1, ~std::uint64_t{0}));
static_assert(!uint256::checked_mul(two128, two128));
static_assert(uint256::checked_mul(uint256::from_limbs(0, std::uint64_t{1} << 63), two128) == two255);   // 2^127 * 2^128
static_assert(uint256{6} * 7 == 42);

// Values pinned from Python: a, d, a / d, a % d and a * d mod 2^256
constexpr uint256 a = uint256::from_limbs(0x8796a5b4c3d2e1f0ull, 0x0f1e2d3c4b5a6978ull, 0x0123456789abcdefull, 0xdeadbeefcafebabeull);
constexpr uint256 d = uint256::from_limbs(0x0123456789abcdefull, 0x0123456789abcdefull);
constexpr uint256 q = uint256::from_limbs(0x4983b55344abaa00ull, 0xb6b4d0c169e2d87aull, 0xc3ull);
constexpr uint256 r = uint256::from_limbs(0x9b2a8c55a26d2bf0ull, 0x003c8d656b47a046ull);
static_assert(a / d == q && a % d == r);
static_assert(a.divmod(d) == std::pair{q, r});
static_assert(q * d + r == a);
static_assert(a * d == uint256::from_limbs(0x196fb4e90c1e1f10ull, 0x703efca944cf48b2ull, 0x33865d2f74a435a1ull, 0x5b6eeacb026b800eull));

// Division: short, long, dividend smaller than divisor, by self, by zero checked
static_assert(uint256{100} / 7 == 14 && uint256{100} % 7 == 2);
static_assert(two64 / 2 == uint256{std::uint64_t{1} << 63});
static_assert((two255 + 7) / two64 == uint256::from_limbs(0, 0, std::uint64_t{1} << 63) && (two255 + 7) % two64 == 7);
static_assert(uint256{5} / two64 == 0 && uint256{5} % two64 == 5);
static_assert(a / a == 1 && a % a == 0);
static_assert(uint256::max() / uint256::max() == 1);
static_assert(uint256::max() / 1 == uint256::max());
static_assert(!uint256::checked_div(1, 0) && !uint256::checked_divmod(1, 0));
static_assert(uint256::checked_div(a, d) == q);

// Powers of ten: 10^18 fits a limb, 10^20 does not, 10^77 is the last that fits
static_assert(uint256::pow10(0) == 1);
static_assert(uint256::pow10(18) == 1'000'000'000'000'000'000ull);
static_assert(uint256::pow10(20) == uint256::from_limbs(0x6bc75e2d63100000ull, 5));
static_assert(uint256::pow10(77).bit_width() == 256);
static_assert(uint256::pow10(77) > two255);

// Shifts and bits
static_assert(((uint256{1} << 200) >> 200) == 1);
static_assert((uint256{1} << 64) == two64 && (two64 >> 64) == 1);
static_assert((uint256{3} << 63) == uint256::from_limbs(std::uint64_t{1} << 63, 1));
static_assert((uint256{1} << 256) == 0 && (uint256::max() >> 256) == 0);
static_assert((uint256::max() >> 255) == 1);
static_assert(~uint256{} == uint256::max());
static_assert((uint256::max() & two64) == two64 && (uint256{5} | 2) == 7 && (uint256{5} ^ 1) == 4);
static_assert(uint256{}.bit_width() == 0 && uint256{1}.bit_width() == 1 && two64.bit_width() == 65 && uint256::max().bit_width() == 256);
static_assert(two64.bit(64) && !two64.bit(0) && !two64.bit(255));

// Observers and comparison
static_assert(uint256{5}.to_uint64() == 5 && !two64.to_uint64());
static_assert((two64 + 3).low64() == 3);
static_assert(two64 > all64 && uint256::max() > two64 && (two64 <=> two64) == std::strong_ordering::equal);
static_assert(uint256{} .is_zero() && !uint256{1}.is_zero() && !static_cast<bool>(uint256{}) && static_cast<bool>(two64));
static_assert(uint256::from_limbs(1, 2, 3, 4).limb(2) == 3 && uint256::from_limbs(1, 2, 3, 4).limbs()[3] == 4);

// Parsing never throws: decimal
static_assert(uint256::from_decimal("0") == 0);
static_assert(uint256::from_decimal("00012") == 12);
static_assert(uint256::from_decimal("115792089237316195423570985008687907853269984665640564039457584007913129639935") == uint256::max());
static_assert(!uint256::from_decimal("115792089237316195423570985008687907853269984665640564039457584007913129639936"));   // 2^256
static_assert(!uint256::from_decimal("") && !uint256::from_decimal("12a") && !uint256::from_decimal("-1") && !uint256::from_decimal(" 1"));

// Parsing never throws: hexadecimal
static_assert(uint256::from_hex("0xff") == 255 && uint256::from_hex("FF") == 255 && uint256::from_hex("0X0a") == 10);
static_assert(uint256::from_hex("0x0") == 0 && uint256::from_hex("0") == 0);
static_assert(!uint256::from_hex("0x") && !uint256::from_hex("") && !uint256::from_hex("0xg") && !uint256::from_hex("x1"));
static_assert(uint256::from_hex("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff") == uint256::max());
static_assert(!uint256::from_hex("10000000000000000000000000000000000000000000000000000000000000000"));   // 65 nibbles
static_assert(uint256::from_hex("0x00000000000000000000000000000000000000000000000000000000000000000000001") == 1);   // leading zeros

constexpr std::string_view one_digit{"1"};   // a literal's conversion to string_view is not noexcept; the function is
static_assert(noexcept(a + d) && noexcept(a * d) && noexcept(a << 1) && noexcept(uint256::checked_add(a, d)) &&
              noexcept(uint256::from_decimal(one_digit)) && noexcept(uint256::from_hex(one_digit)) && noexcept(a.bit_width()));

TEST(Uint256Text, RendersDecimalExactly)
{
    EXPECT_EQ(uint256{}.to_string(), "0");
    EXPECT_EQ(uint256{42}.to_string(), "42");
    EXPECT_EQ(two64.to_string(), "18446744073709551616");
    EXPECT_EQ(two128.to_string(), "340282366920938463463374607431768211456");
    EXPECT_EQ(two255.to_string(), "57896044618658097711785492504343953926634992332820282019728792003956564819968");
    EXPECT_EQ(uint256::max().to_string(), "115792089237316195423570985008687907853269984665640564039457584007913129639935");
    EXPECT_EQ(uint256::pow10(20).to_string(), "100000000000000000000");
    EXPECT_EQ(uint256::pow10(27).to_string(), "1" + std::string(27, '0'));   // a chunk boundary of nine digits
}

// Units: a token's decimals, exactly
static_assert(uint256::parse_units("10000.5", 6) == uint256{10'000'500'000ULL});   // USDT, USDC
static_assert(uint256::parse_units("1", 18) == uint256::pow10(18));                 // ETH
static_assert(uint256::parse_units("0.00100000", 6) == uint256{1000});              // Binance's eight places, zeros past six
static_assert(!uint256::parse_units("0.0000001", 6));                               // a seventh place would be rounded: refused
static_assert(uint256::parse_units(".5", 6) == uint256{500000} && uint256::parse_units("7.", 6) == uint256{7000000});
static_assert(uint256::parse_units("42", 0) == uint256{42} && !uint256::parse_units("4.2", 0));
static_assert(!uint256::parse_units("", 6) && !uint256::parse_units(".", 6) && !uint256::parse_units("1.2.3", 6));
static_assert(!uint256::parse_units("-1", 6) && !uint256::parse_units("1,000", 6));
static_assert(!uint256::parse_units("1", 77 + 1) && uint256::parse_units("1", 77).has_value());
static_assert(!uint256::parse_units("1000", 75));                                   // 10^78 overflows
static_assert(noexcept(uint256::parse_units(std::string_view{}, 6)));

TEST(Uint256Units, FormatsEveryDigitOrTrimmed)
{
    using digits = uint256::fraction_digits;
    EXPECT_EQ(uint256{10'000'500'000ULL}.format_units(6), "10000.500000");
    EXPECT_EQ(uint256{10'000'500'000ULL}.format_units(6, digits::trimmed), "10000.5");
    EXPECT_EQ(uint256{10'000'000'000ULL}.format_units(6, digits::trimmed), "10000");
    EXPECT_EQ(uint256{1000}.format_units(6), "0.001000");
    EXPECT_EQ(uint256{1000}.format_units(8), "0.00001000");
    EXPECT_EQ(uint256{}.format_units(6), "0.000000");
    EXPECT_EQ(uint256{}.format_units(6, digits::trimmed), "0");
    EXPECT_EQ(uint256{42}.format_units(0), "42");
    EXPECT_EQ(uint256::max().format_units(18), "115792089237316195423570985008687907853269984665640564039457.584007913129639935");
}

TEST(Uint256Units, RoundTripThroughText)
{
    for (const char* text : {"0.000001", "1.5", "123456789.123456", "0"})
        EXPECT_EQ(uint256::parse_units(text, 6)->format_units(6, uint256::fraction_digits::trimmed), text);
    const auto wei = uint256::parse_units("1.000000000000000001", 18);
    ASSERT_TRUE(wei.has_value());
    EXPECT_EQ(wei->format_units(18), "1.000000000000000001");
}

TEST(Uint256Text, PrintsInDecimalAsAPrintable)
{
    std::ostringstream os;
    two64.print(os);
    EXPECT_EQ(os.str(), "18446744073709551616");
    os.str("");
    uint256{}.print(os);
    EXPECT_EQ(os.str(), "0");
}

TEST(Uint256Text, RendersHexadecimalMinimalAndAsAnAbiWord)
{
    EXPECT_EQ(uint256{}.to_hex(), "0x0");
    EXPECT_EQ(uint256{255}.to_hex(), "0xff");
    EXPECT_EQ(two64.to_hex(), "0x10000000000000000");
    EXPECT_EQ(uint256::max().to_hex(), "0x" + std::string(64, 'f'));
    EXPECT_EQ(uint256{1}.to_abi_word(), std::string(63, '0') + "1");
    EXPECT_EQ(uint256{1}.to_abi_word().size(), 64u);
    EXPECT_EQ(a.to_abi_word(), "deadbeefcafebabe0123456789abcdef0f1e2d3c4b5a69788796a5b4c3d2e1f0");
}

TEST(Uint256Text, RoundTripsThroughBothRenderings)
{
    const std::vector<uint256> values{uint256{}, uint256{1}, all64, two64, two128m1, a, d, q, r, two255, uint256::max(), uint256::pow10(77)};
    for (const auto& v : values) {
        EXPECT_EQ(uint256::from_decimal(v.to_string()), v) << v.to_string();
        EXPECT_EQ(uint256::from_hex(v.to_hex()), v) << v.to_hex();
        EXPECT_EQ(uint256::from_hex(v.to_abi_word()), v) << v.to_abi_word();
    }
}

std::vector<uint256> generated(std::size_t n)
{
    std::vector<uint256> out;
    std::uint64_t x = 0x9e3779b97f4a7c15ull;
    auto next = [&] { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; };
    for (std::size_t i = 0; i < n; ++i) {
        // every width: 1 to 4 limbs, with some limbs zero
        const auto l0 = next(), l1 = i % 4 >= 1 ? next() : 0, l2 = i % 4 >= 2 ? next() : 0, l3 = i % 4 >= 3 ? next() : 0;
        out.push_back(uint256::from_limbs(l0, i % 5 == 0 ? 0 : l1, l2, i % 7 == 0 ? 0 : l3));
    }
    return out;
}

TEST(Uint256Arithmetic, DivisionAndMultiplicationAgreeOnGeneratedValues)
{
    const auto values = generated(200);
    for (const auto& n : values)
        for (const auto& m : values) {
            if (m.is_zero())
                continue;
            const auto [quotient, remainder] = n.divmod(m);
            EXPECT_LT(remainder, m);
            EXPECT_EQ(quotient * m + remainder, n) << n.to_hex() << " / " << m.to_hex();
            if (const auto product = uint256::checked_mul(n, m)) {
                EXPECT_EQ(*product / m, n);   // a product that fits divides back exactly
            }
        }
}

// The 64-bit fast path against the general one: shifting both operands up a limb forces Knuth's division and the
// schoolbook product, and the results must be the same bits.
constexpr bool fast_path_matches_general(std::uint64_t a, std::uint64_t b)
{
    const uint256 x{a}, y{b};
    const uint256 xs = x << 64, ys = y << 64;
    const auto [q, r] = x.divmod(y);
    const auto [qs, rs] = xs.divmod(ys);   // (a 2^64) / (b 2^64): the same quotient, the remainder shifted
    const auto p = uint256::checked_mul(x, y);
    const auto ps = uint256::checked_mul(xs, y);   // a high limb set: the general product
    uint256 m = x;
    m *= y;
    return q == qs && r == (rs >> 64) && p && ps && *p == (*ps >> 64) && m == *p &&
           *uint256::checked_div(x, y) == q && uint256::checked_divmod(x, y)->second == r;
}

static_assert(fast_path_matches_general(1, 1));
static_assert(fast_path_matches_general(0, 7));
static_assert(fast_path_matches_general(~0ull, 1));
static_assert(fast_path_matches_general(~0ull, ~0ull));
static_assert(fast_path_matches_general(0x0123456789abcdefull, 0xfedcba98ull));
static_assert(uint256::checked_mul(uint256{~0ull}, uint256{~0ull}) == uint256::from_limbs(1, ~0ull - 1));

TEST(Uint256FastPath, SixtyFourBitOperandsGiveTheSameBitsAsTheGeneralPath)
{
    std::uint64_t x = 0x243f6a8885a308d3ull;
    auto next = [&] { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; };
    for (int i = 0; i < 20000; ++i) {
        const std::uint64_t a = next() >> (i % 64), b = (next() >> (i % 61)) | 1;
        ASSERT_TRUE(fast_path_matches_general(a, b)) << a << " " << b;
        const auto [q, r] = uint256{a}.divmod(uint256{b});
        ASSERT_EQ(q, uint256{a / b});
        ASSERT_EQ(r, uint256{a % b});
    }
    EXPECT_TRUE(fast_path_matches_general(~0ull, ~0ull));
}

TEST(Uint256FastPath, OneOperandWiderThanSixtyFourBitsTakesTheGeneralPath)
{
    const uint256 wide = uint256::from_limbs(5, 1);   // 2^64 + 5
    const auto [q, r] = wide.divmod(uint256{2});
    EXPECT_EQ(q, (uint256{1} << 63) + 2);
    EXPECT_EQ(r, uint256{1});
    const auto [q2, r2] = uint256{7}.divmod(wide);   // a smaller dividend: quotient 0
    EXPECT_TRUE(q2.is_zero());
    EXPECT_EQ(r2, uint256{7});
    EXPECT_EQ(*uint256::checked_mul(wide, uint256{3}), uint256::from_limbs(15, 3));
    EXPECT_FALSE(uint256::checked_mul(uint256::max(), uint256{2}));
}

TEST(Uint256Arithmetic, IncrementsAndDecrementsWrap)
{
    uint256 v = uint256::max();
    EXPECT_EQ(v++, uint256::max());
    EXPECT_EQ(v, uint256{});
    EXPECT_EQ(--v, uint256::max());
    EXPECT_EQ(++v, uint256{});
    EXPECT_EQ(v--, uint256{});
    EXPECT_EQ(v, uint256::max());
}

TEST(Uint256Hash, EqualValuesHashEqualAndKeyAnUnorderedSet)
{
    std::unordered_set<uint256> seen{a, d, q, r, two64};
    EXPECT_EQ(seen.size(), 5u);
    EXPECT_TRUE(seen.contains(uint256::from_limbs(0, 1)));
    EXPECT_FALSE(seen.contains(uint256{1}));
    EXPECT_EQ(std::hash<uint256>{}(a), std::hash<uint256>{}(uint256::from_decimal(a.to_string()).value()));
    EXPECT_NE(std::hash<uint256>{}(uint256{1}), std::hash<uint256>{}(two64));   // the limb position counts
}

// ---- mul_div, isqrt and double, against Python's integers and float() ------------------------------------------

constexpr uint256 H(std::string_view hex) { return *uint256::from_hex(hex); }

struct mul_div_case {
    uint256 a, b, d, floor, ceil;
    bool floor_fits, ceil_fits;
};
// Uniswap's FullMath tests first (Q128 / 3 both ways, max * max / max, the two that revert), then random widths
constexpr mul_div_case mul_div_cases[] = {
    {H("100000000000000000000000000000000"), H("80000000000000000000000000000000"), H("180000000000000000000000000000000"), H("55555555555555555555555555555555"), H("55555555555555555555555555555556"), true, true},
    {H("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"), H("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"), H("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"), H("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"), H("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"), true, true},
    {H("100000000000000000000000000000000"), H("2300000000000000000000000000000000"), H("800000000000000000000000000000000"), H("460000000000000000000000000000000"), H("460000000000000000000000000000000"), true, true},
    {H("100000000000000000000000000000000"), H("3e800000000000000000000000000000000"), H("bb800000000000000000000000000000000"), H("55555555555555555555555555555555"), H("55555555555555555555555555555556"), true, true},
    {H("100000000000000000000000000000000"), H("100000000000000000000000000000000"), H("1"), H("0"), H("0"), false, false},
    {H("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"), H("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"), H("fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffe"), H("0"), H("0"), false, false},
    {H("1e695d2db4f97"), H("10d5effea103c44aaf18a26b449186a7de3dd6c1ce3d26d03dfd9"), H("2"), H("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"), H("0"), true, false},
    {H("5"), H("7"), H("0"), H("0"), H("0"), false, false},
    {H("96afcff5"), H("3a818b9fe338e970dc1afab8963f3894"), H("a27056f7"), H("3645f4b4111ed15355110172b53d346c"), H("3645f4b4111ed15355110172b53d346d"), true, true},
    {H("11a64ad207c7ac10083d0a2fcd6a4292f27baaf989bc15a5"), H("51f10900c87ced6d"), H("22a8ff1c07e70715d7d8a6c30df0fadcd3393b0fa1d551dc"), H("29b9e3ed0ab92bba"), H("29b9e3ed0ab92bbb"), true, true},
    {H("17c9b326c33709e3ef3ca884b6989668f7c8122a54644417"), H("7b4895688f96fe97365e12e6a"), H("13069e53d4a4405777321e857881549127f6e6495c41c3db"), H("9a23f973d5f6c6c630aaecf5e"), H("9a23f973d5f6c6c630aaecf5f"), true, true},
    {H("6ec30d101c0072e59e8c85898b5f46af"), H("139ff0fb466af77fb762bba6c74b7a7471a7124481aeb810562d3d5c39f2a8a7"), H("3aee101d55e8dc409bf05d6111ac0c76e06ced8c5ad023419840ede51b4ea5c2"), H("24e2c342061fa2fcdc3e74d7eb42d471"), H("24e2c342061fa2fcdc3e74d7eb42d472"), true, true},
    {H("1d668a64d43cc23d34228470c6b54165c5efc8e65b4c42944d3e6fc36244ba18"), H("9c3b69acfe7c2b113f8754ce95524b29"), H("b634090ab7763102"), H("0"), H("0"), false, false},
    {H("51da45e02cfcd7bd648afeed2"), H("8f62cb88"), H("9510b807a3348bff91902796a97cac00c050341287a12b595da86b482ed77753"), H("0"), H("1"), true, true},
    {H("56530c9fdbb6cdefbdcee8d019c6a57f64f10ef410d971d8308173468ae86eff"), H("926634972c9a2e5c"), H("33bbb0524d040862de0333332f7ca606e32c19e4b74308ffac4daa1600422358"), H("f449eac9b7fe0c95"), H("f449eac9b7fe0c96"), true, true},
    {H("c65f96c63294f39108f81be3ba8f04c1a640f59c845c6213"), H("53460a5270d0ec196457fd25136527ab15f67847f03b07d55d96efab3c11b061"), H("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"), H("408744051a85dfbda80acccd7d220e249942abd44fa96bf7"), H("408744051a85dfbda80acccd7d220e249942abd44fa96bf8"), true, true},
    {H("6096c8d878924c40a9646b9bba54b87a479da393d1dff51a"), H("613abd2d4fc69cb4a8778c8d6226ce53ca40ca4c2621aac2fd23cb58b4779642"), H("1efa7a0ff9cfe96d32fdf0bb0d871cb81be31cc40a7f28b0616d8f0521c97862"), H("12f27efbaba707a1be265ccfb82c5eae7063a7226fdf852d2"), H("12f27efbaba707a1be265ccfb82c5eae7063a7226fdf852d3"), true, true},
    {H("b99278609d28ef52a7fc834e46ecb74e"), H("3f511ce767c746e60e97dcd650a1b1f3e9755fdf82bd01a5e5ca6451d5909c01"), H("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"), H("2de5d7eba0ce5fe69e07961d356a1d7f"), H("2de5d7eba0ce5fe69e07961d356a1d80"), true, true},
    {H("e99643f6540a5e00"), H("e4d72721"), H("45b4248b64054ff9a93777d9dc2a112fecf51904fdc74ca3"), H("0"), H("1"), true, true},
    {H("5afa02dc0fa86a71ef1eb3177d614695866a720fec3ef7c7bfd76e42fea37cf6"), H("c2fe59af"), H("fad968db8c3a66776fd16b80a3b94acc4b2c3e9c54f2b179"), H("46b81bb816161ae7a7d06575"), H("46b81bb816161ae7a7d06576"), true, true},
    {H("13238dcd"), H("418e3f334fdc68db7759cff9939d2e79ae2d5f4cfff4445a71091d0250bbb8c"), H("a83fb24304b7bea3005c3267ace525ba2b312aa34ba20f83e9a388485f6824a7"), H("77509d"), H("77509e"), true, true},
    {H("c23832553ae170f99babbfc0168eb9cb65805679b7b981f6"), H("345905b603b36574a7fc28bdbd5907715e01c21f9afe35f81eb8a1fc8b9be589"), H("5aabf20a27c5d6129d7a39ff576697e10ea4039d36c559ad25b07b66a74d1407"), H("70211c563f35cda6c732e3983b9e6c1c4716831de32939e3"), H("70211c563f35cda6c732e3983b9e6c1c4716831de32939e4"), true, true},
    {H("ee1bb9f34917f395282a24c8a05389ea"), H("3543878382eee836b1e71c130"), H("54e49e2f4b9c3e2bc413d5dd4c0fb6a1"), H("9564fb9244fa6a859dea3639f"), H("9564fb9244fa6a859dea363a0"), true, true},
    {H("aa45c5a3799a5e8ffdd4afe2b"), H("8bf2c0d279ab7fe79c7947f07d8328a5155a8713fb898e36"), H("64eaec5f7b2496396a7d7239e88a0eeb9f915b423d748a9797681ec8455e6d49"), H("ec2068a21"), H("ec2068a22"), true, true},
    {H("77c057bc16f14206cb953ba5910fff3bb5545559ddd82b942e1118386ec208e3"), H("2028b99127c4e0316e9e09843c9790ab"), H("b3a78d26cf39663c9d6d9e110437e1aaeadfeeac8dddd1d"), H("156fa4b861a5dbaee08f15723c1fe462899f8a5ffcf4648df"), H("156fa4b861a5dbaee08f15723c1fe462899f8a5ffcf4648e0"), true, true},
    {H("311aa5956aafb11c2d6489e7b"), H("c8483015215882c20a2a417d84be59c7dcf3a7511b3bb06f539c42f99e54177e"), H("485185997d04013f5e2ae6c947646c9e34871dde931763bf"), H("87fdb849918a22966a1639a798412f403d68feadd"), H("87fdb849918a22966a1639a798412f403d68feade"), true, true},
    {H("54acd97c380274c125f7e8a7e28df03b76704a0bf904a623"), H("575563b050ab96d76b3d30854cd06f46"), H("664c4da66bc7ff597fbce1fba84887fb8a88952b33834e34d2d8f959a287f9"), H("4849e2ebef14e05715"), H("4849e2ebef14e05716"), true, true},
    {H("b8c364edfe1cc32b"), H("74e76a9ff553da555609b8b92784c7410c4eb242a1ba326e78ef565fd02bb4bd"), H("5827a833c5eb87a73bf28688e8375ee179b557c484605c923f4a6011669411e"), H("f504a99c8d5a30586"), H("f504a99c8d5a30587"), true, true},
    {H("282e989f3845abe3"), H("c5fb4a85f4ce113ec4131470df4b16c7fa69cf853500ae8bdfb131972d382dbb"), H("3009a66440ae68cd798f2b7c544f58ea3cc6c979009bdb0a1eb0b0565cfd9342"), H("a59af94d9ccb08d6"), H("a59af94d9ccb08d7"), true, true},
    {H("2f0d8337f874ff3496110b6e65718c1249b57083a4acb862813059a963f4e037"), H("5dd170eaa24b882953d02cd7df4e58b51aea55d2dc51ba72dc12e8e05320e008"), H("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"), H("113e67747f8b351c61f23548d1392c7c8bb61457f991ee21bfbb91ebd31eeecd"), H("113e67747f8b351c61f23548d1392c7c8bb61457f991ee21bfbb91ebd31eeece"), true, true},
    {H("31d083155941724b4b913182ec6a4502ab0cca3fddd0eff5c13bcd82084dcedf"), H("fe7de9ed5b89c134"), H("c93328e9ba7be0c5"), H("3f02486d54240f9c4e5284fe24814a70b73c861daeb09bb903540c0bcdadb23a"), H("3f02486d54240f9c4e5284fe24814a70b73c861daeb09bb903540c0bcdadb23b"), true, true},
    {H("4bcb03005013bfc626594a845bc7dce5655f03f20f267b3bfcc3dfc0f07c061"), H("c622e10e3b22119e1ba8c0472"), H("3aa957ea4839393739ca3ad608b371e1402288b2275e1322a73bc27"), H("1000000000000000000000000000000000"), H("1000000000000000000000000000000001"), true, true},
};

constexpr bool mul_div_matches(const mul_div_case& c)
{
    const auto f = uint256::mul_div(c.a, c.b, c.d);
    const auto u = uint256::mul_div_rounding_up(c.a, c.b, c.d);
    const auto qr = uint256::mul_divmod(c.a, c.b, c.d);
    if (f.has_value() != c.floor_fits || u.has_value() != c.ceil_fits || qr.has_value() != c.floor_fits)
        return false;
    if (f && (*f != c.floor || qr->first != c.floor || (c.ceil_fits && (*u != c.ceil || qr->second.is_zero() != (c.floor == c.ceil)))))
        return false;
    return true;
}

constexpr bool all_mul_div_match()
{
    for (const auto& c : mul_div_cases)
        if (!mul_div_matches(c))
            return false;
    return true;
}
static_assert(all_mul_div_match());   // the four-multiply 128-bit product, in constant evaluation

// The 64-bit fast path and the identities
static_assert(uint256::mul_div(6, 7, 4) == 10 && uint256::mul_div_rounding_up(6, 7, 4) == 11);
static_assert(uint256::mul_divmod(6, 7, 4) == std::pair{uint256{10}, uint256{2}});
static_assert(uint256::mul_div(~std::uint64_t{0}, ~std::uint64_t{0}, ~std::uint64_t{0}) == ~std::uint64_t{0});
static_assert(uint256::mul_div(uint256::max(), 1, 1) == uint256::max());
static_assert(uint256::mul_div(0, uint256::max(), 3) == 0 && uint256::mul_div_rounding_up(0, uint256::max(), 3) == 0);
static_assert(!uint256::mul_div(1, 1, 0) && !uint256::mul_div_rounding_up(1, 1, 0) && !uint256::mul_divmod(1, 1, 0));
static_assert(uint256::mul_div(two128, two128, two128) == two128);   // the product is exactly 2^256
static_assert(!uint256::mul_div(two128, two128, 1));                 // the quotient is 2^256
static_assert(uint256::mul_div(two128, two128, 2) == two255);
static_assert(!uint256::mul_div_rounding_up(uint256::max(), uint256::max(), uint256::max() - 1));

TEST(Uint256MulDiv, MatchesPythonAtRunTime)
{
    for (const auto& c : mul_div_cases)
        EXPECT_TRUE(mul_div_matches(c)) << c.a.to_string() << " * " << c.b.to_string() << " / " << c.d.to_string();
}

TEST(Uint256MulDiv, AgreesWithDivmodWheneverTheProductFits)
{
    std::uint64_t x = 0x9e3779b97f4a7c15ULL;
    auto next = [&] { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; };
    for (int i = 0; i < 2000; ++i) {
        const uint256 a = uint256::from_limbs(next(), i % 2 ? next() : 0);
        const uint256 b = uint256::from_limbs(next(), i % 3 ? next() : 0);
        const uint256 d = uint256::from_limbs(next() | 1, i % 5 ? next() : 0, i % 7 ? next() : 0);
        const auto [q, r] = (a * b).divmod(d);   // a * b < 2^256 here
        ASSERT_EQ(uint256::mul_div(a, b, d), q);
        ASSERT_EQ(uint256::mul_div_rounding_up(a, b, d), r.is_zero() ? q : q + 1);
    }
}

struct isqrt_case {
    uint256 n, root;
};
constexpr isqrt_case isqrt_cases[] = {
    {H("0"), H("0")},
    {H("1"), H("1")},
    {H("2"), H("1")},
    {H("3"), H("1")},
    {H("4"), H("2")},
    {H("f"), H("3")},
    {H("10"), H("4")},
    {H("11"), H("4")},
    {H("ffffffffffffffff"), H("ffffffff")},
    {H("10000000000000000"), H("100000000")},
    {H("fffffffffffffffffffffffffffffffe00000000000000000000000000000001"), H("ffffffffffffffffffffffffffffffff")},
    {H("fffffffffffffffffffffffffffffffe00000000000000000000000000000000"), H("fffffffffffffffffffffffffffffffe")},
    {H("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"), H("ffffffffffffffffffffffffffffffff")},
    {H("e0e80a6e641bbeddb3a16524efe823a7"), H("eff3386c4e39ab07")},
    {H("fb9fb1d3007b77a12d4c6a28c56ab84e7fd779cba18291064c"), H("fdcd6ec88b4fa187a065b2c45")},
    {H("28d8c4e4db9f9e4034605a"), H("664222e5742")},
    {H("c5da78cf1ac95c42098f714043a50e24"), H("e10e7d26376ca1df")},
    {H("da55f4d052334619"), H("ec6b4559")},
    {H("4f2d56b95f"), H("8e5ed")},
    {H("2358c19a5572080bc57fbf"), H("5f1ffcc6407")},
    {H("260472e3083b06f6eed270c"), H("18a9cd9b1892")},
    {H("d87d2f7f23ef3db694e924c55cfb2f0152dbeefbad8b0bda50eda27c0970bb19"), H("eb6ac38656cb66b30788e90f056e6c31")},
    {H("93842f132d121d97f432d91867f6a5da5c438d14a75330906ec89731aae0e77e"), H("c25480c7877cbe802e248fd170fe7864")},
};

constexpr bool all_isqrt_match()
{
    for (const auto& c : isqrt_cases)
        if (snicholls::isqrt(c.n) != c.root)
            return false;
    return true;
}
static_assert(all_isqrt_match());
static_assert(snicholls::isqrt(uint256::max()) == two128m1);
static_assert(isqrt(uint256{144}) == 12);   // found by ADL

TEST(Uint256Isqrt, IsTheFloorOfTheRootEverywhere)
{
    for (const auto& c : isqrt_cases) {
        const uint256 r = snicholls::isqrt(c.n);
        EXPECT_EQ(r, c.root) << c.n.to_string();
        EXPECT_LE(r * r, c.n);
        if (r != two128m1) {
            EXPECT_GT((r + 1) * (r + 1), c.n);
        }
    }
    for (std::uint64_t n = 0; n < 5000; ++n) {
        const std::uint64_t r = snicholls::isqrt(n).low64();
        ASSERT_TRUE(r * r <= n && (r + 1) * (r + 1) > n) << n;
    }
}

struct double_case {
    uint256 n;
    double nearest;
};
// Python's float(n): round to nearest, ties to even, including the ties at 2^53 + 1 and 2^100 + 2^47
constexpr double_case double_cases[] = {
    {H("0"), 0x0.0p+0},
    {H("1"), 0x1.0000000000000p+0},
    {H("20000000000000"), 0x1.0000000000000p+53},
    {H("20000000000001"), 0x1.0000000000000p+53},
    {H("20000000000003"), 0x1.0000000000002p+53},
    {H("ffffffffffffffff"), 0x1.0000000000000p+64},
    {H("10000000000000000"), 0x1.0000000000000p+64},
    {H("10000000000000800000000000"), 0x1.0000000000000p+100},
    {H("10000000000000800000000001"), 0x1.0000000000001p+100},
    {H("10000000000001800000000000"), 0x1.0000000000002p+100},
    {H("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"), 0x1.0000000000000p+256},
    {H("21e19e0c9bab2400000"), 0x1.0f0cf064dd592p+73},
    {H("c9f2c9cd04674edea40000001"), 0x1.93e5939a08ceap+99},
    {H("d12a155a9fffd2bc07efc627dd837ea8d48b3e35f3f1c534e2"), 0x1.a2542ab53fffap+199},
    {H("a11324d8aba43441be75c983f3e11f2c"), 0x1.422649b157487p+127},
    {H("15cb6f035b5491d27b"), 0x1.5cb6f035b5492p+68},
    {H("e05263e5b4599998b4365cb752b625cd"), 0x1.c0a4c7cb68b33p+127},
    {H("26f9af58ffb8073f526bfe562703ba1a2cff1709f456182f9df60215bb205ea6"), 0x1.37cd7ac7fdc04p+253},
    {H("c0781cb7f9d60457b38d3dd16c899ad2a2c915db5d5ad6a489"), 0x1.80f0396ff3ac1p+199},
};

constexpr bool all_doubles_match()
{
    for (const auto& c : double_cases)
        if (c.n.to_double() != c.nearest)
            return false;
    return true;
}
static_assert(all_doubles_match());

// from_double truncates toward zero like a cast, and refuses what does not fit
static_assert(uint256::from_double(0.0) == 0 && uint256::from_double(-0.0) == 0);
static_assert(uint256::from_double(0.9) == 0 && uint256::from_double(-0.9) == 0 && uint256::from_double(1.5) == 1);
static_assert(uint256::from_double(1e22) == uint256::pow10(22));   // 10^22 is a double exactly
static_assert(uint256::from_double(0x1p64) == two64 && uint256::from_double(0x1p255) == two255);
static_assert(uint256::from_double(0x1.fffffffffffffp+255) == uint256::from_limbs(0, 0, 0, ~std::uint64_t{0} << 11));
static_assert(!uint256::from_double(0x1p256) && !uint256::from_double(-1.0));
static_assert(!uint256::from_double(std::numeric_limits<double>::quiet_NaN()));
static_assert(!uint256::from_double(std::numeric_limits<double>::infinity()));
static_assert(uint256::from_double(uint256::max().to_double()) == std::nullopt);   // 2^256 itself

TEST(Uint256Double, RoundTripsEveryDoubleThatIsAnInteger)
{
    for (const auto& c : double_cases) {
        EXPECT_EQ(c.n.to_double(), c.nearest) << c.n.to_string();
        if (c.nearest < 0x1p256) {
            EXPECT_EQ(uint256::from_double(c.nearest)->to_double(), c.nearest);
        }
    }
    for (int e = 0; e < 256; ++e) {
        const uint256 p = uint256{1} << static_cast<unsigned>(e);
        ASSERT_EQ(uint256::from_double(p.to_double()), p) << e;
    }
}

// ---- the rest of Uniswap's integer libraries, and the EVM word as bytes ----------------------------------------

// BitMath: the most significant bit is 255 - countl_zero, the least countr_zero; 0 has none
static_assert(uint256{}.countl_zero() == 256 && uint256{}.countr_zero() == 256 && uint256{}.popcount() == 0);
static_assert(uint256{1}.countl_zero() == 255 && uint256{1}.countr_zero() == 0);
static_assert(two255.countl_zero() == 0 && two255.countr_zero() == 255 && two255.popcount() == 1);
static_assert(two128.countr_zero() == 128 && (two128 + two64).countr_zero() == 64 && (two128 | 8).countr_zero() == 3);
static_assert(uint256::max().countl_zero() == 0 && uint256::max().countr_zero() == 0 && uint256::max().popcount() == 256);
static_assert(a.popcount() == 142);   // Python: bin(a).count("1")

// SafeCast: toUint160 and toUint128 succeed exactly when the value fits
static_assert(((uint256{1} << 160) - 1).fits_bits(160) && !(uint256{1} << 160).fits_bits(160));
static_assert(two128m1.fits_bits(128) && !two128.fits_bits(128) && uint256{}.fits_bits(0) && !uint256{1}.fits_bits(0));
static_assert(uint256::max().fits_bits(256) && !uint256::max().fits_bits(255));

// UnsafeMath.divRoundingUp
static_assert(uint256::div_rounding_up(7, 2) == 4 && uint256::div_rounding_up(8, 2) == 4 && uint256::div_rounding_up(0, 5) == 0);
static_assert(uint256::div_rounding_up(uint256::max(), 2) == two255 && uint256::div_rounding_up(uint256::max(), 1) == uint256::max());
static_assert(!uint256::div_rounding_up(1, 0));
static_assert(uint256::div_rounding_up(a, d) == q + 1);   // r != 0

// checked_pow: exact up to the edge, refused past it
static_assert(uint256::checked_pow(10, 77) == uint256::pow10(77) && !uint256::checked_pow(10, 78));
static_assert(uint256::checked_pow(2, 255) == two255 && !uint256::checked_pow(2, 256));
static_assert(uint256::checked_pow(0, 0) == 1 && uint256::checked_pow(0, 5) == 0 && uint256::checked_pow(1, 1000) == 1);
static_assert(uint256::checked_pow(3, 161) == *uint256::from_decimal("65542350158517637872691969508970705427701150314738255642438471845988797065603"));
static_assert(!uint256::checked_pow(3, 162));   // 3^161 takes all 256 bits
static_assert(uint256::checked_pow(two128, 1) == two128 && !uint256::checked_pow(two128, 2));

// The EVM word: 32 big-endian bytes, and a shorter value left-padded
static_assert(uint256{0x0102}.to_be_bytes()[30] == 1 && uint256{0x0102}.to_be_bytes()[31] == 2 && uint256{0x0102}.to_be_bytes()[0] == 0);
static_assert(two255.to_be_bytes()[0] == 0x80);
static_assert(uint256::from_be_bytes(a.to_be_bytes()) == a && uint256::from_be_bytes(uint256::max().to_be_bytes()) == uint256::max());
constexpr unsigned char short_word[] = {0x01, 0x00, 0x00};
static_assert(uint256::from_be_bytes(short_word) == 0x10000 && uint256::from_be_bytes({}) == 0);
constexpr unsigned char long_word[33] = {};
static_assert(!uint256::from_be_bytes(long_word));

TEST(Uint256Bits, CountsMatchTheStandardLibraryOnEveryLimb)
{
    for (unsigned i = 0; i < 256; ++i) {
        const uint256 p = uint256{1} << i;
        ASSERT_EQ(p.countr_zero(), static_cast<int>(i));
        ASSERT_EQ(p.countl_zero(), static_cast<int>(255 - i));
        ASSERT_EQ((p | 1).popcount(), i == 0 ? 1 : 2);
        ASSERT_TRUE(p.fits_bits(i + 1) && !p.fits_bits(i));
    }
}

TEST(Uint256Bytes, AgreeWithTheAbiWord)
{
    const auto bytes = a.to_be_bytes();
    std::string hex;
    for (const unsigned char b : bytes) {
        constexpr const char* digits = "0123456789abcdef";
        hex += digits[b >> 4];
        hex += digits[b & 15];
    }
    EXPECT_EQ(hex, a.to_abi_word());
    EXPECT_EQ(uint256::from_be_bytes(bytes), a);
}

} // namespace
