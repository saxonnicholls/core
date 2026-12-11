//
//  peer_address_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/peer_address.hpp>: the factories, the queries, ordering and hashing, the text and its
//  parsing, most of it at compile time.
//

#include <snicholls/core/peer_address.hpp>

#include <snicholls/core/meta/enums.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_set>

using namespace snicholls;

namespace {

constexpr peer_address::bytes_type all_nodes{0xff, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
constexpr peer_address::bytes_type link_local{0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
constexpr peer_address::bytes_type documentation{0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1};

// Layout and triviality
static_assert(sizeof(peer_address) == 24);
static_assert(std::is_trivially_copyable_v<peer_address>);
static_assert(std::is_nothrow_default_constructible_v<peer_address>);

// The default is no address
static_assert(!peer_address{}.valid());
static_assert(peer_address{}.kind() == peer_address_kind::none);
static_assert(peer_address{}.port() == 0 && peer_address{}.scope() == 0 && peer_address{}.local_id() == 0);
static_assert(!peer_address{}.multicast());

// IPv4
constexpr peer_address host = peer_address::ipv4(10, 0, 0, 5, 31337);
static_assert(host.valid() && host.kind() == peer_address_kind::ipv4 && host.port() == 31337 && host.scope() == 0);
static_assert(host.bytes()[0] == 10 && host.bytes()[3] == 5 && host.bytes()[4] == 0);
static_assert(!host.multicast());
static_assert(peer_address::ipv4(224, 0, 0, 1, 1).multicast());
static_assert(peer_address::ipv4(239, 255, 255, 255, 1).multicast());
static_assert(!peer_address::ipv4(223, 255, 255, 255, 1).multicast());
static_assert(!peer_address::ipv4(240, 0, 0, 1, 1).multicast());
static_assert(host.local_id() == 0, "only a local address has a local id");

// IPv6
constexpr peer_address group = peer_address::ipv6(all_nodes, 31337);
static_assert(group.valid() && group.kind() == peer_address_kind::ipv6 && group.multicast());
static_assert(!peer_address::ipv6(link_local, 1, 3).multicast());
static_assert(peer_address::ipv6(link_local, 1, 3).scope() == 3);
static_assert(group.bytes() == all_nodes);

// Local
constexpr peer_address memory = peer_address::local(7);
static_assert(memory.valid() && memory.kind() == peer_address_kind::local && memory.local_id() == 7);
static_assert(!memory.multicast() && memory.port() == 0);
static_assert(peer_address::local(0xffffffffffffffffull).local_id() == 0xffffffffffffffffull);
static_assert(peer_address::local(0xe000000000000000ull).multicast() == false, "a local id that looks like 224/4 is not multicast");

// Equality and ordering: kind, bytes, port, scope
static_assert(host == peer_address::ipv4(10, 0, 0, 5, 31337));
static_assert(host != peer_address::ipv4(10, 0, 0, 5, 31338));
static_assert(host != peer_address::ipv4(10, 0, 0, 6, 31337));
static_assert(peer_address::ipv6(link_local, 1, 3) != peer_address::ipv6(link_local, 1, 4));
static_assert(peer_address{} < host && host < group && group < memory, "none, ipv4, ipv6, local");
static_assert(peer_address::ipv4(10, 0, 0, 5, 1) < peer_address::ipv4(10, 0, 0, 5, 2));
static_assert(peer_address::ipv4(10, 0, 0, 5, 9) < peer_address::ipv4(10, 0, 0, 6, 1), "bytes before port");
static_assert(peer_address::ipv6(link_local, 1, 3) < peer_address::ipv6(link_local, 1, 4));
static_assert(peer_address::local(1) < peer_address::local(2) && peer_address::local(255) < peer_address::local(256));
static_assert(host <= host && host >= host && !(host < host) && !(host > host));
static_assert((host <=> host) == std::strong_ordering::equal);

// The hash, at compile time
static_assert(hash_value(host) == hash_value(peer_address::ipv4(10, 0, 0, 5, 31337)));
static_assert(hash_value(host) != hash_value(peer_address::ipv4(10, 0, 0, 5, 31338)));
static_assert(hash_value(peer_address::local(1)) != hash_value(peer_address::local(2)));
static_assert(std::hash<peer_address>{}(host) == hash_value(host));

// Text, at compile time
static_assert(host.text() == "10.0.0.5:31337");
static_assert(peer_address::ipv4(0, 0, 0, 0, 0).text() == "0.0.0.0:0");
static_assert(peer_address::ipv4(255, 255, 255, 255, 65535).text() == "255.255.255.255:65535");
static_assert(group.text() == "[ff02::1]:31337");
static_assert(peer_address::ipv6(link_local, 31337, 3).text() == "[fe80::1%3]:31337");
static_assert(peer_address::ipv6(documentation, 443).text() == "[2001:db8:0:1::1]:443", "the longest run of zeros, not the first");
static_assert(peer_address::ipv6({}, 0).text() == "[::]:0");
static_assert(peer_address::ipv6({0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 1).text() == "[1::]:1");
static_assert(peer_address::ipv6({0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8}, 1).text() == "[1:2:3:4:5:6:7:8]:1");
static_assert(peer_address::ipv6({0, 1, 0, 0, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8}, 1).text() == "[1:0:3:4:5:6:7:8]:1",
              "one zero group is not shortened (RFC 5952)");
static_assert(peer_address::ipv6({0, 1, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 7, 0, 8}, 1).text() == "[1::4:0:0:7:8]:1",
              "of two equal runs, the first");
static_assert(peer_address::ipv6({0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff}, 65535,
                                 0xffffffffu)
                      .text()
                      .view()
                      .size() == 58,
              "the longest text there is fills the string");
static_assert(memory.text() == "local:7");
static_assert(peer_address::local(0xffffffffffffffffull).text() == "local:18446744073709551615");
static_assert(peer_address{}.text() == "none");
static_assert(enum_name(host.kind()) == "ipv4" && enum_name(peer_address_kind::local) == "local");

// Parsing, at compile time
static_assert(parse_peer_address("10.0.0.5:31337") == host);
static_assert(parse_peer_address("[ff02::1]:31337") == group);
static_assert(parse_peer_address("[FF02::1]:31337") == group, "hexadecimal in either case");
static_assert(parse_peer_address("[fe80::1%3]:31337") == peer_address::ipv6(link_local, 31337, 3));
static_assert(parse_peer_address("[::]:0") == peer_address::ipv6({}, 0));
static_assert(parse_peer_address("[::1]:9")->bytes()[15] == 1);
static_assert(parse_peer_address("[1::]:9")->bytes()[1] == 1);
static_assert(parse_peer_address("[1:2:3:4:5:6:7:8]:1")->text() == "[1:2:3:4:5:6:7:8]:1");
static_assert(parse_peer_address("[2001:0db8:0000:0001:0000:0000:0000:0001]:443") == peer_address::ipv6(documentation, 443));
static_assert(parse_peer_address("local:7") == memory);
static_assert(parse_peer_address("local:18446744073709551615")->local_id() == 0xffffffffffffffffull);

constexpr bool refused(std::string_view text) { return !parse_peer_address(text).has_value(); }
static_assert(refused("") && refused("none") && refused("10.0.0.5") && refused("10.0.0.5:") && refused(":80"));
static_assert(refused("10.0.0.256:1") && refused("10.0.0:1") && refused("10.0.0.5.6:1") && refused("10.0.0.5:65536"));
static_assert(refused("010.0.0.5:1") && refused("10.0.0.5:080"), "no leading zeros");
static_assert(refused(" 10.0.0.5:1") && refused("10.0.0.5:1 ") && refused("+10.0.0.5:1") && refused("10.0.0.-5:1"));
static_assert(refused("ff02::1") && refused("[ff02::1]") && refused("[ff02::1]:") && refused("[ff02::1]31337"));
static_assert(refused("[1:2:3:4:5:6:7]:1") && refused("[1:2:3:4:5:6:7:8:9]:1"), "eight groups, or a ::");
static_assert(refused("[1::2::3]:1") && refused("[:::1]:1") && refused("[1:]:1") && refused("[:1]:1"));
static_assert(refused("[12345::]:1") && refused("[g::]:1") && refused("[::1:2:3:4:5:6:7:8]:1"));
static_assert(refused("[fe80::1%]:1") && refused("[fe80::1%eth0]:1") && refused("[fe80::1%4294967296]:1"));
static_assert(refused("[::ffff:10.0.0.5]:1"), "the dotted tail is not parsed");
static_assert(refused("local:") && refused("local:x") && refused("local:18446744073709551616") && refused("local:07") && refused("local7"));

TEST(PeerAddressText, ToStringIsTheTextAndParsesBack)
{
    const peer_address all[] = {host, group, memory, peer_address::ipv6(link_local, 31337, 3), peer_address::ipv6(documentation, 443),
                                peer_address::ipv4(239, 1, 1, 7, 31337), peer_address::local(0)};
    for (const peer_address& a : all) {
        EXPECT_EQ(a.to_string(), std::string(a.text().view()));
        const std::optional<peer_address> back = parse_peer_address(a.to_string());
        ASSERT_TRUE(back.has_value()) << a.to_string();
        EXPECT_EQ(*back, a) << a.to_string();
    }
    EXPECT_EQ(host.to_string(), "10.0.0.5:31337");
    EXPECT_EQ(group.to_string(), "[ff02::1]:31337");
    EXPECT_EQ(memory.to_string(), "local:7");
    EXPECT_EQ(peer_address{}.to_string(), "none");
}

TEST(PeerAddressText, EveryIpv6AddressOfASweepComesBackFromItsText)
{
    // Every placement of zero and non-zero groups: 256 shapes of the :: rule
    for (unsigned shape = 0; shape != 256; ++shape) {
        peer_address::bytes_type bytes{};
        for (unsigned g = 0; g != 8; ++g) {
            if ((shape >> g) & 1u) {
                bytes[2 * g] = static_cast<std::uint8_t>(g == 3 ? 0 : 0xa0 + g);
                bytes[2 * g + 1] = static_cast<std::uint8_t>(g + 1);
            }
        }
        const peer_address a = peer_address::ipv6(bytes, static_cast<std::uint16_t>(shape), shape % 3);
        const std::optional<peer_address> back = parse_peer_address(a.to_string());
        ASSERT_TRUE(back.has_value()) << a.to_string();
        EXPECT_EQ(*back, a) << a.to_string();
    }
}

TEST(PeerAddressKeys, IsAKeyOfOrderedAndUnorderedContainers)
{
    std::map<peer_address, int> ordered{{memory, 3}, {host, 1}, {group, 2}};
    EXPECT_EQ(ordered.begin()->first, host);
    EXPECT_EQ(ordered.rbegin()->first, memory);
    std::unordered_set<peer_address> seen;
    for (std::uint64_t i = 0; i != 1000; ++i) {
        seen.insert(peer_address::local(i));
        seen.insert(peer_address::ipv4(10, 0, static_cast<std::uint8_t>(i >> 8), static_cast<std::uint8_t>(i), 31337));
    }
    EXPECT_EQ(seen.size(), 2000u);
    EXPECT_TRUE(seen.contains(peer_address::local(999)));
    EXPECT_FALSE(seen.contains(peer_address::local(1000)));
}

TEST(PeerAddressKeys, AnIpv4AddressIsNotItsMappedIpv6Form)
{
    const peer_address mapped = peer_address::ipv6({0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 10, 0, 0, 5}, 31337);
    EXPECT_NE(mapped, host);
    EXPECT_EQ(mapped.to_string(), "[::ffff:a00:5]:31337");
}

} // namespace
