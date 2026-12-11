//
//  peer_address_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/peer_address.hpp>: the three kinds of address, their text and its parsing, and an address as a key. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/peer_address.hpp>

#include <snicholls/core/meta/enums.hpp>

#include <cstdio>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>

using namespace snicholls;

namespace {
int failures = 0;
void check(bool ok, const char* what)
{
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok)
        ++failures;
}
} // namespace

int main()
{
    std::printf("snicholls-core peer_address.hpp demo\n");
    //! [address]
    constexpr peer_address host = peer_address::ipv4(10, 0, 0, 5, 31337);                 // one host
    constexpr peer_address group = peer_address::ipv4(239, 1, 1, 7, 31337);               // a multicast group
    constexpr peer_address::bytes_type all_nodes{0xff, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
    constexpr peer_address v6 = peer_address::ipv6(all_nodes, 31337, 3);                  // with a zone index
    constexpr peer_address memory = peer_address::local(7);                               // an in-memory peer

    static_assert(host.text() == "10.0.0.5:31337");                                       // no allocation, at compile time
    static_assert(v6.text() == "[ff02::1%3]:31337");
    static_assert(memory.text() == "local:7");
    static_assert(group.multicast() && v6.multicast() && !host.multicast());
    static_assert(parse_peer_address("[ff02::1%3]:31337") == v6);

    const std::optional<peer_address> typed_in = parse_peer_address("10.0.0.5:31337");   // strict; nullopt if not one
    const std::string shown = host.to_string();
    //! [address]
    check(typed_in.has_value() && *typed_in == host, "text parses back to the address");
    check(shown == "10.0.0.5:31337", "to_string is the text");
    check(!parse_peer_address("10.0.0.5").has_value() && !parse_peer_address("10.0.0.256:1").has_value(), "what is not an address is refused");
    check(!peer_address{}.valid() && peer_address{}.to_string() == "none", "the default is no address");
    check(host.valid() && host.kind() == peer_address_kind::ipv4 && host.port() == 31337, "kind and port");
    check(enum_name(v6.kind()) == "ipv6" && v6.scope() == 3 && v6.bytes()[0] == 0xff, "an IPv6 address keeps its zone");
    check(memory.local_id() == 7 && memory.kind() == peer_address_kind::local && memory.port() == 0, "a local address is a number");
    for (const peer_address& a : {host, group, v6, memory, peer_address{}})
        std::printf("    %-8s %s\n", std::string(enum_name(a.kind())).c_str(), a.to_string().c_str());

    // A key, ordered and hashed
    std::map<peer_address, const char*> names{{memory, "test"}, {host, "pricing"}, {v6, "everyone"}};
    std::unordered_map<peer_address, int> counts;
    ++counts[host];
    ++counts[peer_address::ipv4(10, 0, 0, 5, 31337)];
    check(names.begin()->first == host && names.rbegin()->first == memory, "ordered by kind, then bytes, port and scope");
    check(counts.size() == 1 && counts[host] == 2, "equal addresses hash alike");
    check(host < group && host != group && hash_value(host) == std::hash<peer_address>{}(host), "comparison and hash_value");
    return failures == 0 ? 0 : 1;
}
