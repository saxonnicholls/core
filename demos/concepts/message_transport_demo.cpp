//
//  message_transport_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/concepts/message_transport.hpp>: code written once over any sender and any receiver, a monitor's
//  rates from two readings, the counters every transport keeps, a subscription, and a handler that takes messages and
//  events with no type erasure. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/concepts/message_transport.hpp>
#include <snicholls/core/interfaces/message_transport_reference.hpp>
#include <snicholls/core/meta/enums.hpp>
#include <snicholls/core/overloaded.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <string_view>
#include <vector>

using namespace snicholls;
using namespace std::chrono_literals;

namespace {
int failures = 0;
void check(bool ok, const char* what)
{
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok)
        ++failures;
}
} // namespace

namespace {
//! [concept]
// Written once, for whatever carries the bytes: no virtual call, the transport is known here
template <transport_sender_like<std::string_view> Out>
bool publish(Out& out, std::string_view quote)
{
    return out.broadcast(quote);
}

// A monitor asks every transport the same questions
template <transport_end End>
std::string health(const End& end)
{
    const transport_statistics s = end.statistics();
    return std::to_string(s.connections) + " peers, " + std::to_string(s.messages) + " messages, " +
           std::to_string(s.pings) + " pings";
}
//! [concept]
} // namespace

int main()
{
    std::printf("snicholls-core concepts/message_transport.hpp demo\n");
    memory_transport<> hub;
    memory_transport_sender out(hub);

    //! [handler]
    // The lowest-cost receiver: a handler held by value and called directly. This one takes messages and events.
    int quotes = 0;
    std::vector<std::string> happened;
    memory_transport_receiver in(hub, overloaded{[&](const std::string_view&, const peer_address&) { ++quotes; },
                                                 [&](const transport_event& e) { happened.emplace_back(enum_name(e.kind)); }});
    //! [handler]
    in.open();
    out.open();
    const bool sent = publish(out, "BHP 45.10 45.12");
    check(sent && quotes == 1, "generic code published through the concept, and the handler was called");
    check(health(out) == "1 peers, 1 messages, 0 pings" && health(in) == "1 peers, 1 messages, 0 pings", "both ends answer the same questions");
    out.ping();
    in.close();
    check(happened == std::vector<std::string>{"opened", "peer_joined", "ping", "closed"}, "the same handler was told the events, by name");

    // Which types are messages: text or binary, a view or an owner
    static_assert(transport_message<std::string_view> && transport_message<std::string>);
    static_assert(transport_message<std::span<const std::byte>> && transport_message<std::vector<std::uint8_t>>);
    static_assert(!transport_message<std::wstring> && !transport_message<const char*>);
    static_assert(is_transport_sender_v<memory_transport_sender<>, std::string_view> && !is_transport_receiver_v<memory_transport_sender<>, std::string_view>);
    static_assert(is_transport_message_v<std::string> && is_transport_handler_v<no_transport_handler, std::string> &&
                  !is_transport_event_handler_v<no_transport_handler>);
    check(true, "std::string_view, std::string, std::span<const std::byte> and std::vector<std::uint8_t> are messages; std::wstring is not");

    // A handler that takes no events is simply not told
    auto quiet = [](const std::string_view&, const peer_address&) {};
    notify_transport_handler(quiet, transport_event{transport_event_kind::lost, peer_address::local(1), "gone"});
    no_transport_handler nothing;
    nothing(std::string_view("ignored"), peer_address{});
    check(transport_handler<decltype(quiet), std::string_view> && !transport_event_handler<decltype(quiet)>, "a handler may take messages alone");

    // What every transport keeps, and what a monitor makes of two readings
    transport_counters counters;
    counters.open();
    const transport_statistics before = counters.read(1);
    counters.count(100);                                               // one message of 100 bytes
    counters.count(9, 900, transport_counters::clock::now());          // a batch
    counters.heard();
    counters.drop();
    counters.ping();
    counters.pong();
    transport_statistics after = counters.read(1);
    after.taken = before.taken + 2s;                                   // as though two seconds had passed
    const transport_rates rates = after.rate_since(before);
    check(after.messages == 10 && after.bytes == 1000 && after.dropped == 1 && after.pings == 1 && after.pongs == 1, "the counters");
    check(rates.seconds == 2.0 && rates.messages_per_second == 5.0 && rates.events_per_second() == 5.0, "five events a second between the readings");
    check(rates.megabytes_per_second == 0.0005, "and 500 bytes a second");
    check(after.seconds_open() > 0 && after.messages_per_second() > 0 && after.events_per_second() == after.messages_per_second() &&
              after.megabytes_per_second() > 0 && after.seconds_since_last() >= 0 && after.seconds_since_heard() >= 0,
          "averages over the whole time open, and how stale the feed is");
    std::printf("    %.1f events/s, %.4f MB/s over %.0f s\n", rates.events_per_second(), rates.megabytes_per_second, rates.seconds);

    // A subscription wraps whatever the implementation disconnects with
    int disconnected = 0;
    transport_subscription subscription([&] { ++disconnected; }, [] { return true; });
    const transport_subscription copy = subscription;
    const bool was = copy.connected();
    subscription.disconnect();
    subscription.disconnect();
    check(was && !copy.connected() && disconnected == 1, "disconnect is once, on any copy");
    check(!transport_subscription{}.connected(), "a default subscription is not connected");

    const transport_peer peer{peer_address::local(3), 2, 20, {}, 150us};
    const transport_event event{transport_event_kind::lost, peer.address, "no answer for 3 s"};
    check(enum_name(event.kind) == "lost" && event.peer == peer.address && peer.round_trip == 150us, "a peer and an event are plain values");
    return failures == 0 ? 0 : 1;
}
