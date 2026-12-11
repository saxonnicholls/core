//
//  message_transport_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/concepts/message_transport.hpp>: the concepts on the models and the non-models, at compile
//  time; which types are messages; the statistics' arithmetic, the counters, the subscription and the handler call.
//

#include <snicholls/core/concepts/message_transport.hpp>
#include <snicholls/core/interfaces/message_transport.hpp>
#include <snicholls/core/interfaces/message_transport_reference.hpp>

#include <snicholls/core/containers/inplace_string.hpp>
#include <snicholls/core/fixed_string.hpp>
#include <snicholls/core/meta/enums.hpp>
#include <snicholls/core/overloaded.hpp>

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

using namespace snicholls;
using namespace std::chrono_literals;

namespace {

// ------------------------------------------------------------------------------------------------ messages
static_assert(transport_message<std::string_view> && is_transport_message_v<std::string_view>);
static_assert(transport_message<std::string>);
static_assert(transport_message<std::span<const std::byte>>, "binary, zero copy");
static_assert(transport_message<std::vector<std::uint8_t>>, "binary, owned");
static_assert(transport_message<std::vector<std::byte>>);
static_assert(transport_message<std::span<const char>> && transport_message<std::u8string>);
static_assert(!transport_message<std::wstring> && !is_transport_message_v<std::wstring>, "wide text has no portable bytes");
static_assert(!transport_message<std::u16string>);
static_assert(!transport_message<const char*> && !transport_message<char[8]>, "cannot be made from bytes that arrive");
static_assert(!transport_message<std::array<char, 8>> && !transport_message<std::array<std::byte, 8>>);
static_assert(!transport_message<inplace_string<8>> && !transport_message<fixed_string<8>>);
static_assert(!transport_message<const std::string&> && !transport_message<std::vector<int>> && !transport_message<int>);

// ------------------------------------------------------------------------------------------------ handlers
struct message_only {
    void operator()(const std::string_view&, const peer_address&) {}
};
struct with_events {
    void operator()(const std::string_view&, const peer_address&) {}
    void operator()(const transport_event&) {}
};
static_assert(transport_handler<message_only, std::string_view> && is_transport_handler_v<message_only, std::string_view>);
static_assert(!transport_event_handler<message_only> && !is_transport_event_handler_v<message_only>);
static_assert(transport_handler<with_events, std::string_view> && transport_event_handler<with_events>);
static_assert(transport_handler<no_transport_handler, std::string_view> && transport_handler<no_transport_handler, std::vector<std::byte>>);
static_assert(!transport_event_handler<no_transport_handler>);
static_assert(!transport_handler<int, std::string_view>);
static_assert(!transport_handler<void (*)(const std::string&), std::string>, "a handler takes who sent it too");
static_assert(std::is_empty_v<no_transport_handler>);

// ------------------------------------------------------------------------------------------------ the two ends
template <typename T, typename S = std::string_view>
constexpr bool sender = transport_sender_like<T, S> && is_transport_sender_v<T, S>;
template <typename T, typename S = std::string_view>
constexpr bool receiver = transport_receiver_like<T, S> && is_transport_receiver_v<T, S>;
template <typename T, typename S = std::string_view>
constexpr bool neither = !transport_sender_like<T, S> && !is_transport_sender_v<T, S> && !transport_receiver_like<T, S> &&
                         !is_transport_receiver_v<T, S>;

static_assert(sender<memory_transport_sender<>> && !receiver<memory_transport_sender<>>);
static_assert(receiver<memory_transport_receiver<>> && !sender<memory_transport_receiver<>>);
static_assert(receiver<memory_transport_receiver<std::string_view, with_events>>);
static_assert(sender<memory_transport_sender<std::vector<std::byte>>, std::vector<std::byte>>);
static_assert(sender<transport_sender<std::string_view>> && receiver<transport_receiver<std::string_view>>);
static_assert(sender<transport_sender_adapter<memory_transport_sender<>>> && sender<transport_sender_adapter<memory_transport_sender<>&>>);
static_assert(receiver<transport_receiver_adapter<memory_transport_receiver<>>> &&
              receiver<transport_receiver_adapter<memory_transport_receiver<>&>>);
static_assert(sender<any_transport_sender<std::string_view>> && receiver<any_transport_receiver<std::string_view>>);
static_assert(!sender<memory_transport_sender<std::string>, std::vector<std::byte>>, "a sender of one message type is not one of another");
static_assert(transport_end<memory_transport_sender<>> && transport_end<memory_transport_receiver<>> && !transport_end<int>);

// What both ends need, to take one thing away at a time
struct end_base {
    bool open();
    void close();
    transport_statistics statistics() const;
    std::vector<transport_peer> peers() const;
    std::string error() const;
    transport_subscription connect_events(transport_event_slot);
};
struct good_sender : end_base {
    bool broadcast(const std::string_view&);
    bool send(const std::string_view&, const peer_address&);
    bool ping();
};
struct good_receiver : end_base {
    transport_subscription connect(transport_slot<std::string_view>);
};
static_assert(sender<good_sender> && receiver<good_receiver>);

struct no_ping : end_base {
    bool broadcast(const std::string_view&);
    bool send(const std::string_view&, const peer_address&);
};
struct broadcast_returns_void : end_base {
    void broadcast(const std::string_view&);
    bool send(const std::string_view&, const peer_address&);
    bool ping();
};
struct send_without_a_peer : end_base {
    bool broadcast(const std::string_view&);
    bool send(const std::string_view&);
    bool ping();
};
struct ping_returns_int : end_base {
    bool broadcast(const std::string_view&);
    bool send(const std::string_view&, const peer_address&);
    int ping();
};
struct no_events {
    bool open();
    void close();
    transport_statistics statistics() const;
    std::vector<transport_peer> peers() const;
    std::string error() const;
    bool broadcast(const std::string_view&);
    bool send(const std::string_view&, const peer_address&);
    bool ping();
    transport_subscription connect(transport_slot<std::string_view>);
};
struct open_returns_void {
    void open();
    void close();
    transport_statistics statistics() const;
    std::vector<transport_peer> peers() const;
    std::string error() const;
    transport_subscription connect_events(transport_event_slot);
    bool broadcast(const std::string_view&);
    bool send(const std::string_view&, const peer_address&);
    bool ping();
    transport_subscription connect(transport_slot<std::string_view>);
};
struct statistics_not_const {
    bool open();
    void close();
    transport_statistics statistics();
    std::vector<transport_peer> peers() const;
    std::string error() const;
    transport_subscription connect_events(transport_event_slot);
    bool broadcast(const std::string_view&);
    bool send(const std::string_view&, const peer_address&);
    bool ping();
    transport_subscription connect(transport_slot<std::string_view>);
};
struct connect_returns_void : end_base {
    void connect(transport_slot<std::string_view>);
};
struct connect_takes_a_message_only_slot : end_base {
    transport_subscription connect(std::function<void(const std::string_view&)>);
};
static_assert(neither<no_ping>);
static_assert(neither<broadcast_returns_void>);
static_assert(neither<send_without_a_peer>);
static_assert(neither<ping_returns_int>);
static_assert(neither<no_events>);
static_assert(neither<open_returns_void>);
static_assert(neither<statistics_not_const>);
static_assert(neither<connect_returns_void>);
static_assert(neither<connect_takes_a_message_only_slot>);
static_assert(neither<end_base> && neither<int>);

// Generic code over the concept: no virtual call
template <transport_sender_like<std::string_view> Out>
bool publish(Out& out, std::string_view text)
{
    return out.broadcast(text);
}

TEST(MessageTransportConcept, ConstrainsATemplate)
{
    memory_transport<> hub;
    memory_transport_sender out(hub);
    std::string got;
    memory_transport_receiver in(hub, [&](const std::string_view& m, const peer_address&) { got = m; });
    ASSERT_TRUE(in.open());
    ASSERT_TRUE(out.open());
    EXPECT_TRUE(publish(out, "quote"));
    EXPECT_EQ(got, "quote");
}

// ------------------------------------------------------------------------------------------------ events
static_assert(enum_name(transport_event_kind::opened) == "opened" && enum_name(transport_event_kind::peer_joined) == "peer_joined");
static_assert(enum_name(transport_event_kind::peer_left) == "peer_left" && enum_name(transport_event_kind::lost) == "lost");
static_assert(enum_name(transport_event_kind::error) == "error" && enum_name(transport_event_kind::ping) == "ping");
static_assert(enum_name(transport_event_kind::pong) == "pong" && enum_name(transport_event_kind::closed) == "closed");
static_assert(enum_count_v<transport_event_kind> == 8);

TEST(MessageTransportHandler, NotifyCallsAHandlerThatTakesEventsAndIsNothingForOneThatDoesNot)
{
    int messages = 0;
    std::vector<transport_event_kind> events;
    auto both = overloaded{[&](const std::string_view&, const peer_address&) { ++messages; },
                           [&](const transport_event& e) { events.push_back(e.kind); }};
    static_assert(transport_handler<decltype(both), std::string_view> && transport_event_handler<decltype(both)>);
    notify_transport_handler(both, transport_event{transport_event_kind::lost, peer_address::local(1), "gone"});
    both(std::string_view("m"), peer_address::local(1));
    EXPECT_EQ(messages, 1);
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events[0], transport_event_kind::lost);

    auto only = [&](const std::string_view&, const peer_address&) { ++messages; };
    notify_transport_handler(only, transport_event{});   // compiles, and calls nothing
    no_transport_handler nothing;
    notify_transport_handler(nothing, transport_event{});
    nothing(std::string_view("m"), peer_address{});
    EXPECT_EQ(messages, 1);
    EXPECT_EQ(transport_event{}.kind, transport_event_kind::error);
    EXPECT_FALSE(transport_event{}.peer.valid());
}

// ------------------------------------------------------------------------------------------------ statistics
TEST(MessageTransportStatistics, RatesAreAveragesAndRateSinceIsTheInterval)
{
    const transport_statistics::clock::time_point t0{};
    transport_statistics a;
    a.opened = t0;
    a.last = t0 + 4s;
    a.last_heard = t0 + 9s;
    a.taken = t0 + 10s;
    a.messages = 1000;
    a.bytes = 5'000'000;
    EXPECT_DOUBLE_EQ(a.seconds_open(), 10.0);
    EXPECT_DOUBLE_EQ(a.seconds_since_last(), 6.0);
    EXPECT_DOUBLE_EQ(a.seconds_since_heard(), 1.0);
    EXPECT_DOUBLE_EQ(a.messages_per_second(), 100.0);
    EXPECT_DOUBLE_EQ(a.events_per_second(), a.messages_per_second());
    EXPECT_DOUBLE_EQ(a.megabytes_per_second(), 0.5);

    transport_statistics b = a;
    b.taken = t0 + 12s;
    b.messages = 1500;
    b.bytes = 9'000'000;
    const transport_rates r = b.rate_since(a);
    EXPECT_DOUBLE_EQ(r.seconds, 2.0);
    EXPECT_DOUBLE_EQ(r.messages_per_second, 250.0);
    EXPECT_DOUBLE_EQ(r.events_per_second(), 250.0);
    EXPECT_DOUBLE_EQ(r.megabytes_per_second, 2.0);
}

TEST(MessageTransportStatistics, NoTimeMeansNoRate)
{
    const transport_statistics none;
    EXPECT_EQ(none.messages_per_second(), 0.0);
    EXPECT_EQ(none.megabytes_per_second(), 0.0);
    EXPECT_EQ(none.events_per_second(), 0.0);
    const transport_rates r = none.rate_since(none);
    EXPECT_EQ(r.seconds, 0.0);
    EXPECT_EQ(r.messages_per_second, 0.0);
    static_assert(transport_rates{2.0, 1.0, 1.0}.events_per_second() == 2.0);
    EXPECT_EQ(transport_peer{}.round_trip.count(), 0);
    EXPECT_FALSE(transport_peer{}.address.valid());
}

TEST(MessageTransportCounters, CountDropHeardPingAndPongAreReadBack)
{
    transport_counters c;
    c.open();
    const transport_statistics opened = c.read(0);
    EXPECT_EQ(opened.messages, 0u);
    EXPECT_EQ(opened.last, opened.opened);
    EXPECT_EQ(opened.last_heard, opened.opened);
    EXPECT_GE(opened.taken, opened.opened);

    c.count(10);
    c.count(2, 90, transport_counters::clock::now());
    c.drop();
    c.drop(4);
    c.ping();
    c.ping(2);
    c.pong();
    c.heard();
    const transport_statistics s = c.read(3);
    EXPECT_EQ(s.connections, 3u);
    EXPECT_EQ(s.messages, 3u);
    EXPECT_EQ(s.bytes, 100u);
    EXPECT_EQ(s.dropped, 5u);
    EXPECT_EQ(s.pings, 3u);
    EXPECT_EQ(s.pongs, 1u);
    EXPECT_GE(s.last, s.opened);
    EXPECT_GE(s.last_heard, s.opened);
    EXPECT_LE(s.last, s.taken);
    EXPECT_LE(s.last_heard, s.taken);
    EXPECT_GE(s.seconds_since_last(), 0.0);
    EXPECT_GE(s.seconds_since_heard(), 0.0);

    // A time in the future (another thread's clock read) is never after "taken"
    c.count(1, 1, transport_counters::clock::now() + 1h);
    c.heard(transport_counters::clock::now() + 1h);
    const transport_statistics ahead = c.read(0);
    EXPECT_EQ(ahead.last, ahead.taken);
    EXPECT_EQ(ahead.last_heard, ahead.taken);

    c.open();   // the totals are since open()
    const transport_statistics again = c.read(0);
    EXPECT_EQ(again.messages, 0u);
    EXPECT_EQ(again.bytes, 0u);
    EXPECT_EQ(again.dropped, 0u);
    EXPECT_EQ(again.pings, 0u);
    EXPECT_EQ(again.pongs, 0u);
}

// ------------------------------------------------------------------------------------------------ the subscription
static_assert(std::is_nothrow_default_constructible_v<transport_subscription>);
static_assert(std::is_copy_constructible_v<transport_subscription> && std::is_nothrow_move_constructible_v<transport_subscription>);
static_assert(!std::is_constructible_v<transport_subscription, int, int>);

TEST(MessageTransportSubscription, DefaultIsNotConnectedAndDisconnectIsHarmless)
{
    transport_subscription none;
    EXPECT_FALSE(none.connected());
    none.disconnect();
    none.disconnect();
    EXPECT_FALSE(none.connected());
}

TEST(MessageTransportSubscription, WrapsTwoCallablesAndDisconnectsOnceAcrossCopies)
{
    int disconnected = 0;
    bool alive = true;
    transport_subscription a([&] { ++disconnected; }, [&] { return alive; });
    transport_subscription b = a;
    EXPECT_TRUE(a.connected());
    EXPECT_TRUE(b.connected());
    alive = false;   // the implementation's own connection went
    EXPECT_FALSE(a.connected());
    alive = true;
    b.disconnect();
    EXPECT_EQ(disconnected, 1);
    EXPECT_FALSE(a.connected());
    EXPECT_FALSE(b.connected());
    a.disconnect();
    b.disconnect();
    EXPECT_EQ(disconnected, 1);

    transport_subscription moved = std::move(a);
    EXPECT_FALSE(moved.connected());
    a = transport_subscription([&] { ++disconnected; }, [] { return true; });
    EXPECT_TRUE(a.connected());
    // Destroying a handle does not disconnect
    {
        const transport_subscription copy = a;
    }
    EXPECT_EQ(disconnected, 1);
    EXPECT_TRUE(a.connected());
}

} // namespace

TEST(MessageTransportConcept, BufferVocabulary)
{
    static_assert(enum_name(transport_buffer_policy::keep_latest) == "keep_latest");
    constexpr transport_buffer_limits limits;
    static_assert(limits.max_events == 65536 && limits.max_bytes == (std::uint64_t{1} << 30) &&
                  limits.when_full == transport_buffer_policy::refuse);
    static_assert(limits == transport_buffer_limits{});
    const transport_statistics none;
    EXPECT_EQ(none.queued, 0u);
    EXPECT_EQ(none.queued_bytes, 0u);
    EXPECT_EQ(none.lanes, 1u);
    const transport_buffer_statistics empty;
    EXPECT_EQ(empty.depth + empty.high_water + empty.capacity, 0u);

    struct with_queue {
        bool open();
        void close();
        transport_statistics statistics() const;
        std::vector<transport_peer> peers() const;
        std::string error() const;
        transport_subscription connect_events(transport_event_slot);
        transport_buffer_statistics buffered() const;
    };
    struct without_queue {
        bool open();
        void close();
        transport_statistics statistics() const;
        std::vector<transport_peer> peers() const;
        std::string error() const;
        transport_subscription connect_events(transport_event_slot);
    };
    static_assert(buffered_transport_end<with_queue>);
    static_assert(transport_end<without_queue> && !buffered_transport_end<without_queue>);
}
