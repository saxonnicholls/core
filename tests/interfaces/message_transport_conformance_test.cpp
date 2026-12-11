//
//  message_transport_conformance_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/interfaces/message_transport_conformance.hpp>: the kit passes the reference, and names
//  what is wrong with a transport that breaks the contract: one fault at a time, each put between the kit and the
//  reference.
//

#include <snicholls/core/interfaces/message_transport_conformance.hpp>
#include <snicholls/core/interfaces/message_transport_reference.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace snicholls;
using namespace std::chrono_literals;

namespace {

const auto no_wait = [](std::chrono::milliseconds) {};

bool has(const std::vector<std::string>& failures, std::string_view part)
{
    return std::any_of(failures.begin(), failures.end(), [&](const std::string& f) { return f.find(part) != std::string::npos; });
}

std::string all(const std::vector<std::string>& failures)
{
    std::string text;
    for (const std::string& f : failures)
        text += f + "\n";
    return text;
}

enum class fault {
    none,
    truncates,            // sends all but the last byte of a long message
    loses_the_empty,      // an empty message is not sent
    send_goes_nowhere,    // send() says true and sends nothing
    lies_about_totals,    // statistics() never moves
    no_peers,             // peers() is empty
    sends_after_close,    // broadcast is true after close()
    pings_after_close,    // ping is true after close()
    never_pings,          // ping() is false
    ping_is_a_message,    // a ping is delivered to the message slots
    no_round_trip,        // peers() never has a round trip
    slot_after_disconnect,// a disconnected slot is still called
    closes_twice,         // closed is told for every close()
    events_after_disconnect,   // a disconnected event slot is still told
    no_ping_event         // the receiver is not told of a ping
};

// A sender that keeps the contract except for one thing.
class faulty_sender {
public:
    using message_type = std::string_view;

    faulty_sender(memory_transport<>& hub, fault f) : inner_(hub), fault_(f) {}

    bool open() { return inner_.open(); }
    void close()
    {
        closed_ = true;
        inner_.close();
    }
    bool broadcast(const std::string_view& m)
    {
        if (closed_ && fault_ == fault::sends_after_close)
            return true;
        if (fault_ == fault::truncates && m.size() > 100)
            return inner_.broadcast(m.substr(0, m.size() - 1));
        if (fault_ == fault::loses_the_empty && m.empty())
            return true;
        return inner_.broadcast(m);
    }
    bool send(const std::string_view& m, const peer_address& to)
    {
        if (fault_ == fault::send_goes_nowhere)
            return !closed_;
        return inner_.send(m, to);
    }
    bool ping()
    {
        if (fault_ == fault::never_pings)
            return false;
        if (closed_ && fault_ == fault::pings_after_close)
            return true;
        if (fault_ == fault::ping_is_a_message)
            inner_.broadcast("ping");
        return inner_.ping();
    }
    transport_statistics statistics() const
    {
        if (fault_ == fault::lies_about_totals) {
            transport_statistics s = inner_.statistics();
            s.messages = 0;
            s.bytes = 0;
            return s;
        }
        return inner_.statistics();
    }
    std::vector<transport_peer> peers() const
    {
        std::vector<transport_peer> p = inner_.peers();
        if (fault_ == fault::no_peers)
            p.clear();
        if (fault_ == fault::no_round_trip)
            for (transport_peer& peer : p)
                peer.round_trip = std::chrono::nanoseconds{0};
        return p;
    }
    std::string error() const { return inner_.error(); }
    transport_subscription connect_events(transport_event_slot slot) { return inner_.connect_events(std::move(slot)); }

private:
    memory_transport_sender<> inner_;
    fault fault_;
    bool closed_ = false;
};

// A receiver that keeps the contract except for one thing.
class faulty_receiver {
public:
    using message_type = std::string_view;

    faulty_receiver(memory_transport<>& hub, fault f) : inner_(hub), fault_(f) {}

    bool open() { return inner_.open(); }
    void close()
    {
        const bool was_closed = closed_;
        closed_ = true;
        inner_.close();
        if (was_closed && fault_ == fault::closes_twice)
            for (const transport_event_slot& slot : events_)
                slot(transport_event{transport_event_kind::closed, peer_address{}, std::string{}});
    }
    transport_subscription connect(transport_slot<std::string_view> slot)
    {
        transport_subscription real = inner_.connect(std::move(slot));
        if (fault_ == fault::slot_after_disconnect)
            return transport_subscription([] {}, [] { return false; });   // says it disconnected, and did not
        return real;
    }
    transport_statistics statistics() const { return inner_.statistics(); }
    std::vector<transport_peer> peers() const { return inner_.peers(); }
    std::string error() const { return inner_.error(); }
    transport_subscription connect_events(transport_event_slot slot)
    {
        events_.push_back(slot);
        if (fault_ == fault::no_ping_event) {
            return inner_.connect_events([slot](const transport_event& e) {
                if (e.kind != transport_event_kind::ping)
                    slot(e);
            });
        }
        transport_subscription real = inner_.connect_events(std::move(slot));
        if (fault_ == fault::events_after_disconnect)
            return transport_subscription([] {}, [] { return false; });
        return real;
    }

private:
    memory_transport_receiver<> inner_;
    fault fault_;
    bool closed_ = false;
    std::vector<transport_event_slot> events_;
};

static_assert(transport_sender_like<faulty_sender, std::string_view> && transport_receiver_like<faulty_receiver, std::string_view>);

std::vector<std::string> run(fault f)
{
    memory_transport<> hub;
    faulty_sender out(hub, f);
    faulty_receiver in(hub, f);
    EXPECT_TRUE(in.open());
    EXPECT_TRUE(out.open());
    return check_message_transport(out, in, 20ms, no_wait);
}

TEST(MessageTransportConformance, TheFaultlessWrappersPass)
{
    const auto failures = run(fault::none);
    EXPECT_TRUE(failures.empty()) << all(failures);
}

TEST(MessageTransportConformance, NamesAMessageThatArrivesCut)
{
    const auto failures = run(fault::truncates);
    EXPECT_TRUE(has(failures, "did not arrive as it was sent")) << all(failures);
}

TEST(MessageTransportConformance, NamesALostEmptyMessage)
{
    const auto failures = run(fault::loses_the_empty);
    EXPECT_TRUE(has(failures, "of 64 messages arrived")) << all(failures);
}

TEST(MessageTransportConformance, NamesASendThatDoesNotArrive)
{
    const auto failures = run(fault::send_goes_nowhere);
    EXPECT_TRUE(has(failures, "a message sent to an address from peers() did not arrive")) << all(failures);
}

TEST(MessageTransportConformance, NamesTotalsThatDoNotMove)
{
    const auto failures = run(fault::lies_about_totals);
    EXPECT_TRUE(has(failures, "the sender's totals moved by 0 messages")) << all(failures);
}

TEST(MessageTransportConformance, NamesMissingPeers)
{
    const auto failures = run(fault::no_peers);
    EXPECT_TRUE(has(failures, "the sender has broadcast to someone and peers() is empty")) << all(failures);
}

TEST(MessageTransportConformance, NamesAClosedSenderThatStillSends)
{
    const auto failures = run(fault::sends_after_close);
    EXPECT_TRUE(has(failures, "broadcast returned true after close()")) << all(failures);
    const auto pings = run(fault::pings_after_close);
    EXPECT_TRUE(has(pings, "ping returned true after close()")) << all(pings);
}

TEST(MessageTransportConformance, NamesEachBrokenHeartbeat)
{
    const auto never = run(fault::never_pings);
    EXPECT_TRUE(has(never, "ping returned false with a receiver joined")) << all(never);
    const auto message = run(fault::ping_is_a_message);
    EXPECT_TRUE(has(message, "a ping or its answer was counted in messages or bytes")) << all(message);
    EXPECT_TRUE(has(message, "a message slot was called for a heartbeat")) << all(message);
    const auto trip = run(fault::no_round_trip);
    EXPECT_TRUE(has(trip, "no peer of the sender has a round_trip above zero")) << all(trip);
    const auto untold = run(fault::no_ping_event);
    EXPECT_TRUE(has(untold, "the receiver was not told of the ping as an event")) << all(untold);
}

TEST(MessageTransportConformance, NamesASlotCalledAfterItDisconnected)
{
    const auto failures = run(fault::slot_after_disconnect);
    EXPECT_TRUE(has(failures, "a slot was called after it disconnected")) << all(failures);
}

TEST(MessageTransportConformance, NamesClosedToldTwiceAndAnEventSlotToldAfterItDisconnected)
{
    const auto twice = run(fault::closes_twice);
    EXPECT_TRUE(has(twice, "closed was delivered 2 times to the receiver")) << all(twice);
    const auto after = run(fault::events_after_disconnect);
    EXPECT_TRUE(has(after, "an event slot was called after it disconnected")) << all(after);
}

TEST(MessageTransportConformance, SaysSoWhenTheEndsNeverMeetAndClosesBoth)
{
    memory_transport<> hub;
    memory_transport<> elsewhere;
    memory_transport_sender out(hub);
    memory_transport_receiver in(elsewhere);   // another hub: nothing arrives
    ASSERT_TRUE(in.open());
    ASSERT_TRUE(out.open());
    const auto failures = check_message_transport(out, in, 5ms, no_wait);
    ASSERT_EQ(failures.size(), 1u) << all(failures);
    EXPECT_TRUE(has(failures, "nothing broadcast by the sender reached the receiver"));
    EXPECT_EQ(hub.senders(), 0u);
    EXPECT_EQ(elsewhere.receivers(), 0u);
}

TEST(MessageTransportConformance, TheReferencesFaultsAreCaughtToo)
{
    {
        memory_transport<> hub;
        memory_transport_sender out(hub);
        memory_transport_receiver in(hub);
        ASSERT_TRUE(in.open());
        ASSERT_TRUE(out.open());
        hub.drop_every(7);
        EXPECT_FALSE(check_message_transport(out, in, 5ms, no_wait).empty());
    }
    {
        memory_transport<> hub;
        memory_transport_sender out(hub);
        memory_transport_receiver in(hub);
        ASSERT_TRUE(in.open());
        ASSERT_TRUE(out.open());
        hub.duplicate_every(5);
        EXPECT_FALSE(check_message_transport(out, in, 5ms, no_wait).empty());
    }
    {
        memory_transport<> hub;
        memory_transport_sender out(hub);
        memory_transport_receiver in(hub);
        ASSERT_TRUE(in.open());
        ASSERT_TRUE(out.open());
        hub.reorder(true);
        const auto failures = check_message_transport(out, in, 5ms, no_wait);
        EXPECT_FALSE(failures.empty());
    }
    {
        memory_transport<> hub;
        memory_transport_sender out(hub);
        memory_transport_receiver in(hub);
        ASSERT_TRUE(in.open());
        ASSERT_TRUE(out.open());
        in.answer_pings(false);
        const auto failures = check_message_transport(out, in, 5ms, no_wait);
        EXPECT_TRUE(has(failures, "the sender's pings and pongs did not both move")) << all(failures);
    }
}

TEST(MessageTransportConformance, TheSpinPauseLetsTheTimePass)
{
    const auto before = std::chrono::steady_clock::now();
    transport_spin_pause{}(3ms);
    EXPECT_GE(std::chrono::steady_clock::now() - before, 3ms);
}

} // namespace
