//
//  message_transport_reference_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/interfaces/message_transport_reference.hpp>: delivery, addresses, totals and peers,
//  events, heartbeats, the handler with no type erasure, the record and each fault, slots that change the transport
//  from inside a delivery, moves, destruction in every order, and many threads at once.
//

#include <snicholls/core/interfaces/message_transport_reference.hpp>

#include <snicholls/core/overloaded.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

using namespace snicholls;
using namespace std::chrono_literals;

namespace {

using kind = transport_event_kind;

// Moveable, not copyable; the handler by value
static_assert(std::is_nothrow_move_constructible_v<memory_transport_sender<>> && std::is_move_assignable_v<memory_transport_sender<>>);
static_assert(std::is_nothrow_move_constructible_v<memory_transport_receiver<>> && std::is_move_assignable_v<memory_transport_receiver<>>);
static_assert(!std::is_copy_constructible_v<memory_transport_sender<>> && !std::is_copy_constructible_v<memory_transport_receiver<>>);
static_assert(std::is_copy_constructible_v<memory_transport<>>, "the hub is a handle");
static_assert(std::is_same_v<memory_transport_receiver<>::handler_type, no_transport_handler>);
static_assert(std::is_same_v<memory_transport<>::message_type, std::string_view>);

// Collects what one receiver's slot is given
struct heard {
    std::vector<std::string> messages;
    std::vector<peer_address> from;
    auto slot()
    {
        return [this](const std::string_view& m, const peer_address& who) {
            messages.emplace_back(m);
            from.push_back(who);
        };
    }
};

TEST(MemoryTransportDelivery, ABroadcastReachesEveryOpenReceiverBeforeItReturns)
{
    memory_transport<> hub;
    memory_transport_sender out(hub);
    memory_transport_receiver a(hub);
    memory_transport_receiver b(hub);
    memory_transport_receiver closed(hub);
    heard ha, hb, hc;
    a.connect(ha.slot());
    b.connect(hb.slot());
    closed.connect(hc.slot());
    EXPECT_FALSE(out.broadcast("before open")) << "a closed sender sends nothing";
    ASSERT_TRUE(out.open());
    EXPECT_FALSE(out.broadcast("nobody there")) << "no receiver is open";
    EXPECT_EQ(out.statistics().dropped, 1u);
    EXPECT_EQ(out.statistics().messages, 0u);
    ASSERT_TRUE(a.open());
    ASSERT_TRUE(b.open());
    EXPECT_TRUE(a.open()) << "already open";
    EXPECT_EQ(hub.senders(), 1u);
    EXPECT_EQ(hub.receivers(), 2u);

    EXPECT_TRUE(out.broadcast("quote"));
    EXPECT_EQ(ha.messages, (std::vector<std::string>{"quote"}));
    EXPECT_EQ(hb.messages, (std::vector<std::string>{"quote"}));
    EXPECT_TRUE(hc.messages.empty());
    EXPECT_EQ(ha.from[0], out.address());

    // Whole and binary safe: empty, and with zero bytes
    const std::string binary("a\0b\0", 4);
    EXPECT_TRUE(out.broadcast(std::string_view{}));
    EXPECT_TRUE(out.broadcast(binary));
    ASSERT_EQ(ha.messages.size(), 3u);
    EXPECT_TRUE(ha.messages[1].empty());
    EXPECT_EQ(ha.messages[2], binary);
}

TEST(MemoryTransportDelivery, SendReachesTheOneReceiverWithThatAddress)
{
    memory_transport<> hub;
    memory_transport_sender out(hub);
    memory_transport_receiver a(hub);
    memory_transport_receiver b(hub);
    heard ha, hb;
    a.connect(ha.slot());
    b.connect(hb.slot());
    ASSERT_TRUE(a.open() && b.open() && out.open());
    EXPECT_NE(a.address(), b.address());
    EXPECT_EQ(a.address().kind(), peer_address_kind::local);

    EXPECT_TRUE(out.send("for b", b.address()));
    EXPECT_TRUE(ha.messages.empty());
    EXPECT_EQ(hb.messages, (std::vector<std::string>{"for b"}));
    EXPECT_FALSE(out.send("for nobody", peer_address::local(12345)));
    EXPECT_FALSE(out.send("for no address", peer_address{}));
    EXPECT_FALSE(out.send("for a sender", out.address()));
    b.close();
    EXPECT_FALSE(out.send("for b, gone", b.address()));
    EXPECT_EQ(hb.messages.size(), 1u);
}

TEST(MemoryTransportDelivery, EveryMessageTypeArrivesAsItsOwnType)
{
    {
        memory_transport<std::vector<std::uint8_t>> hub;
        memory_transport_sender out(hub);
        std::vector<std::uint8_t> got;
        memory_transport_receiver in(hub, [&](const std::vector<std::uint8_t>& m, const peer_address&) { got = m; });
        ASSERT_TRUE(in.open() && out.open());
        EXPECT_TRUE(out.broadcast({1, 0, 255}));
        EXPECT_EQ(got, (std::vector<std::uint8_t>{1, 0, 255}));
    }
    {
        memory_transport<std::span<const std::byte>> hub;
        memory_transport_sender out(hub);
        const std::byte bytes[3]{std::byte{7}, std::byte{0}, std::byte{9}};
        const std::byte* seen = nullptr;
        std::size_t size = 0;
        memory_transport_receiver in(hub, [&](const std::span<const std::byte>& m, const peer_address&) {
            seen = m.data();
            size = m.size();
        });
        ASSERT_TRUE(in.open() && out.open());
        hub.record_limit(0);
        EXPECT_TRUE(out.broadcast(std::span<const std::byte>(bytes)));
        EXPECT_EQ(seen, bytes) << "a view is delivered in place: nothing was copied";
        EXPECT_EQ(size, 3u);
    }
}

TEST(MemoryTransportTotals, StatisticsAndPeersAgreeWithWhatWasSent)
{
    memory_transport<> hub;
    memory_transport_sender out(hub);
    memory_transport_sender other(hub);
    memory_transport_receiver a(hub);
    memory_transport_receiver b(hub);
    ASSERT_TRUE(a.open() && b.open() && out.open() && other.open());
    EXPECT_EQ(out.statistics().connections, 2u);
    EXPECT_EQ(a.statistics().connections, 2u);
    EXPECT_EQ(out.statistics().last, out.statistics().opened);

    EXPECT_TRUE(out.broadcast("12345"));
    EXPECT_TRUE(out.send("123", a.address()));
    EXPECT_TRUE(other.broadcast("1"));

    const transport_statistics sent = out.statistics();
    EXPECT_EQ(sent.messages, 2u);
    EXPECT_EQ(sent.bytes, 8u);
    EXPECT_EQ(sent.dropped, 0u);
    EXPECT_GE(sent.last, sent.opened);
    EXPECT_GE(sent.taken, sent.last);
    const transport_statistics got = a.statistics();
    EXPECT_EQ(got.messages, 3u);
    EXPECT_EQ(got.bytes, 9u);
    EXPECT_GE(got.last_heard, got.opened);
    EXPECT_EQ(b.statistics().messages, 2u);
    EXPECT_EQ(b.statistics().bytes, 6u);

    const std::vector<transport_peer> to = out.peers();
    ASSERT_EQ(to.size(), 2u);
    EXPECT_EQ(to[0].address, a.address());
    EXPECT_EQ(to[0].messages, 2u);
    EXPECT_EQ(to[0].bytes, 8u);
    EXPECT_EQ(to[1].address, b.address());
    EXPECT_EQ(to[1].messages, 1u);
    EXPECT_EQ(to[1].bytes, 5u);
    const std::vector<transport_peer> from = a.peers();
    ASSERT_EQ(from.size(), 2u);
    EXPECT_EQ(from[0].address, out.address());
    EXPECT_EQ(from[0].messages, 2u);
    EXPECT_EQ(from[1].address, other.address());
    EXPECT_EQ(from[1].messages, 1u);
    EXPECT_EQ(from[1].bytes, 1u);
    EXPECT_NE(from[0].last_seen, std::chrono::steady_clock::time_point{});

    // A peer that leaves is no longer a peer; reopening starts the totals again
    b.close();
    EXPECT_EQ(out.peers().size(), 1u);
    EXPECT_EQ(out.statistics().connections, 1u);
    EXPECT_TRUE(b.peers().empty());
    out.close();
    ASSERT_TRUE(out.open());
    EXPECT_EQ(out.statistics().messages, 0u);
    EXPECT_EQ(out.statistics().bytes, 0u);
    EXPECT_EQ(out.peers().size(), 1u);
    EXPECT_EQ(out.peers()[0].messages, 0u);
}

TEST(MemoryTransportTotals, AMessageIsCountedBeforeItIsDelivered)
{
    memory_transport<> hub;
    memory_transport_sender out(hub);
    memory_transport_receiver in(hub);
    std::uint64_t seen_in_slot = 0;
    std::uint64_t peer_in_slot = 0;
    in.connect([&](const std::string_view&, const peer_address&) {
        seen_in_slot = in.statistics().messages;
        peer_in_slot = in.peers().at(0).messages;   // a slot may ask anything of its own receiver
    });
    ASSERT_TRUE(in.open() && out.open());
    EXPECT_TRUE(out.broadcast("m"));
    EXPECT_EQ(seen_in_slot, 1u);
    EXPECT_EQ(peer_in_slot, 1u);
}

TEST(MemoryTransportEvents, EachEndIsToldOpenedJoinedLeftAndClosedInOrder)
{
    memory_transport<> hub;
    memory_transport_sender out(hub);
    memory_transport_receiver in(hub);
    std::vector<std::pair<kind, peer_address>> sender_told, receiver_told;
    out.connect_events([&](const transport_event& e) { sender_told.emplace_back(e.kind, e.peer); });
    in.connect_events([&](const transport_event& e) { receiver_told.emplace_back(e.kind, e.peer); });

    ASSERT_TRUE(out.open());
    ASSERT_TRUE(in.open());
    in.close();
    in.close();   // twice is once
    ASSERT_TRUE(in.open());
    out.close();
    out.close();
    in.close();

    const peer_address none;
    EXPECT_EQ(sender_told, (std::vector<std::pair<kind, peer_address>>{{kind::opened, none},
                                                                         {kind::peer_joined, in.address()},
                                                                         {kind::peer_left, in.address()},
                                                                         {kind::peer_joined, in.address()},
                                                                         {kind::closed, none}}));
    EXPECT_EQ(receiver_told, (std::vector<std::pair<kind, peer_address>>{{kind::opened, none},
                                                                           {kind::peer_joined, out.address()},
                                                                           {kind::closed, none},
                                                                           {kind::opened, none},
                                                                           {kind::peer_joined, out.address()},
                                                                           {kind::peer_left, out.address()},
                                                                           {kind::closed, none}}));
}

TEST(MemoryTransportEvents, ADisconnectedEventSlotIsNotToldAndTheHandleSaysSo)
{
    memory_transport<> hub;
    memory_transport_sender out(hub);
    int told = 0;
    transport_subscription s = out.connect_events([&](const transport_event&) { ++told; });
    EXPECT_TRUE(s.connected());
    ASSERT_TRUE(out.open());
    EXPECT_EQ(told, 1);
    s.disconnect();
    EXPECT_FALSE(s.connected());
    out.close();
    EXPECT_EQ(told, 1);
    s.disconnect();
}

TEST(MemoryTransportEvents, RefusedOpensFailWithTheReasonAndTellNobody)
{
    memory_transport<> hub;
    memory_transport_sender out(hub);
    memory_transport_receiver in(hub);
    int told = 0;
    transport_subscription telling = out.connect_events([&](const transport_event&) { ++told; });
    hub.refuse_open("the network is down");
    EXPECT_FALSE(out.open());
    EXPECT_FALSE(in.open());
    EXPECT_EQ(out.error(), "the network is down");
    EXPECT_EQ(in.error(), "the network is down");
    EXPECT_EQ(told, 0);
    EXPECT_EQ(hub.senders(), 0u);
    hub.refuse_open("");
    EXPECT_TRUE(out.open());
    EXPECT_TRUE(in.open());
    EXPECT_TRUE(out.error().empty()) << "error() is the reason the last open() failed";
    EXPECT_TRUE(in.error().empty());
    EXPECT_EQ(told, 2) << "opened and peer_joined, once it could open";
    telling.disconnect();
}

TEST(MemoryTransportHeartbeat, APingIsAnsweredAndBothSidesSeeEachOther)
{
    std::vector<std::pair<kind, peer_address>> sender_told, receiver_told;   // before the ends: their slots outlive them
    memory_transport<> hub;
    memory_transport_sender out(hub);
    memory_transport_receiver in(hub);
    heard h;
    in.connect(h.slot());
    EXPECT_FALSE(out.ping()) << "closed";
    ASSERT_TRUE(out.open());
    EXPECT_FALSE(out.ping()) << "nobody to ask";
    ASSERT_TRUE(in.open());
    out.connect_events([&](const transport_event& e) { sender_told.emplace_back(e.kind, e.peer); });
    in.connect_events([&](const transport_event& e) { receiver_told.emplace_back(e.kind, e.peer); });
    EXPECT_EQ(out.peers().at(0).round_trip.count(), 0) << "0 until a ping has been answered";
    const auto sender_before = out.peers().at(0).last_seen;
    const auto receiver_before = in.peers().at(0).last_seen;
    const transport_statistics s0 = out.statistics();
    const transport_statistics r0 = in.statistics();
    std::this_thread::sleep_for(1ms);

    EXPECT_TRUE(out.ping());

    EXPECT_GT(out.peers().at(0).round_trip.count(), 0);
    EXPECT_GT(out.peers().at(0).last_seen, sender_before);
    EXPECT_GT(in.peers().at(0).last_seen, receiver_before);
    const transport_statistics s1 = out.statistics();
    const transport_statistics r1 = in.statistics();
    EXPECT_EQ(s1.pings, 1u);
    EXPECT_EQ(s1.pongs, 1u);
    EXPECT_EQ(r1.pings, 1u);
    EXPECT_EQ(r1.pongs, 1u);
    EXPECT_EQ(s1.messages, s0.messages);
    EXPECT_EQ(r1.messages, r0.messages);
    EXPECT_EQ(r1.bytes, 0u);
    EXPECT_GT(s1.last_heard, s0.last_heard);
    EXPECT_GT(r1.last_heard, r0.last_heard);
    EXPECT_EQ(r1.last, r0.last) << "last is the last message";
    EXPECT_TRUE(h.messages.empty()) << "no message slot is called for a heartbeat";
    EXPECT_EQ(sender_told, (std::vector<std::pair<kind, peer_address>>{{kind::pong, in.address()}}));
    EXPECT_EQ(receiver_told, (std::vector<std::pair<kind, peer_address>>{{kind::ping, out.address()}}));
    EXPECT_EQ(hub.sent_count(), 0u) << "a ping is not in the record";
}

TEST(MemoryTransportHeartbeat, AReceiverToldNotToAnswerGoesSilentAndTheRoundTripCanBeSet)
{
    memory_transport<> hub;
    memory_transport_sender out(hub);
    memory_transport_receiver quiet(hub);
    memory_transport_receiver live(hub);
    ASSERT_TRUE(out.open() && quiet.open() && live.open());
    quiet.answer_pings(false);
    hub.round_trip(250us);
    int pongs = 0;
    const transport_subscription counting = out.connect_events([&](const transport_event& e) { pongs += e.kind == kind::pong ? 1 : 0; });

    EXPECT_TRUE(out.ping());
    EXPECT_EQ(pongs, 1);
    EXPECT_EQ(out.statistics().pongs, 1u);
    EXPECT_EQ(quiet.statistics().pings, 1u) << "it was asked";
    EXPECT_EQ(quiet.statistics().pongs, 0u) << "and did not answer";
    const std::vector<transport_peer> peers = out.peers();
    ASSERT_EQ(peers.size(), 2u);
    EXPECT_EQ(peers[0].round_trip.count(), 0) << "the silent peer";
    EXPECT_EQ(peers[1].round_trip, std::chrono::nanoseconds(250us)) << "the reported round trip";

    quiet.answer_pings(true);
    hub.round_trip(0ns);
    EXPECT_TRUE(out.ping());
    EXPECT_EQ(pongs, 3);
    EXPECT_GT(out.peers()[0].round_trip.count(), 0) << "measured";
    EXPECT_EQ(out.statistics().pings, 2u) << "one a call, however many peers";
    transport_subscription(counting).disconnect();   // before pongs goes: the sender's destructor tells closed
}

TEST(MemoryTransportHandler, TheHandlerIsCalledDirectlyBeforeTheSlots)
{
    memory_transport<> hub;
    memory_transport_sender out(hub);
    std::vector<std::string> order;
    memory_transport_receiver in(hub, [&](const std::string_view& m, const peer_address& from) {
        order.push_back("handler " + std::string(m) + " " + from.to_string());
    });
    in.connect([&](const std::string_view& m, const peer_address&) { order.push_back("slot " + std::string(m)); });
    ASSERT_TRUE(in.open() && out.open());
    EXPECT_TRUE(out.broadcast("x"));
    EXPECT_EQ(order, (std::vector<std::string>{"handler x " + out.address().to_string(), "slot x"}));
}

TEST(MemoryTransportHandler, AnOverloadedHandlerTakesMessagesAndEventsWithNoSlot)
{
    memory_transport<> hub;
    memory_transport_sender out(hub);
    int messages = 0;
    std::vector<kind> events;
    auto in = make_memory_transport_receiver(hub, overloaded{[&](const std::string_view&, const peer_address&) { ++messages; },
                                                             [&](const transport_event& e) { events.push_back(e.kind); }});
    static_assert(transport_event_handler<decltype(in)::handler_type>);
    ASSERT_TRUE(out.open() && in.open());
    EXPECT_TRUE(out.broadcast("a"));
    EXPECT_TRUE(out.ping());
    EXPECT_TRUE(in.inject("b", peer_address::ipv4(10, 0, 0, 5, 31337)));
    in.close();
    EXPECT_FALSE(in.inject("c", peer_address::local(1))) << "closed";
    EXPECT_EQ(messages, 2);
    EXPECT_EQ(events, (std::vector<kind>{kind::opened, kind::peer_joined, kind::ping, kind::closed}));
}

TEST(MemoryTransportHandler, TheHandlerLivesInTheReceiverAndKeepsItsState)
{
    struct counting {
        int n = 0;
        void operator()(const std::string_view&, const peer_address&) { ++n; }
    };
    memory_transport<> hub;
    memory_transport_sender out(hub);
    memory_transport_receiver<std::string_view, counting> in(hub);
    ASSERT_TRUE(in.open() && out.open());
    for (int i = 0; i != 5; ++i)
        EXPECT_TRUE(out.broadcast("m"));
    EXPECT_EQ(in.handler().n, 5);
    EXPECT_EQ(std::as_const(in).handler().n, 5);
    memory_transport_receiver<std::string_view, counting> moved = std::move(in);
    EXPECT_TRUE(out.broadcast("m"));
    EXPECT_EQ(moved.handler().n, 6) << "the handler moved with its end, at the same address";
}

TEST(MemoryTransportRecord, KeepsTheLastMessagesWithWhoSentThemAndToWhom)
{
    memory_transport<> hub;
    memory_transport_sender out(hub);
    memory_transport_receiver in(hub);
    ASSERT_TRUE(in.open() && out.open());
    EXPECT_EQ(hub.record_limit(), 256u);
    EXPECT_TRUE(out.broadcast("one"));
    EXPECT_TRUE(out.send("two", in.address()));
    std::vector<memory_transport_record> sent = hub.sent();
    ASSERT_EQ(sent.size(), 2u);
    EXPECT_EQ(sent[0].bytes, "one");
    EXPECT_EQ(sent[0].from, out.address());
    EXPECT_FALSE(sent[0].to.valid()) << "a broadcast";
    EXPECT_FALSE(sent[0].dropped);
    EXPECT_FALSE(sent[0].duplicated);
    EXPECT_EQ(sent[1].bytes, "two");
    EXPECT_EQ(sent[1].to, in.address());

    hub.record_limit(3);
    for (int i = 0; i != 10; ++i)
        EXPECT_TRUE(out.broadcast(std::to_string(i)));
    sent = hub.sent();
    ASSERT_EQ(sent.size(), 3u);
    EXPECT_EQ(sent[0].bytes, "7");
    EXPECT_EQ(sent[2].bytes, "9");
    EXPECT_EQ(hub.sent_count(), 12u);
    hub.record_limit(1);
    EXPECT_EQ(hub.sent().size(), 1u);
    hub.clear_sent();
    EXPECT_TRUE(hub.sent().empty());
    hub.record_limit(0);
    EXPECT_TRUE(out.broadcast("unrecorded"));
    EXPECT_TRUE(hub.sent().empty());
    EXPECT_EQ(hub.sent_count(), 13u);
    EXPECT_EQ(in.statistics().messages, 13u);
}

TEST(MemoryTransportFaults, AreOffByDefault)
{
    memory_transport<> hub;
    const memory_transport_faults f = hub.faults();
    EXPECT_EQ(f.dropped, 0u);
    EXPECT_EQ(f.duplicated, 0u);
    EXPECT_EQ(f.reordered, 0u);
    EXPECT_FALSE(f.holding);
    EXPECT_FALSE(hub.flush());
}

TEST(MemoryTransportFaults, DropEveryLosesEveryNthAndCountsIt)
{
    memory_transport<> hub;
    memory_transport_sender out(hub);
    memory_transport_receiver in(hub);
    heard h;
    in.connect(h.slot());
    ASSERT_TRUE(in.open() && out.open());
    hub.drop_every(3);
    for (int i = 1; i <= 9; ++i)
        EXPECT_TRUE(out.broadcast(std::to_string(i))) << "the sender is not told of a loss";
    EXPECT_EQ(h.messages, (std::vector<std::string>{"1", "2", "4", "5", "7", "8"}));
    EXPECT_EQ(hub.faults().dropped, 3u);
    EXPECT_EQ(out.statistics().messages, 9u);
    EXPECT_EQ(in.statistics().messages, 6u);
    const std::vector<memory_transport_record> sent = hub.sent();
    ASSERT_EQ(sent.size(), 9u);
    EXPECT_TRUE(sent[2].dropped);
    EXPECT_FALSE(sent[3].dropped);
    hub.drop_every(0);
    EXPECT_TRUE(out.broadcast("12"));
    EXPECT_EQ(h.messages.back(), "12");
    EXPECT_EQ(hub.faults().dropped, 3u);
}

TEST(MemoryTransportFaults, DuplicateEveryDeliversEveryNthTwice)
{
    memory_transport<> hub;
    memory_transport_sender out(hub);
    memory_transport_receiver in(hub);
    heard h;
    in.connect(h.slot());
    ASSERT_TRUE(in.open() && out.open());
    hub.duplicate_every(2);
    for (int i = 1; i <= 4; ++i)
        EXPECT_TRUE(out.broadcast(std::to_string(i)));
    EXPECT_EQ(h.messages, (std::vector<std::string>{"1", "2", "2", "3", "4", "4"}));
    EXPECT_EQ(hub.faults().duplicated, 2u);
    EXPECT_EQ(out.statistics().messages, 4u);
    EXPECT_EQ(in.statistics().messages, 6u);
    EXPECT_TRUE(hub.sent()[1].duplicated);
}

TEST(MemoryTransportFaults, ReorderSwapsAdjacentMessagesAndFlushDeliversTheOneHeld)
{
    memory_transport<> hub;
    memory_transport_sender out(hub);
    memory_transport_receiver a(hub);
    memory_transport_receiver b(hub);
    heard ha, hb;
    a.connect(ha.slot());
    b.connect(hb.slot());
    ASSERT_TRUE(a.open() && b.open() && out.open());
    hub.reorder(true);
    EXPECT_TRUE(out.broadcast("1"));
    EXPECT_TRUE(ha.messages.empty());
    EXPECT_TRUE(hub.faults().holding);
    EXPECT_TRUE(out.broadcast("2"));
    EXPECT_TRUE(out.send("3", b.address()));
    EXPECT_TRUE(out.broadcast("4"));
    EXPECT_TRUE(out.broadcast("5"));
    EXPECT_EQ(ha.messages, (std::vector<std::string>{"2", "1", "4"}));
    EXPECT_EQ(hb.messages, (std::vector<std::string>{"2", "1", "4", "3"})) << "a held message keeps who it was for";
    EXPECT_EQ(hub.faults().reordered, 2u);
    EXPECT_TRUE(hub.faults().holding);
    EXPECT_TRUE(hub.flush());
    EXPECT_FALSE(hub.flush());
    EXPECT_EQ(ha.messages.back(), "5");
    EXPECT_EQ(ha.from.back(), out.address()) << "a held message keeps who sent it";

    EXPECT_TRUE(out.broadcast("6"));
    hub.reorder(false);   // delivers what is held
    EXPECT_EQ(ha.messages.back(), "6");
    EXPECT_FALSE(hub.faults().holding);
    EXPECT_TRUE(out.broadcast("7"));
    EXPECT_EQ(ha.messages.back(), "7");
}

TEST(MemoryTransportFaults, TheFaultsCombine)
{
    memory_transport<> hub;
    memory_transport_sender out(hub);
    memory_transport_receiver in(hub);
    heard h;
    in.connect(h.slot());
    ASSERT_TRUE(in.open() && out.open());
    hub.drop_every(4);
    hub.duplicate_every(3);
    for (int i = 1; i <= 12; ++i)
        EXPECT_TRUE(out.broadcast(std::to_string(i)));
    // 4, 8 and 12 are lost (12 would have been doubled: a lost message is not doubled); 3, 6 and 9 arrive twice
    EXPECT_EQ(h.messages, (std::vector<std::string>{"1", "2", "3", "3", "5", "6", "6", "7", "9", "9", "10", "11"}));
    EXPECT_EQ(hub.faults().dropped, 3u);
    EXPECT_EQ(hub.faults().duplicated, 3u);
}

TEST(MemoryTransportSlots, ASlotMayDisconnectItselfConnectAnotherAndCloseItsReceiver)
{
    memory_transport<> hub;
    memory_transport_sender out(hub);
    memory_transport_receiver in(hub);
    ASSERT_TRUE(in.open() && out.open());
    int once = 0, always = 0, late = 0;
    transport_subscription self;
    self = in.connect([&](const std::string_view&, const peer_address&) {
        ++once;
        self.disconnect();
        in.connect([&](const std::string_view&, const peer_address&) { ++late; });
    });
    in.connect([&](const std::string_view&, const peer_address&) { ++always; });
    EXPECT_TRUE(out.broadcast("1"));
    EXPECT_EQ(once, 1);
    EXPECT_EQ(always, 1);
    EXPECT_EQ(late, 0) << "a slot connected during a delivery starts with the next message";
    EXPECT_TRUE(out.broadcast("2"));
    EXPECT_EQ(once, 1);
    EXPECT_EQ(always, 2);
    EXPECT_EQ(late, 1);

    // A slot that closes its receiver: no slot after it is called for that message, or again
    int before = 0, after = 0;
    memory_transport_receiver closing(hub);
    closing.connect([&](const std::string_view&, const peer_address&) {
        ++before;
        closing.close();
    });
    closing.connect([&](const std::string_view&, const peer_address&) { ++after; });
    ASSERT_TRUE(closing.open());
    EXPECT_TRUE(out.broadcast("3"));
    EXPECT_TRUE(out.broadcast("4"));
    EXPECT_EQ(before, 1);
    EXPECT_EQ(after, 0);
    EXPECT_EQ(always, 4) << "the other receiver heard both";
    EXPECT_EQ(hub.receivers(), 1u);
}

TEST(MemoryTransportSlots, ASlotMaySendAndOpenAndCloseOtherEndsDuringADelivery)
{
    memory_transport<> hub;
    memory_transport_sender out(hub);
    memory_transport_sender reply(hub);
    memory_transport_receiver in(hub);
    memory_transport_receiver joins(hub);
    memory_transport_receiver leaves(hub);
    std::vector<std::string> got;
    int joined = 0, left = 0;
    in.connect([&](const std::string_view& m, const peer_address&) {
        got.emplace_back(m);
        if (m == "ask") {
            EXPECT_TRUE(reply.broadcast("answer"));   // re-entrant: delivered before "ask" has gone to the rest
            EXPECT_TRUE(joins.open());
            leaves.close();
        }
    });
    joins.connect([&](const std::string_view&, const peer_address&) { ++joined; });
    leaves.connect([&](const std::string_view&, const peer_address&) { ++left; });
    ASSERT_TRUE(in.open() && leaves.open() && out.open() && reply.open());
    EXPECT_TRUE(out.broadcast("ask"));
    EXPECT_EQ(got, (std::vector<std::string>{"ask", "answer"}));
    EXPECT_EQ(left, 1) << "it heard the answer, then was closed before the question reached it";
    EXPECT_EQ(joined, 0) << "a receiver that opens during a delivery starts with the next message";
    EXPECT_TRUE(out.broadcast("next"));
    EXPECT_EQ(joined, 1);
    EXPECT_EQ(left, 1);
    EXPECT_EQ(hub.receivers(), 2u);
    EXPECT_EQ(out.peers().size(), 2u);
}

TEST(MemoryTransportSlots, AnExceptionFromASlotReachesTheSenderAndLeavesTheHubUsable)
{
    memory_transport<> hub;
    memory_transport_sender out(hub);
    memory_transport_receiver in(hub);
    bool fail = true;
    int heard_after = 0;
    transport_subscription bad = in.connect([&](const std::string_view&, const peer_address&) {
        if (fail)
            throw std::runtime_error("slot failed");
    });
    in.connect([&](const std::string_view&, const peer_address&) { ++heard_after; });
    ASSERT_TRUE(in.open() && out.open());
    EXPECT_THROW(out.broadcast("1"), std::runtime_error);
    EXPECT_EQ(heard_after, 0);
    fail = false;
    EXPECT_TRUE(out.broadcast("2"));
    EXPECT_EQ(heard_after, 1);
    bad.disconnect();   // not stuck "in a delivery": the slot really goes
    EXPECT_FALSE(bad.connected());
    in.close();
    EXPECT_EQ(hub.receivers(), 0u);
}

TEST(MemoryTransportOwnership, MoveConstructionAndAssignmentCarryAnOpenEndAndLeaveTheSourceEmpty)
{
    memory_transport<> hub;
    memory_transport_sender out(hub);
    memory_transport_receiver in(hub);
    heard h;
    transport_subscription slot = in.connect(h.slot());
    ASSERT_TRUE(in.open() && out.open());
    EXPECT_TRUE(out.broadcast("before"));
    const peer_address out_address = out.address();
    const peer_address in_address = in.address();

    memory_transport_sender out2 = std::move(out);            // move construction, open
    memory_transport_receiver in2 = std::move(in);
    EXPECT_EQ(out2.address(), out_address);
    EXPECT_EQ(in2.address(), in_address);
    EXPECT_TRUE(out2.broadcast("after the move"));
    EXPECT_EQ(h.messages, (std::vector<std::string>{"before", "after the move"})) << "the slot went with the end";
    EXPECT_TRUE(slot.connected());
    EXPECT_EQ(in2.statistics().messages, 2u) << "and so did the totals";
    EXPECT_EQ(hub.senders(), 1u);
    EXPECT_EQ(hub.receivers(), 1u);

    // The sources are empty: every operation is safe and does nothing
    // NOLINTBEGIN(bugprone-use-after-move): the moved-from state is the test
    EXPECT_FALSE(out.open());
    EXPECT_FALSE(out.broadcast("x"));
    EXPECT_FALSE(out.send("x", in_address));
    EXPECT_FALSE(out.ping());
    EXPECT_FALSE(out.address().valid());
    EXPECT_TRUE(out.peers().empty());
    EXPECT_TRUE(out.error().empty());
    EXPECT_EQ(out.statistics().messages, 0u);
    EXPECT_FALSE(out.connect_events([](const transport_event&) {}).connected());
    out.close();
    EXPECT_FALSE(in.open());
    EXPECT_FALSE(in.inject("x", out_address));
    EXPECT_FALSE(in.address().valid());
    EXPECT_TRUE(in.peers().empty());
    EXPECT_TRUE(in.error().empty());
    EXPECT_EQ(in.statistics().messages, 0u);
    EXPECT_FALSE(in.connect([](const std::string_view&, const peer_address&) {}).connected());
    EXPECT_FALSE(in.connect_events([](const transport_event&) {}).connected());
    in.answer_pings(false);
    in.close();
    // NOLINTEND(bugprone-use-after-move)
    EXPECT_EQ(h.messages.size(), 2u);

    // Move assignment closes what was there and takes the other over
    memory_transport_sender out3(hub);
    memory_transport_receiver in3(hub);
    heard h3;
    in3.connect(h3.slot());
    ASSERT_TRUE(out3.open() && in3.open());
    EXPECT_EQ(hub.senders(), 2u);
    EXPECT_EQ(hub.receivers(), 2u);
    out3 = std::move(out2);
    in3 = std::move(in2);
    EXPECT_EQ(hub.senders(), 1u) << "the assigned-over sender was closed";
    EXPECT_EQ(hub.receivers(), 1u);
    EXPECT_EQ(out3.address(), out_address);
    EXPECT_TRUE(out3.broadcast("after the assignment"));
    EXPECT_EQ(h.messages.back(), "after the assignment");
    EXPECT_TRUE(h3.messages.empty()) << "the assigned-over receiver's slots are gone";
    memory_transport_sender<>& same = out3;
    out3 = std::move(same);   // self-assignment changes nothing
    EXPECT_TRUE(out3.broadcast("still here"));
    EXPECT_EQ(h.messages.back(), "still here");

    // Assigning to a moved-from end revives it
    out = std::move(out3);   // NOLINT(bugprone-use-after-move)
    EXPECT_TRUE(out.broadcast("revived"));
    EXPECT_EQ(h.messages.back(), "revived");
}

TEST(MemoryTransportOwnership, EndsMoveWhileMessagesKeepArrivingFromAnotherThread)
{
    memory_transport<> hub;
    std::atomic<std::uint64_t> received{0};
    std::atomic<bool> stop{false};
    memory_transport_sender out(hub);
    std::optional<memory_transport_receiver<>> home;
    home.emplace(hub);
    home->connect([&](const std::string_view&, const peer_address&) { received.fetch_add(1, std::memory_order_relaxed); });
    ASSERT_TRUE(home->open() && out.open());
    std::uint64_t sent = 0;
    std::thread sender([&] {
        while (!stop.load(std::memory_order_relaxed))
            sent += out.broadcast("tick") ? 1 : 0;
    });
    // The receiver moves from object to object while the sender runs
    for (int i = 0; i != 200; ++i) {
        memory_transport_receiver<> away = std::move(*home);
        home.emplace(std::move(away));
    }
    while (received.load() < 1000)
        std::this_thread::yield();
    stop = true;
    sender.join();
    EXPECT_EQ(received.load(), sent) << "nothing was lost or doubled across the moves";
    EXPECT_EQ(home->statistics().messages, sent);
}

TEST(MemoryTransportOwnership, DestructionInEveryOrderReleasesEverything)
{
    // The hub's handle first
    {
        auto hub = std::make_unique<memory_transport<>>();
        memory_transport_sender out(*hub);
        memory_transport_receiver in(*hub);
        int n = 0;
        in.connect([&](const std::string_view&, const peer_address&) { ++n; });
        ASSERT_TRUE(in.open() && out.open());
        hub.reset();
        EXPECT_TRUE(out.broadcast("the hub's state outlives its handle"));
        EXPECT_EQ(n, 1);
    }
    // The ends first; the sender before the receiver, and the receiver before the sender
    for (const bool sender_first : {true, false}) {
        memory_transport<> hub;
        auto out = std::make_unique<memory_transport_sender<>>(hub);
        auto in = std::make_unique<memory_transport_receiver<>>(hub);
        std::vector<kind> sender_told, receiver_told;
        auto counted = std::make_shared<int>(0);
        transport_subscription slot = in->connect([counted](const std::string_view&, const peer_address&) { ++*counted; });
        transport_subscription events = out->connect_events([&](const transport_event& e) { sender_told.push_back(e.kind); });
        in->connect_events([&](const transport_event& e) { receiver_told.push_back(e.kind); });
        ASSERT_TRUE(in->open() && out->open());
        EXPECT_TRUE(out->broadcast("m"));
        EXPECT_EQ(counted.use_count(), 2) << "the slot holds what it captured";
        if (sender_first) {
            out.reset();
            EXPECT_EQ(receiver_told.back(), kind::peer_left);
            EXPECT_EQ(hub.senders(), 0u);
            EXPECT_EQ(hub.receivers(), 1u);
            in.reset();
        } else {
            in.reset();
            EXPECT_EQ(sender_told.back(), kind::peer_left);
            EXPECT_EQ(hub.receivers(), 0u);
            EXPECT_FALSE(out->broadcast("nobody"));
            out.reset();
        }
        EXPECT_EQ(hub.senders(), 0u);
        EXPECT_EQ(hub.receivers(), 0u);
        EXPECT_EQ(counted.use_count(), 1) << "the destroyed receiver destroyed its slots";
        EXPECT_FALSE(slot.connected()) << "a subscription that outlives its end is not connected";
        EXPECT_FALSE(events.connected());
        slot.disconnect();     // and disconnecting it is harmless
        events.disconnect();
        EXPECT_EQ(std::count(receiver_told.begin(), receiver_told.end(), kind::closed), 1);
        EXPECT_EQ(std::count(sender_told.begin(), sender_told.end(), kind::closed), 1);
    }
    // An end destroyed from inside its own slot
    {
        memory_transport<> hub;
        memory_transport_sender out(hub);
        auto in = std::make_unique<memory_transport_receiver<>>(hub);
        int n = 0;
        in->connect([&](const std::string_view&, const peer_address&) {
            ++n;
            in.reset();
        });
        ASSERT_TRUE(in->open() && out.open());
        EXPECT_TRUE(out.broadcast("last"));
        EXPECT_FALSE(out.broadcast("nobody"));
        EXPECT_EQ(n, 1);
        EXPECT_EQ(hub.receivers(), 0u);
    }
}

TEST(MemoryTransportThreads, ManySendersAndReceiversAtOnceLoseNothing)
{
    memory_transport<std::string> hub;
    hub.record_limit(0);
    constexpr int senders = 4;
    constexpr int each = 2000;
    std::atomic<std::uint64_t> handled{0};
    std::atomic<std::uint64_t> slotted{0};
    auto a = make_memory_transport_receiver(hub, [&](const std::string&, const peer_address&) { handled.fetch_add(1); });
    memory_transport_receiver<std::string> b(hub);
    b.connect([&](const std::string&, const peer_address&) { slotted.fetch_add(1); });
    ASSERT_TRUE(a.open() && b.open());
    std::atomic<bool> stop{false};
    std::thread watcher([&] {
        while (!stop.load()) {   // asking never stops the transport, and connecting is safe from any thread
            static_cast<void>(a.statistics());
            static_cast<void>(b.peers());
            transport_subscription s = b.connect([](const std::string&, const peer_address&) {});
            s.disconnect();
        }
    });
    std::vector<std::thread> threads;
    for (int t = 0; t != senders; ++t) {
        threads.emplace_back([&hub] {
            memory_transport_sender<std::string> out(hub);
            EXPECT_TRUE(out.open());
            for (int i = 0; i != each; ++i)
                EXPECT_TRUE(out.broadcast("payload"));
            EXPECT_TRUE(out.ping());
            EXPECT_EQ(out.statistics().messages, static_cast<std::uint64_t>(each));
        });
    }
    for (std::thread& t : threads)
        t.join();
    stop = true;
    watcher.join();
    EXPECT_EQ(handled.load(), static_cast<std::uint64_t>(senders * each));
    EXPECT_EQ(slotted.load(), static_cast<std::uint64_t>(senders * each));
    EXPECT_EQ(a.statistics().messages, static_cast<std::uint64_t>(senders * each));
    EXPECT_EQ(a.statistics().pings, static_cast<std::uint64_t>(senders));
    EXPECT_EQ(hub.senders(), 0u);
}

} // namespace
