//
//  message_transport_reference_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/interfaces/message_transport_reference.hpp>: a hub with a sender and two receivers, the
//  handler with no type erasure, heartbeats, the record and each fault, and ends that move. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/interfaces/message_transport_reference.hpp>
#include <snicholls/core/meta/enums.hpp>
#include <snicholls/core/overloaded.hpp>

#include <chrono>
#include <cstdio>
#include <string>
#include <string_view>
#include <utility>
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

int main()
{
    std::printf("snicholls-core interfaces/message_transport_reference.hpp demo\n");
    {
        //! [reference]
        memory_transport<> hub;                       // what joins the ends; std::string_view messages
        memory_transport_sender out(hub);
        memory_transport_receiver desk(hub);
        memory_transport_receiver risk(hub);

        std::vector<std::string> at_desk, at_risk;
        transport_subscription slot = desk.connect([&](const std::string_view& m, const peer_address&) { at_desk.emplace_back(m); });
        risk.connect([&](const std::string_view& m, const peer_address&) { at_risk.emplace_back(m); });
        desk.open();
        risk.open();
        out.open();

        out.broadcast("BHP 45.10 45.12");             // to everyone, delivered before this returns
        out.send("fill 100 BHP", desk.address());     // to one
        //! [reference]
        check(at_desk == std::vector<std::string>{"BHP 45.10 45.12", "fill 100 BHP"}, "the desk heard the quote and its fill");
        check(at_risk == std::vector<std::string>{"BHP 45.10 45.12"}, "risk heard the quote alone");
        check(hub.senders() == 1 && hub.receivers() == 2 && desk.address() == peer_address::local(2), "ends are local:n on the hub");
        check(out.statistics().messages == 2 && out.statistics().connections == 2 && desk.statistics().bytes == 27, "the totals");
        check(out.peers().size() == 2 && out.peers()[0].messages == 2 && desk.peers().at(0).address == out.address(), "the peers");
        check(out.error().empty() && desk.error().empty(), "nothing failed to open");
        check(slot.connected(), "a slot stays connected until it is disconnected");
        slot.disconnect();
        out.broadcast("unheard at the desk");
        check(at_desk.size() == 2 && at_risk.size() == 2, "a disconnected slot is not called again");

        // Heartbeats: asked and answered at once; a receiver can be told to go silent
        int pongs = 0;
        transport_subscription events = out.connect_events([&](const transport_event& e) { pongs += e.kind == transport_event_kind::pong ? 1 : 0; });
        hub.round_trip(250us);
        risk.answer_pings(false);
        const bool asked = out.ping();
        check(asked && pongs == 1 && out.statistics().pings == 1 && out.statistics().pongs == 1, "one of two peers answered the ping");
        check(out.peers()[0].round_trip == 250us && out.peers()[1].round_trip == 0ns && risk.statistics().pings == 1, "the silent peer has no round trip");
        events.disconnect();
        desk.close();
        risk.close();
        out.close();
        check(!out.broadcast("closed") && !out.ping() && hub.receivers() == 0, "closed ends send and receive nothing");
    }
    {
        //! [handler]
        memory_transport<> hub;
        memory_transport_sender out(hub);
        int quotes = 0;
        std::vector<std::string> happened;
        // The handler's type is deduced and it is called directly: no std::function on the delivery path.
        // With overloaded, one handler takes the messages and the events.
        memory_transport_receiver in(hub, overloaded{[&](const std::string_view&, const peer_address&) { ++quotes; },
                                                     [&](const transport_event& e) { happened.emplace_back(enum_name(e.kind)); }});
        in.open();
        out.open();
        out.broadcast("BHP 45.10 45.12");
        out.ping();
        in.close();
        //! [handler]
        check(quotes == 1, "the handler was called with the message");
        check(happened == std::vector<std::string>{"opened", "peer_joined", "ping", "closed"}, "and with each event");

        // The same through the helper, with a handler that keeps its own state and takes no events
        struct counting {
            int n = 0;
            void operator()(const std::string_view&, const peer_address&) { ++n; }
        };
        auto counted = make_memory_transport_receiver(hub, counting{});
        memory_transport_receiver<std::string_view, counting> moved = std::move(counted);   // ends move, open or closed
        moved.open();
        out.broadcast("one");
        const bool injected = moved.inject("two", peer_address::ipv4(10, 0, 0, 5, 31337));   // as though it had arrived
        check(injected && moved.handler().n == 2 && std::as_const(moved).handler().n == 2, "a handler's state lives in its receiver, across a move");
        memory_transport_sender<> other(hub);
        other = std::move(out);   // move assignment closes what was there and takes the open end over
        check(other.broadcast("after the move") && moved.handler().n == 3, "a moved sender still sends");
    }
    {
        //! [faults]
        memory_transport<> hub;
        memory_transport_sender out(hub);
        std::vector<std::string> got;
        memory_transport_receiver in(hub, [&](const std::string_view& m, const peer_address&) { got.emplace_back(m); });
        in.open();
        out.open();

        hub.drop_every(3);                            // every third message is lost
        for (const char* m : {"1", "2", "3", "4"})
            out.broadcast(m);                         // got: 1 2 4
        hub.drop_every(0);
        hub.duplicate_every(2);                       // every second message arrives twice
        out.broadcast("5");
        out.broadcast("6");                           // got: ... 5 6 6
        hub.duplicate_every(0);
        hub.reorder(true);                            // adjacent messages swap
        out.broadcast("7");
        out.broadcast("8");                           // got: ... 8 7
        out.broadcast("9");                           // held
        hub.flush();                                  // got: ... 9
        hub.reorder(false);
        const memory_transport_faults faults = hub.faults();
        const std::vector<memory_transport_record> record = hub.sent();   // everything put on the hub
        //! [faults]
        check(got == std::vector<std::string>{"1", "2", "4", "5", "6", "6", "8", "7", "9"}, "dropped, duplicated and reordered as asked");
        check(faults.dropped == 1 && faults.duplicated == 1 && faults.reordered == 1 && !faults.holding, "and counted");
        check(record.size() == 9 && record[2].bytes == "3" && record[2].dropped && record[5].duplicated && record[0].from == out.address() &&
                  !record[0].to.valid(),
              "the record has all nine, the lost one among them");
        check(hub.sent_count() == 9 && hub.record_limit() == 256, "the record is bounded");
        hub.record_limit(2);
        check(hub.sent().size() == 2 && hub.sent()[1].bytes == "9", "a smaller limit keeps the newest");
        hub.clear_sent();
        check(hub.sent().empty(), "and it can be cleared");

        hub.refuse_open("no route to host");
        memory_transport_sender late(hub);
        const bool opened = late.open();
        check(!opened && late.error() == "no route to host", "a refused open says why");
        hub.refuse_open("");
        check(late.open() && late.error().empty(), "and opens once the hub allows it");
    }
    return failures == 0 ? 0 : 1;
}
