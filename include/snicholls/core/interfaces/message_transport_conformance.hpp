//
//  message_transport_conformance.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::check_message_transport`: the kit every message transport runs through.
/// \ingroup core
///
/// **Overview.** Give it a sender and a receiver that are open and joined to each other, on a path that loses
/// nothing (loopback, or the reference with its faults off), with no other end attached. It checks what
/// `concepts/message_transport.hpp` promises and returns the failures as text: empty is a pass. It works on either
/// form: a model, or an interface through `any_transport_sender` and `any_transport_receiver` (or a reference to the
/// interface itself). It closes both ends.
///
/// \snippet interfaces/message_transport_conformance_demo.cpp kit
///
/// The checks:
/// - messages arrive whole, byte for byte, in order, an empty one and one of every byte value among them;
/// - each slot is told who sent it, and a second slot gets every message the first did;
/// - a slot that disconnects is not called again;
/// - the totals and the peers of both ends agree with what was sent, `last` moves when messages do,
///   `seconds_since_last()` is between 0 and `seconds_open()`, and `rate_since()` is positive;
/// - a message sent to one peer, named as `peers()` names it, arrives;
/// - a heartbeat: `ping()` is `true`; within the patience the sender's peer has a round trip above zero and a later
///   `last_seen`, the receiver's peer for the sender has a later `last_seen`, `pings` and `pongs` moved on both ends
///   and `messages` did not, `last_heard` moved on both, the receiver was told `ping` and the sender `pong`, and no
///   message slot was called;
/// - a closed end sends and delivers nothing, and `ping()` is then `false`;
/// - `closed` is delivered exactly once for each end, however many times it is closed, and an event slot that
///   disconnects is not called again.
///
/// `opened` is not checked: the kit is given ends that are already open.
///
/// **Waiting.** A real transport delivers on another thread, so the kit waits: up to `patience` for each thing it
/// expects, and short fixed pauses to see that something does *not* happen. Core starts no thread and never sleeps,
/// so *how* to pause is the caller's: a library with threads passes
/// `[](std::chrono::milliseconds d) { std::this_thread::sleep_for(d); }`. The default, `transport_spin_pause`, reads
/// the steady clock until the time has passed: correct everywhere, and it keeps one core busy for about a fifth of a
/// second a run. For a synchronous transport such as the reference, a pause that returns at once is enough.
///
/// **Relationships.** `concepts/message_transport.hpp`, `interfaces/message_transport.hpp`; run on the reference in
/// every form by `tests/interfaces/message_transport_test.cpp`; `function_ref.hpp` (the pause). Group: \ref core.
///
/// **Implementations / variants.** One function.
///
/// **Guarantees.** Both ends are closed on return, and every slot the kit connected is disconnected. The kit's slots
/// are safe to call from any thread.
///
/// **Errors.** Failures are data: each is one sentence saying what did not hold. An exception from the transport
/// propagates.
///
/// **Performance.** Not benchmarked: a test kit. A passing run sends 68 messages and takes about 0.2 s of pauses
/// with the default pause.
///
/// **Tests and demos.** `tests/interfaces/message_transport_conformance_test.cpp` (the kit catches broken
/// transports), `demos/interfaces/message_transport_conformance_demo.cpp`.
///
/// **Dependencies.** `<chrono>`, `<cstddef>`, `<cstdint>`, `<memory>`, `<mutex>`, `<string>`, `<vector>`,
/// `concepts/message_transport.hpp`, `function_ref.hpp`.
///
/// **Known issues.** The check that every peer of the receiver has messages assumes every sender joined to it has
/// sent: run the kit on a pair with nothing else attached. "Not called again" and "exactly once" are observed over a
/// pause, not proven.
///
/// **Status.** New in 0.30.0. Experimental, with the contract.

#ifndef snicholls_core_interfaces_message_transport_conformance_hpp
#define snicholls_core_interfaces_message_transport_conformance_hpp

#include <snicholls/core/concepts/message_transport.hpp>
#include <snicholls/core/function_ref.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace snicholls {

    /// \brief The kit's default pause: reads the steady clock until the time has passed. No thread, no sleep.
    /// \ingroup core
    struct transport_spin_pause {
        /// \brief Returns once `d` has passed.
        /// \param d How long.
        void operator()(std::chrono::milliseconds d) const noexcept
        {
            const auto until = std::chrono::steady_clock::now() + d;
            while (std::chrono::steady_clock::now() < until) {
            }
        }
    };

    /// \brief Checks a sender and a receiver, open and joined to each other, against the message transport contract.
    /// \ingroup core
    /// \tparam Sender   A `transport_sender_like<S>`.
    /// \tparam Receiver A `transport_receiver_like<S>`.
    /// \tparam S        The message type; the sender's `message_type` unless given.
    /// \param sender   The sender, open; closed on return.
    /// \param receiver The receiver, open and reached by the sender's broadcasts; closed on return.
    /// \param patience How long to wait for each thing that must happen.
    /// \param pause    How to let time pass: called with the time to wait. Only called during this call.
    /// \return Every failed expectation, as text; empty when the pair keeps the contract.
    template <typename Sender, typename Receiver, typename S = typename Sender::message_type>
        requires transport_sender_like<Sender, S> && transport_receiver_like<Receiver, S>
    std::vector<std::string> check_message_transport(Sender& sender, Receiver& receiver,
                                                     std::chrono::milliseconds patience = std::chrono::milliseconds(5000),
                                                     function_ref<void(std::chrono::milliseconds)> pause = transport_spin_pause{})
    {
        using clock = std::chrono::steady_clock;
        using std::chrono::milliseconds;
        std::vector<std::string> failures;

        struct heard {
            std::mutex m;
            std::vector<std::string> messages;
            std::vector<peer_address> from;
        };
        struct told {
            std::mutex m;
            std::vector<transport_event_kind> kinds;
        };
        auto first = std::make_shared<heard>();
        auto second = std::make_shared<heard>();
        const auto listen = [](std::shared_ptr<heard> h) {
            return [h](const S& message, const peer_address& from) {
                const std::lock_guard<std::mutex> lock(h->m);
                h->messages.push_back(from_bytes_view<std::string>(as_bytes_view(message)));
                h->from.push_back(from);
            };
        };
        const auto count = [](heard& h) {
            const std::lock_guard<std::mutex> lock(h.m);
            return h.messages.size();
        };
        const auto wait_for = [&](heard& h, std::size_t n) {
            const auto until = clock::now() + patience;
            while (count(h) < n && clock::now() < until)
                pause(milliseconds(1));
            return count(h) >= n;
        };
        const auto note = [](std::shared_ptr<told> t) {
            return [t](const transport_event& event) {
                const std::lock_guard<std::mutex> lock(t->m);
                t->kinds.push_back(event.kind);
            };
        };
        const auto seen = [](told& t, transport_event_kind kind) {
            const std::lock_guard<std::mutex> lock(t.m);
            std::size_t n = 0;
            for (const transport_event_kind k : t.kinds)
                n += k == kind ? 1 : 0;
            return n;
        };
        const auto seen_any = [](told& t) {
            const std::lock_guard<std::mutex> lock(t.m);
            return t.kinds.size();
        };
        const auto as_message = [](const std::string& bytes) { return from_bytes_view<S>(as_bytes_view(bytes)); };

        transport_subscription one = receiver.connect(listen(first));
        transport_subscription two = receiver.connect(listen(second));
        auto sender_told = std::make_shared<told>();
        auto receiver_told = std::make_shared<told>();
        auto sender_gone = std::make_shared<told>();
        auto receiver_gone = std::make_shared<told>();
        transport_subscription sender_events = sender.connect_events(note(sender_told));
        transport_subscription receiver_events = receiver.connect_events(note(receiver_told));
        transport_subscription sender_events_gone = sender.connect_events(note(sender_gone));
        transport_subscription receiver_events_gone = receiver.connect_events(note(receiver_gone));
        if (!one.connected() || !sender_events.connected() || !receiver_events.connected())
            failures.push_back("a subscription just handed back by connect or connect_events is not connected()");

        // Until the two ends have found each other a broadcast may reach nobody: that is not a failure
        const std::string hello = "hello";
        {
            const auto until = clock::now() + patience;
            while (count(*first) == 0 && clock::now() < until) {
                sender.broadcast(as_message(hello));
                pause(milliseconds(10));
            }
            if (count(*first) == 0) {
                failures.push_back("nothing broadcast by the sender reached the receiver: " + std::string(sender.error()) +
                                   " " + std::string(receiver.error()));
                sender.close();
                receiver.close();
                return failures;
            }
        }
        // Let the hellos still on their way arrive, then start counting from here
        for (std::size_t had = 0, quiet = 0; quiet < 10;) {
            pause(milliseconds(5));
            const std::size_t now = count(*first);
            quiet = now == had ? quiet + 1 : 0;
            had = now;
        }
        const std::size_t before = count(*first);
        // A message already on its way when the kit began may have reached the first slot before the second was
        // connected: the second is compared with the first from here on, not from the beginning
        const std::size_t second_before = count(*second);
        const std::size_t lead = before - (second_before < before ? second_before : before);
        const transport_statistics sent_before = sender.statistics();
        const transport_statistics got_before = receiver.statistics();
        if (sent_before.last < sent_before.opened || got_before.last < got_before.opened)
            failures.push_back("statistics().last is before statistics().opened");
        if (got_before.connections == 0)
            failures.push_back("the receiver has received messages and reports no connections");

        std::vector<std::string> wanted;
        wanted.emplace_back();                                   // an empty message is a message
        wanted.emplace_back(1, 'x');
        std::string every;
        for (int b = 0; b != 256; ++b)
            every.push_back(static_cast<char>(b));               // every byte value, the zero byte among them
        wanted.push_back(every);
        for (int i = 0; i != 61; ++i)
            wanted.push_back("message " + std::to_string(i) +
                             std::string(static_cast<std::size_t>(i * 13 % 700), static_cast<char>('a' + i % 26)));
        std::uint64_t bytes = 0;
        for (const std::string& m : wanted) {
            bytes += m.size();
            if (!sender.broadcast(as_message(m)))
                failures.push_back("broadcast returned false for a message of " + std::to_string(m.size()) + " bytes");
        }
        if (!wait_for(*first, before + wanted.size())) {
            failures.push_back(std::to_string(count(*first) - before) + " of " + std::to_string(wanted.size()) +
                               " messages arrived");
        } else {
            const std::lock_guard<std::mutex> lock(first->m);
            for (std::size_t i = 0; i != wanted.size(); ++i) {
                if (first->messages[before + i] != wanted[i]) {
                    failures.push_back("message " + std::to_string(i) + " did not arrive as it was sent, or not in order (" +
                                       std::to_string(first->messages[before + i].size()) + " bytes for " +
                                       std::to_string(wanted[i].size()) + ")");
                    break;
                }
                if (!first->from[before + i].valid()) {
                    failures.push_back("a slot was called without the sender's address");
                    break;
                }
            }
        }
        if (!wait_for(*second, second_before + wanted.size()))
            failures.push_back("a second slot did not get every message the first did");

        const transport_statistics sent = sender.statistics();
        const transport_statistics got = receiver.statistics();
        if (sent.messages - sent_before.messages != wanted.size() || sent.bytes - sent_before.bytes != bytes)
            failures.push_back("the sender's totals moved by " + std::to_string(sent.messages - sent_before.messages) +
                               " messages and " + std::to_string(sent.bytes - sent_before.bytes) + " bytes for " +
                               std::to_string(wanted.size()) + " and " + std::to_string(bytes));
        if (got.messages - got_before.messages != wanted.size() || got.bytes - got_before.bytes != bytes)
            failures.push_back("the receiver's totals moved by " + std::to_string(got.messages - got_before.messages) +
                               " messages and " + std::to_string(got.bytes - got_before.bytes) + " bytes for " +
                               std::to_string(wanted.size()) + " and " + std::to_string(bytes));
        if (sent.connections == 0)
            failures.push_back("the sender has peers it broadcasts to and reports no connections");
        if (got.last <= got_before.last || sent.last <= sent_before.last)
            failures.push_back("statistics().last did not move when messages did");
        if (got.seconds_since_last() < 0 || got.seconds_since_last() > got.seconds_open())
            failures.push_back("seconds_since_last() is not between 0 and seconds_open()");
        const transport_rates rates = got.rate_since(got_before);
        if (rates.messages_per_second <= 0 || rates.megabytes_per_second <= 0 || rates.events_per_second() <= 0)
            failures.push_back("rate_since() over an interval with messages in it is not positive");

        const std::vector<transport_peer> heard_from = receiver.peers();
        if (heard_from.empty())
            failures.push_back("the receiver has received messages and peers() is empty");
        peer_address sender_address;   // as the receiver's slots were given it
        {
            const std::lock_guard<std::mutex> lock(first->m);
            sender_address = first->from.back();
            bool known = false;
            for (const transport_peer& p : heard_from)
                known = known || p.address == sender_address;
            if (!heard_from.empty() && !known)
                failures.push_back("peers() of the receiver does not have the address its slots were given");
        }
        for (const transport_peer& p : heard_from)
            if (p.messages == 0 || p.last_seen == clock::time_point{})
                failures.push_back("a peer of the receiver has no messages or no last_seen");

        // To one peer
        const std::vector<transport_peer> sent_to = sender.peers();
        if (sent_to.empty()) {
            failures.push_back("the sender has broadcast to someone and peers() is empty");
        } else {
            const std::size_t had = count(*first);
            const std::string direct = "to one peer";
            if (!sender.send(as_message(direct), sent_to.front().address))
                failures.push_back("send to an address from peers() returned false");
            else if (!wait_for(*first, had + 1))
                failures.push_back("a message sent to an address from peers() did not arrive");
            else {
                const std::lock_guard<std::mutex> lock(first->m);
                if (first->messages.back() != direct)
                    failures.push_back("a message sent to one peer did not arrive as it was sent");
            }
        }

        // An event slot that has disconnected is not called again: everything from here on would reach it
        sender_events_gone.disconnect();
        receiver_events_gone.disconnect();
        sender_events_gone.disconnect();   // twice is once
        if (sender_events_gone.connected() || receiver_events_gone.connected())
            failures.push_back("a subscription is connected() after disconnect()");
        const std::size_t sender_gone_had = seen_any(*sender_gone);
        const std::size_t receiver_gone_had = seen_any(*receiver_gone);

        // A heartbeat: asked, answered, seen by both sides, and no message
        {
            wait_for(*second, count(*first) - lead);
            pause(milliseconds(2));   // so that "later" is later on any clock
            const transport_statistics asked_before = sender.statistics();
            const transport_statistics answered_before = receiver.statistics();
            const std::vector<transport_peer> sender_peers_before = sender.peers();
            const std::vector<transport_peer> receiver_peers_before = receiver.peers();
            const std::size_t first_had = count(*first);
            const std::size_t second_had = count(*second);
            const auto seen_before = [](const std::vector<transport_peer>& peers, const peer_address& address) {
                for (const transport_peer& p : peers)
                    if (p.address == address)
                        return p.last_seen;
                return clock::time_point{};
            };
            const auto answered = [&] {
                for (const transport_peer& p : sender.peers())
                    if (p.round_trip.count() > 0 && p.last_seen > seen_before(sender_peers_before, p.address))
                        return true;
                return false;
            };
            const auto receiver_saw = [&] {
                for (const transport_peer& p : receiver.peers())
                    if (p.address == sender_address && p.last_seen > seen_before(receiver_peers_before, p.address))
                        return true;
                return false;
            };
            if (!sender.ping()) {
                failures.push_back("ping returned false with a receiver joined");
            } else {
                const auto until = clock::now() + patience;
                const auto settled = [&] {
                    const transport_statistics s = sender.statistics();
                    const transport_statistics r = receiver.statistics();
                    return answered() && receiver_saw() && s.pongs > asked_before.pongs && r.pongs > answered_before.pongs &&
                           r.pings > answered_before.pings && seen(*receiver_told, transport_event_kind::ping) != 0 &&
                           seen(*sender_told, transport_event_kind::pong) != 0;
                };
                while (!settled() && clock::now() < until)
                    pause(milliseconds(1));
                const transport_statistics asked = sender.statistics();
                const transport_statistics answering = receiver.statistics();
                if (!answered())
                    failures.push_back("after an answered ping no peer of the sender has a round_trip above zero and a later last_seen");
                if (!receiver_saw())
                    failures.push_back("after a ping the receiver's peer for the sender has no later last_seen");
                if (asked.pings <= asked_before.pings || asked.pongs <= asked_before.pongs)
                    failures.push_back("the sender's pings and pongs did not both move for an answered ping");
                if (answering.pings <= answered_before.pings || answering.pongs <= answered_before.pongs)
                    failures.push_back("the receiver's pings and pongs did not both move for an answered ping");
                if (asked.messages != asked_before.messages || asked.bytes != asked_before.bytes ||
                    answering.messages != answered_before.messages || answering.bytes != answered_before.bytes)
                    failures.push_back("a ping or its answer was counted in messages or bytes");
                if (asked.last_heard <= asked_before.last_heard || answering.last_heard <= answered_before.last_heard)
                    failures.push_back("statistics().last_heard did not move on both ends for an answered ping");
                if (asked.seconds_since_heard() < 0 || asked.seconds_since_heard() > asked.seconds_open())
                    failures.push_back("seconds_since_heard() is not between 0 and seconds_open()");
                if (seen(*receiver_told, transport_event_kind::ping) == 0)
                    failures.push_back("the receiver was not told of the ping as an event");
                if (seen(*sender_told, transport_event_kind::pong) == 0)
                    failures.push_back("the sender was not told of the answer as a pong event");
                pause(milliseconds(20));
                if (count(*first) != first_had || count(*second) != second_had)
                    failures.push_back("a message slot was called for a heartbeat");
            }
        }

        // A slot that has disconnected is not called again
        wait_for(*second, count(*first) - lead);
        two.disconnect();
        if (two.connected())
            failures.push_back("a message subscription is connected() after disconnect()");
        const std::size_t second_had = count(*second);
        const std::size_t first_had = count(*first);
        sender.broadcast(as_message(hello));
        if (!wait_for(*first, first_had + 1))
            failures.push_back("a message after a slot disconnected did not reach the slot still connected");
        if (count(*second) != second_had)
            failures.push_back("a slot was called after it disconnected");

        // Closed ends
        const auto closed_once = [&](told& t, const char* which) {
            const auto until = clock::now() + patience;
            while (seen(t, transport_event_kind::closed) == 0 && clock::now() < until)
                pause(milliseconds(1));
            pause(milliseconds(20));
            const std::size_t n = seen(t, transport_event_kind::closed);
            if (n != 1)
                failures.push_back(std::string("closed was delivered ") + std::to_string(n) + " times to the " + which +
                                   " for close() called twice: it is delivered exactly once");
        };
        receiver.close();
        const std::size_t closed_at = count(*first);
        sender.broadcast(as_message(hello));
        pause(milliseconds(50));
        if (count(*first) != closed_at)
            failures.push_back("a slot was called after the receiver's close() returned");
        receiver.close();
        closed_once(*receiver_told, "receiver");
        sender.close();
        if (sender.broadcast(as_message(hello)))
            failures.push_back("broadcast returned true after close()");
        if (!sent_to.empty() && sender.send(as_message(hello), sent_to.front().address))
            failures.push_back("send returned true after close()");
        if (sender.ping())
            failures.push_back("ping returned true after close()");
        sender.close();
        closed_once(*sender_told, "sender");
        if (seen_any(*sender_gone) != sender_gone_had || seen_any(*receiver_gone) != receiver_gone_had)
            failures.push_back("an event slot was called after it disconnected");
        one.disconnect();
        sender_events.disconnect();
        receiver_events.disconnect();
        return failures;
    }

} // namespace snicholls

#endif // snicholls_core_interfaces_message_transport_conformance_hpp
