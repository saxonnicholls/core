//
//  message_transport_typed_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/interfaces/message_transport_typed.hpp>: quotes, not bytes, over the in-memory transport by
//  the raw codec: with slots, and with a typed handler and no type erasure. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/interfaces/message_transport_reference.hpp>
#include <snicholls/core/interfaces/message_transport_typed.hpp>
#include <snicholls/core/interfaces/value_codec_reference.hpp>
#include <snicholls/core/meta/enums.hpp>
#include <snicholls/core/overloaded.hpp>

#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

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

namespace {
struct quote {
    std::uint64_t sequence;
    std::uint32_t instrument;
    std::uint32_t lots;
    double bid;
    double ask;
};
} // namespace

int main()
{
    std::printf("snicholls-core interfaces/message_transport_typed.hpp demo\n");
    {
        //! [typed]
        memory_transport<> hub;   // what carries the bytes: any transport
        typed_sender<quote, raw_value_codec, memory_transport_sender<>> out{memory_transport_sender(hub)};
        typed_receiver<quote, raw_value_codec, memory_transport_receiver<>> in{memory_transport_receiver(hub)};

        std::vector<quote> book;
        std::vector<std::string> problems;
        transport_subscription slot = in.connect([&](const quote& q, const peer_address&) { book.push_back(q); });
        transport_subscription events = in.connect_events([&](const transport_event& e) {
            if (e.kind == transport_event_kind::error)
                problems.push_back(e.detail);
        });
        in.open();
        out.open();

        out.broadcast(quote{1, 42, 10, 45.10, 45.12});                    // a quote, not bytes
        out.send(quote{2, 42, 5, 45.11, 45.12}, in.transport().address());
        out.transport().broadcast("not a quote");                         // someone else's bytes on the feed
        //! [typed]
        check(book.size() == 2 && book[0].sequence == 1 && book[1].bid == 45.11, "two quotes arrived as quotes");
        check(in.undecoded() == 1 && problems.size() == 1, "what was not a quote was counted and reported, and reached no slot");
        std::printf("    %s\n", problems.at(0).c_str());
        check(out.ping() && out.statistics().messages == 3 && in.statistics().messages == 3 && out.peers().size() == 1 && in.peers().size() == 1,
              "ping, statistics and peers are the transport's");
        check(out.error().empty() && in.error().empty() && out.connect_events([](const transport_event&) {}).connected(), "and so are error and events");
        static_cast<void>(out.codec());
        static_cast<void>(in.codec());
        static_cast<void>(std::as_const(out).transport());
        static_cast<void>(std::as_const(in).transport());
        slot.disconnect();
        events.disconnect();
        typed_receiver<quote, raw_value_codec, memory_transport_receiver<>> moved = std::move(in);   // a holder: it moves, open
        int after = 0;
        moved.connect([&](const quote&, const peer_address&) { ++after; });
        out.broadcast(quote{3, 42, 1, 45.12, 45.13});
        check(after == 1 && book.size() == 2, "moved while open, and the disconnected slot stayed disconnected");
        moved.close();
        out.close();
        check(!out.broadcast(quote{4, 42, 1, 0, 0}), "closed");
    }
    {
        //! [handler]
        memory_transport<> hub;
        typed_sender<quote, raw_value_codec, memory_transport_sender<>> out{memory_transport_sender(hub)};

        std::vector<quote> book;
        std::vector<std::string> happened;
        // Decoded once and handed straight to the lambda: no std::function anywhere on the way.
        // overloaded gives the same handler the transport's events, a message that does not decode among them.
        auto handler = make_typed_handler<quote>(raw_value_codec{},
                                                 overloaded{[&](const quote& q, const peer_address&) { book.push_back(q); },
                                                            [&](const transport_event& e) { happened.emplace_back(enum_name(e.kind)); }});
        const auto counter = handler;                       // a copy shares the count of undecoded messages
        memory_transport_receiver in(hub, std::move(handler));
        in.open();
        out.open();
        out.broadcast(quote{1, 42, 10, 45.10, 45.12});
        out.transport().broadcast("not a quote");
        in.close();
        //! [handler]
        check(book.size() == 1 && book[0].ask == 45.12, "the quote reached the lambda as a quote");
        check(happened == std::vector<std::string>{"opened", "peer_joined", "error", "closed"}, "the events reached the same handler");
        check(counter.undecoded() == 1 && in.handler().undecoded() == 1, "the count is readable outside the receiver");
        static_cast<void>(in.handler().function());
        static_cast<void>(in.handler().codec());

        // A handler whose function takes no events is not told them
        int values = 0;
        auto plain = make_typed_handler<quote>(raw_value_codec{}, [&](const quote&, const peer_address&) { ++values; });
        static_assert(!transport_event_handler<decltype(plain)>);
        plain(std::string_view("junk"), peer_address::local(9));
        const quote q{5, 1, 1, 1.0, 2.0};
        plain(raw_value_codec{}.view(q), peer_address::local(9));
        check(values == 1 && plain.undecoded() == 1, "a typed handler is a plain callable");
    }
    return failures == 0 ? 0 : 1;
}
