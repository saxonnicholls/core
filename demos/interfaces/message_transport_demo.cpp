//
//  message_transport_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/interfaces/message_transport.hpp>: a transport chosen at run time and used through the
//  interface, a model seen through an adapter, and the value wrappers. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/interfaces/message_transport.hpp>
#include <snicholls/core/interfaces/message_transport_reference.hpp>

#include <cstdio>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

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
//! [virtual]
// The program holds its transport by pointer and never learns what it is
std::unique_ptr<transport_sender<std::string_view>> make_sender(memory_transport<>& hub)
{
    return std::make_unique<transport_sender_adapter<memory_transport_sender<>>>(hub);   // UDP, TCP, ... in a real program
}

bool publish(transport_sender<std::string_view>& out, std::string_view quote)
{
    return out.broadcast(quote);
}
//! [virtual]

// Code over the concept takes the wrapper too
template <transport_receiver_like<std::string_view> In>
transport_subscription listen(In& in, std::string& into)
{
    return in.connect([&into](const std::string_view& m, const peer_address&) { into = m; });
}
} // namespace

int main()
{
    std::printf("snicholls-core interfaces/message_transport.hpp demo\n");
    memory_transport<> hub;
    std::string got;
    int events = 0;

    const std::unique_ptr<transport_sender<std::string_view>> out = make_sender(hub);
    transport_receiver_adapter<memory_transport_receiver<>> adapter(hub);
    transport_receiver<std::string_view>& in = adapter;
    transport_subscription slot = in.connect([&](const std::string_view& m, const peer_address&) { got = m; });
    transport_subscription told = out->connect_events([&](const transport_event&) { ++events; });
    check(in.open() && out->open(), "both ends open through the interface");
    check(publish(*out, "BHP 45.10 45.12") && got == "BHP 45.10 45.12", "a broadcast through the interface arrives");
    check(out->send("to one", adapter.implementation().address()) && got == "to one", "send to the address peers() gives");
    check(out->ping() && out->peers().at(0).round_trip.count() > 0 && in.peers().size() == 1, "a ping is answered: both ends see each other");
    check(out->statistics().messages == 2 && in.statistics().messages == 2 && out->error().empty() && in.error().empty(), "statistics and error");
    in.connect_events([](const transport_event&) {}).disconnect();
    slot.disconnect();
    in.close();
    out->close();
    check(!publish(*out, "closed") && events == 5, "closed; the sender was told opened, peer_joined, pong, peer_left and closed");
    told.disconnect();

    // A model the program already has, seen through the interface: the adapter is a view when Impl is a reference
    memory_transport_sender<> model(hub);
    transport_sender_adapter<memory_transport_sender<>&> view(model);
    check(&view.implementation() == &model && view.open() && model.statistics().opened == view.statistics().opened, "an adapter over a reference is a view");
    view.close();

    // The interface as a value that models the concept: made in place, from a model, or from a pointer
    auto any_out = any_transport_sender<std::string_view>::make<memory_transport_sender<>>(hub);
    auto any_in = any_transport_receiver<std::string_view>::of(memory_transport_receiver<>(hub));
    any_transport_receiver<std::string_view> from_pointer(std::make_unique<transport_receiver_adapter<memory_transport_receiver<>>>(hub));
    any_transport_receiver<std::string_view> made = any_transport_receiver<std::string_view>::make<memory_transport_receiver<>>(hub);
    any_transport_sender<std::string_view> from_model = any_transport_sender<std::string_view>::of(memory_transport_sender<>(hub));
    const any_transport_sender<std::string_view> empty;
    transport_subscription heard = listen(any_in, got);
    check(any_in.open() && any_out.open() && from_pointer.open() && made.open() && from_model.open(), "the wrappers open");
    check(any_out.broadcast("through a value") && got == "through a value", "a wrapper is a sender and a receiver like any other");
    check(any_out.send("one", any_in.peers().at(0).address) == false, "a sender is not a receiver's address to send to");
    check(any_out.send("one", any_out.peers().at(0).address) && got == "one" && any_out.ping(), "send and ping through the wrapper");
    check(static_cast<bool>(any_out) && !static_cast<bool>(empty) && any_out.get().statistics().messages == 2 &&
              any_in.get().statistics().messages == 2 && any_out.statistics().pongs == 3 && any_in.statistics().pings == 1,
          "operator bool, get() and statistics");
    check(any_out.error().empty() && any_in.error().empty() && any_out.connect_events([](const transport_event&) {}).connected() &&
              any_in.connect_events([](const transport_event&) {}).connected(),
          "error and connect_events");
    any_transport_sender<std::string_view> moved = std::move(any_out);
    check(moved.broadcast("after a move") && got == "after a move", "moved while open, and still sending");
    heard.disconnect();
    any_in.close();
    from_pointer.close();
    made.close();
    from_model.close();
    moved.close();
    check(hub.senders() == 0 && hub.receivers() == 0, "everything closed");
    return failures == 0 ? 0 : 1;
}
