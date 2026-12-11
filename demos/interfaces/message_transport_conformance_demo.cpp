//
//  message_transport_conformance_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/interfaces/message_transport_conformance.hpp>: the kit run on the reference, as a model and
//  through the interface, and on a transport that loses messages. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/interfaces/message_transport.hpp>
#include <snicholls/core/interfaces/message_transport_conformance.hpp>
#include <snicholls/core/interfaces/message_transport_reference.hpp>

#include <chrono>
#include <cstdio>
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

int main()
{
    std::printf("snicholls-core interfaces/message_transport_conformance.hpp demo\n");
    //! [kit]
    memory_transport<> hub;
    memory_transport_sender out(hub);
    memory_transport_receiver in(hub);
    in.open();
    out.open();
    // Open and joined: the kit does the rest, and closes both. A library with threads passes a pause that sleeps:
    //     check_message_transport(out, in, 5s, [](std::chrono::milliseconds d) { std::this_thread::sleep_for(d); });
    const std::vector<std::string> failures_found = check_message_transport(out, in);
    for (const std::string& failure : failures_found)
        std::printf("    %s\n", failure.c_str());   // none: the pair keeps the contract
    //! [kit]
    check(failures_found.empty(), "the reference passes, with the default patience and pause");
    check(hub.senders() == 0 && hub.receivers() == 0, "the kit closed both ends");

    // The same pair behind the virtual interface; the reference is synchronous, so a pause that returns at once will do
    const auto no_wait = [](std::chrono::milliseconds) {};
    transport_sender_adapter<memory_transport_sender<>> virtual_out(hub);
    transport_receiver_adapter<memory_transport_receiver<>> virtual_in(hub);
    transport_sender<std::string_view>& sender = virtual_out;
    transport_receiver<std::string_view>& receiver = virtual_in;
    receiver.open();
    sender.open();
    check(check_message_transport(sender, receiver, 1s, no_wait).empty(), "and through the interface");

    // A transport that breaks the contract is told what it broke
    memory_transport_sender lossy_out(hub);
    memory_transport_receiver lossy_in(hub);
    lossy_in.open();
    lossy_out.open();
    hub.drop_every(10);
    const std::vector<std::string> lossy = check_message_transport(lossy_out, lossy_in, 10ms, no_wait);
    for (const std::string& failure : lossy)
        std::printf("    lossy: %s\n", failure.c_str());
    check(!lossy.empty(), "a hub that drops every tenth message fails the kit");

    const auto before = std::chrono::steady_clock::now();
    transport_spin_pause{}(2ms);
    check(std::chrono::steady_clock::now() - before >= 2ms, "the default pause lets the time pass without sleeping");
    return failures == 0 ? 0 : 1;
}
