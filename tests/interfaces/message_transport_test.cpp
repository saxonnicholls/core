//
//  message_transport_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/interfaces/message_transport.hpp>: the kit passes on the reference in every form and for
//  every message type, the adapters forward every operation, and the wrappers own, move and say when they are empty.
//

#include <snicholls/core/interfaces/message_transport.hpp>
#include <snicholls/core/interfaces/message_transport_conformance.hpp>
#include <snicholls/core/interfaces/message_transport_reference.hpp>

#include <gtest/gtest.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

using namespace snicholls;
using namespace std::chrono_literals;

namespace {

static_assert(std::is_abstract_v<transport_sender<std::string_view>> && std::is_abstract_v<transport_receiver<std::string_view>>);
static_assert(std::has_virtual_destructor_v<transport_sender<std::string>> && std::has_virtual_destructor_v<transport_receiver<std::string>>);
static_assert(std::is_move_constructible_v<any_transport_sender<std::string_view>> &&
              std::is_move_assignable_v<any_transport_receiver<std::string_view>>);
static_assert(!std::is_copy_constructible_v<any_transport_sender<std::string_view>>);
static_assert(std::is_same_v<transport_receiver<std::string>::slot_type, transport_slot<std::string>>);

// The reference delivers before broadcast returns, so the kit need not wait for anything
const auto no_wait = [](std::chrono::milliseconds) {};

std::string all(const std::vector<std::string>& failures)
{
    std::string text;
    for (const std::string& f : failures)
        text += f + "\n";
    return text;
}

template <typename S>
class MessageTransportForms : public ::testing::Test {};
using message_types = ::testing::Types<std::string_view, std::string, std::span<const std::byte>, std::vector<std::uint8_t>,
                                       std::vector<std::byte>>;
TYPED_TEST_SUITE(MessageTransportForms, message_types);

TYPED_TEST(MessageTransportForms, TheKitPassesOnTheModels)
{
    using S = TypeParam;
    memory_transport<S> hub;
    memory_transport_sender<S> out(hub);
    memory_transport_receiver<S> in(hub);
    ASSERT_TRUE(in.open());
    ASSERT_TRUE(out.open());
    const auto failures = check_message_transport(out, in, 2s, no_wait);
    EXPECT_TRUE(failures.empty()) << all(failures);
}

TYPED_TEST(MessageTransportForms, TheKitPassesThroughTheInterfaces)
{
    using S = TypeParam;
    memory_transport<S> hub;
    transport_sender_adapter<memory_transport_sender<S>> out(hub);     // built in place
    transport_receiver_adapter<memory_transport_receiver<S>> in(hub);
    transport_sender<S>& sender = out;
    transport_receiver<S>& receiver = in;
    ASSERT_TRUE(receiver.open());
    ASSERT_TRUE(sender.open());
    const auto failures = check_message_transport(sender, receiver, 2s, no_wait);
    EXPECT_TRUE(failures.empty()) << all(failures);
}

TYPED_TEST(MessageTransportForms, TheKitPassesThroughTheValueWrappers)
{
    using S = TypeParam;
    memory_transport<S> hub;
    auto out = any_transport_sender<S>::template make<memory_transport_sender<S>>(hub);
    auto in = any_transport_receiver<S>::of(memory_transport_receiver<S>(hub));
    ASSERT_TRUE(in.open());
    ASSERT_TRUE(out.open());
    const auto failures = check_message_transport(out, in, 2s, no_wait);
    EXPECT_TRUE(failures.empty()) << all(failures);
}

TEST(MessageTransportInterface, TheKitPassesWithAReceiverBuiltWithADirectHandlerAndWithOneBuiltWithout)
{
    memory_transport<> hub;
    {
        std::size_t handled = 0;
        std::size_t events = 0;
        struct counting {
            std::size_t* handled;
            std::size_t* events;
            void operator()(const std::string_view&, const peer_address&) { ++*handled; }
            void operator()(const transport_event&) { ++*events; }
        };
        memory_transport_sender out(hub);
        memory_transport_receiver in(hub, counting{&handled, &events});
        ASSERT_TRUE(in.open());
        ASSERT_TRUE(out.open());
        const auto failures = check_message_transport(out, in, 2s, no_wait);
        EXPECT_TRUE(failures.empty()) << all(failures);
        EXPECT_EQ(handled, in.statistics().messages) << "the handler saw every message the slots did";
        EXPECT_GE(handled, 66u);
        EXPECT_GE(events, 4u) << "opened, peer_joined, ping, closed";
    }
    {
        memory_transport_sender out(hub);
        memory_transport_receiver in(hub);   // no handler: slots alone
        ASSERT_TRUE(in.open());
        ASSERT_TRUE(out.open());
        const auto failures = check_message_transport(out, in, 2s, no_wait);
        EXPECT_TRUE(failures.empty()) << all(failures);
    }
    {
        // A handler behind the interface: the adapter keeps the model's handler
        std::size_t handled = 0;
        memory_transport_sender out(hub);
        auto model = make_memory_transport_receiver(hub, [&](const std::string_view&, const peer_address&) { ++handled; });
        transport_receiver_adapter<decltype(model)&> view(model);
        transport_receiver<std::string_view>& in = view;
        ASSERT_TRUE(in.open());
        ASSERT_TRUE(out.open());
        const auto failures = check_message_transport(out, in, 2s, no_wait);
        EXPECT_TRUE(failures.empty()) << all(failures);
        EXPECT_GE(handled, 66u);
    }
}

TEST(MessageTransportInterface, TheKitPassesWithItsDefaultPatienceAndPause)
{
    memory_transport<> hub;
    memory_transport_sender out(hub);
    memory_transport_receiver in(hub);
    ASSERT_TRUE(in.open());
    ASSERT_TRUE(out.open());
    const auto failures = check_message_transport(out, in);
    EXPECT_TRUE(failures.empty()) << all(failures);
}

TEST(MessageTransportInterface, OneFormOnEachEnd)
{
    memory_transport<std::string> hub;
    memory_transport_sender<std::string> out(hub);
    auto in = any_transport_receiver<std::string>::of(memory_transport_receiver<std::string>(hub));
    ASSERT_TRUE(in.open());
    ASSERT_TRUE(out.open());
    const auto failures = check_message_transport(out, in, 2s, no_wait);
    EXPECT_TRUE(failures.empty()) << all(failures);
}

TEST(MessageTransportInterface, TheAdaptersForwardEveryOperation)
{
    memory_transport<> hub;
    memory_transport_sender<> model_out(hub);
    memory_transport_receiver<> model_in(hub);
    transport_sender_adapter<memory_transport_sender<>&> out(model_out);
    transport_receiver_adapter<memory_transport_receiver<>&> in(model_in);
    EXPECT_EQ(&out.implementation(), &model_out);
    EXPECT_EQ(&std::as_const(in).implementation(), &model_in);

    hub.refuse_open("no route");
    EXPECT_FALSE(out.open());
    EXPECT_FALSE(in.open());
    EXPECT_EQ(out.error(), "no route");
    EXPECT_EQ(in.error(), "no route");
    hub.refuse_open("");

    std::vector<transport_event_kind> sender_events;
    std::vector<transport_event_kind> receiver_events;
    transport_subscription a = out.connect_events([&](const transport_event& e) { sender_events.push_back(e.kind); });
    transport_subscription b = in.connect_events([&](const transport_event& e) { receiver_events.push_back(e.kind); });
    std::string got;
    peer_address from;
    transport_subscription slot = in.connect([&](const std::string_view& m, const peer_address& who) {
        got = m;
        from = who;
    });
    EXPECT_TRUE(in.open());
    EXPECT_TRUE(out.open());
    EXPECT_TRUE(out.error().empty());

    EXPECT_TRUE(out.broadcast("to all"));
    EXPECT_EQ(got, "to all");
    EXPECT_EQ(from, model_out.address());
    EXPECT_TRUE(out.send("to one", model_in.address()));
    EXPECT_EQ(got, "to one");
    EXPECT_FALSE(out.send("to nobody", peer_address::local(999)));
    EXPECT_TRUE(out.ping());

    EXPECT_EQ(out.statistics().messages, 2u);
    EXPECT_EQ(out.statistics().pongs, 1u);
    EXPECT_EQ(in.statistics().messages, 2u);
    EXPECT_EQ(in.statistics().pings, 1u);
    ASSERT_EQ(out.peers().size(), 1u);
    EXPECT_EQ(out.peers()[0].address, model_in.address());
    ASSERT_EQ(in.peers().size(), 1u);
    EXPECT_EQ(in.peers()[0].address, model_out.address());

    slot.disconnect();
    EXPECT_TRUE(out.broadcast("unheard"));
    EXPECT_EQ(got, "to one");
    in.close();
    out.close();
    EXPECT_FALSE(out.broadcast("closed"));
    EXPECT_FALSE(out.ping());
    EXPECT_FALSE(model_out.broadcast("closed"));
    using k = transport_event_kind;
    EXPECT_EQ(sender_events, (std::vector<k>{k::opened, k::peer_joined, k::pong, k::peer_left, k::closed}));
    EXPECT_EQ(receiver_events, (std::vector<k>{k::opened, k::peer_joined, k::ping, k::closed}));
    a.disconnect();
    b.disconnect();
}

TEST(MessageTransportInterface, TheWrappersOwnMoveAndSayWhenTheyAreEmpty)
{
    any_transport_sender<std::string_view> none;
    any_transport_receiver<std::string_view> nothing;
    EXPECT_FALSE(static_cast<bool>(none));
    EXPECT_FALSE(static_cast<bool>(nothing));

    memory_transport<> hub;
    std::string got;
    any_transport_sender<std::string_view> out(std::make_unique<transport_sender_adapter<memory_transport_sender<>>>(hub));
    auto in = any_transport_receiver<std::string_view>::make<memory_transport_receiver<>>(hub);
    ASSERT_TRUE(static_cast<bool>(out));
    ASSERT_TRUE(static_cast<bool>(in));
    transport_subscription slot = in.connect([&](const std::string_view& m, const peer_address&) { got = m; });
    ASSERT_TRUE(in.open());
    ASSERT_TRUE(out.open());
    EXPECT_TRUE(out.get().broadcast("through the interface"));
    EXPECT_EQ(got, "through the interface");

    // Moved while open: messages still arrive, and the source is empty
    any_transport_sender<std::string_view> out2 = std::move(out);
    any_transport_receiver<std::string_view> in2;
    in2 = std::move(in);
    EXPECT_FALSE(static_cast<bool>(out));   // NOLINT(bugprone-use-after-move): the moved-from state is the test
    EXPECT_FALSE(static_cast<bool>(in));    // NOLINT(bugprone-use-after-move)
    EXPECT_TRUE(out2.broadcast("after the move"));
    EXPECT_EQ(got, "after the move");
    EXPECT_TRUE(slot.connected());
    EXPECT_EQ(in2.get().statistics().messages, 2u);
    EXPECT_EQ(hub.receivers(), 1u);

    // Destroying the wrapper closes what it owns
    in2 = any_transport_receiver<std::string_view>{};
    EXPECT_EQ(hub.receivers(), 0u);
    EXPECT_FALSE(slot.connected());
    EXPECT_FALSE(out2.broadcast("nobody"));
}

} // namespace
