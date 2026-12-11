//
//  message_transport_typed_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/interfaces/message_transport_typed.hpp>: a value in and the same value out over every
//  message type and by codecs with and without a view; messages that do not decode; the handler with no type erasure;
//  what is forwarded to the transport; moves.
//

#include <snicholls/core/interfaces/message_transport_typed.hpp>

#include <snicholls/core/interfaces/message_transport.hpp>
#include <snicholls/core/interfaces/message_transport_reference.hpp>
#include <snicholls/core/interfaces/value_codec.hpp>
#include <snicholls/core/interfaces/value_codec_reference.hpp>
#include <snicholls/core/overloaded.hpp>

#include <gtest/gtest.h>

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

using namespace snicholls;

namespace {

using kind = transport_event_kind;

struct quote {
    std::uint64_t sequence;
    std::uint32_t instrument;
    std::uint32_t lots;
    double bid;
    double ask;
    bool operator==(const quote&) const = default;
};

// A codec with no view: a number as decimal text
struct decimal_text_codec {
    template <typename T>
    void encode(const T& value, std::string& out) const
    {
        out = std::to_string(value);
    }
    template <typename T>
    T decode(std::string_view bytes) const
    {
        T value{};
        const auto [end, error] = std::from_chars(bytes.data(), bytes.data() + bytes.size(), value);
        if (error != std::errc{} || end != bytes.data() + bytes.size())
            throw std::invalid_argument("not a number");
        return value;
    }
};

// A codec whose decode throws something that is not a std::exception
struct rude_codec {
    void encode(const int& value, std::string& out) const { raw_value_codec{}.encode(value, out); }
    template <typename T>
    T decode(std::string_view bytes) const
    {
        if (bytes.size() != sizeof(T))
            throw 42;
        return raw_value_codec{}.decode<T>(bytes);
    }
};

template <typename S>
using quote_sender = typed_sender<quote, raw_value_codec, memory_transport_sender<S>>;
template <typename S>
using quote_receiver = typed_receiver<quote, raw_value_codec, memory_transport_receiver<S>>;

// Holders with no special members: they move when what they hold moves
static_assert(std::is_move_constructible_v<quote_sender<std::string_view>> && std::is_move_assignable_v<quote_sender<std::string_view>>);
static_assert(std::is_move_constructible_v<quote_receiver<std::string_view>> && std::is_move_assignable_v<quote_receiver<std::string_view>>);
static_assert(!std::is_copy_constructible_v<quote_sender<std::string_view>>);
static_assert(std::is_same_v<quote_sender<std::string>::value_type, quote> && std::is_same_v<quote_sender<std::string>::message_type, std::string>);
static_assert(std::is_same_v<quote_receiver<std::string>::slot_type, std::function<void(const quote&, const peer_address&)>>);

template <typename S>
class TypedTransport : public ::testing::Test {};
using message_types = ::testing::Types<std::string_view, std::string, std::span<const std::byte>, std::vector<std::uint8_t>,
                                       std::vector<std::byte>>;
TYPED_TEST_SUITE(TypedTransport, message_types);

TYPED_TEST(TypedTransport, AValueGoesInAndTheSameValueComesOutOverEveryMessageType)
{
    using S = TypeParam;
    memory_transport<S> hub;
    quote_sender<S> out{memory_transport_sender<S>(hub)};
    quote_receiver<S> in{memory_transport_receiver<S>(hub)};
    std::vector<quote> got;
    peer_address from;
    transport_subscription slot = in.connect([&](const quote& q, const peer_address& who) {
        got.push_back(q);
        from = who;
    });
    ASSERT_TRUE(in.open());
    ASSERT_TRUE(out.open());
    const quote a{1, 42, 10, 99.5, 100.5};
    const quote b{2, 42, 20, 99.75, 100.25};
    EXPECT_TRUE(out.broadcast(a));
    EXPECT_TRUE(out.send(b, in.transport().address()));
    EXPECT_FALSE(out.send(b, peer_address::local(999)));
    EXPECT_EQ(got, (std::vector<quote>{a, b}));
    EXPECT_EQ(from, out.transport().address());
    EXPECT_EQ(in.undecoded(), 0u);
    EXPECT_EQ(out.statistics().messages, 2u);
    EXPECT_EQ(out.statistics().bytes, 2 * sizeof(quote));
    EXPECT_EQ(in.statistics().messages, 2u);
    ASSERT_EQ(out.peers().size(), 1u);
    ASSERT_EQ(in.peers().size(), 1u);
    EXPECT_EQ(in.peers()[0].address, out.transport().address());
    EXPECT_EQ(hub.sent().at(0).bytes.size(), sizeof(quote));

    slot.disconnect();
    EXPECT_TRUE(out.broadcast(a));
    EXPECT_EQ(got.size(), 2u);
    in.close();
    out.close();
    EXPECT_FALSE(out.broadcast(a));
}

TYPED_TEST(TypedTransport, ACodecWithoutAViewEncodesIntoABufferForEveryMessageType)
{
    using S = TypeParam;
    memory_transport<S> hub;
    typed_sender<long, decimal_text_codec, memory_transport_sender<S>> out{memory_transport_sender<S>(hub)};
    typed_receiver<long, decimal_text_codec, memory_transport_receiver<S>> in{memory_transport_receiver<S>(hub)};
    std::vector<long> got;
    in.connect([&](const long& v, const peer_address&) { got.push_back(v); });
    ASSERT_TRUE(in.open() && out.open());
    EXPECT_TRUE(out.broadcast(31337));
    EXPECT_TRUE(out.broadcast(-5));
    EXPECT_TRUE(out.send(1234567L, in.transport().address()));
    EXPECT_EQ(got, (std::vector<long>{31337, -5, 1234567L}));
    EXPECT_EQ(hub.sent().at(0).bytes, "31337") << "the codec's bytes are what the transport carries";
}

TEST(TypedSender, AViewingCodecSendsTheValuesOwnBytesWithNoCopy)
{
    memory_transport<std::string_view> hub;
    hub.record_limit(0);
    quote_sender<std::string_view> out{memory_transport_sender(hub)};
    const void* seen = nullptr;
    memory_transport_receiver in(hub, [&](const std::string_view& m, const peer_address&) { seen = m.data(); });
    ASSERT_TRUE(in.open() && out.open());
    const quote q{1, 2, 3, 4.0, 5.0};
    EXPECT_TRUE(out.broadcast(q));
    EXPECT_EQ(seen, static_cast<const void*>(&q)) << "the receiver was handed the sender's own value, in place";
}

TEST(TypedSender, ASlotThatSendsDuringADeliveryDoesNotOverwriteTheBytesBeingDelivered)
{
    // The codec has no view, so every send goes through the sending thread's buffer; a reply sent from inside a slot
    // must not write over the message still being delivered to the receivers after it.
    memory_transport<std::string_view> hub;
    using sender = typed_sender<long, decimal_text_codec, memory_transport_sender<std::string_view>>;
    using receiver = typed_receiver<long, decimal_text_codec, memory_transport_receiver<std::string_view>>;
    sender out{memory_transport_sender(hub)};
    sender reply{memory_transport_sender(hub)};
    receiver first{memory_transport_receiver(hub)};
    receiver second{memory_transport_receiver(hub)};
    std::vector<long> heard_first, heard_second;
    first.connect([&](const long& v, const peer_address&) {
        heard_first.push_back(v);
        if (v == 1111111) {
            EXPECT_TRUE(reply.broadcast(2));
        }
    });
    second.connect([&](const long& v, const peer_address&) { heard_second.push_back(v); });
    ASSERT_TRUE(first.open() && second.open() && out.open() && reply.open());
    EXPECT_TRUE(out.broadcast(1111111));
    EXPECT_EQ(heard_first, (std::vector<long>{1111111, 2}));
    EXPECT_EQ(heard_second, (std::vector<long>{2, 1111111})) << "the question arrives whole after the answer";
    EXPECT_TRUE(out.broadcast(3333333));
    EXPECT_EQ(heard_second.back(), 3333333);
}

TEST(TypedSender, ForwardsOpenErrorPingAndEventsToTheTransport)
{
    memory_transport<> hub;
    quote_sender<std::string_view> out{memory_transport_sender(hub)};
    memory_transport_receiver in(hub);
    hub.refuse_open("refused");
    EXPECT_FALSE(out.open());
    EXPECT_EQ(out.error(), "refused");
    hub.refuse_open("");
    std::vector<kind> told;
    transport_subscription events = out.connect_events([&](const transport_event& e) { told.push_back(e.kind); });
    ASSERT_TRUE(out.open());
    EXPECT_FALSE(out.ping()) << "nobody to ask";
    ASSERT_TRUE(in.open());
    EXPECT_TRUE(out.ping());
    EXPECT_EQ(out.statistics().pongs, 1u);
    EXPECT_GT(out.peers().at(0).round_trip.count(), 0);
    out.close();
    EXPECT_EQ(told, (std::vector<kind>{kind::opened, kind::peer_joined, kind::pong, kind::closed}));
    EXPECT_FALSE(out.ping());
    EXPECT_EQ(&out.transport(), &std::as_const(out).transport());
    static_assert(std::is_same_v<decltype(out.codec()), const raw_value_codec&>);
    events.disconnect();
}

TEST(TypedReceiver, AMessageThatDoesNotDecodeReachesNoSlotIsCountedAndIsAnErrorEvent)
{
    memory_transport<> hub;
    memory_transport_sender raw(hub);
    quote_receiver<std::string_view> in{memory_transport_receiver(hub)};
    int values = 0;
    std::vector<transport_event> told;
    in.connect([&](const quote&, const peer_address&) { ++values; });
    transport_subscription events = in.connect_events([&](const transport_event& e) { told.push_back(e); });
    ASSERT_TRUE(in.open() && raw.open());

    EXPECT_TRUE(raw.broadcast("not a quote"));
    EXPECT_EQ(values, 0);
    EXPECT_EQ(in.undecoded(), 1u);
    EXPECT_EQ(in.statistics().messages, 1u) << "the transport received it";
    ASSERT_EQ(told.size(), 3u);
    EXPECT_EQ(told[0].kind, kind::opened) << "the transport's events come through the same slot";
    EXPECT_EQ(told[1].kind, kind::peer_joined);
    EXPECT_EQ(told[2].kind, kind::error);
    EXPECT_EQ(told[2].peer, raw.address());
    EXPECT_EQ(told[2].detail, "a message of 11 bytes did not decode: raw_value_codec: 11 bytes is not a value of 32");

    const quote q{1, 2, 3, 4.0, 5.0};
    EXPECT_TRUE(raw.broadcast(raw_value_codec{}.view(q)));
    EXPECT_EQ(values, 1);
    EXPECT_EQ(in.undecoded(), 1u);

    // A disconnected event slot hears neither kind again
    EXPECT_TRUE(events.connected());
    events.disconnect();
    EXPECT_FALSE(events.connected());
    events.disconnect();
    EXPECT_TRUE(raw.broadcast("x"));
    EXPECT_TRUE(raw.ping());
    in.close();
    EXPECT_EQ(in.undecoded(), 2u);
    EXPECT_EQ(told.size(), 3u);
}

TEST(TypedReceiver, EachSlotDecodesForItselfSoAnUndecodableMessageIsCountedOnceASlot)
{
    memory_transport<> hub;
    memory_transport_sender raw(hub);
    quote_receiver<std::string_view> in{memory_transport_receiver(hub)};
    int a = 0, b = 0, errors = 0;
    in.connect([&](const quote&, const peer_address&) { ++a; });
    transport_subscription second = in.connect([&](const quote&, const peer_address&) { ++b; });
    in.connect_events([&](const transport_event& e) { errors += e.kind == kind::error ? 1 : 0; });
    ASSERT_TRUE(in.open() && raw.open());
    const quote q{1, 2, 3, 4.0, 5.0};
    EXPECT_TRUE(raw.broadcast(raw_value_codec{}.view(q)));
    EXPECT_EQ(a, 1);
    EXPECT_EQ(b, 1);
    EXPECT_TRUE(raw.broadcast("bad"));
    EXPECT_EQ(in.undecoded(), 2u);
    EXPECT_EQ(errors, 2);
    second.disconnect();
    EXPECT_TRUE(raw.broadcast("bad"));
    EXPECT_EQ(in.undecoded(), 3u);
    EXPECT_EQ(errors, 3);
    in.close();   // while what its event slot captured is alive
}

TEST(TypedReceiver, AnExceptionThatIsNotAStdExceptionIsStillAnUndecodedMessageAndASlotsOwnIsNotCaught)
{
    memory_transport<> hub;
    memory_transport_sender raw(hub);
    typed_receiver<int, rude_codec, memory_transport_receiver<>> in{memory_transport_receiver(hub)};
    std::string detail;
    bool fail = false;
    in.connect([&](const int&, const peer_address&) {
        if (fail)
            throw std::runtime_error("the slot's own");
    });
    in.connect_events([&](const transport_event& e) {
        if (e.kind == kind::error)
            detail = e.detail;
    });
    ASSERT_TRUE(in.open() && raw.open());
    EXPECT_TRUE(raw.broadcast("abc"));
    EXPECT_EQ(in.undecoded(), 1u);
    EXPECT_EQ(detail, "a message of 3 bytes did not decode");
    fail = true;
    const int value = 7;
    EXPECT_THROW(raw.broadcast(raw_value_codec{}.view(value)), std::runtime_error);
    EXPECT_EQ(in.undecoded(), 1u) << "a slot's exception is not a decoding failure";
}

TEST(TypedReceiver, AnEventSlotMayDisconnectItselfWhileBeingToldOfAnError)
{
    memory_transport<> hub;
    memory_transport_sender raw(hub);
    quote_receiver<std::string_view> in{memory_transport_receiver(hub)};
    in.connect([](const quote&, const peer_address&) {});
    int once = 0, always = 0;
    transport_subscription self;
    self = in.connect_events([&](const transport_event& e) {
        if (e.kind != kind::error)
            return;
        ++once;
        self.disconnect();
    });
    in.connect_events([&](const transport_event& e) { always += e.kind == kind::error ? 1 : 0; });
    ASSERT_TRUE(in.open() && raw.open());
    EXPECT_TRUE(raw.broadcast("bad"));
    EXPECT_TRUE(raw.broadcast("bad"));
    EXPECT_EQ(once, 1);
    EXPECT_EQ(always, 2);
    in.close();
}

TEST(TypedReceiver, MovesWhileOpenAndValuesStillArrive)
{
    memory_transport<> hub;
    quote_sender<std::string_view> out{memory_transport_sender(hub)};
    quote_receiver<std::string_view> in{memory_transport_receiver(hub)};
    std::vector<quote> got;
    int errors = 0;
    transport_subscription slot = in.connect([&](const quote& q, const peer_address&) { got.push_back(q); });
    transport_subscription events = in.connect_events([&](const transport_event& e) { errors += e.kind == kind::error ? 1 : 0; });
    ASSERT_TRUE(in.open() && out.open());
    const quote q{9, 8, 7, 6.0, 5.0};
    EXPECT_TRUE(out.broadcast(q));

    quote_receiver<std::string_view> in2 = std::move(in);      // move construction, open
    quote_sender<std::string_view> out2 = std::move(out);
    EXPECT_TRUE(out2.broadcast(q));
    EXPECT_TRUE(out2.transport().broadcast("bad"));
    EXPECT_EQ(got.size(), 2u);
    EXPECT_EQ(in2.undecoded(), 1u);
    EXPECT_EQ(errors, 1);
    EXPECT_TRUE(slot.connected());

    quote_receiver<std::string_view> in3{memory_transport_receiver(hub)};
    quote_sender<std::string_view> out3{memory_transport_sender(hub)};
    in3 = std::move(in2);                                       // move assignment
    out3 = std::move(out2);
    EXPECT_EQ(hub.receivers(), 1u);
    EXPECT_EQ(hub.senders(), 1u);
    EXPECT_TRUE(out3.broadcast(q));
    EXPECT_EQ(got.size(), 3u);
    EXPECT_EQ(in3.undecoded(), 1u);

    // Destroying the typed receiver destroys its transport's slots; the handles are then not connected
    {
        const quote_receiver<std::string_view> gone = std::move(in3);
    }
    EXPECT_EQ(hub.receivers(), 0u);
    EXPECT_FALSE(slot.connected());
    events.disconnect();
    EXPECT_FALSE(events.connected());
    EXPECT_FALSE(out3.broadcast(q));
}

TEST(TypedReceiver, WorksOverTheVirtualInterfaceAndWithACodecChosenAtRunTime)
{
    memory_transport<std::string> hub;
    using any_sender = any_transport_sender<std::string>;
    using any_receiver = any_transport_receiver<std::string>;
    typed_sender<quote, any_value_codec<quote>, any_sender> out{any_sender::of(memory_transport_sender<std::string>(hub)),
                                                                any_value_codec<quote>::of(raw_value_codec{})};
    typed_receiver<quote, any_value_codec<quote>, any_receiver> in{any_receiver::of(memory_transport_receiver<std::string>(hub)),
                                                                   any_value_codec<quote>::of(raw_value_codec{})};
    std::vector<quote> got;
    in.connect([&](const quote& q, const peer_address&) { got.push_back(q); });
    ASSERT_TRUE(in.open() && out.open());
    const quote q{1, 2, 3, 4.0, 5.0};
    EXPECT_TRUE(out.broadcast(q));
    EXPECT_EQ(got, (std::vector<quote>{q}));
    EXPECT_TRUE(out.ping());
    static_assert(std::is_same_v<decltype(in.codec()), const any_value_codec<quote>&>);
}

// ------------------------------------------------------------------------------------------------ typed_handler
TEST(TypedHandler, DecodesOnceAndCallsTheFunctionDirectly)
{
    memory_transport<> hub;
    quote_sender<std::string_view> out{memory_transport_sender(hub)};
    std::vector<quote> got;
    peer_address from;
    auto handler = make_typed_handler<quote>(raw_value_codec{}, [&](const quote& q, const peer_address& who) {
        got.push_back(q);
        from = who;
    });
    static_assert(transport_handler<decltype(handler), std::string_view> && transport_handler<decltype(handler), std::vector<std::byte>>);
    static_assert(!transport_event_handler<decltype(handler)>, "the function takes no events, so neither does the handler");
    static_assert(std::is_same_v<decltype(handler)::value_type, quote>);
    const auto counted = handler;   // a copy kept outside: it shares the count
    memory_transport_receiver in(hub, std::move(handler));
    ASSERT_TRUE(in.open() && out.open());
    const quote q{5, 6, 7, 8.0, 9.0};
    EXPECT_TRUE(out.broadcast(q));
    EXPECT_EQ(got, (std::vector<quote>{q}));
    EXPECT_EQ(from, out.transport().address());

    EXPECT_TRUE(out.transport().broadcast("junk"));
    EXPECT_EQ(got.size(), 1u);
    EXPECT_EQ(counted.undecoded(), 1u) << "read from the copy outside the receiver";
    EXPECT_EQ(in.handler().undecoded(), 1u);
    static_assert(std::is_same_v<decltype(in.handler().codec()), const raw_value_codec&>);
}

TEST(TypedHandler, WithAnOverloadedFunctionTakesEventsAndIsToldOfAMessageThatDoesNotDecode)
{
    memory_transport<std::span<const std::byte>> hub;
    typed_sender<quote, raw_value_codec, memory_transport_sender<std::span<const std::byte>>> out{memory_transport_sender(hub)};
    std::vector<quote> got;
    std::vector<transport_event> told;
    auto in = make_memory_transport_receiver(
        hub, make_typed_handler<quote>(raw_value_codec{}, overloaded{[&](const quote& q, const peer_address&) { got.push_back(q); },
                                                                     [&](const transport_event& e) { told.push_back(e); }}));
    static_assert(transport_event_handler<decltype(in)::handler_type>);
    ASSERT_TRUE(out.open() && in.open());
    const quote q{5, 6, 7, 8.0, 9.0};
    EXPECT_TRUE(out.broadcast(q));
    EXPECT_TRUE(out.ping());
    const std::byte junk[5]{};
    EXPECT_TRUE(out.transport().broadcast(std::span<const std::byte>(junk)));
    in.close();

    EXPECT_EQ(got, (std::vector<quote>{q}));
    ASSERT_EQ(told.size(), 5u);
    EXPECT_EQ(told[0].kind, kind::opened);
    EXPECT_EQ(told[1].kind, kind::peer_joined);
    EXPECT_EQ(told[2].kind, kind::ping);
    EXPECT_EQ(told[3].kind, kind::error);
    EXPECT_EQ(told[3].peer, out.transport().address());
    EXPECT_EQ(told[3].detail, "a message of 5 bytes did not decode: raw_value_codec: 5 bytes is not a value of 32");
    EXPECT_EQ(told[4].kind, kind::closed);
    EXPECT_EQ(in.handler().undecoded(), 1u);
}

TEST(TypedHandler, IsAPlainCallableAndKeepsItsFunction)
{
    struct summing {
        long total = 0;
        void operator()(const long& v, const peer_address&) { total += v; }
    };
    typed_handler<long, decimal_text_codec, summing> handler(decimal_text_codec{}, summing{});
    handler(std::string_view("40"), peer_address::local(1));
    handler(std::string("2"), peer_address::local(1));
    const std::vector<std::uint8_t> binary{'1', '0', '0'};
    handler(binary, peer_address::local(2));
    handler(std::string_view("forty"), peer_address::local(1));
    EXPECT_EQ(handler.function().total, 142);
    EXPECT_EQ(std::as_const(handler).function().total, 142);
    EXPECT_EQ(handler.undecoded(), 1u);
    typed_handler<long, decimal_text_codec, summing> moved = std::move(handler);
    moved(std::string_view("8"), peer_address::local(1));
    EXPECT_EQ(moved.function().total, 150);
    EXPECT_EQ(moved.undecoded(), 1u);
}

} // namespace
