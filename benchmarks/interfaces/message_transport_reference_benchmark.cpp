//
//  message_transport_reference_benchmark.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  What one message costs on the in-memory transport, each way of receiving it, on identical messages: a direct
//  handler against one std::function slot (through the hub, and injected with no hub), the sender behind the virtual
//  interface, and a typed value against raw bytes (a viewing codec, a codec that encodes into a buffer, typed slots).
//  The hand-written rows are the floor: the same work with no transport (a plain call), and with only what any
//  thread-safe transport that keeps the contract's totals must do (a lock, a clock read, the counts). The fairness
//  check refuses to run unless every form hands the consumer exactly the same quotes.
//

#include <snicholls/core/interfaces/message_transport.hpp>
#include <snicholls/core/interfaces/message_transport_reference.hpp>
#include <snicholls/core/interfaces/message_transport_typed.hpp>
#include <snicholls/core/interfaces/value_codec_reference.hpp>

#include <benchmark/benchmark.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>

namespace {

using namespace snicholls;

struct quote {
    std::uint64_t sequence;
    std::uint32_t instrument;
    std::uint32_t lots;
    double bid;
    double ask;
};

std::array<quote, 64> quotes()
{
    std::array<quote, 64> out{};
    for (std::size_t i = 0; i != out.size(); ++i)
        out[i] = quote{i * 2654435761u + 1, static_cast<std::uint32_t>(i % 7), static_cast<std::uint32_t>(i + 1), 45.0 + 0.01 * double(i),
                       45.02 + 0.01 * double(i)};
    return out;
}

// What the consumer does with a quote, the same in every form: fold its fields into one number.
struct book {
    std::uint64_t total = 0;
    void take(const quote& q) noexcept { total = total * 31 + q.sequence + q.lots + static_cast<std::uint64_t>(q.bid * 100.0); }
    void take_bytes(std::string_view bytes) noexcept
    {
        quote q;
        std::memcpy(&q, bytes.data(), sizeof q);
        take(q);
    }
};

std::string_view bytes_of(const quote& q) noexcept { return raw_value_codec{}.view(q); }

// The raw codec without its view: every send is encoded into the sending thread's buffer
struct copying_codec {
    template <typename T>
    void encode(const T& value, std::string& out) const
    {
        raw_value_codec{}.encode(value, out);
    }
    template <typename T>
    T decode(std::string_view bytes) const
    {
        return raw_value_codec{}.decode<T>(bytes);
    }
};

using sender = memory_transport_sender<>;
template <typename Codec>
using typed_out = typed_sender<quote, Codec, sender>;

// ------------------------------------------------------------------------------------------------ each form
// Every form is a struct with send(q) and a book; run() and fair() drive them alike.

struct hand_written_call {
    book b;
    void send(const quote& q) { b.take_bytes(bytes_of(q)); }
};

// What a thread-safe transport that keeps the contract's totals cannot avoid: a lock, a clock read and the counts
struct hand_written_locked_and_counted {
    book b;
    std::recursive_mutex mutex;
    transport_counters sent;
    transport_counters received;
    void send(const quote& q)
    {
        const std::lock_guard<std::recursive_mutex> lock(mutex);
        const std::string_view bytes = bytes_of(q);
        const auto now = transport_counters::clock::now();
        sent.count(1, bytes.size(), now);
        received.count(1, bytes.size(), now);
        received.heard(now);
        b.take_bytes(bytes);
    }
};

struct broadcast_to_handler {
    book b;
    memory_transport<> hub;
    sender out{hub};
    struct handler {
        book* b;
        void operator()(const std::string_view& m, const peer_address&) const noexcept { b->take_bytes(m); }
    };
    memory_transport_receiver<std::string_view, handler> in{hub, handler{&b}};
    broadcast_to_handler()
    {
        hub.record_limit(0);
        in.open();
        out.open();
    }
    void send(const quote& q) { out.broadcast(bytes_of(q)); }
};

struct broadcast_to_one_slot {
    book b;
    memory_transport<> hub;
    sender out{hub};
    memory_transport_receiver<> in{hub};
    broadcast_to_one_slot()
    {
        hub.record_limit(0);
        in.connect([this](const std::string_view& m, const peer_address&) { b.take_bytes(m); });
        in.open();
        out.open();
    }
    void send(const quote& q) { out.broadcast(bytes_of(q)); }
};

struct broadcast_through_the_interface : broadcast_to_handler {
    transport_sender_adapter<sender&> adapter{out};
    transport_sender<std::string_view>* virtual_out = &adapter;
    void send(const quote& q) { virtual_out->broadcast(bytes_of(q)); }
};

struct inject_to_handler : broadcast_to_handler {
    void send(const quote& q) { in.inject(bytes_of(q), peer_address::local(1)); }
};

struct inject_to_one_slot : broadcast_to_one_slot {
    void send(const quote& q) { in.inject(bytes_of(q), peer_address::local(1)); }
};

template <typename Codec>
struct typed_to_handler {
    book b;
    memory_transport<> hub;
    typed_out<Codec> out{sender(hub)};
    struct taker {
        book* b;
        void operator()(const quote& q, const peer_address&) const noexcept { b->take(q); }
    };
    memory_transport_receiver<std::string_view, typed_handler<quote, Codec, taker>> in{hub,
                                                                                         typed_handler<quote, Codec, taker>(Codec{}, taker{&b})};
    typed_to_handler()
    {
        hub.record_limit(0);
        in.open();
        out.open();
    }
    void send(const quote& q) { out.broadcast(q); }
};

struct typed_to_one_slot {
    book b;
    memory_transport<> hub;
    typed_out<raw_value_codec> out{sender(hub)};
    typed_receiver<quote, raw_value_codec, memory_transport_receiver<>> in{memory_transport_receiver<>(hub)};
    typed_to_one_slot()
    {
        hub.record_limit(0);
        in.connect([this](const quote& q, const peer_address&) { b.take(q); });
        in.open();
        out.open();
    }
    void send(const quote& q) { out.broadcast(q); }
};

template <typename Form>
std::uint64_t total_of()
{
    Form form;
    for (const quote& q : quotes())
        form.send(q);
    return form.b.total;
}

bool fair()
{
    const std::uint64_t expected = total_of<hand_written_call>();
    return expected != 0 && total_of<hand_written_locked_and_counted>() == expected && total_of<broadcast_to_handler>() == expected &&
           total_of<broadcast_to_one_slot>() == expected && total_of<broadcast_through_the_interface>() == expected &&
           total_of<inject_to_handler>() == expected && total_of<inject_to_one_slot>() == expected &&
           total_of<typed_to_handler<raw_value_codec>>() == expected && total_of<typed_to_handler<copying_codec>>() == expected &&
           total_of<typed_to_one_slot>() == expected;
}

template <typename Form>
void run(benchmark::State& state)
{
    Form form;
    const auto qs = quotes();
    std::size_t i = 0;
    for (auto _ : state) {
        form.send(qs[i++ & 63]);
        benchmark::DoNotOptimize(form.b.total);
    }
    state.SetItemsProcessed(state.iterations());
}

BENCHMARK(run<hand_written_call>)->Name("hand_written_call");
BENCHMARK(run<hand_written_locked_and_counted>)->Name("hand_written_locked_and_counted");
BENCHMARK(run<inject_to_handler>)->Name("inject_to_handler");
BENCHMARK(run<inject_to_one_slot>)->Name("inject_to_one_slot");
BENCHMARK(run<broadcast_to_handler>)->Name("broadcast_to_handler");
BENCHMARK(run<broadcast_to_one_slot>)->Name("broadcast_to_one_slot");
BENCHMARK(run<broadcast_through_the_interface>)->Name("broadcast_through_the_interface_to_handler");
BENCHMARK(run<typed_to_handler<raw_value_codec>>)->Name("typed_view_to_typed_handler");
BENCHMARK(run<typed_to_handler<copying_codec>>)->Name("typed_encoded_to_typed_handler");
BENCHMARK(run<typed_to_one_slot>)->Name("typed_view_to_one_typed_slot");

} // namespace

int main(int argc, char** argv)
{
    if (!fair()) {
        std::fprintf(stderr, "message_transport_reference benchmark: fairness check FAILED - the forms disagree; not benchmarking\n");
        return 1;
    }
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv))
        return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
