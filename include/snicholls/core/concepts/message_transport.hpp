//
//  message_transport.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The contract of a sender and a receiver of whole messages, whatever carries them: the values both forms share
//  (statistics, peers, events, the subscription a receiver hands back) and the concepts.
//

/// \file
/// \brief `snicholls::transport_sender_like` and `transport_receiver_like`: whole messages out and in, whatever
/// carries them, as concepts, with the values of the contract.
/// \ingroup core
///
/// **Overview.** The code that publishes quotes should not know whether they leave by multicast, by TCP to each
/// subscriber, through a WebSocket, in memory, or by something not written yet, and the code that watches a feed
/// should ask every transport the same questions. This contract is that: a message goes in whole and comes out
/// whole, and the transport is a choice made where the program is configured. It is `message_transport`, not
/// `message_sender` (`concepts/message_sender.hpp`, which sends an email or an SMS to a person).
///
/// `S` is the message as the program holds it (`transport_message<S>`), text or binary: any of core's sequences
/// with portable bytes (`byte_viewable`: a byte sequence, or text of one-byte code units) that can also be made from
/// the bytes that arrived (`constructible_from_bytes`, both in `reflect/string_access.hpp`). `std::string_view` and
/// `std::span<const std::byte>` copy nothing; `std::string`, `std::vector<std::uint8_t>` and
/// `std::vector<std::byte>` own their bytes. A character array, a `const char*`, `std::array`, `fixed_string` and
/// `inplace_string` are not messages (none can be made from a run of bytes whose length is known only on arrival),
/// and neither is wide text (`std::wstring`: its bytes are not portable). A transport reads a message's bytes with
/// `as_bytes_view(m)` and makes the message it delivers with `from_bytes_view<S>(bytes)`: core's own accessors, never
/// a second idea of what a string is.
///
/// \snippet concepts/message_transport_demo.cpp concept
///
/// **The contract** (`interfaces/message_transport_conformance.hpp` checks it).
///
/// A sender:
/// - `open()` makes it ready to send; `false` if it could not, and `error()` says why. Once.
/// - `broadcast(m)` sends one message to every peer. Never waits. `false`: closed, or it reached nobody it was meant
///   for.
/// - `send(m, to)` sends one message to one peer, named as `peers()` names it. Never waits.
/// - `ping()` asks every peer to answer. Never waits. `false`: closed, or there was nobody to ask.
/// - `close()` sends nothing more; `broadcast`, `send` and `ping` then return `false`. Safe to call twice.
///
/// A receiver:
/// - `connect(slot)` connects a slot called with each message and who sent it. Any number of slots, connected and
///   disconnected at any time from any thread. Slots run on the transport's receiving thread, one message at a time,
///   in the order the messages arrived; a view passed to a slot is good until the slot returns. A message is counted
///   (in `statistics()` and `peers()`) before it is delivered, so a slot that asks sees its own message.
/// - `open()` starts receiving. Connect the slots that must not miss the first message before it.
/// - `close()`: no slot is called after it returns, unless it is called from a slot. Safe to call twice.
///
/// Both:
/// - `statistics()` gives the totals since `open()`, from any thread, without stopping the transport;
/// - `peers()` gives each peer with its own totals, when it was last seen and the round trip of the last ping;
/// - `error()` is the reason the last `open()` failed, and empty when it did not;
/// - `connect_events(slot)` connects a slot told what happens to the transport after `open()`
///   (`transport_event`): `opened`, `peer_joined`, `peer_left`, `lost` (the far end went away, the connection
///   failed, or a peer stopped answering for longer than the implementation's limit), `error` (a message could not
///   be handled, the reason in `detail`), `ping` and `pong` (a heartbeat, below) and `closed` (once for each
///   `close()` of an open end). Events are delivered on the thread where they happen, and an implementation never
///   calls an event slot while holding a lock the slot could need.
///
/// What "delivered" means is the transport's: TCP delivers every message in order or closes; UDP may lose, repeat or
/// reorder. The contract is only that a message is never delivered cut or joined to another: whole messages, binary
/// safe, an empty one and one with zero bytes in it included.
///
/// **Heartbeats: ping and pong.** A feed that is quiet and a feed that is dead look the same from the totals of
/// messages, so a sender can ask. `ping()` asks every peer to answer; a receiver answers with a pong. Both are the
/// transport's own traffic: no message slot and no message handler is ever called for them, and they are not counted
/// in `messages` or `bytes`. They are counted in `pings` (sent by a sender, received by a receiver) and `pongs`
/// (received by a sender, sent by a receiver), and both sides see each other: once a ping has been answered the
/// sender's `peers()` has that receiver with a fresh `last_seen` and a `round_trip` above zero, and the receiver's
/// `peers()` has the sender with a fresh `last_seen`. `statistics().last_heard` is when anything at all last
/// arrived, heartbeats included, while `last` stays the last message. A receiver is told of a ping as a
/// `transport_event` of kind `ping` (its `peer` the sender), and a sender of each answer as kind `pong` (its `peer`
/// the receiver), so a handler or an event slot can act on a heartbeat. How often to ping, and after how long
/// without an answer a peer is reported `lost`, are options of an implementation, not of the contract.
///
/// **The lowest-cost form: a handler, not a slot.** A slot is a `std::function`, which is the run-time form: slots
/// are added and removed while the transport runs, and the virtual interface needs them. A call through one cannot
/// be inlined. So a model of the receiver may also take a *handler*: a type given as a template parameter and held by
/// value, called directly with each message before any slot (`handler(message, from)`), which the compiler inlines.
/// With a handler and no slots, no `std::function` is touched on the delivery path. A handler is any type callable
/// with `(const S&, const peer_address&)` (`transport_handler<H, S>`); if it is also callable with
/// `(const transport_event&)` (`transport_event_handler<H>`), the model calls it for events too, decided at
/// compile time, so `overloaded{[](const S&, const peer_address&) {...}, [](const transport_event&) {...}}`
/// (`overloaded.hpp`) is a complete handler with no type erasure. `no_transport_handler` is the handler that does nothing and costs nothing;
/// `notify_transport_handler(h, event)` is what a model calls for an event.
///
/// **Relationships.** The virtual twin and the adapters, `interfaces/message_transport.hpp`; the in-memory reference
/// with fault injection, `interfaces/message_transport_reference.hpp`; the kit,
/// `interfaces/message_transport_conformance.hpp`; values instead of bytes, by any codec,
/// `interfaces/message_transport_typed.hpp`; `peer_address.hpp`. Group: \ref core.
///
/// **Implementations.** `memory_transport` (the reference: in memory, synchronous). Above core, in ts-moveables:
/// UDP (multicast and unicast) and TCP; a WebSocket transport fits unchanged.
///
/// The name of an event's kind is `enum_name(event.kind)` (`meta/enums.hpp`). Each concept has a `bool` twin for
/// a `static_assert` or an `if`: `is_transport_message_v`, `is_transport_handler_v`, `is_transport_event_handler_v`,
/// `is_transport_sender_v`, `is_transport_receiver_v`.
///
/// **Guarantees.** The concepts are no code. `transport_statistics`, `transport_rates` and
/// `transport_peer` are plain values. `transport_counters` is lock-free where `std::atomic<std::uint64_t>` is: two
/// relaxed additions and one store a message (a receiver adds one store for `heard`), and reading it takes no lock.
/// `transport_subscription` is a copyable
/// handle; its copies share one connection, and `disconnect()` on any of them, from any thread, any number of times,
/// disconnects once.
///
/// **Errors.** Nothing here throws except by `std::bad_alloc` (`transport_subscription`'s constructor,
/// `transport_event::detail`). A transport reports failure by `false` and `error()`, and afterwards by events.
///
/// **Performance.** `transport_counters::count` is two relaxed `fetch_add`s and a store. A handler against one slot,
/// measured on the reference (Intel Xeon W-3245, macOS, AppleClang 17, Release, 2026-12-11): 111 ns against 114 ns a
/// message through the hub, 86 ns against 89 ns injected, of which the lock and the clock read are about 85 ns:
/// `benchmarks/interfaces/message_transport_reference_benchmark.cpp`.
///
/// **Tests and demos.** `tests/concepts/message_transport_test.cpp`, `demos/concepts/message_transport_demo.cpp`.
///
/// **Dependencies.** `<atomic>`, `<chrono>`, `<cstddef>`, `<cstdint>`, `<functional>`, `<memory>`, `<string>`,
/// `<concepts>`, `<string_view>`, `<type_traits>`, `<utility>`, `<vector>`, `first_match.hpp`, `peer_address.hpp`,
/// `reflect/string_access.hpp`, `reflect/string_traits.hpp`.
///
/// **Known issues.** `connections` means what the transport can know. TCP: open connections. A connectionless
/// transport (UDP) has none: a sender counts the destinations it broadcasts to, a receiver the senders it has heard
/// from.
///
/// **Status.** New in 0.30.0. Experimental until two real implementations pass the kit.

#ifndef snicholls_core_concepts_message_transport_hpp
#define snicholls_core_concepts_message_transport_hpp

#include <snicholls/core/first_match.hpp>
#include <snicholls/core/peer_address.hpp>
#include <snicholls/core/reflect/string_access.hpp>
#include <snicholls/core/reflect/string_traits.hpp>

#include <atomic>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace snicholls {

    /// \brief Messages and megabytes a second over an interval.
    /// \ingroup core
    struct transport_rates {
        double messages_per_second = 0;    ///< messages a second
        double megabytes_per_second = 0;   ///< megabytes (1,000,000 bytes) a second
        double seconds = 0;                ///< the interval they were measured over

        /// \brief Events a second: another name for `messages_per_second`.
        /// \return `messages_per_second`.
        [[nodiscard]] constexpr double events_per_second() const noexcept { return messages_per_second; }
    };

    /// \brief One end's totals since `open()`.
    ///
    /// Take two and `rate_since()` gives the rates between them, which is what a monitor polls for; the rates on one
    /// alone are averages over its whole life.
    /// \ingroup core
    struct transport_statistics {
        /// \brief The clock every time in the statistics is read from.
        using clock = std::chrono::steady_clock;

        /// \brief Peers this end is in touch with now. TCP: open connections. UDP has no connections: a sender counts
        /// the destinations it broadcasts to, a receiver the senders it has heard from.
        std::size_t connections = 0;
        std::uint64_t messages = 0;   ///< sent, or received
        std::uint64_t bytes = 0;      ///< of those messages: payload, without the transport's own framing
        std::uint64_t dropped = 0;    ///< not sent (a full buffer, a slow peer, nobody there) or received cut short
        clock::time_point opened{};   ///< when `open()` returned
        clock::time_point last{};     ///< when the last message went or came; equal to `opened` if none has
        clock::time_point taken{};    ///< when this was read
        /// \brief When anything at all last arrived, heartbeats included; equal to `opened` if nothing has.
        clock::time_point last_heard{};
        std::uint64_t pings = 0;      ///< pings sent (a sender) or received (a receiver)
        std::uint64_t pongs = 0;      ///< answers received (a sender) or sent (a receiver)
        std::size_t queued = 0;       ///< messages waiting in this end's own queue, if it has one; 0 if it has none
        std::uint64_t queued_bytes = 0;  ///< the bytes of those messages
        std::size_t lanes = 1;        ///< connections side by side that carry this end's messages; 1 unless it has lanes

        /// \brief How long the end had been open when this was read.
        /// \return Seconds.
        [[nodiscard]] double seconds_open() const noexcept { return std::chrono::duration<double>(taken - opened).count(); }
        /// \brief Since a message last went or came: how stale the feed is.
        /// \return Seconds.
        [[nodiscard]] double seconds_since_last() const noexcept { return std::chrono::duration<double>(taken - last).count(); }
        /// \brief Since anything at all last arrived, heartbeats included: how long the far end has been silent.
        /// \return Seconds.
        [[nodiscard]] double seconds_since_heard() const noexcept { return std::chrono::duration<double>(taken - last_heard).count(); }
        /// \brief The average over the whole time open.
        /// \return Messages a second; 0 before any time has passed.
        [[nodiscard]] double messages_per_second() const noexcept
        {
            return seconds_open() > 0 ? static_cast<double>(messages) / seconds_open() : 0;
        }
        /// \brief Events a second: another name for `messages_per_second()`.
        /// \return `messages_per_second()`.
        [[nodiscard]] double events_per_second() const noexcept { return messages_per_second(); }
        /// \brief The average over the whole time open.
        /// \return Megabytes (1,000,000 bytes) a second; 0 before any time has passed.
        [[nodiscard]] double megabytes_per_second() const noexcept
        {
            return seconds_open() > 0 ? static_cast<double>(bytes) / 1e6 / seconds_open() : 0;
        }

        /// \brief The rates between an earlier reading of the same end and this one.
        /// \param earlier The earlier reading.
        /// \return The rates; all zero when no time passed between the two.
        [[nodiscard]] transport_rates rate_since(const transport_statistics& earlier) const noexcept
        {
            transport_rates r;
            r.seconds = std::chrono::duration<double>(taken - earlier.taken).count();
            if (r.seconds > 0) {
                r.messages_per_second = static_cast<double>(messages - earlier.messages) / r.seconds;
                r.megabytes_per_second = static_cast<double>(bytes - earlier.bytes) / 1e6 / r.seconds;
            }
            return r;
        }
    };

    /// \brief What a transport with a queue of its own does with a message when the queue is full.
    /// \ingroup core
    ///
    /// The names are `enum_name(policy)`.
    enum class transport_buffer_policy : std::uint8_t {
        refuse,       ///< the new message is not taken, and the caller is told: nothing already taken is lost
        drop_oldest,  ///< the oldest waiting message makes room for it
        keep_latest   ///< one waiting message a key: a newer one with the same key replaces it where it waits
    };

    /// \brief How much a transport's own queue may hold: it is full at whichever limit is reached first.
    /// \ingroup core
    struct transport_buffer_limits {
        std::size_t max_events = 65536;                       ///< messages; a transport may round it up to a power of two
        std::uint64_t max_bytes = std::uint64_t{1} << 30;      ///< bytes of those messages: 1 GiB
        transport_buffer_policy when_full = transport_buffer_policy::refuse;  ///< what happens to the next message

        /// \brief Equality, member by member.
        friend constexpr bool operator==(const transport_buffer_limits&, const transport_buffer_limits&) noexcept = default;
    };

    /// \brief What a transport's own queue holds and has cost, as `buffered()` reports it.
    /// \ingroup core
    struct transport_buffer_statistics {
        std::size_t capacity = 0;          ///< messages it may hold
        std::uint64_t capacity_bytes = 0;  ///< bytes it may hold
        std::size_t depth = 0;             ///< messages waiting now
        std::uint64_t depth_bytes = 0;     ///< their bytes
        std::size_t high_water = 0;        ///< the most messages that have ever waited
        std::uint64_t accepted = 0;        ///< taken into the queue
        std::uint64_t delivered = 0;       ///< handed on from it
        std::uint64_t refused = 0;         ///< not taken because it was full (`refuse`)
        std::uint64_t dropped_oldest = 0;  ///< pushed out to make room (`drop_oldest`)
        std::uint64_t conflated = 0;       ///< replaced where they waited by a newer one (`keep_latest`)
    };

    /// \brief One peer, as `peers()` reports it.
    /// \ingroup core
    struct transport_peer {
        peer_address address;        ///< who
        std::uint64_t messages = 0;  ///< messages from it, or to it
        std::uint64_t bytes = 0;     ///< bytes of those messages
        /// \brief When anything last came from this peer or was answered by it: a message, a ping or a pong. Until
        /// then, when it joined or a message last went to it.
        std::chrono::steady_clock::time_point last_seen{};
        std::chrono::nanoseconds round_trip{0};  ///< from the last ping to its answer; 0 until one has been answered
    };

    /// \brief What happened to a transport. Its name is `enum_name(kind)`.
    /// \ingroup core
    enum class transport_event_kind : std::uint8_t {
        opened,       ///< `open()` succeeded
        peer_joined,  ///< a peer is there: a connection was made, a new sender was heard from
        peer_left,    ///< a peer went away in good order
        lost,         ///< the far end went away or the connection failed
        error,        ///< a message could not be handled (too large for the transport, not decodable): see `detail`
        ping,         ///< a receiver was pinged: `peer` is the sender
        pong,         ///< a sender's ping was answered: `peer` is the receiver
        closed        ///< `close()` of an open end: nothing more is sent or delivered
    };

    /// \brief One thing that happened to a transport after `open()`, as `connect_events` slots are told it.
    /// \ingroup core
    struct transport_event {
        transport_event_kind kind = transport_event_kind::error;  ///< what happened
        peer_address peer;   ///< the peer it is about; not `valid()` when it is not about one peer
        std::string detail;  ///< the reason, for `lost` and `error`; may be empty
    };

    /// \brief What `connect` and `connect_events` hand back: a small copyable handle on one connected slot.
    ///
    /// Default-constructed it is not connected. An implementation makes one from two callables, so it can wrap the
    /// connection type of whatever signal it keeps its slots in. Copies share the connection: `disconnect()` on any
    /// of them disconnects it, once. Destroying the handle does not disconnect.
    /// \ingroup core
    class transport_subscription {
    public:
        /// \brief A handle on nothing: `connected()` is `false`.
        transport_subscription() noexcept = default;

        /// \brief A handle that disconnects by calling `disconnect` (at most once) and asks `connected`.
        /// \tparam Disconnect A callable `void()`.
        /// \tparam Connected  A callable returning something convertible to `bool`.
        /// \param disconnect Disconnects the slot.
        /// \param connected  Whether the slot is still connected, as far as the implementation knows.
        template <std::invocable Disconnect, std::predicate Connected>
        transport_subscription(Disconnect disconnect, Connected connected)
            : state_(std::make_shared<state>(std::move(disconnect), std::move(connected)))
        {
        }

        /// \brief Disconnects the slot: it is not called again. Does nothing the second time, on this or any copy.
        void disconnect()
        {
            if (state_ && !state_->done.exchange(true, std::memory_order_acq_rel))
                state_->disconnect();
        }

        /// \brief Whether the slot is still connected.
        /// \return `false` for a default-constructed handle, after `disconnect()` on any copy, and when the
        /// implementation says the connection has gone.
        [[nodiscard]] bool connected() const
        {
            return state_ && !state_->done.load(std::memory_order_acquire) && static_cast<bool>(state_->connected());
        }

    private:
        struct state {
            template <typename Disconnect, typename Connected>
            state(Disconnect d, Connected c) : disconnect(std::move(d)), connected(std::move(c))
            {
            }
            std::function<void()> disconnect;
            std::function<bool()> connected;
            std::atomic<bool> done{false};
        };

        std::shared_ptr<state> state_;
    };

    /// \brief The slot a receiver of `S` calls with each message and who sent it: the run-time form.
    /// \ingroup core
    /// \tparam S The message type.
    template <typename S>
    using transport_slot = std::function<void(const S&, const peer_address&)>;

    /// \brief The slot either end calls with each event.
    /// \ingroup core
    using transport_event_slot = std::function<void(const transport_event&)>;

    /// \brief The handler that does nothing: the default of a receiver that takes a handler type, so one built
    /// without a handler pays for none.
    /// \ingroup core
    struct no_transport_handler {
        /// \brief Does nothing with a message.
        /// \tparam S The message type.
        template <typename S>
        constexpr void operator()(const S&, const peer_address&) const noexcept
        {
        }
    };

    /// \brief A message type, text or binary: `byte_viewable`, and made from received bytes
    /// (`constructible_from_bytes`).
    ///
    /// `std::string_view`, `std::string`, `std::span<const std::byte>`, `std::vector<std::uint8_t>` and
    /// `std::vector<std::byte>` are; arrays, pointers, `fixed_string`, `inplace_string` and wide strings are not.
    /// \ingroup core
    template <typename S>
    concept transport_message = constructible_from_bytes<S>;

    /// \brief A handler of `S` messages: callable with `(const S&, const peer_address&)`. The compile-time form of a
    /// slot.
    /// \ingroup core
    template <typename H, typename S>
    concept transport_handler = std::invocable<H&, const S&, const peer_address&>;

    /// \brief A handler that also takes events: callable with `(const transport_event&)`.
    /// \ingroup core
    template <typename H>
    concept transport_event_handler = std::invocable<H&, const transport_event&>;

    /// \brief What both ends have: `open`, `close`, `statistics`, `peers`, `error` and `connect_events`.
    /// \ingroup core
    template <typename T>
    concept transport_end = requires(T& t, const T& c, transport_event_slot events) {
        { t.open() } -> std::same_as<bool>;
        t.close();
        { c.statistics() } -> std::same_as<transport_statistics>;
        { c.peers() } -> std::same_as<std::vector<transport_peer>>;
        { c.error() } -> std::convertible_to<std::string>;
        { t.connect_events(std::move(events)) } -> std::same_as<transport_subscription>;
    };

    /// \brief An end with a queue of its own between the caller and the carrier: it says what the queue holds.
    /// \ingroup core
    /// \tparam T the end.
    template <typename T>
    concept buffered_transport_end = transport_end<T> && requires(const T& c) {
        { c.buffered() } -> std::same_as<transport_buffer_statistics>;
    };

    /// \brief A sender of `S` messages: a `transport_end` with `broadcast(m)`, `send(m, to)` and `ping()`.
    /// \ingroup core
    template <typename T, typename S>
    concept transport_sender_like = transport_end<T> && requires(T& t, const S& m, const peer_address& to) {
        { t.broadcast(m) } -> std::same_as<bool>;
        { t.send(m, to) } -> std::same_as<bool>;
        { t.ping() } -> std::same_as<bool>;
    };

    /// \brief A receiver of `S` messages: a `transport_end` with `connect(slot)`.
    /// \ingroup core
    template <typename T, typename S>
    concept transport_receiver_like = transport_end<T> && requires(T& t, transport_slot<S> slot) {
        { t.connect(std::move(slot)) } -> std::same_as<transport_subscription>;
    };

    /// \brief `transport_message<S>` as a `bool`.
    /// \ingroup core
    /// \tparam S The type.
    template <typename S>
    inline constexpr bool is_transport_message_v = transport_message<S>;
    /// \brief `transport_handler<H, S>` as a `bool`.
    /// \ingroup core
    /// \tparam H The handler.
    /// \tparam S The message type.
    template <typename H, typename S>
    inline constexpr bool is_transport_handler_v = transport_handler<H, S>;
    /// \brief `transport_event_handler<H>` as a `bool`.
    /// \ingroup core
    /// \tparam H The handler.
    template <typename H>
    inline constexpr bool is_transport_event_handler_v = transport_event_handler<H>;
    /// \brief `transport_sender_like<T, S>` as a `bool`.
    /// \ingroup core
    /// \tparam T The sender.
    /// \tparam S The message type.
    template <typename T, typename S>
    inline constexpr bool is_transport_sender_v = transport_sender_like<T, S>;
    /// \brief `transport_receiver_like<T, S>` as a `bool`.
    /// \ingroup core
    /// \tparam T The receiver.
    /// \tparam S The message type.
    template <typename T, typename S>
    inline constexpr bool is_transport_receiver_v = transport_receiver_like<T, S>;

    /// \brief Tells a handler an event, if it takes events: what a model with a handler calls for each one.
    ///
    /// Decided at compile time: for a handler that is not callable with a `transport_event` this is no code.
    /// \ingroup core
    /// \tparam H The handler's type.
    /// \param handler The handler.
    /// \param event   The event.
    template <typename H>
    constexpr void notify_transport_handler(H& handler, const transport_event& event)
    {
        first_match{[](transport_event_handler auto& h, const transport_event& e) { h(e); },
                    [](auto&, const transport_event&) noexcept {}}(handler, event);
    }

    /// \brief The totals every transport keeps, the same way.
    ///
    /// Counting is two relaxed additions and one store a message; reading takes no lock, so asking never slows the
    /// transport. Any thread may count and any thread may read.
    /// \ingroup core
    class transport_counters {
    public:
        /// \brief The statistics' clock.
        using clock = transport_statistics::clock;

        /// \brief Starts the totals again from zero, opened now: call it as `open()` succeeds.
        void open() noexcept
        {
            const auto now = clock::now().time_since_epoch().count();
            messages_.store(0, std::memory_order_relaxed);
            bytes_.store(0, std::memory_order_relaxed);
            dropped_.store(0, std::memory_order_relaxed);
            pings_.store(0, std::memory_order_relaxed);
            pongs_.store(0, std::memory_order_relaxed);
            heard_.store(now, std::memory_order_relaxed);
            opened_.store(now, std::memory_order_relaxed);
            last_.store(now, std::memory_order_relaxed);
        }

        /// \brief Counts one message of `bytes`, now.
        /// \param bytes Its payload size.
        void count(std::size_t bytes) noexcept { count(1, bytes, clock::now()); }
        /// \brief Counts a batch of messages that went or came at `when`.
        /// \param messages How many.
        /// \param bytes    Their payload, in total.
        /// \param when     When the last of them went or came.
        void count(std::uint64_t messages, std::uint64_t bytes, clock::time_point when) noexcept
        {
            messages_.fetch_add(messages, std::memory_order_relaxed);
            bytes_.fetch_add(bytes, std::memory_order_relaxed);
            last_.store(when.time_since_epoch().count(), std::memory_order_relaxed);
        }
        /// \brief Counts messages that were not sent, or were received cut short.
        /// \param n How many.
        void drop(std::uint64_t n = 1) noexcept { dropped_.fetch_add(n, std::memory_order_relaxed); }

        /// \brief Records that something arrived, now: a receiver calls it with each message, either end with each
        /// heartbeat that comes in.
        void heard() noexcept { heard(clock::now()); }
        /// \brief Records that something arrived at `when`.
        /// \param when When.
        void heard(clock::time_point when) noexcept { heard_.store(when.time_since_epoch().count(), std::memory_order_relaxed); }
        /// \brief Counts pings: sent by a sender, received by a receiver.
        /// \param n How many.
        void ping(std::uint64_t n = 1) noexcept { pings_.fetch_add(n, std::memory_order_relaxed); }
        /// \brief Counts answers: received by a sender, sent by a receiver.
        /// \param n How many.
        void pong(std::uint64_t n = 1) noexcept { pongs_.fetch_add(n, std::memory_order_relaxed); }

        /// \brief The totals now.
        /// \param connections What `transport_statistics::connections` is to say.
        /// \return The statistics, `taken` now.
        [[nodiscard]] transport_statistics read(std::size_t connections) const noexcept
        {
            transport_statistics s;
            s.connections = connections;
            s.messages = messages_.load(std::memory_order_relaxed);
            s.bytes = bytes_.load(std::memory_order_relaxed);
            s.dropped = dropped_.load(std::memory_order_relaxed);
            s.opened = clock::time_point(clock::duration(opened_.load(std::memory_order_relaxed)));
            s.last = clock::time_point(clock::duration(last_.load(std::memory_order_relaxed)));
            s.pings = pings_.load(std::memory_order_relaxed);
            s.pongs = pongs_.load(std::memory_order_relaxed);
            s.last_heard = clock::time_point(clock::duration(heard_.load(std::memory_order_relaxed)));
            s.taken = clock::now();
            if (s.last > s.taken)
                s.last = s.taken;
            if (s.last_heard > s.taken)
                s.last_heard = s.taken;
            return s;
        }

    private:
        std::atomic<std::uint64_t> messages_{0};
        std::atomic<std::uint64_t> bytes_{0};
        std::atomic<std::uint64_t> dropped_{0};
        std::atomic<clock::rep> opened_{0};
        std::atomic<clock::rep> last_{0};
        std::atomic<std::uint64_t> pings_{0};
        std::atomic<std::uint64_t> pongs_{0};
        std::atomic<clock::rep> heard_{0};
    };

    static_assert(transport_message<std::string> && transport_message<std::string_view>,
                  "snicholls::transport_message no longer holds for std::string and std::string_view");
    static_assert(transport_handler<no_transport_handler, std::string_view> && !transport_event_handler<no_transport_handler>,
                  "snicholls::no_transport_handler takes messages and no events");

} // namespace snicholls

#endif // snicholls_core_concepts_message_transport_hpp
