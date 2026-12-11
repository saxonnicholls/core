//
//  message_transport_typed.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Typed messages: a value in, the same value out, over any message transport, by any value codec.
//

/// \file
/// \brief `snicholls::typed_sender`, `typed_receiver` and `typed_handler`: values instead of bytes, over any message
/// transport, by any value codec.
/// \ingroup core
///
/// **Overview.** Two choices, made apart: what carries the bytes (any `transport_sender_like` or
/// `transport_receiver_like`, of any message type, `concepts/message_transport.hpp`) and how a value becomes bytes
/// (a `value_codec`, `concepts/value_codec.hpp`). Changing either leaves the other, and the code that publishes and
/// listens, as they were.
///
/// - `typed_sender<T, Codec, Sender>` owns a sender and a codec: `broadcast(value)` and `send(value, to)` take a `T`.
///   A codec with `view` (`viewing_value_codec`) is not asked to encode, and nothing is copied before the transport's
///   send when the transport's message type is a view. Otherwise the bytes are encoded into a buffer each sending
///   thread keeps, so a send allocates only if the codec does.
/// - `typed_receiver<T, Codec, Receiver>` owns a receiver and a codec: `connect(slot)` takes a slot of `(const T&,
///   const peer_address&)`. This is the run-time form: each typed slot is one slot of the transport that decodes the
///   message and calls it.
/// - `typed_handler<T, Codec, F>` is the form with no type erasure: a handler (callable with a message and who sent
///   it) that decodes once and calls `F` with the value directly. Give it to a receiver that takes a handler type
///   (`memory_transport_receiver`, or a transport above core) and a decoded value reaches `F` with no
///   `std::function` anywhere. If `F` also takes a `transport_event`, the transport's events go to it too.
///
/// \snippet interfaces/message_transport_typed_demo.cpp typed
///
/// \snippet interfaces/message_transport_typed_demo.cpp handler
///
/// **A message that does not decode** calls no slot and no `F`. It is counted (`undecoded()`) and reported as a
/// `transport_event` of kind `error`, its `peer` the sender and its `detail` the codec's reason: by `typed_receiver`
/// to the slots connected through its own `connect_events`, and by `typed_handler` to `F` when `F` takes events.
///
/// **Relationships.** `concepts/message_transport.hpp`, `concepts/value_codec.hpp`,
/// `interfaces/value_codec_reference.hpp` (`raw_value_codec`), `interfaces/message_transport_reference.hpp`;
/// `reflect/string_access.hpp` (`as_bytes_view`, `from_bytes_view`: the bytes of any message type). Group: \ref core.
///
/// **Implementations / variants.** The three class templates; `make_typed_handler<T>(codec, f)` deduces the rest.
///
/// **Guarantees.** Thread safety, ordering and delivery are the transport's. All three are holders with no special
/// members: they move when what they hold moves, and release everything when destroyed (a `typed_receiver`'s slots
/// go with its receiver). A `typed_receiver`'s state that its slots use lives on the heap, so it may be moved while
/// open. `typed_handler` is copyable when `Codec` and `F` are; its copies share one count of undecoded messages, so
/// the count can be read from a copy kept outside the receiver that holds the handler. An exception from a slot or
/// from `F` is not caught: it propagates as the transport lets it. An exception from the codec's `decode` is caught
/// and becomes the count and the event.
///
/// **Errors.** `open()` and `error()` are the transport's. `broadcast` and `send` propagate what the codec's `encode`
/// throws.
///
/// **Performance.** A typed send with a viewing codec is the transport's send; a typed delivery is one `decode`
/// more. On the reference (Intel Xeon W-3245, macOS, AppleClang 17, Release, 2026-12-11), a 32-byte quote by
/// `raw_value_codec`: 111 ns to a `typed_handler`, the same as raw bytes to a handler; 118 ns to one typed slot;
/// 121 ns when the codec has no view and encodes into the buffer. Measured in
/// `benchmarks/interfaces/message_transport_reference_benchmark.cpp` (see BENCHMARKS.md).
///
/// **Tests and demos.** `tests/interfaces/message_transport_typed_test.cpp`,
/// `demos/interfaces/message_transport_typed_demo.cpp`.
///
/// **Dependencies.** `<atomic>`, `<cstdint>`, `<exception>`, `<functional>`, `<memory>`, `<mutex>`, `<optional>`,
/// `<string>`, `<string_view>`, `<utility>`, `<vector>`, `concepts/message_transport.hpp`, `concepts/value_codec.hpp`,
/// `first_match.hpp`.
///
/// **Known issues.** Each typed slot of a `typed_receiver` decodes for itself: with three slots a message is decoded
/// three times, and one that does not decode is counted and reported three times. For one decode a message use one
/// slot, or a `typed_handler`. The transport's own event slots are not told of a message that does not decode: the
/// transport handled it.
///
/// **Status.** New in 0.30.0. Experimental, with the contracts.

#ifndef snicholls_core_interfaces_message_transport_typed_hpp
#define snicholls_core_interfaces_message_transport_typed_hpp

#include <snicholls/core/concepts/message_transport.hpp>
#include <snicholls/core/concepts/value_codec.hpp>
#include <snicholls/core/first_match.hpp>

#include <atomic>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace snicholls {

    namespace detail {
        // Decodes a message and calls f with the value; bad(reason) if it is not one. f's own exceptions are not caught.
        template <typename T, typename Codec, typename S, typename F, typename Bad>
        void typed_deliver(const Codec& codec, const S& message, const peer_address& from, F& f, Bad&& bad)
        {
            const std::string_view bytes = from_bytes_view<std::string_view>(as_bytes_view(message));
            std::optional<T> value;
            try {
                value.emplace(codec.template decode<T>(bytes));
            } catch (const std::exception& e) {
                bad(std::string("a message of ") + std::to_string(bytes.size()) + " bytes did not decode: " + e.what());
                return;
            } catch (...) {
                bad(std::string("a message of ") + std::to_string(bytes.size()) + " bytes did not decode");
                return;
            }
            f(std::as_const(*value), from);
        }
    } // namespace detail

    /// \brief A sender of `T` values: a transport's sender and a codec, owned.
    /// \ingroup core
    /// \tparam T      The value type.
    /// \tparam Codec  A `value_codec<T>`.
    /// \tparam Sender A `transport_sender_like` of its own `message_type`, any `transport_message`.
    template <typename T, typename Codec, typename Sender>
        requires value_codec<Codec, T> && transport_sender_like<Sender, typename Sender::message_type>
    class typed_sender {
    public:
        /// \brief The value type.
        using value_type = T;
        /// \brief The transport's message type.
        using message_type = typename Sender::message_type;

        /// \brief Takes the sender and the codec.
        /// \param sender The transport's sender; moved in.
        /// \param codec  The codec.
        explicit typed_sender(Sender sender, Codec codec = Codec{}) : sender_(std::move(sender)), codec_(std::move(codec)) {}

        /// \brief The transport's `open()`.
        /// \return As the transport.
        bool open() { return sender_.open(); }
        /// \brief The transport's `close()`.
        void close() { sender_.close(); }

        /// \brief One value to every peer.
        /// \param value The value.
        /// \return As the transport's `broadcast`.
        bool broadcast(const T& value)
        {
            return with_bytes(value, [this](const message_type& message) { return sender_.broadcast(message); });
        }
        /// \brief One value to one peer.
        /// \param value The value.
        /// \param to    The peer, named as `peers()` names it.
        /// \return As the transport's `send`.
        bool send(const T& value, const peer_address& to)
        {
            return with_bytes(value, [this, &to](const message_type& message) { return sender_.send(message, to); });
        }
        /// \brief The transport's `ping()`.
        /// \return As the transport.
        bool ping() { return sender_.ping(); }

        /// \brief The transport's totals.
        /// \return Them.
        [[nodiscard]] transport_statistics statistics() const { return sender_.statistics(); }
        /// \brief The transport's peers.
        /// \return Them.
        [[nodiscard]] std::vector<transport_peer> peers() const { return sender_.peers(); }
        /// \brief The transport's `error()`.
        /// \return It.
        [[nodiscard]] std::string error() const { return std::string(sender_.error()); }
        /// \brief The transport's `connect_events`, unchanged.
        /// \param slot The slot.
        /// \return The transport's handle.
        transport_subscription connect_events(transport_event_slot slot) { return sender_.connect_events(std::move(slot)); }

        /// \brief The transport's sender.
        /// \return It.
        [[nodiscard]] Sender& transport() noexcept { return sender_; }
        /// \brief The transport's sender.
        /// \return It.
        [[nodiscard]] const Sender& transport() const noexcept { return sender_; }
        /// \brief The codec.
        /// \return It.
        [[nodiscard]] const Codec& codec() const noexcept { return codec_; }

    private:
        // Calls send(message) with the value's bytes as the transport's message type.
        template <typename Send>
        bool with_bytes(const T& value, Send&& send) const
        {
            const auto as_message = [](std::string_view bytes) { return from_bytes_view<message_type>(as_bytes_view(bytes)); };
            return first_match{
                // the value's bytes in place: nothing encoded, nothing copied
                [&](const viewing_value_codec<T> auto& codec) { return send(as_message(std::string_view(codec.view(value)))); },
                [&](const auto& codec) {
                    // This thread's buffer, taken for the call: a slot that sends from inside a delivery finds it
                    // gone and uses its own, so the bytes being delivered are never overwritten.
                    thread_local std::string kept;
                    std::string buffer = std::move(kept);
                    codec.encode(value, buffer);
                    const bool sent = send(as_message(buffer));
                    kept = std::move(buffer);
                    return sent;
                }}(codec_);
        }

        Sender sender_;
        Codec codec_;
    };

    /// \brief A receiver of `T` values: a transport's receiver and a codec, owned. The run-time form: slots.
    /// \ingroup core
    /// \tparam T        The value type.
    /// \tparam Codec    A `value_codec<T>`.
    /// \tparam Receiver A `transport_receiver_like` of its own `message_type`, any `transport_message`.
    template <typename T, typename Codec, typename Receiver>
        requires value_codec<Codec, T> && transport_receiver_like<Receiver, typename Receiver::message_type>
    class typed_receiver {
    public:
        /// \brief The value type.
        using value_type = T;
        /// \brief The transport's message type.
        using message_type = typename Receiver::message_type;
        /// \brief The slot `connect` takes: called with each value and who sent it.
        using slot_type = std::function<void(const T&, const peer_address&)>;

        /// \brief Takes the receiver and the codec.
        /// \param receiver The transport's receiver; moved in.
        /// \param codec    The codec.
        explicit typed_receiver(Receiver receiver, Codec codec = Codec{})
            : state_(std::make_shared<state>(std::move(codec))), receiver_(std::move(receiver))
        {
        }

        /// \brief The transport's `open()`.
        /// \return As the transport.
        bool open() { return receiver_.open(); }
        /// \brief The transport's `close()`.
        void close() { receiver_.close(); }

        /// \brief Connects a slot called with each value and who sent it: one slot of the transport, which decodes
        /// the message and calls `slot`. A message that does not decode does not reach it.
        /// \param slot The slot.
        /// \return The transport's handle.
        transport_subscription connect(slot_type slot)
        {
            return receiver_.connect([state = state_, slot = std::move(slot)](const message_type& message, const peer_address& from) {
                detail::typed_deliver<T>(state->codec, message, from, slot,
                                         [&](std::string reason) { state->undecodable(from, std::move(reason)); });
            });
        }

        /// \brief The transport's totals: messages, decodable or not.
        /// \return Them.
        [[nodiscard]] transport_statistics statistics() const { return receiver_.statistics(); }
        /// \brief The transport's peers.
        /// \return Them.
        [[nodiscard]] std::vector<transport_peer> peers() const { return receiver_.peers(); }
        /// \brief The transport's `error()`.
        /// \return It.
        [[nodiscard]] std::string error() const { return std::string(receiver_.error()); }
        /// \brief Connects a slot told the transport's events, and an `error` event for each message that does not
        /// decode.
        /// \param slot The slot.
        /// \return The handle that disconnects it from both.
        transport_subscription connect_events(transport_event_slot slot)
        {
            auto shared = std::make_shared<event_entry>(std::move(slot));
            transport_subscription transport = receiver_.connect_events([shared](const transport_event& event) {
                if (shared->active.load(std::memory_order_acquire))
                    shared->slot(event);
            });
            {
                const std::lock_guard<std::recursive_mutex> lock(state_->mutex);
                state_->events.push_back(shared);
            }
            const std::weak_ptr<state> weak = state_;
            return transport_subscription(
                [weak, shared, transport]() mutable {
                    transport.disconnect();
                    if (const auto s = weak.lock())
                        s->remove(shared);
                    else
                        shared->active.store(false, std::memory_order_release);
                },
                [shared] { return shared->active.load(std::memory_order_acquire); });
        }
        /// \brief How many times a message arrived for a slot and was not a `T`.
        /// \return The count.
        [[nodiscard]] std::uint64_t undecoded() const noexcept { return state_->undecoded.load(std::memory_order_relaxed); }

        /// \brief The transport's receiver.
        /// \return It.
        [[nodiscard]] Receiver& transport() noexcept { return receiver_; }
        /// \brief The transport's receiver.
        /// \return It.
        [[nodiscard]] const Receiver& transport() const noexcept { return receiver_; }
        /// \brief The codec.
        /// \return It.
        [[nodiscard]] const Codec& codec() const noexcept { return state_->codec; }

    private:
        struct event_entry {
            explicit event_entry(transport_event_slot s) : slot(std::move(s)) {}
            transport_event_slot slot;
            std::atomic<bool> active{true};
        };

        // What the slots use: on the heap, so the receiver may be moved while messages arrive.
        struct state {
            explicit state(Codec c) : codec(std::move(c)) {}

            void undecodable(const peer_address& from, std::string reason)
            {
                undecoded.fetch_add(1, std::memory_order_relaxed);
                const transport_event event{transport_event_kind::error, from, std::move(reason)};
                // Held while the slots run, so a slot is not called once disconnect() has returned; recursive, so a
                // slot may disconnect itself or connect another.
                const std::lock_guard<std::recursive_mutex> lock(mutex);
                const std::vector<std::shared_ptr<event_entry>> now = events;
                for (const std::shared_ptr<event_entry>& entry : now)
                    if (entry->active.load(std::memory_order_acquire))
                        entry->slot(event);
            }

            void remove(const std::shared_ptr<event_entry>& entry)
            {
                const std::lock_guard<std::recursive_mutex> lock(mutex);
                entry->active.store(false, std::memory_order_release);
                std::erase(events, entry);
            }

            Codec codec;
            std::atomic<std::uint64_t> undecoded{0};
            std::recursive_mutex mutex;
            std::vector<std::shared_ptr<event_entry>> events;
        };

        std::shared_ptr<state> state_;
        Receiver receiver_;   // last: it stops before what its slots use goes
    };

    /// \brief A handler that decodes each message once and calls `F` with the value: typed delivery with no type
    /// erasure.
    ///
    /// Callable with any message type and who sent it, so it is a `transport_handler` of every transport. If `F` is
    /// also callable with a `transport_event`, so is this (it forwards the transport's events to `F`), and a message
    /// that does not decode is reported to `F` as an `error` event.
    /// \ingroup core
    /// \tparam T     The value type.
    /// \tparam Codec A `value_codec<T>`.
    /// \tparam F     A callable with `(const T&, const peer_address&)`, and optionally with `(const transport_event&)`
    ///               (an `overloaded` of two lambdas).
    template <typename T, typename Codec, typename F>
        requires value_codec<Codec, T> && std::invocable<F&, const T&, const peer_address&>
    class typed_handler {
    public:
        /// \brief The value type.
        using value_type = T;

        /// \brief Takes the codec and the function.
        /// \param codec The codec.
        /// \param f     Called with each decoded value and who sent it.
        typed_handler(Codec codec, F f)
            : codec_(std::move(codec)), f_(std::move(f)), undecoded_(std::make_shared<std::atomic<std::uint64_t>>(0))
        {
        }

        /// \brief Decodes `message` and calls the function with the value; counts it, and tells the function an
        /// `error` event if it takes events, when it does not decode.
        /// \tparam S The transport's message type.
        /// \param message The message.
        /// \param from    Who sent it.
        template <transport_message S>
        void operator()(const S& message, const peer_address& from)
        {
            detail::typed_deliver<T>(codec_, message, from, f_, [&](std::string reason) {
                undecoded_->fetch_add(1, std::memory_order_relaxed);
                notify_transport_handler(f_, transport_event{transport_event_kind::error, from, std::move(reason)});
            });
        }

        /// \brief Forwards one of the transport's events to the function. Only there when the function takes events.
        /// \param event The event.
        void operator()(const transport_event& event)
            requires transport_event_handler<F>
        {
            f_(event);
        }

        /// \brief How many messages arrived and were not a `T`, counted by this handler and every copy of it.
        /// \return The count.
        [[nodiscard]] std::uint64_t undecoded() const noexcept { return undecoded_->load(std::memory_order_relaxed); }
        /// \brief The function.
        /// \return It.
        [[nodiscard]] F& function() noexcept { return f_; }
        /// \brief The function.
        /// \return It.
        [[nodiscard]] const F& function() const noexcept { return f_; }
        /// \brief The codec.
        /// \return It.
        [[nodiscard]] const Codec& codec() const noexcept { return codec_; }

    private:
        Codec codec_;
        F f_;
        std::shared_ptr<std::atomic<std::uint64_t>> undecoded_;   // shared with copies: readable from outside a receiver
    };

    /// \brief A `typed_handler` of `T` with the codec's and the function's types deduced:
    /// `make_typed_handler<quote>(raw_value_codec{}, [](const quote&, const peer_address&) {...})`.
    /// \ingroup core
    /// \tparam T     The value type; given.
    /// \tparam Codec The codec's type; deduced.
    /// \tparam F     The function's type; deduced.
    /// \param codec The codec.
    /// \param f     Called with each decoded value and who sent it.
    /// \return The handler.
    template <typename T, typename Codec, typename F>
        requires value_codec<Codec, T> && std::invocable<F&, const T&, const peer_address&>
    [[nodiscard]] typed_handler<T, Codec, F> make_typed_handler(Codec codec, F f)
    {
        return typed_handler<T, Codec, F>(std::move(codec), std::move(f));
    }

} // namespace snicholls

#endif // snicholls_core_interfaces_message_transport_typed_hpp
