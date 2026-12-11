//
//  message_transport.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The pure virtual form of the message transport contract, for a transport chosen at run time, with the adapters
//  both ways.
//

/// \file
/// \brief `snicholls::transport_sender<S>` and `transport_receiver<S>`: the virtual twins of `transport_sender_like`
/// and `transport_receiver_like`, and the adapters both ways.
/// \ingroup core
///
/// **Overview.** A program that chooses its transport where it is configured (UDP on the trading network, TCP to a
/// subscriber across a firewall, in memory under test) holds it by pointer:
/// `std::unique_ptr<transport_sender<std::string_view>>`. The two interfaces have exactly the operations of the
/// contract in `concepts/message_transport.hpp`, which is where the contract is written. The adapters:
/// - `transport_sender_adapter<Impl, S>` and `transport_receiver_adapter<Impl, S>`: the interface implemented by
///   forwarding to a model, built in place and held by value, or bound to one when `Impl` is a reference (a view);
/// - `any_transport_sender<S>` and `any_transport_receiver<S>`: a value owning a `std::unique_ptr` to the interface,
///   which models the concept, so each form can be used where the other is asked for.
///
/// \snippet interfaces/message_transport_demo.cpp virtual
///
/// The virtual form is the run-time form throughout: a receiver behind the interface is reached through slots
/// (`std::function`). A receiver that must pay for no type erasure is used as its own type, with a handler
/// (`concepts/message_transport.hpp`, "The lowest-cost form"); an adapter over such a model keeps the model's
/// handler, so both paths work at once.
///
/// **Relationships.** `concepts/message_transport.hpp` (the contract, the traits and concepts, the values),
/// `interfaces/message_transport_reference.hpp`, `interfaces/message_transport_conformance.hpp`,
/// `interfaces/message_transport_typed.hpp`. Group: \ref core.
///
/// **Implementations / variants.** The adapters over any model; `memory_transport`'s ends through them. ts-moveables'
/// transports are models, adapted where a run-time choice is wanted.
///
/// **Guarantees.** The adapters add one virtual call and nothing else: thread safety, ordering and exception
/// behaviour are the model's. `any_transport_sender` and `any_transport_receiver` are moveable and own what they
/// hold: a moved-from one is empty, and may be destroyed or assigned to. Calling an operation on an empty one is
/// undefined (test it with `operator bool`).
///
/// **Errors.** None of their own.
///
/// **Performance.** One virtual call an operation: 114 ns against 111 ns a message on the reference (Intel Xeon
/// W-3245, macOS, AppleClang 17, Release, 2026-12-11), measured in
/// `benchmarks/interfaces/message_transport_reference_benchmark.cpp`.
///
/// **Tests and demos.** `tests/interfaces/message_transport_test.cpp` (the kit through every form),
/// `demos/interfaces/message_transport_demo.cpp`.
///
/// **Dependencies.** `<concepts>`, `<memory>`, `<string>`, `<type_traits>`, `<utility>`, `<vector>`,
/// `concepts/message_transport.hpp`.
///
/// **Known issues.** The accessor of the wrappers is `get()`, not
/// `interface()`: `interface` is a macro in the Windows headers.
///
/// **Status.** New in 0.30.0. Experimental until two real implementations pass the kit.

#ifndef snicholls_core_interfaces_message_transport_hpp
#define snicholls_core_interfaces_message_transport_hpp

#include <snicholls/core/concepts/message_transport.hpp>

#include <concepts>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace snicholls {

    /// \brief A sender of whole messages, chosen at run time: the virtual twin of `transport_sender_like`.
    /// \ingroup core
    /// \tparam S The message type.
    template <transport_message S>
    class transport_sender {
    public:
        /// \brief The message type.
        using message_type = S;
        /// \brief The slot `connect_events` takes.
        using event_slot_type = transport_event_slot;

        /// \brief Destroys the sender.
        virtual ~transport_sender() = default;

        /// \brief Makes it ready to send. Once.
        /// \return `false` if it could not, and `error()` says why.
        virtual bool open() = 0;
        /// \brief Sends nothing more: `broadcast` and `send` then return `false`. Safe to call twice.
        virtual void close() = 0;
        /// \brief One message to every peer. Never waits.
        /// \param message The message, whole.
        /// \return `false`: closed, or it reached nobody it was meant for.
        virtual bool broadcast(const S& message) = 0;
        /// \brief One message to one peer. Never waits.
        /// \param message The message, whole.
        /// \param to      The peer, named as `peers()` names it.
        /// \return `false`: closed, or it could not be sent to that peer.
        virtual bool send(const S& message, const peer_address& to) = 0;
        /// \brief Asks every peer to answer: a heartbeat. Never waits; the answers arrive as `pong` events and in
        /// `peers()`. No message slot is called for a ping or its answer, and neither is counted as a message.
        /// \return `false`: closed, or there was nobody to ask.
        virtual bool ping() = 0;
        /// \brief The totals since `open()`, from any thread, without stopping the transport.
        /// \return Them.
        virtual transport_statistics statistics() const = 0;
        /// \brief Each peer with its own totals, when it was last seen and the round trip of the last ping.
        /// \return Them.
        virtual std::vector<transport_peer> peers() const = 0;
        /// \brief Why the last `open()` failed.
        /// \return The reason; empty when it did not fail.
        virtual std::string error() const = 0;
        /// \brief Connects a slot told what happens to the sender after `open()`.
        /// \param slot The slot; called on the thread where the event happens.
        /// \return The handle that disconnects it.
        virtual transport_subscription connect_events(event_slot_type slot) = 0;

    protected:
        /// \brief Constructs the base.
        transport_sender() = default;
        /// \brief Copies the base.
        transport_sender(const transport_sender&) = default;
        /// \brief Assigns the base.
        /// \return `*this`.
        transport_sender& operator=(const transport_sender&) = default;
    };

    /// \brief A receiver of whole messages, chosen at run time: the virtual twin of `transport_receiver_like`.
    /// \ingroup core
    /// \tparam S The message type.
    template <transport_message S>
    class transport_receiver {
    public:
        /// \brief The message type.
        using message_type = S;
        /// \brief The slot `connect` takes: called with each message and who sent it.
        using slot_type = transport_slot<S>;
        /// \brief The slot `connect_events` takes.
        using event_slot_type = transport_event_slot;

        /// \brief Destroys the receiver.
        virtual ~transport_receiver() = default;

        /// \brief Starts receiving. Connect the slots that must not miss the first message before it.
        /// \return `false` if it could not, and `error()` says why.
        virtual bool open() = 0;
        /// \brief Stops receiving: no slot is called after it returns, unless it is called from a slot. Safe to call
        /// twice.
        virtual void close() = 0;
        /// \brief Connects a slot called with each message and who sent it, on the receiving thread, one message at a
        /// time, in the order they arrived.
        /// \param slot The slot; a view passed to it is good until it returns.
        /// \return The handle that disconnects it.
        virtual transport_subscription connect(slot_type slot) = 0;
        /// \brief The totals since `open()`, from any thread, without stopping the transport.
        /// \return Them.
        virtual transport_statistics statistics() const = 0;
        /// \brief Each peer with its own totals and when it was last seen (a message or a ping).
        /// \return Them.
        virtual std::vector<transport_peer> peers() const = 0;
        /// \brief Why the last `open()` failed.
        /// \return The reason; empty when it did not fail.
        virtual std::string error() const = 0;
        /// \brief Connects a slot told what happens to the receiver after `open()`.
        /// \param slot The slot; called on the thread where the event happens.
        /// \return The handle that disconnects it.
        virtual transport_subscription connect_events(event_slot_type slot) = 0;

    protected:
        /// \brief Constructs the base.
        transport_receiver() = default;
        /// \brief Copies the base.
        transport_receiver(const transport_receiver&) = default;
        /// \brief Assigns the base.
        /// \return `*this`.
        transport_receiver& operator=(const transport_receiver&) = default;
    };

    /// \brief `transport_sender<S>` implemented by forwarding to a model: built in place and held by value, or bound
    /// to one when `Impl` is a reference.
    /// \ingroup core
    /// \tparam Impl The model, or a reference to one.
    /// \tparam S    The message type; the model's `message_type` unless given.
    template <typename Impl, typename S = typename std::remove_reference_t<Impl>::message_type>
    class transport_sender_adapter final : public transport_sender<S> {
        static_assert(transport_sender_like<std::remove_reference_t<Impl>, S>,
                      "snicholls::transport_sender_adapter: Impl needs open, close, broadcast, send, ping, statistics, "
                      "peers, error and connect_events as concepts/message_transport.hpp gives them");

    public:
        /// \brief The model's type.
        using implementation_type = std::remove_reference_t<Impl>;

        /// \brief Constructs (or binds) the model from `args`.
        /// \tparam Args The arguments' types.
        /// \param args The arguments.
        template <typename... Args>
            requires std::constructible_from<Impl, Args...>
        explicit transport_sender_adapter(Args&&... args) : impl_(std::forward<Args>(args)...)
        {
        }

        /// \brief The model.
        /// \return It.
        implementation_type& implementation() noexcept { return impl_; }
        /// \brief The model.
        /// \return It.
        const implementation_type& implementation() const noexcept { return impl_; }

        /// \brief Forwards to the model.
        /// \return As the model.
        bool open() override { return impl_.open(); }
        /// \brief Forwards to the model.
        void close() override { impl_.close(); }
        /// \brief Forwards to the model.
        /// \param message The message.
        /// \return As the model.
        bool broadcast(const S& message) override { return impl_.broadcast(message); }
        /// \brief Forwards to the model.
        /// \param message The message.
        /// \param to      The peer.
        /// \return As the model.
        bool send(const S& message, const peer_address& to) override { return impl_.send(message, to); }
        /// \brief Forwards to the model.
        /// \return As the model.
        bool ping() override { return impl_.ping(); }
        /// \brief Forwards to the model.
        /// \return As the model.
        transport_statistics statistics() const override { return impl_.statistics(); }
        /// \brief Forwards to the model.
        /// \return As the model.
        std::vector<transport_peer> peers() const override { return impl_.peers(); }
        /// \brief Forwards to the model.
        /// \return As the model.
        std::string error() const override { return impl_.error(); }
        /// \brief Forwards to the model.
        /// \param slot The slot.
        /// \return As the model.
        transport_subscription connect_events(transport_event_slot slot) override { return impl_.connect_events(std::move(slot)); }

    private:
        Impl impl_;
    };

    /// \brief `transport_receiver<S>` implemented by forwarding to a model: built in place and held by value, or
    /// bound to one when `Impl` is a reference.
    /// \ingroup core
    /// \tparam Impl The model, or a reference to one.
    /// \tparam S    The message type; the model's `message_type` unless given.
    template <typename Impl, typename S = typename std::remove_reference_t<Impl>::message_type>
    class transport_receiver_adapter final : public transport_receiver<S> {
        static_assert(transport_receiver_like<std::remove_reference_t<Impl>, S>,
                      "snicholls::transport_receiver_adapter: Impl needs open, close, connect, statistics, peers, error "
                      "and connect_events as concepts/message_transport.hpp gives them");

    public:
        /// \brief The model's type.
        using implementation_type = std::remove_reference_t<Impl>;
        /// \brief The slot `connect` takes.
        using slot_type = transport_slot<S>;

        /// \brief Constructs (or binds) the model from `args`.
        /// \tparam Args The arguments' types.
        /// \param args The arguments.
        template <typename... Args>
            requires std::constructible_from<Impl, Args...>
        explicit transport_receiver_adapter(Args&&... args) : impl_(std::forward<Args>(args)...)
        {
        }

        /// \brief The model.
        /// \return It.
        implementation_type& implementation() noexcept { return impl_; }
        /// \brief The model.
        /// \return It.
        const implementation_type& implementation() const noexcept { return impl_; }

        /// \brief Forwards to the model.
        /// \return As the model.
        bool open() override { return impl_.open(); }
        /// \brief Forwards to the model.
        void close() override { impl_.close(); }
        /// \brief Forwards to the model.
        /// \param slot The slot.
        /// \return As the model.
        transport_subscription connect(slot_type slot) override { return impl_.connect(std::move(slot)); }
        /// \brief Forwards to the model.
        /// \return As the model.
        transport_statistics statistics() const override { return impl_.statistics(); }
        /// \brief Forwards to the model.
        /// \return As the model.
        std::vector<transport_peer> peers() const override { return impl_.peers(); }
        /// \brief Forwards to the model.
        /// \return As the model.
        std::string error() const override { return impl_.error(); }
        /// \brief Forwards to the model.
        /// \param slot The slot.
        /// \return As the model.
        transport_subscription connect_events(transport_event_slot slot) override { return impl_.connect_events(std::move(slot)); }

    private:
        Impl impl_;
    };

    /// \brief A sender as a value: owns a `std::unique_ptr<transport_sender<S>>` and models the concept.
    /// \ingroup core
    /// \tparam S The message type.
    template <typename S>
    class any_transport_sender {
    public:
        /// \brief The message type.
        using message_type = S;

        /// \brief Holds nothing: `operator bool` is `false`, and no operation may be called.
        any_transport_sender() noexcept = default;
        /// \brief Takes ownership of `sender`.
        /// \param sender The sender.
        explicit any_transport_sender(std::unique_ptr<transport_sender<S>> sender) noexcept : p_(std::move(sender)) {}

        /// \brief A sender made of a model built in place from its constructor's arguments, adapted and owned.
        /// \tparam Impl The model's type.
        /// \tparam Args The arguments' types.
        /// \param args The model's constructor arguments.
        /// \return The value.
        template <typename Impl, typename... Args>
        [[nodiscard]] static any_transport_sender make(Args&&... args)
        {
            return any_transport_sender(std::make_unique<transport_sender_adapter<Impl, S>>(std::forward<Args>(args)...));
        }

        /// \brief A sender made from a moveable model, adapted and owned.
        /// \tparam Impl The model's type.
        /// \param impl The model.
        /// \return The value.
        template <typename Impl>
        [[nodiscard]] static any_transport_sender of(Impl impl)
        {
            return any_transport_sender(std::make_unique<transport_sender_adapter<Impl, S>>(std::move(impl)));
        }

        /// \brief Whether it holds a sender.
        /// \return `true` when it does.
        explicit operator bool() const noexcept { return p_ != nullptr; }
        /// \brief The interface.
        /// \return It.
        [[nodiscard]] transport_sender<S>& get() noexcept { return *p_; }

        /// \brief Forwards to the interface.
        /// \return As the interface.
        bool open() { return p_->open(); }
        /// \brief Forwards to the interface.
        void close() { p_->close(); }
        /// \brief Forwards to the interface.
        /// \param message The message.
        /// \return As the interface.
        bool broadcast(const S& message) { return p_->broadcast(message); }
        /// \brief Forwards to the interface.
        /// \param message The message.
        /// \param to      The peer.
        /// \return As the interface.
        bool send(const S& message, const peer_address& to) { return p_->send(message, to); }
        /// \brief Forwards to the interface.
        /// \return As the interface.
        bool ping() { return p_->ping(); }
        /// \brief Forwards to the interface.
        /// \return As the interface.
        [[nodiscard]] transport_statistics statistics() const { return p_->statistics(); }
        /// \brief Forwards to the interface.
        /// \return As the interface.
        [[nodiscard]] std::vector<transport_peer> peers() const { return p_->peers(); }
        /// \brief Forwards to the interface.
        /// \return As the interface.
        [[nodiscard]] std::string error() const { return p_->error(); }
        /// \brief Forwards to the interface.
        /// \param slot The slot.
        /// \return As the interface.
        transport_subscription connect_events(transport_event_slot slot) { return p_->connect_events(std::move(slot)); }

    private:
        std::unique_ptr<transport_sender<S>> p_;
    };

    /// \brief A receiver as a value: owns a `std::unique_ptr<transport_receiver<S>>` and models the concept.
    /// \ingroup core
    /// \tparam S The message type.
    template <typename S>
    class any_transport_receiver {
    public:
        /// \brief The message type.
        using message_type = S;
        /// \brief The slot `connect` takes.
        using slot_type = transport_slot<S>;

        /// \brief Holds nothing: `operator bool` is `false`, and no operation may be called.
        any_transport_receiver() noexcept = default;
        /// \brief Takes ownership of `receiver`.
        /// \param receiver The receiver.
        explicit any_transport_receiver(std::unique_ptr<transport_receiver<S>> receiver) noexcept : p_(std::move(receiver)) {}

        /// \brief A receiver made of a model built in place from its constructor's arguments, adapted and owned.
        /// \tparam Impl The model's type.
        /// \tparam Args The arguments' types.
        /// \param args The model's constructor arguments.
        /// \return The value.
        template <typename Impl, typename... Args>
        [[nodiscard]] static any_transport_receiver make(Args&&... args)
        {
            return any_transport_receiver(std::make_unique<transport_receiver_adapter<Impl, S>>(std::forward<Args>(args)...));
        }

        /// \brief A receiver made from a moveable model, adapted and owned.
        /// \tparam Impl The model's type.
        /// \param impl The model.
        /// \return The value.
        template <typename Impl>
        [[nodiscard]] static any_transport_receiver of(Impl impl)
        {
            return any_transport_receiver(std::make_unique<transport_receiver_adapter<Impl, S>>(std::move(impl)));
        }

        /// \brief Whether it holds a receiver.
        /// \return `true` when it does.
        explicit operator bool() const noexcept { return p_ != nullptr; }
        /// \brief The interface.
        /// \return It.
        [[nodiscard]] transport_receiver<S>& get() noexcept { return *p_; }

        /// \brief Forwards to the interface.
        /// \return As the interface.
        bool open() { return p_->open(); }
        /// \brief Forwards to the interface.
        void close() { p_->close(); }
        /// \brief Forwards to the interface.
        /// \param slot The slot.
        /// \return As the interface.
        transport_subscription connect(slot_type slot) { return p_->connect(std::move(slot)); }
        /// \brief Forwards to the interface.
        /// \return As the interface.
        [[nodiscard]] transport_statistics statistics() const { return p_->statistics(); }
        /// \brief Forwards to the interface.
        /// \return As the interface.
        [[nodiscard]] std::vector<transport_peer> peers() const { return p_->peers(); }
        /// \brief Forwards to the interface.
        /// \return As the interface.
        [[nodiscard]] std::string error() const { return p_->error(); }
        /// \brief Forwards to the interface.
        /// \param slot The slot.
        /// \return As the interface.
        transport_subscription connect_events(transport_event_slot slot) { return p_->connect_events(std::move(slot)); }

    private:
        std::unique_ptr<transport_receiver<S>> p_;
    };

    static_assert(transport_sender_like<transport_sender<std::string_view>, std::string_view> &&
                      transport_receiver_like<transport_receiver<std::string_view>, std::string_view>,
                  "snicholls::transport_sender and transport_receiver no longer match the concepts");
    static_assert(transport_sender_like<any_transport_sender<std::string>, std::string> &&
                      transport_receiver_like<any_transport_receiver<std::string>, std::string>,
                  "snicholls::any_transport_sender and any_transport_receiver no longer match the concepts");

} // namespace snicholls

#endif // snicholls_core_interfaces_message_transport_hpp
