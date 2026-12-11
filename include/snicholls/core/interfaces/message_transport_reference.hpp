//
//  message_transport_reference.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The standard-library reference message transport: senders and receivers joined by a hub in memory, with a record
//  of what was sent and faults a test can switch on.
//

/// \file
/// \brief `snicholls::memory_transport`, `memory_transport_sender` and `memory_transport_receiver`: the in-memory
/// reference message transport, for tests and debugging, with a record of everything sent and fault injection.
/// \ingroup core
///
/// **Overview.** A `memory_transport<S>` is a hub. Every `memory_transport_sender<S>` and
/// `memory_transport_receiver<S, Handler>` made on it is one end, with an address of its own
/// (`peer_address::local(n)`). `broadcast(m)` delivers `m` to every open receiver on the hub and `send(m, to)` to the
/// one receiver with that address, synchronously, on the calling thread, before the call returns: no thread is
/// started and nothing is queued. It is what code written against the contract is tested on, with no socket and no
/// sleep, and what a transport bug is reproduced on.
///
/// \snippet interfaces/message_transport_reference_demo.cpp reference
///
/// **The handler: no type erasure.** `memory_transport_receiver<S, Handler>` holds a `Handler` by value and calls it
/// directly with each message, before any slot; when the handler also takes a `transport_event` it is called for
/// events (`concepts/message_transport.hpp`, "The lowest-cost form"). The handler's type is deduced:
/// `memory_transport_receiver in(hub, [](const std::string_view& m, const peer_address& from) {...});` or
/// `make_memory_transport_receiver(hub, handler)`. With the default, `no_transport_handler`, the call compiles to
/// nothing, and with no slot connected delivery touches no `std::function`. (The hub reaches each receiver through
/// one virtual call, which stands where a real transport has its socket: the sender cannot know the receiver's type.
/// Inside the receiver the handler is called directly. `inject()` delivers with no hub at all.)
///
/// \snippet interfaces/message_transport_reference_demo.cpp handler
///
/// **For tests of the code above it**, all on the hub and all off by default:
/// - the record: `sent()` is the last `record_limit()` messages put on the hub (256 unless changed; 0 keeps none),
///   each with its bytes, who sent it, who it was for and what the faults did to it;
/// - `drop_every(n)`: every nth message is lost: the sender is told `true`, no receiver gets it, `faults().dropped`
///   counts it;
/// - `duplicate_every(n)`: every nth message is delivered twice;
/// - `reorder(true)`: adjacent messages are swapped: one is held until the next has been delivered, then delivered
///   after it (`flush()` delivers a message still held; so does `reorder(false)`);
/// - `refuse_open(reason)`: every `open()` fails with that `error()` until `refuse_open("")`;
/// - `round_trip(d)`: the round trip every answered ping reports, instead of the time it really took;
/// - `memory_transport_receiver::answer_pings(false)`: the receiver stops answering pings, so the code above can be
///   tested against a peer that has gone silent;
/// - `memory_transport_receiver::inject(m, from)`: a message delivered as though it had arrived from `from`.
///
/// \snippet interfaces/message_transport_reference_demo.cpp faults
///
/// **Events.** Each end tells its event slots `opened` and `closed`; a sender is told `peer_joined` and `peer_left`
/// as receivers open and close on the hub, and a receiver likewise for senders. `peers()` is those peers: the open
/// ends of the other kind, each with the messages and bytes exchanged with it, and `connections` is how many. A
/// message lost to `drop_every` is not an event: a network that loses a message tells nobody.
///
/// **Heartbeats.** `ping()` is answered at once, on the calling thread: each open receiver counts the ping, is told
/// it as a `ping` event and (unless `answer_pings(false)`) answers; the sender counts each answer, records the round
/// trip in its `peers()` and is told it as a `pong` event. Pings are not messages: they are not in the record, the
/// faults do not touch them, and no handler or slot for messages sees them. Nothing is ever reported `lost`: the
/// reference has no timer; the code above decides from `last_seen`.
///
/// **Relationships.** Models `transport_sender_like` and `transport_receiver_like`
/// (`concepts/message_transport.hpp`); passes `interfaces/message_transport_conformance.hpp` with the faults off,
/// directly and through `interfaces/message_transport.hpp`. Group: \ref core.
///
/// **Implementations / variants.** One hub; any number of ends; `S` is any message type.
///
/// **Guarantees.** Thread-safe: any thread may call any operation of the hub or of any end. One recursive mutex a
/// hub guards everything but `statistics()`, which takes no lock, and it is held while handlers and slots run; being
/// recursive, a handler or a slot may itself call anything on the hub or on any of its ends (connect, disconnect,
/// broadcast, close its own receiver). Messages are delivered one at a time, in the order they were sent, each
/// counted before it is delivered. A slot or event slot is not called once `disconnect()` has returned. An exception
/// from a handler or a slot propagates to the thread that called `broadcast`, `send` or `inject`, and leaves the hub
/// usable.
///
/// Ownership: each end's state (its handler, slots, totals) lives at one address on the heap for the end's whole
/// life, so the ends are moveable, open or closed, with messages arriving before and after the move; a moved-from end
/// is empty: every operation on it is safe and does nothing (`open()` is `false`), and it may be destroyed, closed
/// or assigned to. An end's destructor closes it, which takes it off the hub and destroys its slots; a
/// `transport_subscription` that outlives its end is simply not connected. The hub's state lives for as long as its
/// handle or any end made on it does, so the hub and its ends may be destroyed in any order.
///
/// **Errors.** `open()` fails only when `refuse_open` says so. `broadcast` is `false` when the sender is closed or no
/// receiver is open; `send` when the sender is closed or no open receiver has that address; both then count one
/// `dropped` in the sender's statistics.
///
/// **Performance.** A broadcast to one receiver costs the lock, one clock read, the counts and the calls. On an Intel
/// Xeon W-3245 (3.2 GHz, macOS, AppleClang 17, Release, 2026-12-11), a 32-byte message: 111 ns to a handler and 114 ns
/// to one `std::function` slot through the hub; 86 ns and 89 ns injected with no hub; 114 ns with the sender behind
/// the virtual interface. The same lock, clock read and counts written by hand are 90 ns, and the bare call 2 ns: the
/// cost is the mutex and the clock, and a slot costs 2 to 3 ns more than a handler. Measured in
/// `benchmarks/interfaces/message_transport_reference_benchmark.cpp` (see BENCHMARKS.md). Turn the record off (`record_limit(0)`) when timing: it copies every message.
///
/// **Tests and demos.** `tests/interfaces/message_transport_reference_test.cpp`,
/// `demos/interfaces/message_transport_reference_demo.cpp`.
///
/// **Dependencies.** `<algorithm>`, `<atomic>`, `<chrono>`, `<concepts>`, `<cstddef>`, `<cstdint>`, `<deque>`, `<list>`,
/// `<memory>`, `<mutex>`, `<string>`, `<utility>`, `<vector>`, `concepts/message_transport.hpp`.
///
/// **Known issues.** An end's destructor closes it, so its event slots are told `closed` (and its peers' slots
/// `peer_left`) from the destructor: what a slot captures by reference must outlive the end, or the slot is
/// disconnected first. Delivery is synchronous, so a slot that waits for another thread that is itself calling the hub
/// waits for ever. With `reorder(true)` the last message of a run stays held until `flush()`.
///
/// **Status.** New in 0.30.0. Experimental, with the contract.

#ifndef snicholls_core_interfaces_message_transport_reference_hpp
#define snicholls_core_interfaces_message_transport_reference_hpp

#include <snicholls/core/concepts/message_transport.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace snicholls {

    /// \brief One message put on a `memory_transport`, as its record keeps it.
    /// \ingroup core
    struct memory_transport_record {
        std::string bytes;        ///< the message
        peer_address from;        ///< the sender's address
        peer_address to;          ///< the one receiver it was for; not `valid()` for a broadcast
        bool dropped = false;     ///< lost to `drop_every`
        bool duplicated = false;  ///< delivered twice by `duplicate_every`
    };

    /// \brief What a `memory_transport`'s faults have done so far.
    /// \ingroup core
    struct memory_transport_faults {
        std::uint64_t dropped = 0;     ///< messages lost to `drop_every`
        std::uint64_t duplicated = 0;  ///< messages delivered twice by `duplicate_every`
        std::uint64_t reordered = 0;   ///< pairs swapped by `reorder`
        bool holding = false;          ///< whether `reorder` holds a message now
    };

    namespace detail {
        // Lowers a depth counter when a call that raised it returns or throws.
        struct memory_transport_depth {
            int& depth;
            explicit memory_transport_depth(int& d) noexcept : depth(d) { ++depth; }
            ~memory_transport_depth() { --depth; }
            memory_transport_depth(const memory_transport_depth&) = delete;
            memory_transport_depth& operator=(const memory_transport_depth&) = delete;
        };

        // Slots that may be connected and disconnected while they are being called (from inside one of them). Guarded
        // by the hub's mutex.
        template <typename... Args>
        class memory_transport_slots {
        public:
            std::uint64_t add(std::function<void(Args...)> slot)
            {
                entries_.push_back(entry{next_, std::move(slot), true});
                ++live_;
                return next_++;
            }

            void remove(std::uint64_t id)
            {
                for (auto it = entries_.begin(); it != entries_.end(); ++it) {
                    if (it->id != id || !it->active)
                        continue;
                    it->active = false;
                    --live_;
                    if (calling_ != 0)
                        stale_ = true;   // one of them is running: erased when the outermost call returns
                    else
                        entries_.erase(it);
                    return;
                }
            }

            [[nodiscard]] bool has(std::uint64_t id) const
            {
                for (const entry& e : entries_)
                    if (e.id == id)
                        return e.active;
                return false;
            }

            // Calls each slot connected when the call began, until `stopped()`.
            template <typename Stopped>
            void call(const Stopped& stopped, Args... args)
            {
                if (live_ == 0)
                    return;
                {
                    const memory_transport_depth calling(calling_);
                    std::size_t left = entries_.size();
                    for (auto it = entries_.begin(); left != 0 && !stopped(); ++it, --left)
                        if (it->active)
                            it->slot(args...);
                }
                if (calling_ == 0 && stale_) {
                    entries_.remove_if([](const entry& e) { return !e.active; });
                    stale_ = false;
                }
            }

        private:
            struct entry {
                std::uint64_t id;
                std::function<void(Args...)> slot;
                bool active;
            };

            std::list<entry> entries_;
            std::uint64_t next_ = 1;
            std::size_t live_ = 0;
            int calling_ = 0;
            bool stale_ = false;
        };

        template <typename S>
        struct memory_transport_hub;

        // One end's state, as the hub sees it. Everything but the counters and `connections` is guarded by the hub's
        // mutex.
        template <typename S>
        struct memory_transport_end {
            memory_transport_end(std::shared_ptr<memory_transport_hub<S>> h, bool is_sender) : hub(std::move(h)), sender(is_sender)
            {
                const std::lock_guard<std::recursive_mutex> lock(hub->mutex);
                address = peer_address::local(hub->next_id++);
            }
            virtual ~memory_transport_end() = default;
            memory_transport_end(const memory_transport_end&) = delete;
            memory_transport_end& operator=(const memory_transport_end&) = delete;

            // A message for this end, which arrived at `now`: a receiver's handler and slots.
            virtual void deliver(const S&, const peer_address&, transport_statistics::clock::time_point) {}
            // An event for this end.
            virtual void notify(const transport_event& event)
            {
                events.call([] { return false; }, event);
            }

            void set_peers_changed() noexcept { connections.store(peers.size(), std::memory_order_relaxed); }

            transport_subscription subscribe_events(const std::shared_ptr<memory_transport_end>& self, transport_event_slot slot)
            {
                std::uint64_t id = 0;
                {
                    const std::lock_guard<std::recursive_mutex> lock(hub->mutex);
                    id = events.add(std::move(slot));
                }
                const std::weak_ptr<memory_transport_end> weak = self;
                return transport_subscription(
                    [weak, id] {
                        if (const auto end = weak.lock()) {
                            const std::lock_guard<std::recursive_mutex> lock(end->hub->mutex);
                            end->events.remove(id);
                        }
                    },
                    [weak, id] {
                        const auto end = weak.lock();
                        if (!end)
                            return false;
                        const std::lock_guard<std::recursive_mutex> lock(end->hub->mutex);
                        return end->events.has(id);
                    });
            }

            std::shared_ptr<memory_transport_hub<S>> hub;
            bool sender;
            peer_address address;
            bool is_open = false;
            bool answering = true;   // a receiver: whether it answers pings
            std::atomic<std::size_t> connections{0};
            transport_counters counters;
            std::vector<transport_peer> peers;
            memory_transport_slots<const transport_event&> events;
            std::string error;
        };

        // The hub: the open ends, the record and the faults.
        template <typename S>
        struct memory_transport_hub {
            using end_type = memory_transport_end<S>;
            using end_pointer = std::shared_ptr<end_type>;
            using clock = transport_statistics::clock;

            struct held_message {
                std::string bytes;
                peer_address from;
                peer_address to;
            };

            mutable std::recursive_mutex mutex;
            std::uint64_t next_id = 1;
            // The open ends. One that closes while the hub is walking a list stays in it, closed, until the walk is over.
            std::vector<end_pointer> senders;
            std::vector<end_pointer> receivers;
            int walking = 0;
            bool stale = false;

            std::deque<memory_transport_record> record;
            std::size_t record_limit = 256;
            std::uint64_t sent = 0;

            std::uint64_t drop_every = 0;
            std::uint64_t duplicate_every = 0;
            bool reorder = false;
            memory_transport_faults faults;
            held_message held;
            std::string refusal;
            std::chrono::nanoseconds round_trip{0};   // reported for every answered ping when not zero

            static std::size_t open_count(const std::vector<end_pointer>& ends)
            {
                std::size_t n = 0;
                for (const end_pointer& e : ends)
                    n += e->is_open ? 1 : 0;
                return n;
            }

            void tidy()
            {
                if (walking != 0 || !stale)
                    return;
                const auto closed = [](const end_pointer& e) { return !e->is_open; };
                senders.erase(std::remove_if(senders.begin(), senders.end(), closed), senders.end());
                receivers.erase(std::remove_if(receivers.begin(), receivers.end(), closed), receivers.end());
                stale = false;
            }

            // Calls f(end) for each end that was in the list when the walk began; f may open and close ends.
            template <typename F>
            void walk(std::vector<end_pointer>& ends, F&& f)
            {
                {
                    const memory_transport_depth depth(walking);
                    const std::size_t n = ends.size();
                    for (std::size_t i = 0; i != n; ++i) {
                        end_type& end = *ends[i];   // the list keeps it alive: nothing is erased during a walk
                        f(end);
                    }
                }
                tidy();
            }

            bool open(const end_pointer& self)
            {
                const std::lock_guard<std::recursive_mutex> lock(mutex);
                if (self->is_open)
                    return true;
                if (!refusal.empty()) {
                    self->error = refusal;
                    return false;
                }
                self->error.clear();
                self->counters.open();
                self->peers.clear();
                self->is_open = true;
                std::vector<end_pointer>& own = self->sender ? senders : receivers;
                std::vector<end_pointer>& others = self->sender ? receivers : senders;
                if (std::find(own.begin(), own.end(), self) == own.end())
                    own.push_back(self);
                const auto now = clock::now();
                for (const end_pointer& other : others) {
                    if (!other->is_open)
                        continue;
                    self->peers.push_back(transport_peer{other->address, 0, 0, now, std::chrono::nanoseconds{0}});
                    other->peers.push_back(transport_peer{self->address, 0, 0, now, std::chrono::nanoseconds{0}});
                    other->set_peers_changed();
                }
                self->set_peers_changed();
                // Everything is in place: now tell them, and anything may happen in a slot
                {
                    const memory_transport_depth depth(walking);
                    self->notify(transport_event{transport_event_kind::opened, peer_address{}, std::string{}});
                    const std::size_t n = others.size();
                    for (std::size_t i = 0; i != n; ++i) {
                        end_type& other = *others[i];
                        if (self->is_open && other.is_open)
                            self->notify(transport_event{transport_event_kind::peer_joined, other.address, std::string{}});
                        if (self->is_open && other.is_open)
                            other.notify(transport_event{transport_event_kind::peer_joined, self->address, std::string{}});
                    }
                }
                tidy();
                return true;
            }

            void close(const end_pointer& self)
            {
                {
                    const std::lock_guard<std::recursive_mutex> lock(mutex);
                    if (!self->is_open)
                        return;
                    self->is_open = false;
                    stale = true;
                    self->peers.clear();
                    self->set_peers_changed();
                    std::vector<end_pointer>& others = self->sender ? receivers : senders;
                    const peer_address address = self->address;
                    for (const end_pointer& other : others) {
                        auto& peers = other->peers;
                        peers.erase(std::remove_if(peers.begin(), peers.end(),
                                                   [&](const transport_peer& p) { return p.address == address; }),
                                    peers.end());
                        other->set_peers_changed();
                    }
                    {
                        const memory_transport_depth depth(walking);
                        self->notify(transport_event{transport_event_kind::closed, peer_address{}, std::string{}});
                        const std::size_t n = others.size();
                        for (std::size_t i = 0; i != n; ++i) {
                            end_type& other = *others[i];
                            if (other.is_open && !self->is_open)
                                other.notify(transport_event{transport_event_kind::peer_left, address, std::string{}});
                        }
                    }
                    tidy();
                }
            }

            // A heartbeat: every open receiver is asked, and answers here and now unless it has been told not to.
            bool ping(end_type& self)
            {
                const std::lock_guard<std::recursive_mutex> lock(mutex);
                if (!self.is_open || self.peers.empty())
                    return false;
                self.counters.ping();
                const peer_address from = self.address;
                const auto asked = clock::now();
                walk(receivers, [&](end_type& receiver) {
                    if (!receiver.is_open || !self.is_open)
                        return;
                    const auto arrived = clock::now();
                    receiver.counters.ping();
                    receiver.counters.heard(arrived);
                    for (transport_peer& p : receiver.peers)
                        if (p.address == from)
                            p.last_seen = arrived;
                    receiver.notify(transport_event{transport_event_kind::ping, from, std::string{}});
                    if (!receiver.is_open || !self.is_open || !receiver.answering)
                        return;
                    receiver.counters.pong();
                    const auto answered = clock::now();
                    self.counters.pong();
                    self.counters.heard(answered);
                    for (transport_peer& p : self.peers) {
                        if (p.address == receiver.address) {
                            p.last_seen = answered;
                            p.round_trip = round_trip.count() != 0
                                               ? round_trip
                                               : std::max(std::chrono::nanoseconds{1},
                                                          std::chrono::duration_cast<std::chrono::nanoseconds>(answered - asked));
                        }
                    }
                    self.notify(transport_event{transport_event_kind::pong, receiver.address, std::string{}});
                });
                return true;
            }

            // Delivers to the open receivers a message is for. True if there was one.
            bool route(const S& message, const peer_address& from, const peer_address& to, clock::time_point now)
            {
                bool reached = false;
                walk(receivers, [&](end_type& receiver) {
                    if (receiver.is_open && (!to.valid() || receiver.address == to)) {
                        reached = true;
                        receiver.deliver(message, from, now);
                    }
                });
                return reached;
            }

            void swap_or_route(const S& message, const peer_address& from, const peer_address& to, clock::time_point now)
            {
                if (!reorder) {
                    route(message, from, to, now);
                    return;
                }
                if (!faults.holding) {
                    held = held_message{from_bytes_view<std::string>(as_bytes_view(message)), from, to};
                    faults.holding = true;
                    return;
                }
                route(message, from, to, now);   // the later one first
                release();
                ++faults.reordered;
            }

            bool release()
            {
                if (!faults.holding)
                    return false;
                const held_message was = std::move(held);
                held = held_message{};
                faults.holding = false;
                route(from_bytes_view<S>(as_bytes_view(was.bytes)), was.from, was.to, clock::now());
                return true;
            }

            bool transmit(end_type& self, const S& message, const peer_address& to)
            {
                const std::lock_guard<std::recursive_mutex> lock(mutex);
                if (!self.is_open)
                    return false;
                const std::size_t size = length_of(message);
                const auto now = clock::now();
                bool anyone = false;
                for (transport_peer& p : self.peers) {
                    if (to.valid() && !(p.address == to))
                        continue;
                    anyone = true;
                    ++p.messages;
                    p.bytes += size;
                    p.last_seen = now;
                }
                if (!anyone) {
                    self.counters.drop();
                    return false;
                }
                self.counters.count(1, size, now);
                const std::uint64_t n = ++sent;
                const bool drop = drop_every != 0 && n % drop_every == 0;
                const bool twice = !drop && duplicate_every != 0 && n % duplicate_every == 0;
                if (record_limit != 0) {
                    while (record.size() >= record_limit)
                        record.pop_front();
                    record.push_back(memory_transport_record{from_bytes_view<std::string>(as_bytes_view(message)), self.address, to, drop, twice});
                }
                if (drop) {
                    ++faults.dropped;
                    return true;   // as a network loses one: the sender is not told
                }
                const peer_address from = self.address;
                swap_or_route(message, from, to, now);   // one clock read a message: it arrives when it is sent
                if (twice) {
                    ++faults.duplicated;
                    swap_or_route(message, from, to, now);
                }
                return true;
            }
        };

        // A receiver's state: the handler by value, called directly, then the slots.
        template <typename S, typename Handler>
        struct memory_transport_receiver_state final : memory_transport_end<S> {
            memory_transport_receiver_state(std::shared_ptr<memory_transport_hub<S>> h, Handler f)
                : memory_transport_end<S>(std::move(h), false), handler(std::move(f))
            {
            }

            void deliver(const S& message, const peer_address& from, transport_statistics::clock::time_point now) override
            {
                const std::size_t size = length_of(message);
                this->counters.count(1, size, now);   // counted before it is delivered
                this->counters.heard(now);
                for (transport_peer& p : this->peers) {
                    if (p.address == from) {
                        ++p.messages;
                        p.bytes += size;
                        p.last_seen = now;
                        break;
                    }
                }
                handler(message, from);   // the direct call: no type erasure
                slots.call([this] { return !this->is_open; }, message, from);
            }

            void notify(const transport_event& event) override
            {
                notify_transport_handler(handler, event);
                this->events.call([] { return false; }, event);
            }

            Handler handler;
            memory_transport_slots<const S&, const peer_address&> slots;
        };
    } // namespace detail

    template <transport_message S>
    class memory_transport_sender;
    template <transport_message S, transport_handler<S> Handler>
    class memory_transport_receiver;

    /// \brief The hub of an in-memory transport: its senders and receivers reach each other through it, and it keeps
    /// the record and the faults.
    ///
    /// A handle: copies name the same hub.
    /// \ingroup core
    /// \tparam S The message type.
    template <transport_message S = std::string_view>
    class memory_transport {
    public:
        /// \brief The message type.
        using message_type = S;

        /// \brief A hub with no ends, the faults off and a record of 256 messages.
        memory_transport() : hub_(std::make_shared<detail::memory_transport_hub<S>>()) {}

        /// \brief Loses every nth message put on the hub from now on.
        /// \param n Which; 0 (the default state) loses none.
        void drop_every(std::uint64_t n)
        {
            const std::lock_guard<std::recursive_mutex> lock(hub_->mutex);
            hub_->drop_every = n;
        }
        /// \brief Delivers every nth message twice from now on.
        /// \param n Which; 0 (the default state) duplicates none.
        void duplicate_every(std::uint64_t n)
        {
            const std::lock_guard<std::recursive_mutex> lock(hub_->mutex);
            hub_->duplicate_every = n;
        }
        /// \brief Swaps adjacent messages: holds one until the next has been delivered. Turning it off delivers a
        /// message still held.
        /// \param on Whether to reorder; off by default.
        void reorder(bool on)
        {
            const std::lock_guard<std::recursive_mutex> lock(hub_->mutex);
            hub_->reorder = on;
            if (!on)
                hub_->release();
        }
        /// \brief Delivers the message `reorder` holds, if it holds one.
        /// \return Whether there was one.
        bool flush()
        {
            const std::lock_guard<std::recursive_mutex> lock(hub_->mutex);
            return hub_->release();
        }
        /// \brief What the faults have done so far.
        /// \return The counts.
        [[nodiscard]] memory_transport_faults faults() const
        {
            const std::lock_guard<std::recursive_mutex> lock(hub_->mutex);
            return hub_->faults;
        }
        /// \brief Makes every `open()` on this hub fail with `reason` as its `error()`.
        /// \param reason The reason; empty lets ends open again.
        void refuse_open(std::string reason)
        {
            const std::lock_guard<std::recursive_mutex> lock(hub_->mutex);
            hub_->refusal = std::move(reason);
        }

        /// \brief Sets the round trip every answered ping reports from now on.
        /// \param reported The round trip; zero (the default state) reports the time the answer really took.
        void round_trip(std::chrono::nanoseconds reported)
        {
            const std::lock_guard<std::recursive_mutex> lock(hub_->mutex);
            hub_->round_trip = reported;
        }

        /// \brief The record: the last `record_limit()` messages put on the hub, oldest first.
        /// \return A copy.
        [[nodiscard]] std::vector<memory_transport_record> sent() const
        {
            const std::lock_guard<std::recursive_mutex> lock(hub_->mutex);
            return std::vector<memory_transport_record>(hub_->record.begin(), hub_->record.end());
        }
        /// \brief How many messages have been put on the hub, recorded or not, dropped or not.
        /// \return The count.
        [[nodiscard]] std::uint64_t sent_count() const
        {
            const std::lock_guard<std::recursive_mutex> lock(hub_->mutex);
            return hub_->sent;
        }
        /// \brief Forgets the record.
        void clear_sent()
        {
            const std::lock_guard<std::recursive_mutex> lock(hub_->mutex);
            hub_->record.clear();
        }
        /// \brief How many messages the record keeps.
        /// \return The limit.
        [[nodiscard]] std::size_t record_limit() const
        {
            const std::lock_guard<std::recursive_mutex> lock(hub_->mutex);
            return hub_->record_limit;
        }
        /// \brief Sets how many messages the record keeps; the oldest beyond it are forgotten.
        /// \param limit The limit; 0 records nothing, so a send copies nothing.
        void record_limit(std::size_t limit)
        {
            const std::lock_guard<std::recursive_mutex> lock(hub_->mutex);
            hub_->record_limit = limit;
            while (hub_->record.size() > limit)
                hub_->record.pop_front();
        }

        /// \brief How many senders are open on the hub.
        /// \return The count.
        [[nodiscard]] std::size_t senders() const
        {
            const std::lock_guard<std::recursive_mutex> lock(hub_->mutex);
            return hub_->open_count(hub_->senders);
        }
        /// \brief How many receivers are open on the hub.
        /// \return The count.
        [[nodiscard]] std::size_t receivers() const
        {
            const std::lock_guard<std::recursive_mutex> lock(hub_->mutex);
            return hub_->open_count(hub_->receivers);
        }

    private:
        friend class memory_transport_sender<S>;
        template <transport_message T, transport_handler<T> Handler>
        friend class memory_transport_receiver;

        std::shared_ptr<detail::memory_transport_hub<S>> hub_;
    };

    /// \brief The sending end of a `memory_transport`: models `transport_sender_like<S>`.
    /// \ingroup core
    /// \tparam S The message type.
    template <transport_message S = std::string_view>
    class memory_transport_sender {
    public:
        /// \brief The message type.
        using message_type = S;

        /// \brief A closed sender on `hub`, with the next address of the hub.
        /// \param hub The hub.
        explicit memory_transport_sender(const memory_transport<S>& hub)
            : end_(std::make_shared<detail::memory_transport_end<S>>(hub.hub_, true))
        {
        }
        /// \brief Closes the sender and takes it off the hub.
        ~memory_transport_sender() { close(); }
        /// \brief Takes over `other`'s end, open or closed; `other` is left empty.
        /// \param other The sender moved from.
        memory_transport_sender(memory_transport_sender&& other) noexcept = default;
        /// \brief Closes this sender and takes over `other`'s end; `other` is left empty.
        /// \param other The sender moved from.
        /// \return `*this`.
        memory_transport_sender& operator=(memory_transport_sender&& other)
        {
            if (this != &other) {
                close();
                end_ = std::move(other.end_);
            }
            return *this;
        }

        /// \brief Joins the hub: every open receiver becomes a peer.
        /// \return `true`, also when already open; `false` while the hub refuses (`memory_transport::refuse_open`),
        /// and for a moved-from sender.
        bool open() { return end_ && end_->hub->open(end_); }
        /// \brief Leaves the hub. Safe to call twice, and on a moved-from sender.
        void close()
        {
            if (end_)
                end_->hub->close(end_);
        }
        /// \brief Delivers `message` to every open receiver on the hub, on this thread, before returning.
        /// \param message The message.
        /// \return `false` when closed or when no receiver is open.
        bool broadcast(const S& message) { return end_ && end_->hub->transmit(*end_, message, peer_address{}); }
        /// \brief Delivers `message` to the open receiver with the address `to`, on this thread, before returning.
        /// \param message The message.
        /// \param to      The receiver's address.
        /// \return `false` when closed or when no open receiver has that address.
        bool send(const S& message, const peer_address& to) { return end_ && to.valid() && end_->hub->transmit(*end_, message, to); }
        /// \brief Asks every open receiver to answer; each that answers does so before this returns.
        /// \return `false` when closed or when no receiver is open.
        bool ping() { return end_ && end_->hub->ping(*end_); }
        /// \brief The totals since `open()`. Takes no lock.
        /// \return Them; `connections` is the number of open receivers. All zero for a moved-from sender.
        [[nodiscard]] transport_statistics statistics() const
        {
            return end_ ? end_->counters.read(end_->connections.load(std::memory_order_relaxed)) : transport_statistics{};
        }
        /// \brief The open receivers, each with what has been sent to it and the round trip of the last ping.
        /// \return Them.
        [[nodiscard]] std::vector<transport_peer> peers() const
        {
            if (!end_)
                return {};
            const std::lock_guard<std::recursive_mutex> lock(end_->hub->mutex);
            return end_->peers;
        }
        /// \brief Why the last `open()` failed.
        /// \return The hub's refusal; empty when it did not fail.
        [[nodiscard]] std::string error() const
        {
            if (!end_)
                return {};
            const std::lock_guard<std::recursive_mutex> lock(end_->hub->mutex);
            return end_->error;
        }
        /// \brief Connects a slot told `opened`, `peer_joined`, `peer_left`, `pong` and `closed`.
        /// \param slot The slot.
        /// \return The handle that disconnects it; not connected for a moved-from sender.
        transport_subscription connect_events(transport_event_slot slot)
        {
            return end_ ? end_->subscribe_events(end_, std::move(slot)) : transport_subscription{};
        }

        /// \brief This end's address on the hub: `peer_address::local(n)`.
        /// \return It; not `valid()` for a moved-from sender.
        [[nodiscard]] peer_address address() const noexcept { return end_ ? end_->address : peer_address{}; }

    private:
        std::shared_ptr<detail::memory_transport_end<S>> end_;
    };

    /// \brief The receiving end of a `memory_transport`: models `transport_receiver_like<S>`, with a handler called
    /// directly.
    /// \ingroup core
    /// \tparam S       The message type.
    /// \tparam Handler A type callable with `(const S&, const peer_address&)`, held by value and called with each
    ///                 message before any slot; if it is also callable with `(const transport_event&)`, with each
    ///                 event. The default does nothing and costs nothing.
    template <transport_message S = std::string_view, transport_handler<S> Handler = no_transport_handler>
    class memory_transport_receiver {
    public:
        /// \brief The message type.
        using message_type = S;
        /// \brief The handler's type.
        using handler_type = Handler;
        /// \brief The slot `connect` takes.
        using slot_type = transport_slot<S>;

        /// \brief A closed receiver on `hub`, with the next address of the hub.
        /// \param hub     The hub.
        /// \param handler The handler.
        explicit memory_transport_receiver(const memory_transport<S>& hub, Handler handler = Handler())
            : end_(std::make_shared<state_type>(hub.hub_, std::move(handler)))
        {
        }
        /// \brief Closes the receiver and takes it off the hub; its slots are destroyed.
        ~memory_transport_receiver() { close(); }
        /// \brief Takes over `other`'s end, open or closed, with its handler and slots; `other` is left empty.
        /// \param other The receiver moved from.
        memory_transport_receiver(memory_transport_receiver&& other) noexcept = default;
        /// \brief Closes this receiver and takes over `other`'s end; `other` is left empty.
        /// \param other The receiver moved from.
        /// \return `*this`.
        memory_transport_receiver& operator=(memory_transport_receiver&& other)
        {
            if (this != &other) {
                close();
                end_ = std::move(other.end_);
            }
            return *this;
        }

        /// \brief Joins the hub: every open sender becomes a peer, and messages sent from now on arrive.
        /// \return `true`, also when already open; `false` while the hub refuses (`memory_transport::refuse_open`),
        /// and for a moved-from receiver.
        bool open() { return end_ && end_->hub->open(end_); }
        /// \brief Leaves the hub: neither the handler nor a slot is called after it returns, unless it is called from
        /// one. Safe to call twice, and on a moved-from receiver.
        void close()
        {
            if (end_)
                end_->hub->close(end_);
        }
        /// \brief Connects a slot called with each message, after the handler, on the sender's thread.
        /// \param slot The slot.
        /// \return The handle that disconnects it; not connected for a moved-from receiver.
        transport_subscription connect(slot_type slot)
        {
            if (!end_)
                return {};
            std::uint64_t id = 0;
            {
                const std::lock_guard<std::recursive_mutex> lock(end_->hub->mutex);
                id = end_->slots.add(std::move(slot));
            }
            const std::weak_ptr<state_type> weak = end_;
            return transport_subscription(
                [weak, id] {
                    if (const auto end = weak.lock()) {
                        const std::lock_guard<std::recursive_mutex> lock(end->hub->mutex);
                        end->slots.remove(id);
                    }
                },
                [weak, id] {
                    const auto end = weak.lock();
                    if (!end)
                        return false;
                    const std::lock_guard<std::recursive_mutex> lock(end->hub->mutex);
                    return end->slots.has(id);
                });
        }
        /// \brief The totals since `open()`. Takes no lock.
        /// \return Them; `connections` is the number of open senders. All zero for a moved-from receiver.
        [[nodiscard]] transport_statistics statistics() const
        {
            return end_ ? end_->counters.read(end_->connections.load(std::memory_order_relaxed)) : transport_statistics{};
        }
        /// \brief The open senders, each with what has come from it.
        /// \return Them.
        [[nodiscard]] std::vector<transport_peer> peers() const
        {
            if (!end_)
                return {};
            const std::lock_guard<std::recursive_mutex> lock(end_->hub->mutex);
            return end_->peers;
        }
        /// \brief Why the last `open()` failed.
        /// \return The hub's refusal; empty when it did not fail.
        [[nodiscard]] std::string error() const
        {
            if (!end_)
                return {};
            const std::lock_guard<std::recursive_mutex> lock(end_->hub->mutex);
            return end_->error;
        }
        /// \brief Connects a slot told `opened`, `peer_joined`, `peer_left`, `ping` and `closed`, after the handler if
        /// it takes events.
        /// \param slot The slot.
        /// \return The handle that disconnects it; not connected for a moved-from receiver.
        transport_subscription connect_events(transport_event_slot slot)
        {
            return end_ ? end_->subscribe_events(end_, std::move(slot)) : transport_subscription{};
        }

        /// \brief Delivers `message` as though it had arrived from `from`: counted, then the handler, then the slots,
        /// on this thread. A test's way to feed a receiver without a sender.
        /// \param message The message.
        /// \param from    Who it is to appear to come from.
        /// \return `false` when the receiver is closed, and nothing is delivered.
        bool inject(const S& message, const peer_address& from)
        {
            if (!end_)
                return false;
            const std::lock_guard<std::recursive_mutex> lock(end_->hub->mutex);
            if (!end_->is_open)
                return false;
            end_->deliver(message, from, transport_statistics::clock::now());
            return true;
        }
        /// \brief Whether this receiver answers pings: a test's way to make a peer go silent.
        /// \param answer `false` to stop answering (the ping is still counted and reported); `true`, the default
        /// state, to answer.
        void answer_pings(bool answer)
        {
            if (!end_)
                return;
            const std::lock_guard<std::recursive_mutex> lock(end_->hub->mutex);
            end_->answering = answer;
        }

        /// \brief This end's address on the hub: `peer_address::local(n)`.
        /// \return It; not `valid()` for a moved-from receiver.
        [[nodiscard]] peer_address address() const noexcept { return end_ ? end_->address : peer_address{}; }
        /// \brief The handler. Not synchronised: read what it holds when nothing is being delivered, or keep the
        /// handler's own state thread-safe.
        /// \pre The receiver has not been moved from.
        /// \return It.
        [[nodiscard]] Handler& handler() noexcept { return end_->handler; }
        /// \brief The handler.
        /// \pre The receiver has not been moved from.
        /// \return It.
        [[nodiscard]] const Handler& handler() const noexcept { return end_->handler; }

    private:
        using state_type = detail::memory_transport_receiver_state<S, Handler>;

        std::shared_ptr<state_type> end_;
    };

    /// \brief Deduces the message type from the hub: a receiver with no handler.
    /// \tparam S The hub's message type.
    template <typename S>
    memory_transport_receiver(const memory_transport<S>&) -> memory_transport_receiver<S, no_transport_handler>;
    /// \brief Deduces the message type from the hub and the handler's type from the handler.
    /// \tparam S       The hub's message type.
    /// \tparam Handler The handler's type.
    template <typename S, typename Handler>
    memory_transport_receiver(const memory_transport<S>&, Handler) -> memory_transport_receiver<S, Handler>;
    /// \brief Deduces the message type from the hub.
    /// \tparam S The hub's message type.
    template <typename S>
    memory_transport_sender(const memory_transport<S>&) -> memory_transport_sender<S>;

    /// \brief A receiver on `hub` that calls `handler` directly: the handler's type is deduced.
    /// \ingroup core
    /// \tparam S       The hub's message type.
    /// \tparam Handler The handler's type.
    /// \param hub     The hub.
    /// \param handler The handler; held by value.
    /// \return The receiver, closed.
    template <typename S, typename Handler>
    [[nodiscard]] memory_transport_receiver<S, Handler> make_memory_transport_receiver(const memory_transport<S>& hub, Handler handler)
    {
        return memory_transport_receiver<S, Handler>(hub, std::move(handler));
    }

    static_assert(transport_sender_like<memory_transport_sender<std::string_view>, std::string_view> &&
                      transport_receiver_like<memory_transport_receiver<std::string_view>, std::string_view> &&
                      transport_sender_like<memory_transport_sender<std::string>, std::string> &&
                      transport_receiver_like<memory_transport_receiver<std::string>, std::string>,
                  "snicholls::memory_transport's ends must model the message transport concepts");

} // namespace snicholls

#endif // snicholls_core_interfaces_message_transport_reference_hpp
