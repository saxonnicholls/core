//
//  peer_address.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The address of one end of a message transport, as a value of the standard library only: what a socket address
//  says (family, address bytes, port, IPv6 zone) without the platform's sockaddr.
//

/// \file
/// \brief `snicholls::peer_address`: who a message came from or goes to: IPv4, IPv6 or an in-memory peer, as a value.
/// \ingroup core
///
/// **Overview.** A message transport tells each slot who sent a message and is told who to send one to
/// (`concepts/message_transport.hpp`). The operating system's form of that is a `sockaddr`, which core cannot name;
/// `peer_address` is the same facts as a plain value: a kind (`none`, `ipv4`, `ipv6`, `local`), sixteen address bytes
/// in network order, a 16-bit port and a 32-bit scope (the IPv6 zone index). A library with sockets converts at its
/// edge, in both directions, losing nothing. `local(id)` names a peer that has no network address at all: an end of
/// an in-memory transport, a test double.
///
/// Use it wherever a peer is named above the socket. Do not use it to resolve names (that is the operating
/// system's) or as a URL.
///
/// \snippet peer_address_demo.cpp address
///
/// **Text.** `text()` (an `inplace_string`: no allocation, `constexpr`) and `to_string()`: `10.0.0.5:31337` for IPv4;
/// `[ff02::1]:31337` for IPv6, the address in RFC 5952's canonical form (lowercase, the longest run of zero groups
/// as `::`), with a non-zero scope as `%<number>` inside the brackets (`[fe80::1%3]:31337`); `local:7`; `none`.
/// `parse_peer_address` reads the IPv4, bracketed IPv6 and `local:` forms back, strictly. The kind's own name is
/// `enum_name(address.kind())` (`meta/enums.hpp`).
///
/// **Relationships.** `concepts/message_transport.hpp` and `interfaces/message_transport.hpp` (every slot and every
/// `send` takes one); `hash/hash_combine.hpp` (the hash),
/// `containers/inplace_string.hpp` (the text), `meta/enums.hpp` (the kinds' names). Group: \ref core.
///
/// **Implementations / variants.** One type; the kind says which of the three addresses it holds.
///
/// **Guarantees.** Trivially copyable, 24 bytes, no allocation, every member `constexpr` and `noexcept` except
/// `to_string()` (which allocates). Equality and ordering (`==`, `<=>`) compare kind, address bytes, port and scope,
/// in that order, so the type is a key of `std::map` and `std::set`; `std::hash<snicholls::peer_address>` makes it a key of
/// the unordered containers. An IPv4 address and its IPv4-mapped IPv6 form are different values.
///
/// **Errors.** None thrown. `parse_peer_address` returns `std::nullopt` for text that is not exactly one of the
/// forms above.
///
/// **Performance.** Not benchmarked: comparisons and the hash are a few loads; `text()` writes at most 58 characters.
///
/// **Tests and demos.** `tests/peer_address_test.cpp`, `demos/peer_address_demo.cpp`.
///
/// **Dependencies.** `<array>`, `<compare>`, `<cstddef>`, `<cstdint>`, `<functional>` (for `std::hash`),
/// `<optional>`, `<string>`, `<string_view>`, `<type_traits>`, `containers/inplace_string.hpp` (and through it
/// `result.hpp`), `hash/hash_combine.hpp`, `meta/enums.hpp`.
///
/// **Known issues.** The scope is a number: a zone *name* (`%eth0`) is the operating system's to resolve, and is not
/// parsed. An IPv6 address with an embedded dotted IPv4 tail (`::ffff:10.0.0.5`) is not parsed and is never
/// written. The hash is not portable across builds, like every `std::hash`.
///
/// **Status.** New in 0.30.0. Experimental, with the message transport contract.

#ifndef snicholls_core_peer_address_hpp
#define snicholls_core_peer_address_hpp

#include <snicholls/core/containers/inplace_string.hpp>
#include <snicholls/core/hash/hash_combine.hpp>
#include <snicholls/core/meta/enums.hpp>

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>

namespace snicholls {

    /// \brief Which address a `peer_address` holds.
    /// \ingroup core
    enum class peer_address_kind : std::uint8_t {
        none,   ///< no address: a default-constructed value
        ipv4,   ///< four address bytes and a port
        ipv6,   ///< sixteen address bytes, a port and a scope (zone index)
        local   ///< a 64-bit identifier of a peer with no network address (an in-memory transport's end)
    };

    /// \brief The text of a `peer_address`, in place: at most 58 characters, no allocation.
    /// \ingroup core
    using peer_address_string = inplace_string<58>;

    /// \brief One end of a message transport: an IPv4 or IPv6 address with its port, or an in-memory peer.
    /// \ingroup core
    class peer_address {
    public:
        /// \brief The sixteen address bytes, network order.
        using bytes_type = std::array<std::uint8_t, 16>;

        /// \brief No address: `valid()` is `false`.
        constexpr peer_address() noexcept = default;

        /// \brief The IPv4 address `a.b.c.d` with `port`.
        /// \param a    The first octet.
        /// \param b    The second.
        /// \param c    The third.
        /// \param d    The fourth.
        /// \param port The port, host order.
        /// \return The address.
        [[nodiscard]] static constexpr peer_address ipv4(std::uint8_t a, std::uint8_t b, std::uint8_t c, std::uint8_t d,
                                                         std::uint16_t port) noexcept
        {
            peer_address p;
            p.kind_ = peer_address_kind::ipv4;
            p.bytes_[0] = a;
            p.bytes_[1] = b;
            p.bytes_[2] = c;
            p.bytes_[3] = d;
            p.port_ = port;
            return p;
        }

        /// \brief The IPv6 address of `bytes` with `port` and `scope`.
        /// \param bytes The sixteen address bytes, network order.
        /// \param port  The port, host order.
        /// \param scope The zone index of a link-local address; 0 for none.
        /// \return The address.
        [[nodiscard]] static constexpr peer_address ipv6(const bytes_type& bytes, std::uint16_t port,
                                                         std::uint32_t scope = 0) noexcept
        {
            peer_address p;
            p.kind_ = peer_address_kind::ipv6;
            p.bytes_ = bytes;
            p.port_ = port;
            p.scope_ = scope;
            return p;
        }

        /// \brief A peer with no network address, named by a number: an end of an in-memory transport.
        /// \param id The identifier.
        /// \return The address; `local_id()` gives `id` back.
        [[nodiscard]] static constexpr peer_address local(std::uint64_t id) noexcept
        {
            peer_address p;
            p.kind_ = peer_address_kind::local;
            for (std::size_t i = 0; i != 8; ++i)
                p.bytes_[i] = static_cast<std::uint8_t>(id >> (56 - 8 * i));
            return p;
        }

        /// \brief Which address this is.
        /// \return The kind.
        [[nodiscard]] constexpr peer_address_kind kind() const noexcept { return kind_; }
        /// \brief Whether this names a peer at all.
        /// \return `kind() != peer_address_kind::none`.
        [[nodiscard]] constexpr bool valid() const noexcept { return kind_ != peer_address_kind::none; }
        /// \brief Whether this is a multicast group: IPv4 `224.0.0.0/4` or IPv6 `ff00::/8`.
        /// \return `true` for a multicast address; `false` for every other, a local one included.
        [[nodiscard]] constexpr bool multicast() const noexcept
        {
            return (kind_ == peer_address_kind::ipv4 && (bytes_[0] & 0xf0u) == 0xe0u) ||
                   (kind_ == peer_address_kind::ipv6 && bytes_[0] == 0xffu);
        }
        /// \brief The port, host order.
        /// \return It; 0 for `none` and `local`.
        [[nodiscard]] constexpr std::uint16_t port() const noexcept { return port_; }
        /// \brief The IPv6 zone index.
        /// \return It; 0 when there is none.
        [[nodiscard]] constexpr std::uint32_t scope() const noexcept { return scope_; }
        /// \brief The address bytes, network order: the first four for IPv4, all sixteen for IPv6.
        /// \return Them.
        [[nodiscard]] constexpr const bytes_type& bytes() const noexcept { return bytes_; }
        /// \brief The identifier `local(id)` was made from.
        /// \return It; 0 for any other kind.
        [[nodiscard]] constexpr std::uint64_t local_id() const noexcept
        {
            std::uint64_t id = 0;
            if (kind_ == peer_address_kind::local)
                for (std::size_t i = 0; i != 8; ++i)
                    id = (id << 8) | bytes_[i];
            return id;
        }

        /// \brief Whether two addresses are the same kind, bytes, port and scope.
        /// \param a One address.
        /// \param b The other.
        /// \return `true` when equal.
        [[nodiscard]] friend constexpr bool operator==(const peer_address& a, const peer_address& b) noexcept = default;
        /// \brief Orders by kind, then address bytes, then port, then scope.
        /// \param a One address.
        /// \param b The other.
        /// \return The ordering.
        [[nodiscard]] friend constexpr std::strong_ordering operator<=>(const peer_address& a, const peer_address& b) noexcept = default;

        /// \brief The text, in place: `10.0.0.5:31337`, `[ff02::1]:31337`, `[fe80::1%3]:31337`, `local:7`, `none`.
        /// \return It.
        [[nodiscard]] constexpr peer_address_string text() const noexcept;

        /// \brief The text as a `std::string`.
        /// \return `text()`, copied.
        [[nodiscard]] std::string to_string() const
        {
            return std::string(text().view());
        }

    private:
        // In the order they are compared: 24 bytes, one of them padding
        peer_address_kind kind_ = peer_address_kind::none;
        bytes_type bytes_{};
        std::uint16_t port_ = 0;
        std::uint32_t scope_ = 0;
    };

    static_assert(sizeof(peer_address) == 24 && alignof(peer_address) == alignof(std::uint32_t),
                  "snicholls::peer_address is 24 bytes: sixteen of address, a scope, a port and a kind");
    static_assert(std::is_trivially_copyable_v<peer_address> && std::is_trivially_destructible_v<peer_address>,
                  "snicholls::peer_address is trivially copyable");

    namespace detail {
        // Appends characters to a buffer that is always large enough for an address.
        struct peer_address_writer {
            std::array<char, 58> chars{};
            std::size_t size = 0;

            constexpr void put(char c) noexcept { chars[size++] = c; }
            constexpr void put(std::string_view s) noexcept
            {
                for (const char c : s)
                    put(c);
            }
            constexpr void decimal(std::uint64_t v) noexcept
            {
                char digits[20]{};
                std::size_t n = 0;
                do {
                    digits[n++] = static_cast<char>('0' + v % 10);
                    v /= 10;
                } while (v != 0);
                while (n != 0)
                    put(digits[--n]);
            }
            constexpr void hex(std::uint16_t v) noexcept
            {
                bool started = false;
                for (int shift = 12; shift >= 0; shift -= 4) {
                    const unsigned nibble = (v >> shift) & 0xfu;
                    if (nibble != 0 || started || shift == 0) {
                        put("0123456789abcdef"[nibble]);
                        started = true;
                    }
                }
            }
        };

        // Reads characters from the front of a view.
        struct peer_address_reader {
            std::string_view s;

            [[nodiscard]] constexpr bool done() const noexcept { return s.empty(); }
            [[nodiscard]] constexpr bool peek(char c) const noexcept { return !s.empty() && s.front() == c; }
            constexpr bool take(char c) noexcept
            {
                if (!peek(c))
                    return false;
                s.remove_prefix(1);
                return true;
            }
            constexpr bool take(std::string_view word) noexcept
            {
                if (s.substr(0, word.size()) != word)
                    return false;
                s.remove_prefix(word.size());
                return true;
            }
            // A decimal number of at most `max`, with no sign, no space and no leading zero.
            constexpr bool decimal(std::uint64_t max, std::uint64_t& value) noexcept
            {
                std::size_t n = 0;
                std::uint64_t v = 0;
                while (n != s.size() && s[n] >= '0' && s[n] <= '9') {
                    const std::uint64_t digit = static_cast<std::uint64_t>(s[n] - '0');
                    if (v > (max - digit) / 10)
                        return false;
                    v = v * 10 + digit;
                    ++n;
                }
                if (n == 0 || (n > 1 && s[0] == '0'))
                    return false;
                s.remove_prefix(n);
                value = v;
                return true;
            }
            // One to four hexadecimal digits.
            constexpr bool group(std::uint16_t& value) noexcept
            {
                std::size_t n = 0;
                unsigned v = 0;
                while (n != s.size() && n != 4) {
                    const char c = s[n];
                    unsigned digit = 0;
                    if (c >= '0' && c <= '9')
                        digit = static_cast<unsigned>(c - '0');
                    else if (c >= 'a' && c <= 'f')
                        digit = static_cast<unsigned>(c - 'a') + 10;
                    else if (c >= 'A' && c <= 'F')
                        digit = static_cast<unsigned>(c - 'A') + 10;
                    else
                        break;
                    v = v * 16 + digit;
                    ++n;
                }
                if (n == 0)
                    return false;
                s.remove_prefix(n);
                value = static_cast<std::uint16_t>(v);
                return true;
            }
        };
    } // namespace detail

    constexpr peer_address_string peer_address::text() const noexcept
    {
        detail::peer_address_writer w;
        switch (kind_) {
        case peer_address_kind::none:
            w.put(enum_name(kind_));
            break;
        case peer_address_kind::local:
            w.put(enum_name(kind_));
            w.put(':');
            w.decimal(local_id());
            break;
        case peer_address_kind::ipv4:
            for (std::size_t i = 0; i != 4; ++i) {
                if (i != 0)
                    w.put('.');
                w.decimal(bytes_[i]);
            }
            w.put(':');
            w.decimal(port_);
            break;
        case peer_address_kind::ipv6: {
            std::array<std::uint16_t, 8> groups{};
            for (std::size_t i = 0; i != 8; ++i)
                groups[i] = static_cast<std::uint16_t>((bytes_[2 * i] << 8) | bytes_[2 * i + 1]);
            // RFC 5952: the longest run of two or more zero groups becomes "::", the first of equals
            std::size_t best = 8;
            std::size_t best_length = 1;
            for (std::size_t i = 0; i != 8;) {
                std::size_t j = i;
                while (j != 8 && groups[j] == 0)
                    ++j;
                if (j - i > best_length) {
                    best = i;
                    best_length = j - i;
                }
                i = j == i ? i + 1 : j;
            }
            w.put('[');
            for (std::size_t i = 0; i != 8;) {
                if (i == best) {
                    w.put(std::string_view("::"));
                    i += best_length;
                    continue;
                }
                if (i != 0 && i != best + best_length)
                    w.put(':');
                w.hex(groups[i]);
                ++i;
            }
            if (scope_ != 0) {
                w.put('%');
                w.decimal(scope_);
            }
            w.put(std::string_view("]:"));
            w.decimal(port_);
            break;
        }
        }
        return *peer_address_string::make(std::string_view(w.chars.data(), w.size));   // it always fits
    }

    /// \brief Reads an address from text: `a.b.c.d:port`, `[ipv6]:port`, `[ipv6%scope]:port` or `local:id`.
    ///
    /// Strict: the whole of `text` must be the address; numbers are decimal with no sign, space or leading zero;
    /// IPv6 groups are one to four hexadecimal digits in either case, with at most one `::`; the scope is a number.
    /// \ingroup core
    /// \param text The text.
    /// \return The address, or `std::nullopt` when `text` is not one.
    [[nodiscard]] constexpr std::optional<peer_address> parse_peer_address(std::string_view text) noexcept
    {
        detail::peer_address_reader r{text};
        std::uint64_t number = 0;
        if (r.take(enum_name(peer_address_kind::local))) {
            if (!r.take(':'))
                return std::nullopt;
            if (!r.decimal(~std::uint64_t{0}, number) || !r.done())
                return std::nullopt;
            return peer_address::local(number);
        }
        if (r.take('[')) {
            std::array<std::uint16_t, 8> groups{};
            std::size_t count = 0;
            std::size_t gap = 8;   // where "::" stands, in groups read so far; 8: nowhere
            if (r.take(std::string_view("::")))
                gap = 0;
            while (!r.peek(']') && !r.peek('%')) {
                if (count == 8 || !r.group(groups[count]))
                    return std::nullopt;
                ++count;
                if (r.peek(']') || r.peek('%'))
                    break;
                if (!r.take(':'))
                    return std::nullopt;
                if (r.take(':')) {
                    if (gap != 8)
                        return std::nullopt;
                    gap = count;
                } else if (r.peek(']') || r.peek('%')) {
                    return std::nullopt;   // a single colon at the end
                }
            }
            if (gap == 8 ? count != 8 : count > 7)
                return std::nullopt;
            peer_address::bytes_type bytes{};
            for (std::size_t i = 0; i != count; ++i) {
                const std::size_t at = i < gap ? i : 8 - count + i;
                bytes[2 * at] = static_cast<std::uint8_t>(groups[i] >> 8);
                bytes[2 * at + 1] = static_cast<std::uint8_t>(groups[i] & 0xffu);
            }
            std::uint64_t scope = 0;
            if (r.take('%') && !r.decimal(0xffffffffu, scope))
                return std::nullopt;
            if (!r.take(std::string_view("]:")) || !r.decimal(0xffffu, number) || !r.done())
                return std::nullopt;
            return peer_address::ipv6(bytes, static_cast<std::uint16_t>(number), static_cast<std::uint32_t>(scope));
        }
        std::array<std::uint8_t, 4> octets{};
        for (std::size_t i = 0; i != 4; ++i) {
            if ((i != 0 && !r.take('.')) || !r.decimal(0xffu, number))
                return std::nullopt;
            octets[i] = static_cast<std::uint8_t>(number);
        }
        if (!r.take(':') || !r.decimal(0xffffu, number) || !r.done())
            return std::nullopt;
        return peer_address::ipv4(octets[0], octets[1], octets[2], octets[3], static_cast<std::uint16_t>(number));
    }

    /// \brief A well-mixed `std::size_t` of the kind, bytes, port and scope (what `std::hash<peer_address>` returns).
    ///
    /// `constexpr`. Not portable across builds or architectures, like every `std::hash`.
    /// \ingroup core
    /// \param a The address.
    /// \return The hash.
    [[nodiscard]] constexpr std::size_t hash_value(const peer_address& a) noexcept
    {
        std::uint64_t high = 0;
        std::uint64_t low = 0;
        for (std::size_t i = 0; i != 8; ++i) {
            high = (high << 8) | a.bytes()[i];
            low = (low << 8) | a.bytes()[8 + i];
        }
        const std::uint64_t rest = (static_cast<std::uint64_t>(a.kind()) << 48) |
                                   (static_cast<std::uint64_t>(a.port()) << 32) | a.scope();
        std::size_t seed = hash_combine(static_cast<std::size_t>(rest), static_cast<std::size_t>(high));
        seed = hash_combine(seed, static_cast<std::size_t>(high >> 32));
        seed = hash_combine(seed, static_cast<std::size_t>(low));
        return hash_combine(seed, static_cast<std::size_t>(low >> 32));
    }

} // namespace snicholls

// std::hash of an address, so it is a key of the unordered containers.
/// \cond
template <>
struct std::hash<snicholls::peer_address> {
    /// \brief Hashes it.
    /// \param a The address.
    /// \return `snicholls::hash_value(a)`.
    constexpr std::size_t operator()(const snicholls::peer_address& a) const noexcept { return snicholls::hash_value(a); }
};
/// \endcond

#endif // snicholls_core_peer_address_hpp
