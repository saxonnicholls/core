//
//  value_codec_reference.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::raw_value_codec`: the reference value codec: the bytes of a trivially copyable value, as they
/// are in memory.
/// \ingroup core
///
/// **Overview.** The value codec contract's reference implementation, and what tests of the code above a codec use.
/// It writes no format: a value's bytes are the `sizeof(T)` bytes it has in memory, and decoding copies them back.
/// Nothing is smaller or faster, and it is right only between programs built for the same machine layout (the same
/// byte order, sizes, alignment and padding), which a test is, and which an internal network of one architecture
/// is. It is not a wire format: anything that crosses architectures, is kept, or is read by another language takes a
/// real codec from the libraries above core (JSON, compact binary, base-N), which fit the same contract.
///
/// It has `view`, so a sender encodes nothing and copies nothing.
///
/// \snippet interfaces/value_codec_reference_demo.cpp reference
///
/// **Relationships.** Models `viewing_value_codec` (`concepts/value_codec.hpp`); passes
/// `interfaces/value_codec_conformance.hpp` directly and through `interfaces/value_codec.hpp`; the codec of the
/// typed transport's demos (`interfaces/message_transport_typed.hpp`). Group: \ref core.
///
/// **Implementations / variants.** One. Stateless, so one `raw_value_codec` serves every type and every thread.
///
/// **Guarantees.** `view` is `noexcept` and allocates nothing. `encode` gives the strong guarantee. `decode` checks
/// the length and nothing else: every bit pattern of the right length is accepted, so a `T` with invariants (a
/// `bool`, an enumeration, a pointer) is the caller's to validate. Padding bytes are sent as they are in memory.
///
/// **Errors.** `decode<T>` throws `std::invalid_argument` when `bytes.size() != sizeof(T)`.
///
/// **Performance.** `view`: no code beyond forming the view. `decode`: one `memcpy` of `sizeof(T)`. Measured as the
/// typed layer's codec in `benchmarks/interfaces/message_transport_reference_benchmark.cpp`.
///
/// **Tests and demos.** `tests/interfaces/value_codec_reference_test.cpp`,
/// `demos/interfaces/value_codec_reference_demo.cpp`.
///
/// **Dependencies.** `<cstring>`, `<stdexcept>`, `<string>`, `<string_view>`, `<type_traits>`,
/// `concepts/value_codec.hpp`.
///
/// **Known issues.** Not portable across architectures, by design. Padding bytes of a value are whatever the program
/// left in them: never send a type with padding to a party that must not see stale memory.
///
/// **Status.** New in 0.30.0. Experimental, with the contract.

#ifndef snicholls_core_interfaces_value_codec_reference_hpp
#define snicholls_core_interfaces_value_codec_reference_hpp

#include <snicholls/core/concepts/value_codec.hpp>

#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace snicholls {

    /// \brief The reference value codec: the bytes of a trivially copyable value, as they are in memory.
    /// \ingroup core
    struct raw_value_codec {
        /// \brief The value's bytes, in place.
        /// \tparam T A trivially copyable type.
        /// \param value The value.
        /// \return A view of its `sizeof(T)` bytes, good while `value` is.
        template <typename T>
            requires std::is_trivially_copyable_v<T>
        [[nodiscard]] std::string_view view(const T& value) const noexcept
        {
            return {reinterpret_cast<const char*>(&value), sizeof(T)};
        }

        /// \brief Replaces `out` with the value's bytes.
        /// \tparam T A trivially copyable type.
        /// \param value The value.
        /// \param out   The buffer; what it held is gone.
        template <typename T>
            requires std::is_trivially_copyable_v<T>
        void encode(const T& value, std::string& out) const
        {
            const std::string_view bytes = view(value);
            out.assign(bytes.data(), bytes.size());
        }

        /// \brief The value whose bytes these are.
        /// \tparam T A trivially copyable, default constructible type.
        /// \param bytes Exactly `sizeof(T)` bytes.
        /// \return The value.
        /// \throws std::invalid_argument when `bytes.size() != sizeof(T)`.
        template <typename T>
            requires std::is_trivially_copyable_v<T> && std::is_default_constructible_v<T>
        [[nodiscard]] T decode(std::string_view bytes) const
        {
            if (bytes.size() != sizeof(T))
                throw std::invalid_argument("raw_value_codec: " + std::to_string(bytes.size()) + " bytes is not a value of " +
                                            std::to_string(sizeof(T)));
            T value;
            std::memcpy(static_cast<void*>(&value), bytes.data(), sizeof(T));
            return value;
        }
    };

    static_assert(viewing_value_codec<raw_value_codec, int>, "snicholls::raw_value_codec must model viewing_value_codec");
    static_assert(!value_codec<raw_value_codec, std::string>, "snicholls::raw_value_codec is for trivially copyable values only");

} // namespace snicholls

#endif // snicholls_core_interfaces_value_codec_reference_hpp
