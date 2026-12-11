//
//  value_codec.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The contract of a codec of values: how a value becomes bytes and comes back. The codecs themselves (JSON text,
//  compact binary, base-N) live in the libraries above core and fit this contract as they are.
//

/// \file
/// \brief `snicholls::value_codec<C, T>`: a value in, bytes out, and the same value back, as a concept.
/// \ingroup core
///
/// **Overview.** Sending a value over a transport, or keeping one in a store, is two choices made apart: what
/// carries or keeps the bytes, and how a value becomes bytes. A value codec is the second. It is a class with
///
///     template <class T> void encode(const T& value, std::string& out) const;   // replaces what out held
///     template <class T> T    decode(std::string_view bytes) const;             // throws if they are not a T
///
/// which is the shape the family's codecs already have, so a codec written for storing objects is a codec for
/// messages with nothing in between. `std::string` is a buffer of bytes here, not text: a codec may write any byte.
/// A codec may also have
///
///     template <class T> std::string_view view(const T& value) const;           // the value's bytes, in place
///
/// (`viewing_value_codec<C, T>`): then `encode` need not be called and nothing is copied before the bytes are used.
/// The view is good while the value is.
///
/// \snippet concepts/value_codec_demo.cpp concept
///
/// **The contract** (`interfaces/value_codec_conformance.hpp` checks it): `decode<T>` of what `encode` wrote for a
/// value gives an equal value; `encode` replaces `out`, whatever it held; `view`, where there is one, is the bytes
/// `encode` writes; `decode<T>` of bytes that are not a `T` throws (an exception derived from `std::exception`) and
/// never returns a value made of them.
///
/// **Relationships.** The virtual twin `interfaces/value_codec.hpp`; the reference
/// `interfaces/value_codec_reference.hpp` (`raw_value_codec`); the kit `interfaces/value_codec_conformance.hpp`;
/// used by `interfaces/message_transport_typed.hpp`. Group: \ref core.
///
/// **Implementations.** `raw_value_codec` (the bytes of a trivially copyable value). Above core: the JSON and binary
/// object codecs, and base-N text codecs, in the libraries that own those formats. Core holds no format.
///
/// **Guarantees.** Concepts: no code. A codec's operations are `const`: one codec may be used from many threads if
/// its own state allows it.
///
/// **Errors.** `decode` throws for bytes that are not a value; `encode` may throw `std::bad_alloc`.
///
/// **Performance.** Not applicable: the cost is the codec's. The reference is measured in
/// `benchmarks/interfaces/message_transport_reference_benchmark.cpp`.
///
/// **Tests and demos.** `tests/concepts/value_codec_test.cpp`, `demos/concepts/value_codec_demo.cpp`.
///
/// **Dependencies.** `<concepts>`, `<string>`, `<string_view>`.
///
/// **Known issues.** The contract is by exception, as the family's codecs are, not by `result`: a caller that wants
/// a value for "not decodable" catches at its edge, as the typed transport layer does.
///
/// **Status.** New in 0.30.0. Experimental until two real implementations pass the kit.

#ifndef snicholls_core_concepts_value_codec_hpp
#define snicholls_core_concepts_value_codec_hpp

#include <concepts>
#include <string>
#include <string_view>

namespace snicholls {

    /// \brief A codec of `T`: `encode(value, out)` replaces `out` with the value's bytes, and `decode<T>(bytes)` gives
    /// the value back or throws.
    /// \ingroup core
    template <typename C, typename T>
    concept value_codec = requires(const C& c, const T& value, std::string& out, std::string_view in) {
        c.encode(value, out);
        { c.template decode<T>(in) } -> std::same_as<T>;
    };

    /// \brief A codec of `T` that can also give a value's bytes in place: `view(value)`, with no copy.
    /// \ingroup core
    template <typename C, typename T>
    concept viewing_value_codec = value_codec<C, T> && requires(const C& c, const T& value) {
        { c.view(value) } -> std::convertible_to<std::string_view>;
    };

    /// \brief `value_codec<C, T>` as a `bool`.
    /// \ingroup core
    /// \tparam C The codec.
    /// \tparam T The value type.
    template <typename C, typename T>
    inline constexpr bool is_value_codec_v = value_codec<C, T>;

    /// \brief `viewing_value_codec<C, T>` as a `bool`.
    /// \ingroup core
    /// \tparam C The codec.
    /// \tparam T The value type.
    template <typename C, typename T>
    inline constexpr bool is_viewing_value_codec_v = viewing_value_codec<C, T>;

} // namespace snicholls

#endif // snicholls_core_concepts_value_codec_hpp
