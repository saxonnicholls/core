//
//  value_codec_conformance.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::check_value_codec`: the conformance kit of the value codec contract.
/// \ingroup core
///
/// **Overview.** Drives any codec of `T` (a model, a `value_codec_interface<T>&`, an `any_value_codec<T>`) through
/// the contract of `concepts/value_codec.hpp` with values the caller gives, and returns the failures as text: empty
/// is a pass. The checks, for each value: `a value comes back from its own bytes`; `encode replaces what the buffer
/// held` (the same bytes into an empty buffer and into a full one); `view is the bytes encode writes` (for a codec
/// with `view`). And for each run of bytes the caller says is not a value: `decode throws for bytes that are not a
/// value`.
///
/// \snippet interfaces/value_codec_conformance_demo.cpp kit
///
/// **Relationships.** `concepts/value_codec.hpp`, `interfaces/value_codec.hpp`; run on `raw_value_codec` in every
/// form by `tests/interfaces/value_codec_test.cpp`. Group: \ref core.
///
/// **Implementations / variants.** One function.
///
/// **Guarantees.** The kit changes nothing but its own buffers. An exception from `encode`, or from `decode` of a
/// value's own bytes, is recorded as a failure, not let out.
///
/// **Errors.** Failures are data.
///
/// **Performance.** Not benchmarked: a test kit.
///
/// **Tests and demos.** `tests/interfaces/value_codec_conformance_test.cpp` (the kit catches broken codecs),
/// `demos/interfaces/value_codec_conformance_demo.cpp`.
///
/// **Dependencies.** `<concepts>`, `<cstddef>`, `<exception>`, `<string>`, `<string_view>`, `<vector>`, `concepts/value_codec.hpp`,
/// `first_match.hpp`.
///
/// **Known issues.** The kit knows only the values it is given: give it the edge cases of the type.
///
/// **Status.** New in 0.30.0. Experimental, with the contract.

#ifndef snicholls_core_interfaces_value_codec_conformance_hpp
#define snicholls_core_interfaces_value_codec_conformance_hpp

#include <snicholls/core/concepts/value_codec.hpp>
#include <snicholls/core/first_match.hpp>

#include <concepts>
#include <cstddef>
#include <exception>
#include <string>
#include <string_view>
#include <vector>

namespace snicholls {

    /// \brief Checks `codec` against the value codec contract with the values given.
    /// \ingroup core
    /// \tparam Codec A `value_codec<T>`.
    /// \tparam T     The value type, comparable for equality.
    /// \param codec      The codec.
    /// \param values     Values that must each come back from their own bytes.
    /// \param not_values Runs of bytes that are not a `T`: `decode<T>` must throw for each.
    /// \return Every failed expectation, as text; empty when the codec conforms.
    template <typename Codec, std::equality_comparable T>
        requires value_codec<Codec, T>
    std::vector<std::string> check_value_codec(const Codec& codec, const std::vector<T>& values,
                                               const std::vector<std::string>& not_values = {})
    {
        std::vector<std::string> fail;
        for (std::size_t i = 0; i != values.size(); ++i) {
            const std::string which = "value " + std::to_string(i) + ": ";
            try {
                std::string fresh;
                codec.encode(values[i], fresh);
                std::string used = "what the buffer held before, longer than most values are, to be replaced";
                codec.encode(values[i], used);
                if (fresh != used)
                    fail.push_back(which + "encode replaces what the buffer held");
                if (!(codec.template decode<T>(std::string_view(fresh)) == values[i]))
                    fail.push_back(which + "a value comes back from its own bytes");
                const bool same_view =
                    first_match{[&](const viewing_value_codec<T> auto& c) { return std::string_view(c.view(values[i])) == fresh; },
                                [](const auto&) { return true; }}(codec);
                if (!same_view)
                    fail.push_back(which + "view is the bytes encode writes");
            } catch (const std::exception& e) {
                fail.push_back(which + "encoding a value and decoding its own bytes does not throw (" + e.what() + ")");
            } catch (...) {
                fail.push_back(which + "encoding a value and decoding its own bytes does not throw");
            }
        }
        for (std::size_t i = 0; i != not_values.size(); ++i) {
            bool threw = false;
            try {
                static_cast<void>(codec.template decode<T>(std::string_view(not_values[i])));
            } catch (...) {
                threw = true;
            }
            if (!threw)
                fail.push_back("bytes " + std::to_string(i) + " (" + std::to_string(not_values[i].size()) +
                               " of them): decode throws for bytes that are not a value");
        }
        return fail;
    }

} // namespace snicholls

#endif // snicholls_core_interfaces_value_codec_conformance_hpp
