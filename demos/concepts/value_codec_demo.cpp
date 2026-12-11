//
//  value_codec_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/concepts/value_codec.hpp>: one function over any codec, run with the raw codec (which has a
//  view) and with a text codec written here (which has none). Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/concepts/value_codec.hpp>
#include <snicholls/core/interfaces/value_codec_reference.hpp>

#include <charconv>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>

using namespace snicholls;

namespace {
int failures = 0;
void check(bool ok, const char* what)
{
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok)
        ++failures;
}
} // namespace

namespace {
//! [concept]
// A codec of the family's shape: encode replaces the buffer, decode throws on bytes that are not a value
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

// Written once, for any codec: store a value's bytes, whatever they are
template <typename T, value_codec<T> Codec>
std::string stored(const Codec& codec, const T& value)
{
    std::string bytes;
    codec.encode(value, bytes);
    return bytes;
}
//! [concept]
} // namespace

int main()
{
    std::printf("snicholls-core concepts/value_codec.hpp demo\n");
    const std::string text = stored(decimal_text_codec{}, 31337);
    const std::string raw = stored(raw_value_codec{}, 31337);
    check(text == "31337", "the text codec's bytes are digits");
    check(raw.size() == sizeof(int), "the raw codec's are the value's own");
    check(decimal_text_codec{}.decode<int>(text) == 31337 && raw_value_codec{}.decode<int>(raw) == 31337, "each decodes its own");
    bool threw = false;
    try {
        static_cast<void>(decimal_text_codec{}.decode<int>("31337x"));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "bytes that are not a value throw");

    static_assert(value_codec<decimal_text_codec, int> && !viewing_value_codec<decimal_text_codec, int>);
    static_assert(viewing_value_codec<raw_value_codec, int>);
    static_assert(is_value_codec_v<raw_value_codec, double> && is_viewing_value_codec_v<raw_value_codec, double>);
    static_assert(!is_value_codec_v<int, int> && !is_viewing_value_codec_v<decimal_text_codec, int>);
    check(true, "value_codec and viewing_value_codec tell the two apart at compile time");
    return failures == 0 ? 0 : 1;
}
