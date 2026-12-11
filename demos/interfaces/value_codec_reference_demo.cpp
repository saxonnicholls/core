//
//  value_codec_reference_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/interfaces/value_codec_reference.hpp>: the raw codec: a value's own bytes in place, into a
//  buffer and back, and a wrong length refused. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/interfaces/value_codec_reference.hpp>

#include <cstdint>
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
struct quote {
    std::uint64_t sequence;
    double bid;
    double ask;
};
} // namespace

int main()
{
    std::printf("snicholls-core interfaces/value_codec_reference.hpp demo\n");
    //! [reference]
    const raw_value_codec codec;
    const quote q{7, 45.10, 45.12};

    const std::string_view in_place = codec.view(q);     // the value's own bytes: nothing copied
    std::string buffer = "whatever was here";
    codec.encode(q, buffer);                              // replaced by the same 24 bytes
    const quote back = codec.decode<quote>(buffer);       // copied back; throws if the length is not a quote's
    //! [reference]
    check(static_cast<const void*>(in_place.data()) == static_cast<const void*>(&q) && in_place.size() == sizeof(quote), "view is the value, in place");
    check(buffer.size() == sizeof(quote) && std::string_view(buffer) == in_place, "encode replaces the buffer with the same bytes");
    check(back.sequence == 7 && back.bid == 45.10 && back.ask == 45.12, "decode gives the value back");
    std::string reason;
    try {
        static_cast<void>(codec.decode<quote>("too short"));
    } catch (const std::invalid_argument& e) {
        reason = e.what();
    }
    check(reason == "raw_value_codec: 9 bytes is not a value of 24", "a wrong length throws and says both lengths");
    std::printf("    %s\n", reason.c_str());
    return failures == 0 ? 0 : 1;
}
