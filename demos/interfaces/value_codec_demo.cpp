//
//  value_codec_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/interfaces/value_codec.hpp>: a codec chosen at run time behind the interface, a model seen
//  through an adapter, and the value wrapper. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/interfaces/value_codec.hpp>
#include <snicholls/core/interfaces/value_codec_reference.hpp>

#include <cstdio>
#include <memory>
#include <string>
#include <utility>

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
struct order {
    int quantity;
    double limit;
};

//! [virtual]
// Chosen where the program is configured; the code that stores orders never learns which
std::unique_ptr<value_codec_interface<order>> make_codec()
{
    return std::make_unique<value_codec_adapter<order, raw_value_codec>>();   // JSON, compact binary, ... in a real program
}

std::string stored(const value_codec_interface<order>& codec, const order& o)
{
    std::string bytes;
    codec.encode(o, bytes);
    return bytes;
}
//! [virtual]
} // namespace

int main()
{
    std::printf("snicholls-core interfaces/value_codec.hpp demo\n");
    const std::unique_ptr<value_codec_interface<order>> codec = make_codec();
    const std::string bytes = stored(*codec, order{100, 45.12});
    const order back = codec->decode_bytes(bytes);
    check(bytes.size() == sizeof(order) && back.quantity == 100 && back.limit == 45.12, "an order through the interface and back");
    check(codec->decode<order>(bytes).quantity == 100, "decode<T> is the concept's spelling of decode_bytes");

    raw_value_codec model;
    value_codec_adapter<order, raw_value_codec&> view(model);
    check(&view.implementation() == &model && &std::as_const(view).implementation() == &model, "an adapter over a reference is a view");

    any_value_codec<order> any = any_value_codec<order>::of(raw_value_codec{});
    const any_value_codec<order> empty;
    std::string again;
    any.encode(order{7, 1.5}, again);
    check(again.size() == sizeof(order) && any.decode<order>(again).quantity == 7 && any.get().decode_bytes(again).limit == 1.5,
          "the wrapper is a codec of one type, by value");
    check(static_cast<bool>(any) && !static_cast<bool>(empty), "and says when it is empty");
    const any_value_codec<order> owned(std::make_unique<value_codec_adapter<order, raw_value_codec>>());
    const any_value_codec<order> moved = std::move(any);
    check(owned.decode<order>(again).quantity == 7 && moved.decode<order>(again).quantity == 7, "made from a pointer, and moved");
    static_assert(value_codec<any_value_codec<order>, order> && value_codec<value_codec_interface<order>, order>);
    return failures == 0 ? 0 : 1;
}
