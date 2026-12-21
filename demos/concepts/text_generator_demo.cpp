//
//  text_generator_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/concepts/text_generator.hpp>: a route written once against the concept, and the stream filter. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/concepts/text_generator.hpp>
#include <snicholls/core/interfaces/text_generator_reference.hpp>

#include <array>
#include <cstdio>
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

// Generic code: any generator, chosen at compile time. A route would write each piece as a server-sent event.
template <text_generator G>
std::string complete(G& generator, std::string_view prompt, std::size_t max_tokens)
{
    generation_request r;
    r.prompt = prompt;
    r.max_tokens = max_tokens;
    std::string reply;
    (void)generator.generate(r, [&](std::string_view piece) { reply += piece; return true; });
    return reply;
}
} // namespace

int main()
{
    std::printf("snicholls-core concepts/text_generator.hpp demo\n");
    //! [concept]
    scripted_text_generator model{"scripted", 64, "a fine day"};
    const std::string reply = complete(model, "The weather:", 6);

    const std::array<std::string_view, 1> stops{"\nUser:"};
    text_stream_filter filter{stops};   // what an engine feeds each token's bytes through
    std::string sent = filter.push("Sure.\nUs");
    sent += filter.push("er: more");
    //! [concept]
    check(reply == "a fine", "max_tokens bounds the reply");
    check(sent == "Sure." && filter.stopped(), "the stop string is held back, then cut");
    generation_request bad;
    check(validate(bad).is_err(), "a request with neither turns nor a prompt is invalid");
    return failures == 0 ? 0 : 1;
}
