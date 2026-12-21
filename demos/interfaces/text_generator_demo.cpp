//
//  text_generator_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/interfaces/text_generator.hpp>: a generator chosen at run time through the virtual interface, the adapter and the handle, as a server's routes hold it. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/interfaces/text_generator.hpp>
#include <snicholls/core/interfaces/text_generator_reference.hpp>

#include <cstdio>
#include <memory>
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

int main()
{
    std::printf("snicholls-core interfaces/text_generator.hpp demo\n");
    //! [virtual]
    std::unique_ptr<text_generator_interface> chosen =
        std::make_unique<text_generator_adapter<scripted_text_generator>>(scripted_text_generator{"scripted", 64, "Hello!"});
    text_generator_ref routes{*chosen};   // copyable, models the concept: what a route keeps
    generation_request r;
    r.prompt = "Say hello.";
    r.max_tokens = 16;
    std::string reply;
    const auto summary = routes.generate(r, [&](std::string_view piece) { reply += piece; return true; });
    //! [virtual]
    check(summary.is_ok() && reply == "Hello!", "generated through the interface");
    check(routes.info().model == "scripted" && chosen->info().context_length == 64, "info answers through both");
    check(summary->prompt_tokens == *routes.count_tokens(r), "prompt_tokens is count_tokens");
    return failures == 0 ? 0 : 1;
}
