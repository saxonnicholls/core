//
//  text_generator_reference_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/interfaces/text_generator_reference.hpp>: the scripted generator a route's tests run on. Exits non-zero if a result is not the one documented.
//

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
} // namespace

int main()
{
    std::printf("snicholls-core interfaces/text_generator_reference.hpp demo\n");
    //! [reference]
    scripted_text_generator g{"scripted", 128, "Blue."};
    const std::array<chat_turn, 2> turns{{{chat_role::system, "Answer in one word."}, {chat_role::user, "Name a colour."}}};
    generation_request r;
    r.turns = turns;
    r.max_tokens = 16;
    std::string reply;
    const auto summary = g.generate(r, [&](std::string_view piece) { reply += piece; return true; });
    //! [reference]
    check(reply == "Blue." && summary->finish == finish_reason::end, "the script is the reply");
    check(summary->prompt_tokens == scripted_text_generator::render(turns).size(), "the rendered turns are the prompt");
    g.fail_next(capability_errc::unavailable);
    check(g.generate(r, [](std::string_view) { return true; }).is_err(), "fail_next fails the next request");
    return failures == 0 ? 0 : 1;
}
