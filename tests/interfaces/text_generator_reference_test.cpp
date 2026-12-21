//
//  text_generator_reference_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/interfaces/text_generator_reference.hpp>: the script and its rotation by the seed, the
//  rendering of chat turns, the limits, cancellation, stop strings, and the injected failure.
//

#include <snicholls/core/interfaces/text_generator_reference.hpp>

#include <gtest/gtest.h>

#include <array>
#include <string>
#include <string_view>

using namespace snicholls;

namespace {

generation_request prompt(std::string_view p, std::size_t max_tokens = 64, float temperature = 0.0f, std::uint64_t seed = 0)
{
    generation_request r;
    r.prompt = p;
    r.max_tokens = max_tokens;
    r.sampling.temperature = temperature;
    r.sampling.seed = seed;
    return r;
}

std::string collect(scripted_text_generator& g, const generation_request& r, capability_result<generation_summary>* out = nullptr)
{
    std::string text;
    auto result = g.generate(r, [&](std::string_view piece) { text += piece; return true; });
    if (out)
        *out = result;
    return text;
}

TEST(ScriptedTextGenerator, GreedyIsTheScriptAndItsEndIsTheEndOfText)
{
    scripted_text_generator g{"script", 128, "héllo €"};
    capability_result<generation_summary> r = fail(capability_errc::internal);
    EXPECT_EQ(collect(g, prompt("abc"), &r), "héllo €");
    ASSERT_TRUE(r.is_ok());
    EXPECT_EQ(r->finish, finish_reason::end);
    EXPECT_EQ(r->prompt_tokens, 3u);
    EXPECT_EQ(r->completion_tokens, 7u);   // code points, not bytes
}

TEST(ScriptedTextGenerator, SamplingRotatesTheScriptByTheSeed)
{
    scripted_text_generator g{"script", 128, "abcdef"};
    EXPECT_EQ(collect(g, prompt("p", 64, 0.8f, 2)), "cdefab");
    EXPECT_EQ(collect(g, prompt("p", 64, 0.8f, 8)), "cdefab");   // 8 mod 6
    EXPECT_EQ(collect(g, prompt("p", 64, 0.0f, 2)), "abcdef");   // greedy ignores the seed
}

TEST(ScriptedTextGenerator, MaxTokensStopsAtLength)
{
    scripted_text_generator g{"script", 128, "abcdef"};
    capability_result<generation_summary> r = fail(capability_errc::internal);
    EXPECT_EQ(collect(g, prompt("p", 4), &r), "abcd");
    EXPECT_EQ(r->finish, finish_reason::length);
    EXPECT_EQ(r->completion_tokens, 4u);
}

TEST(ScriptedTextGenerator, AStopStringIsNotSent)
{
    scripted_text_generator g{"script", 128, "one\nUser: two"};
    const std::array<std::string_view, 1> stops{"\nUser:"};
    generation_request r = prompt("p");
    r.stop = stops;
    capability_result<generation_summary> out = fail(capability_errc::internal);
    EXPECT_EQ(collect(g, r, &out), "one");
    EXPECT_EQ(out->finish, finish_reason::stop);
    EXPECT_EQ(out->completion_tokens, 9u);   // the stop string's tokens were generated
}

TEST(ScriptedTextGenerator, ChatTurnsAreRenderedAndCounted)
{
    const std::array<chat_turn, 2> turns{{{chat_role::system, "Be brief."}, {chat_role::user, "Hi"}}};
    EXPECT_EQ(scripted_text_generator::render(turns), "system: Be brief.\nuser: Hi\nassistant: ");
    scripted_text_generator g{"script", 128, "ok"};
    generation_request r;
    r.turns = turns;
    EXPECT_EQ(*g.count_tokens(r), scripted_text_generator::render(turns).size());
    scripted_text_generator plain{"plain", 128, "ok", false};
    EXPECT_EQ(plain.count_tokens(r).unwrap_err().code, capability_errc::unsupported);
}

TEST(ScriptedTextGenerator, TheContextBoundsPromptAndReply)
{
    scripted_text_generator g{"script", 10, "abcdef"};
    EXPECT_TRUE(g.generate(prompt("abc", 7), [](std::string_view) { return true; }).is_ok());
    const auto r = g.generate(prompt("abc", 8), [](std::string_view) { return true; });
    EXPECT_EQ(r.unwrap_err().message, std::string_view{"the prompt and max_tokens exceed the context"});
    EXPECT_EQ(g.calls(), 1u);
}

TEST(ScriptedTextGenerator, CancellingStopsTheStream)
{
    scripted_text_generator g{"script", 128, "abcdef"};
    int pieces = 0;
    const auto r = g.generate(prompt("p"), [&](std::string_view) { return ++pieces < 2; });
    EXPECT_EQ(pieces, 2);
    EXPECT_EQ(r->finish, finish_reason::cancelled);
}

TEST(ScriptedTextGenerator, FailNextFailsOnceThenRecovers)
{
    scripted_text_generator g{"script", 128, "abc"};
    g.fail_next(capability_errc::unavailable);
    const auto first = g.generate(prompt("p"), [](std::string_view) { return true; });
    EXPECT_TRUE(first.unwrap_err().retryable());
    EXPECT_EQ(g.calls(), 0u);
    EXPECT_EQ(collect(g, prompt("p")), "abc");
}

} // namespace
