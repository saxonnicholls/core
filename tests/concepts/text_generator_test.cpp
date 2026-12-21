//
//  text_generator_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/concepts/text_generator.hpp>: the models and the non-models at compile time, validate,
//  and text_stream_filter's hold-back of unfinished UTF-8 and of stop strings.
//

#include <snicholls/core/concepts/text_generator.hpp>
#include <snicholls/core/interfaces/text_generator_reference.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <limits>
#include <string>
#include <string_view>

using namespace snicholls;

namespace {

static_assert(text_generator<scripted_text_generator>);
static_assert(text_generator<text_generator_interface>);
static_assert(text_generator<text_generator_adapter<scripted_text_generator>>);
static_assert(text_generator<text_generator_adapter<scripted_text_generator&>>);
static_assert(text_generator<text_generator_ref>);

struct no_count {
    generator_info info() const;
    capability_result<generation_summary> generate(const generation_request&, generation_sink);
};
struct info_not_const {
    generator_info info();
    capability_result<std::size_t> count_tokens(const generation_request&) const;
    capability_result<generation_summary> generate(const generation_request&, generation_sink);
};
struct generate_returns_text {
    generator_info info() const;
    capability_result<std::size_t> count_tokens(const generation_request&) const;
    std::string generate(const generation_request&, generation_sink);
};
static_assert(!text_generator<no_count>);
static_assert(!text_generator<info_not_const>);
static_assert(!text_generator<generate_returns_text>);
static_assert(!text_generator<int>);

constexpr generation_request prompt_request(std::string_view prompt)
{
    generation_request r;
    r.prompt = prompt;
    return r;
}
static_assert(validate(prompt_request("Hello")).is_ok());
static_assert(validate(prompt_request("")).is_err());
static_assert(to_string(chat_role::assistant) == "assistant");
static_assert(to_api_string(finish_reason::end) == "stop" && to_api_string(finish_reason::length) == "length");

// The filter is constexpr: a stop string split across tokens, found at compile time.
constexpr bool split_stop_is_found()
{
    constexpr std::array<std::string_view, 1> stops{"END"};
    text_stream_filter f{stops};
    std::string out = f.push("abcE");
    out += f.push("N");
    out += f.push("Dxyz");
    return out == "abc" && f.stopped() && f.finish().empty();
}
static_assert(split_stop_is_found());

TEST(TextGeneratorConcept, ValidateNamesTheFieldNeverItsValue)
{
    const std::array<chat_turn, 1> turns{{{chat_role::user, "hi"}}};
    generation_request r = prompt_request("secret prompt");
    r.turns = turns;
    EXPECT_EQ(validate(r).unwrap_err().message, std::string_view{"a request is either chat turns or a prompt"});
    r = prompt_request("\xC3");
    EXPECT_EQ(validate(r).unwrap_err().message, std::string_view{"the prompt is not UTF-8"});
    r = prompt_request("p");
    r.max_tokens = 0;
    EXPECT_EQ(validate(r).unwrap_err().message, std::string_view{"max_tokens is 0"});
    r = prompt_request("p");
    r.sampling.temperature = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(validate(r).unwrap_err().message, std::string_view{"temperature is outside [0, 2]"});
    r.sampling.temperature = 2.0f;
    EXPECT_TRUE(validate(r).is_ok());
    r.sampling.top_p = 0.0f;
    EXPECT_EQ(validate(r).unwrap_err().message, std::string_view{"top_p is outside (0, 1]"});
    r.sampling.top_p = 1.0f;
    r.sampling.min_p = 1.0f;
    EXPECT_EQ(validate(r).unwrap_err().message, std::string_view{"min_p is outside [0, 1)"});
    r.sampling.min_p = 0.05f;
    const std::array<std::string_view, 5> five{"a", "b", "c", "d", "e"};
    r.stop = five;
    EXPECT_EQ(validate(r).unwrap_err().message, std::string_view{"more than four stop strings"});
    const std::string long_stop(max_stop_length + 1, 's');
    const std::array<std::string_view, 1> too_long{long_stop};
    r.stop = too_long;
    EXPECT_EQ(validate(r).unwrap_err().code, capability_errc::invalid_argument);
    const std::array<chat_turn, 1> odd{{{static_cast<chat_role>(9), "x"}}};
    generation_request c;
    c.turns = odd;
    EXPECT_EQ(validate(c).unwrap_err().message, std::string_view{"a turn has an unknown role"});
}

TEST(TextStreamFilter, AUtf8SequenceCutBetweenTokensIsHeldUntilWhole)
{
    text_stream_filter f;
    EXPECT_EQ(f.push("a\xE2\x82"), "a");   // the first two bytes of the euro sign
    EXPECT_EQ(f.push("\xAC" "b"), "\xE2\x82\xAC" "b");
    EXPECT_EQ(f.push("\xF0\x9F"), "");      // half an emoji
    EXPECT_EQ(f.finish(), "\xEF\xBF\xBD");  // never finished: U+FFFD
}

TEST(TextStreamFilter, ABadByteBecomesTheReplacementCharacter)
{
    text_stream_filter f;
    EXPECT_EQ(f.push("x\xFFy"), "x\xEF\xBF\xBDy");
    EXPECT_EQ(f.push("\x80"), "\xEF\xBF\xBD");   // a stray continuation byte
}

TEST(TextStreamFilter, TextThatMayStartAStopStringIsHeldBack)
{
    const std::array<std::string_view, 2> stops{"\nUser:", "###"};
    text_stream_filter f{stops};
    EXPECT_EQ(f.push("Hello"), "Hello");
    EXPECT_EQ(f.push("\nUs"), "");        // could be "\nUser:"
    EXPECT_EQ(f.push("ed it"), "\nUsed it");   // it was not
    EXPECT_EQ(f.push(" #"), " ");
    EXPECT_EQ(f.push("#"), "");
    EXPECT_EQ(f.finish(), "##");          // the end: no stop string came
    EXPECT_FALSE(f.stopped());
}

TEST(TextStreamFilter, TheFirstStopStringToAppearWins)
{
    const std::array<std::string_view, 2> stops{"cd", "b"};
    text_stream_filter f{stops};
    EXPECT_EQ(f.push("abcd"), "a");
    EXPECT_TRUE(f.stopped());
    EXPECT_EQ(f.push("more"), "");
}

} // namespace
