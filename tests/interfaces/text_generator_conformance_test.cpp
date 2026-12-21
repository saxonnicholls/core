//
//  text_generator_conformance_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/interfaces/text_generator_conformance.hpp>: the kit passes the reference and catches
//  broken generators: one that ignores max_tokens, one that sends bytes cut through a code point, one that keeps
//  calling a sink that said stop, and one that echoes the prompt in its errors.
//

#include <snicholls/core/interfaces/text_generator_conformance.hpp>
#include <snicholls/core/interfaces/text_generator_reference.hpp>

#include "capability_probes.hpp"

#include <gtest/gtest.h>

#include <string>
#include <string_view>

using namespace snicholls;

namespace {

enum class defect { none, ignores_max_tokens, cuts_code_points, ignores_cancel, echoes_prompt };

// The reference, with one defect.
template <defect D>
struct broken_generator {
    scripted_text_generator inner{"broken", 256, "Café € 😀, jumps over the lazy dog."};
    generator_info info() const { return inner.info(); }
    capability_result<std::size_t> count_tokens(const generation_request& r) const { return inner.count_tokens(r); }
    capability_result<generation_summary> generate(const generation_request& r, generation_sink sink)
    {
        if constexpr (D == defect::echoes_prompt) {
            if (validate(r).is_err())
                return err(capability_error{capability_errc::invalid_argument, *provider_code::make(capability_redaction_marker), {}});
        }
        if constexpr (D == defect::ignores_max_tokens) {
            generation_request longer = r;
            if (validate(r).is_ok())
                longer.max_tokens = r.max_tokens + 1;
            return inner.generate(longer, sink);
        }
        if constexpr (D == defect::cuts_code_points) {
            return inner.generate(r, [&](std::string_view piece) {
                bool go = true;
                for (const char c : piece)
                    go = sink(std::string_view(&c, 1)) && go;
                return go;
            });
        }
        if constexpr (D == defect::ignores_cancel)
            return inner.generate(r, [&](std::string_view piece) { (void)sink(piece); return true; });
        return inner.generate(r, sink);
    }
};

template <defect D>
struct broken_probe {
    broken_generator<D> g;
    auto& generator() { return g; }
};

TEST(TextGeneratorConformance, TheReferencePasses)
{
    const auto r = run_text_generator_conformance<test::text_generator_probe<test::form::concept_model>>();
    EXPECT_TRUE(r.ok()) << test::describe(r);
    EXPECT_TRUE(run_text_generator_conformance<broken_probe<defect::none>>().ok());
}

TEST(TextGeneratorConformance, IgnoringMaxTokensIsCaught)
{
    const auto r = run_text_generator_conformance<broken_probe<defect::ignores_max_tokens>>();
    EXPECT_TRUE(r.failed("max_tokens bounds the reply")) << test::describe(r);
}

TEST(TextGeneratorConformance, PiecesCutThroughACodePointAreCaught)
{
    const auto r = run_text_generator_conformance<broken_probe<defect::cuts_code_points>>();
    EXPECT_TRUE(r.failed("every piece is non-empty UTF-8")) << test::describe(r);
}

TEST(TextGeneratorConformance, ASinkCalledAfterStopIsCaught)
{
    const auto r = run_text_generator_conformance<broken_probe<defect::ignores_cancel>>();
    EXPECT_TRUE(r.failed("a sink that returns false cancels")) << test::describe(r);
}

TEST(TextGeneratorConformance, AnEchoedPromptIsCaught)
{
    const auto r = run_text_generator_conformance<broken_probe<defect::echoes_prompt>>();
    EXPECT_TRUE(r.failed("an invalid request is refused without echoing it")) << test::describe(r);
    EXPECT_EQ(r.failures.size(), 11u) << test::describe(r);   // once for each invalid request
}

} // namespace
