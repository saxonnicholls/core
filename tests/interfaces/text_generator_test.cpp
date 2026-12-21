//
//  text_generator_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/interfaces/text_generator.hpp>: the conformance kit passes on the reference in every form
//  (the concept, the virtual interface over a borrowing adapter, the handle), and the adapters forward every operation.
//

#include <snicholls/core/interfaces/text_generator.hpp>
#include <snicholls/core/interfaces/text_generator_conformance.hpp>

#include "capability_probes.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <string_view>
#include <type_traits>

using namespace snicholls;

namespace {

static_assert(text_generator<text_generator_interface>);
static_assert(text_generator<text_generator_ref>);
static_assert(std::is_abstract_v<text_generator_interface>);

TEST(TextGeneratorInterface, TheKitPassesInEveryForm)
{
    const auto direct = run_text_generator_conformance<test::text_generator_probe<test::form::concept_model>>();
    const auto virtual_form = run_text_generator_conformance<test::text_generator_probe<test::form::interface>>();
    const auto handle = run_text_generator_conformance<test::text_generator_probe<test::form::ref>>();
    EXPECT_TRUE(direct.ok()) << test::describe(direct);
    EXPECT_TRUE(virtual_form.ok()) << test::describe(virtual_form);
    EXPECT_TRUE(handle.ok()) << test::describe(handle);
    EXPECT_EQ(direct.checks, 9u);
    EXPECT_EQ(virtual_form.checks, 9u);
    EXPECT_EQ(handle.checks, 9u);
}

TEST(TextGeneratorInterface, TheKitPassesWithoutChat)
{
    const auto r = run_text_generator_conformance<test::text_generator_probe<test::form::ref, false>>();
    EXPECT_TRUE(r.ok()) << test::describe(r);
}

// Counts every call, to see the adapters forward.
struct counting_generator {
    mutable int calls = 0;
    generator_info info() const { ++calls; return {"counting", 64, false}; }
    capability_result<std::size_t> count_tokens(const generation_request&) const { ++calls; return ok(std::size_t{3}); }
    capability_result<generation_summary> generate(const generation_request&, generation_sink sink)
    {
        ++calls;
        (void)sink("piece");
        return ok(generation_summary{finish_reason::end, 3, 1});
    }
};
static_assert(text_generator<counting_generator>);

TEST(TextGeneratorInterface, TheAdaptersForwardEveryOperation)
{
    counting_generator impl;
    text_generator_adapter<counting_generator&> borrowed{impl};
    text_generator_ref g{borrowed};
    EXPECT_EQ(g.info().model, "counting");
    EXPECT_EQ(*g.count_tokens({}), 3u);
    std::string got;
    const auto r = g.generate({}, [&](std::string_view piece) { got += piece; return true; });
    EXPECT_EQ(got, "piece");
    EXPECT_EQ(r->completion_tokens, 1u);
    EXPECT_EQ(impl.calls, 3);
    text_generator_adapter owned{counting_generator{}};   // deduced: owns its copy
    static_assert(std::is_same_v<decltype(owned), text_generator_adapter<counting_generator>>);
    EXPECT_FALSE(owned.info().chat);
    EXPECT_EQ(owned.get().calls, 1);
}

} // namespace
