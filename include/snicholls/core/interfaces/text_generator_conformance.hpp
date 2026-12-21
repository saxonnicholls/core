//
//  text_generator_conformance.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::run_text_generator_conformance`: the conformance kit of the `text_generator` contract.
/// \ingroup core
///
/// **Overview.** Drives any `text_generator`, in either form, through the contract of `concepts/text_generator.hpp`
/// and reports which check failed (`interfaces/capability_conformance.hpp`). Every check is a property that holds for
/// a real model as much as for the reference: no check knows what the model will say. The stop-string check, for
/// one, generates greedily, picks a stop string out of the model's own reply, and generates again. The probe is a
/// default-constructible type with `auto& generator()`: the implementation, a model of the concept (a generator, a
/// `text_generator_interface&`, a `text_generator_ref`), whose context holds at least 64 tokens.
///
/// A fresh probe is made for every check. The checks: `it describes itself`, `an invalid request is refused without
/// echoing it`, `chat turns are taken only when offered`, `max_tokens bounds the reply`, `every piece is non-empty
/// UTF-8`, `a sink that returns false cancels`, `greedy and seeded replies repeat`, `a stop string ends the reply
/// before it`, `the context bounds prompt and reply`.
///
/// \snippet interfaces/text_generator_conformance_demo.cpp kit
///
/// **Relationships.** `concepts/text_generator.hpp`, `interfaces/capability_conformance.hpp`; run on
/// `scripted_text_generator` in every form by `tests/interfaces/text_generator_test.cpp`. Group: \ref core.
///
/// **Implementations / variants.** One kit for every form.
///
/// **Guarantees.** As `interfaces/capability_conformance.hpp`: no exception escapes a check.
///
/// **Errors.** Failures are data.
///
/// **Performance.** About a dozen generations of at most 16 tokens: seconds on a real model.
///
/// **Tests and demos.** `tests/interfaces/text_generator_conformance_test.cpp` (the kit catches broken generators),
/// `demos/interfaces/text_generator_conformance_demo.cpp`.
///
/// **Dependencies.** `<array>`, `<cstddef>`, `<limits>`, `<string>`, `<string_view>`, `<type_traits>`, `<utility>`,
/// `concepts/text_generator.hpp`, `interfaces/capability_conformance.hpp`, `strings/utf8.hpp`.
///
/// **Known issues.** A model whose greedy reply to the kit's prompt is empty passes the cancellation and stop-string
/// checks vacuously; the `max_tokens` check makes an empty reply visible only through `finish_reason::end`.
///
/// **Status.** New in 0.49.0.

#ifndef snicholls_core_interfaces_text_generator_conformance_hpp
#define snicholls_core_interfaces_text_generator_conformance_hpp

#include <snicholls/core/concepts/text_generator.hpp>
#include <snicholls/core/interfaces/capability_conformance.hpp>
#include <snicholls/core/strings/utf8.hpp>

#include <array>
#include <cstddef>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace snicholls {

    namespace detail {
        inline constexpr std::string_view kit_prompt = "The quick brown fox";
        inline constexpr std::array<chat_turn, 2> kit_turns{{{chat_role::system, "Answer in one word."},
                                                             {chat_role::user, "Name a colour."}}};

        constexpr generation_request kit_request(std::size_t max_tokens, float temperature = 0.0f, std::uint64_t seed = 0) noexcept
        {
            generation_request r;
            r.prompt = kit_prompt;
            r.max_tokens = max_tokens;
            r.sampling.temperature = temperature;
            r.sampling.seed = seed;
            return r;
        }

        // A request's result and the pieces it sent.
        struct kit_run {
            capability_result<generation_summary> result;
            std::string text;
            std::size_t pieces = 0;
            bool all_valid = true;
        };

        template <typename G>
        kit_run kit_generate(G& g, const generation_request& r, std::size_t cancel_after = std::numeric_limits<std::size_t>::max())
        {
            kit_run run{fail(capability_errc::internal), {}, 0, true};
            run.result = g.generate(r, [&](std::string_view piece) {
                ++run.pieces;
                run.all_valid = run.all_valid && !piece.empty() && strings::is_valid_utf8(piece);
                run.text.append(piece);
                return run.pieces < cancel_after;
            });
            return run;
        }

        template <typename Probe>
        concept text_generator_probe = std::is_default_constructible_v<Probe> &&
            text_generator<std::remove_reference_t<decltype(std::declval<Probe&>().generator())>>;
    } // namespace detail

    /// \brief Runs every check of the `text_generator` contract, each on a fresh `Probe`.
    /// \ingroup core
    /// \tparam Probe The probe (see the file's overview).
    /// \return The report.
    template <typename Probe>
        requires detail::text_generator_probe<Probe>
    [[nodiscard]] capability_conformance_report run_text_generator_conformance()
    {
        capability_conformance_report report;
        using detail::kit_generate;
        using detail::kit_request;

        detail::capability_check<Probe>(report, "it describes itself", [](Probe& p, const auto& expect) {
            const generator_info i = p.generator().info();
            expect(!i.model.empty(), "the model has a name");
            expect(i.context_length >= 64, "the context holds at least 64 tokens");
        });

        detail::capability_check<Probe>(report, "an invalid request is refused without echoing it", [](Probe& p, const auto& expect) {
            auto& g = p.generator();
            const std::string secret = std::string("Tell no one: ") + std::string(capability_redaction_marker);
            const std::string not_utf8 = std::string("\xFF ") + std::string(capability_redaction_marker);
            const std::array<std::string_view, 1> empty_stop{""};
            const std::array<std::string_view, 5> five_stops{"a", "b", "c", "d", "e"};
            const std::array<chat_turn, 1> turns{{{chat_role::user, secret}}};
            std::array<generation_request, 11> bad{};
            for (generation_request& r : bad) {
                r = kit_request(4);
                r.prompt = secret;
            }
            bad[0].prompt = {};                       // neither turns nor a prompt
            bad[1].turns = turns;                     // both
            bad[2].prompt = not_utf8;
            bad[3].max_tokens = 0;
            bad[4].sampling.temperature = -1.0f;
            bad[5].sampling.temperature = std::numeric_limits<float>::quiet_NaN();
            bad[6].sampling.top_p = 0.0f;
            bad[7].sampling.min_p = 1.0f;
            bad[8].stop = empty_stop;
            bad[9].stop = five_stops;
            bad[10].sampling.temperature = 2.5f;
            for (const generation_request& r : bad) {
                const auto counted = g.count_tokens(r);
                expect(counted.is_err() && counted.unwrap_err().code == capability_errc::invalid_argument,
                       "count_tokens refuses an invalid request with invalid_argument");
                const auto run = kit_generate(g, r);
                expect(run.result.is_err() && run.result.unwrap_err().code == capability_errc::invalid_argument,
                       "generate refuses an invalid request with invalid_argument");
                expect(run.pieces == 0, "the sink is not called for an invalid request");
                if (run.result.is_err())
                    expect(!capability_error_leaks(run.result.unwrap_err(), capability_redaction_marker), "the error does not echo the request");
            }
        });

        detail::capability_check<Probe>(report, "chat turns are taken only when offered", [](Probe& p, const auto& expect) {
            auto& g = p.generator();
            generation_request r = kit_request(4);
            r.prompt = {};
            r.turns = detail::kit_turns;
            const auto run = kit_generate(g, r);
            if (g.info().chat) {
                expect(run.result.is_ok(), "a chat request is answered");
                expect(g.count_tokens(r).is_ok(), "a chat request is counted");
            } else {
                expect(run.result.is_err() && run.result.unwrap_err().code == capability_errc::unsupported,
                       "a chat request is unsupported");
                expect(run.pieces == 0, "nothing is sent for an unsupported request");
            }
        });

        detail::capability_check<Probe>(report, "max_tokens bounds the reply", [](Probe& p, const auto& expect) {
            auto& g = p.generator();
            const generation_request r = kit_request(4);
            const auto counted = g.count_tokens(r);
            const auto run = kit_generate(g, r);
            expect(counted.is_ok() && *counted > 0, "the prompt has tokens");
            expect(run.result.is_ok(), "a valid request is answered");
            if (run.result.is_ok() && counted.is_ok()) {
                const generation_summary& s = *run.result;
                expect(s.completion_tokens <= 4, "no more than max_tokens are generated");
                expect(s.prompt_tokens == *counted, "prompt_tokens is count_tokens");
                expect(s.finish != finish_reason::length || s.completion_tokens == 4, "length means max_tokens were generated");
                expect(s.finish != finish_reason::stop && s.finish != finish_reason::cancelled, "no stop and no cancellation without a cause");
            }
        });

        detail::capability_check<Probe>(report, "every piece is non-empty UTF-8", [](Probe& p, const auto& expect) {
            auto& g = p.generator();
            const auto greedy = kit_generate(g, kit_request(16));
            const auto sampled = kit_generate(g, kit_request(16, 1.0f, 7));
            expect(greedy.all_valid && sampled.all_valid, "every piece is non-empty and valid UTF-8 on its own");
            expect(strings::is_valid_utf8(greedy.text) && strings::is_valid_utf8(sampled.text), "the reply is UTF-8");
        });

        detail::capability_check<Probe>(report, "a sink that returns false cancels", [](Probe& p, const auto& expect) {
            auto& g = p.generator();
            const auto run = kit_generate(g, kit_request(16), 1);
            expect(run.result.is_ok(), "a cancelled generation is a success");
            if (run.result.is_ok() && run.pieces > 0) {
                expect(run.pieces == 1, "the sink is not called after it returned false");
                expect(run.result->finish == finish_reason::cancelled, "the reason is cancelled");
            }
        });

        detail::capability_check<Probe>(report, "greedy and seeded replies repeat", [](Probe& p, const auto& expect) {
            auto& g = p.generator();
            const auto a = kit_generate(g, kit_request(16));
            const auto b = kit_generate(g, kit_request(16, 0.0f, 99));   // the seed is unused when greedy
            const auto c = kit_generate(g, kit_request(16, 1.0f, 42));
            const auto d = kit_generate(g, kit_request(16, 1.0f, 42));
            expect(a.result.is_ok() && b.result.is_ok() && c.result.is_ok() && d.result.is_ok(), "every request is answered");
            expect(a.text == b.text, "greedy decoding repeats, whatever the seed");
            expect(c.text == d.text, "the same seed repeats");
        });

        detail::capability_check<Probe>(report, "a stop string ends the reply before it", [](Probe& p, const auto& expect) {
            auto& g = p.generator();
            const auto first = kit_generate(g, kit_request(16));
            expect(first.result.is_ok(), "the greedy reply is answered");
            const std::string& text = first.text;
            const strings::utf8_decoded lead = strings::decode_utf8(text, 0);
            if (!first.result.is_ok() || lead.length == 0 || lead.length >= text.size())
                return;   // fewer than two code points: nothing to stop on
            const strings::utf8_decoded second = strings::decode_utf8(text, lead.length);
            const std::string stop_text = text.substr(lead.length, second.length);
            const std::array<std::string_view, 1> stops{stop_text};
            generation_request r = kit_request(16);
            r.stop = stops;
            const auto again = kit_generate(g, r);
            expect(again.result.is_ok(), "a request with a stop string is answered");
            if (again.result.is_ok()) {
                expect(again.text == text.substr(0, text.find(stop_text)), "the reply is the text before the stop string");
                expect(again.result->finish == finish_reason::stop, "the reason is stop");
            }
        });

        detail::capability_check<Probe>(report, "the context bounds prompt and reply", [](Probe& p, const auto& expect) {
            auto& g = p.generator();
            const auto run = kit_generate(g, kit_request(g.info().context_length));
            expect(run.result.is_err() && run.result.unwrap_err().code == capability_errc::invalid_argument,
                   "a prompt and max_tokens beyond the context are invalid_argument");
            expect(run.pieces == 0, "nothing is sent");
        });

        return report;
    }

} // namespace snicholls

#endif // snicholls_core_interfaces_text_generator_conformance_hpp
