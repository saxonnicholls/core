//
//  text_generator_reference.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::scripted_text_generator`: the standard-library reference `text_generator`; it "generates" a
/// fixed script, one token per code point, and applies the whole contract around it.
/// \ingroup core
///
/// **Overview.** What a server's routes are tested through without a model, a GPU or a weight file: every request is
/// validated, counted and bounded exactly as the contract says, and the reply is the script given at construction,
/// streamed one code point at a time through `text_stream_filter`, so stop strings, `max_tokens`, cancellation and
/// UTF-8 boundaries all behave as a real model's would. At `temperature == 0` the reply is the script; at any other
/// temperature it is the script rotated by `seed` code points, so a test can see that the seed matters and that the
/// same seed repeats. A chat request is rendered as `"<role>: <content>\n"` per turn, then `"assistant: "`; its
/// tokens are that text's code points. `fail_next(code)` makes the next valid request fail as an engine would, to
/// test a caller's error path.
///
/// \snippet interfaces/text_generator_reference_demo.cpp reference
///
/// **Relationships.** Models `text_generator` (`concepts/text_generator.hpp`); passes
/// `interfaces/text_generator_conformance.hpp` directly and through `interfaces/text_generator.hpp`. Group: \ref core.
///
/// **Implementations / variants.** One; chat turns can be switched off.
///
/// **Guarantees.** Not thread-safe (one per test). Deterministic. Errors follow the redaction rule.
///
/// **Errors.** As the contract, and whatever `fail_next` armed.
///
/// **Performance.** Not benchmarked: a test double.
///
/// **Tests and demos.** `tests/interfaces/text_generator_reference_test.cpp`,
/// `demos/interfaces/text_generator_reference_demo.cpp`.
///
/// **Dependencies.** `<cstddef>`, `<optional>`, `<string>`, `<string_view>`, `<utility>`, `<vector>`,
/// `interfaces/text_generator.hpp`, `strings/utf8.hpp`.
///
/// **Known issues.** None.
///
/// **Status.** New in 0.49.0.

#ifndef snicholls_core_interfaces_text_generator_reference_hpp
#define snicholls_core_interfaces_text_generator_reference_hpp

#include <snicholls/core/interfaces/text_generator.hpp>
#include <snicholls/core/strings/utf8.hpp>

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace snicholls {

    /// \brief The reference text generator.
    /// \ingroup core
    class scripted_text_generator {
    public:
        /// \brief A generator that replies with `script`.
        /// \param model          Its name.
        /// \param context_length The most tokens (code points) of prompt and reply together.
        /// \param script         The reply, UTF-8; each code point is one token, and its end is the model's end of text.
        /// \param chat           Whether it takes chat turns.
        scripted_text_generator(std::string model, std::size_t context_length, std::string_view script, bool chat = true)
            : model_(std::move(model)), context_length_(context_length), chat_(chat)
        {
            for (std::size_t i = 0; i < script.size();) {
                const strings::utf8_decoded d = strings::decode_utf8(script, i);
                const std::size_t n = d.length == 0 ? 1 : d.length;
                script_.emplace_back(script.substr(i, n));
                i += n;
            }
        }

        /// \brief What the generator says about itself.
        /// \return As constructed.
        [[nodiscard]] generator_info info() const { return {model_, context_length_, chat_}; }

        /// \brief The prompt's tokens: the code points of the prompt, or of the rendered conversation.
        /// \param r The request.
        /// \return The count, or the contract's error.
        [[nodiscard]] capability_result<std::size_t> count_tokens(const generation_request& r) const
        {
            if (auto valid = validate(r); !valid)
                return err(valid.unwrap_err());
            if (!r.turns.empty() && !chat_)
                return fail(capability_errc::unsupported, {}, "this generator takes no chat turns");
            return ok(code_points(r.turns.empty() ? std::string(r.prompt) : render(r.turns)));
        }

        /// \brief Streams the script (rotated by the seed when sampling), applying the contract.
        /// \param r    The request.
        /// \param sink Where each piece goes.
        /// \return The summary, or the contract's error.
        capability_result<generation_summary> generate(const generation_request& r, generation_sink sink)
        {
            auto counted = count_tokens(r);
            if (!counted)
                return err(counted.unwrap_err());
            const std::size_t prompt_tokens = *counted;
            if (prompt_tokens + r.max_tokens > context_length_)
                return fail(capability_errc::invalid_argument, {}, "the prompt and max_tokens exceed the context");
            if (injected_) {
                const capability_error e = *injected_;
                injected_.reset();
                return err(e);
            }
            ++calls_;
            text_stream_filter filter{r.stop};
            const std::size_t n = script_.size();
            const std::size_t shift = r.sampling.temperature == 0.0f || n == 0 ? 0 : static_cast<std::size_t>(r.sampling.seed % n);
            generation_summary summary{finish_reason::end, prompt_tokens, 0};
            for (std::size_t i = 0; i < n; ++i) {
                if (summary.completion_tokens == r.max_tokens) {
                    summary.finish = finish_reason::length;
                    break;
                }
                ++summary.completion_tokens;
                const std::string piece = filter.push(script_[(i + shift) % n]);
                if (!piece.empty() && !sink(piece)) {
                    summary.finish = finish_reason::cancelled;
                    return ok(summary);
                }
                if (filter.stopped()) {
                    summary.finish = finish_reason::stop;
                    return ok(summary);
                }
            }
            if (const std::string rest = filter.finish(); !rest.empty() && !sink(rest))
                summary.finish = finish_reason::cancelled;
            return ok(summary);
        }

        /// \brief Makes the next valid `generate` fail (once) with `code`, as an engine failure would.
        /// \param code The error's code.
        void fail_next(capability_errc code) noexcept { injected_ = capability_error{code, {}, "the engine failed"}; }

        /// \brief How many generations ran to the model (refused requests are not counted).
        /// \return The count.
        [[nodiscard]] std::size_t calls() const noexcept { return calls_; }

        /// \brief The conversation as this generator renders it: `"<role>: <content>\n"` per turn, then `"assistant: "`.
        /// \param turns The turns.
        /// \return The text the turns' tokens are counted over.
        [[nodiscard]] static std::string render(std::span<const chat_turn> turns)
        {
            std::string out;
            for (const chat_turn& t : turns) {
                out.append(to_string(t.role));
                out.append(": ");
                out.append(t.content);
                out.push_back('\n');
            }
            out.append("assistant: ");
            return out;
        }

    private:
        std::string model_;
        std::size_t context_length_;
        bool chat_;
        std::vector<std::string> script_;   // one token per code point
        std::optional<capability_error> injected_;
        std::size_t calls_ = 0;

        static std::size_t code_points(std::string_view s) noexcept
        {
            std::size_t n = 0;
            for (std::size_t i = 0; i < s.size(); ++n) {
                const strings::utf8_decoded d = strings::decode_utf8(s, i);
                i += d.length == 0 ? 1 : d.length;
            }
            return n;
        }
    };

    static_assert(text_generator<scripted_text_generator>, "snicholls::scripted_text_generator must model snicholls::text_generator");

} // namespace snicholls

#endif // snicholls_core_interfaces_text_generator_reference_hpp
