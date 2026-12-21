//
//  text_generator.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::text_generator`: anything that continues a prompt or a conversation with text, streamed in
/// pieces, with no model, device or transport in sight.
/// \ingroup core
///
/// **Overview.** A language model behind a route (a chat or completion endpoint, a command line, a test) is seen
/// through three operations: `info()` (its name, its context length, whether it takes chat turns),
/// `count_tokens(request)` (what the prompt costs, so a caller can refuse an oversized request before any work) and
/// `generate(request, sink)` (the reply, handed to `sink` piece by piece as it is made; the sink returns `false` to
/// stop, for a client that went away). The model, its tokenizer and chat template, the device and the batching are
/// the implementation's, above core; the HTTP routes, their JSON and server-sent events are the server's. This is the
/// concept half of a pair; the pure virtual half is `text_generator_interface` (`interfaces/text_generator.hpp`), with
/// the adapter `text_generator_adapter<G>` and the handle `text_generator_ref`.
///
/// **The contract** (every implementation; `interfaces/text_generator_conformance.hpp` checks it):
/// - `validate(r)` passes before any work: a request is chat turns or a prompt, never both and never neither; every
///   text is UTF-8; `max_tokens` is at least 1; `temperature` is in [0, 2], `top_p` in (0, 1], `min_p` in [0, 1);
///   at most `max_stop_strings` stop strings, each non-empty, UTF-8 and at most `max_stop_length` bytes. An invalid
///   request is `capability_errc::invalid_argument` from `count_tokens` and `generate`, and the sink is not called.
/// - Every generator takes a prompt; chat turns only when `info().chat`, and otherwise they are
///   `capability_errc::unsupported`.
/// - When the prompt's tokens and `max_tokens` exceed `info().context_length`, the request is `invalid_argument`.
/// - `generate` hands the sink non-empty pieces, each valid UTF-8 on its own (a code point cut between two tokens is
///   held back until it is whole). It produces at most `max_tokens` tokens; `completion_tokens` counts them, those
///   absorbed by a stop string included, and `prompt_tokens` is `count_tokens(r)`.
/// - The reply ends at the model's end of text (`finish_reason::end`), at `max_tokens` (`length`), at the first stop
///   string (`stop`: the text before it is delivered and the stop string itself is not), or when the sink returns
///   `false` (`cancelled`: a success, and the sink is not called again).
/// - Reproducible: on one implementation and configuration, the same request gives the same pieces: greedy decoding
///   at `temperature == 0` (the seed is then unused), and the same `seed` at any other temperature.
/// - Nothing returned or logged contains the request's text: errors carry fixed messages (the redaction rule of
///   `capability_error.hpp`).
///
/// `text_stream_filter` is the part of the contract every implementation needs and nobody should write twice: it
/// takes the bytes of each token as they are decoded, and gives back what may be sent now, holding back an unfinished
/// UTF-8 sequence and any text that could be the start of a stop string, and saying when a stop string matched.
///
/// \snippet concepts/text_generator_demo.cpp concept
///
/// **Relationships.** `capability_error.hpp`, `function_ref.hpp`, `strings/utf8.hpp`; the twin
/// `interfaces/text_generator.hpp`, the reference `interfaces/text_generator_reference.hpp`, the kit
/// `interfaces/text_generator_conformance.hpp`. The sampling settings are `ml/sampling.hpp`'s and `ml/samplers.hpp`'s
/// (temperature, top-p, top-k, min-p). Group: \ref core.
///
/// **Implementations.** `scripted_text_generator` (`interfaces/text_generator_reference.hpp`, standard library only,
/// one token per code point of a fixed script; for tests). Above core: snicholls-ml's engines over its models.
///
/// **Guarantees.** `validate` and the predicates are `constexpr` and `noexcept`; `text_stream_filter` is `constexpr`.
/// Thread safety is the implementation's: a generator shared by a server's connections must accept concurrent calls
/// or serialise them itself.
///
/// **Errors.** `capability_error`, as the contract says; an engine's failure (a device out of memory) is
/// `unavailable` or `internal`.
///
/// **Performance.** The filter is linear in the text it is given, times the stop strings' lengths. The generator is
/// the model's cost.
///
/// **Tests and demos.** `tests/concepts/text_generator_test.cpp`, `demos/concepts/text_generator_demo.cpp`.
///
/// **Dependencies.** `<algorithm>`, `<concepts>`, `<cstddef>`, `<cstdint>`, `<span>`, `<string>`, `<string_view>`,
/// `capability_error.hpp`, `function_ref.hpp`, `strings/utf8.hpp`.
///
/// **Known issues.** No tool calls, images, grammars, log-probabilities or embeddings yet: each joins as a field or an
/// operation when a route needs it. The request is borrowed for the call; an implementation that queues it copies it.
///
/// **Status.** New in 0.49.0. Experimental until two real implementations pass the kit.

#ifndef snicholls_core_concepts_text_generator_hpp
#define snicholls_core_concepts_text_generator_hpp

#include <snicholls/core/capability_error.hpp>
#include <snicholls/core/function_ref.hpp>
#include <snicholls/core/strings/utf8.hpp>

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace snicholls {

    /// \brief Who said a turn of a conversation.
    /// \ingroup core
    enum class chat_role : std::uint8_t {
        system = 1,     ///< the instructions
        user = 2,       ///< the person
        assistant = 3,  ///< the model, earlier in the conversation
    };

    /// \brief The role's name as chat APIs write it.
    /// \ingroup core
    /// \param r The role.
    /// \return `"system"`, `"user"`, `"assistant"`, or `"unknown"`.
    [[nodiscard]] constexpr std::string_view to_string(chat_role r) noexcept
    {
        switch (r) {
        case chat_role::system: return "system";
        case chat_role::user: return "user";
        case chat_role::assistant: return "assistant";
        }
        return "unknown";
    }

    /// \brief One turn of a conversation, borrowed for the call.
    /// \ingroup core
    struct chat_turn {
        chat_role role{chat_role::user};  ///< who said it
        std::string_view content;         ///< what was said, UTF-8

        /// \brief Equality, member by member.
        friend constexpr bool operator==(const chat_turn&, const chat_turn&) noexcept = default;
    };

    /// \brief How the next token is chosen. The defaults sample from the model's distribution unchanged.
    /// \ingroup core
    struct sampling_settings {
        float temperature = 1.0f;  ///< 0 is greedy; otherwise in (0, 2]
        float top_p = 1.0f;        ///< nucleus: the smallest set of tokens holding this much probability, in (0, 1]
        float min_p = 0.0f;        ///< tokens at least this fraction as probable as the most probable, in [0, 1)
        std::uint32_t top_k = 0;   ///< the k most probable tokens only; 0 for all
        std::uint64_t seed = 0;    ///< the sampler's seed: the same seed, the same reply

        /// \brief Equality, member by member.
        friend constexpr bool operator==(const sampling_settings&, const sampling_settings&) noexcept = default;
    };

    /// \brief The most stop strings a request may carry (as the common chat APIs allow).
    /// \ingroup core
    inline constexpr std::size_t max_stop_strings = 4;
    /// \brief The longest stop string accepted, in bytes.
    /// \ingroup core
    inline constexpr std::size_t max_stop_length = 256;

    /// \brief One request, borrowed for the call: chat turns or a prompt, how long, how to sample, where to stop.
    /// \ingroup core
    struct generation_request {
        std::span<const chat_turn> turns;         ///< a conversation, rendered by the model's own chat template
        std::string_view prompt;                  ///< or a raw prompt, continued as it is
        std::size_t max_tokens = 256;             ///< the most tokens to generate, at least 1
        sampling_settings sampling;               ///< how to choose each token
        std::span<const std::string_view> stop;   ///< the reply ends before the first of these that appears
    };

    /// \brief Why a reply ended.
    /// \ingroup core
    enum class finish_reason : std::uint8_t {
        end = 1,        ///< the model's end of text
        stop = 2,       ///< a stop string appeared (it is not in the reply)
        length = 3,     ///< `max_tokens` were generated
        cancelled = 4,  ///< the sink returned `false`
    };

    /// \brief The reason's name as chat APIs write it: `end` and `stop` are both `"stop"` there.
    /// \ingroup core
    /// \param f The reason.
    /// \return `"stop"`, `"length"`, `"cancelled"`, or `"unknown"`.
    [[nodiscard]] constexpr std::string_view to_api_string(finish_reason f) noexcept
    {
        switch (f) {
        case finish_reason::end:
        case finish_reason::stop: return "stop";
        case finish_reason::length: return "length";
        case finish_reason::cancelled: return "cancelled";
        }
        return "unknown";
    }

    /// \brief What a finished `generate` reports; the text itself went to the sink.
    /// \ingroup core
    struct generation_summary {
        finish_reason finish{finish_reason::end};  ///< why it ended
        std::size_t prompt_tokens = 0;             ///< the prompt's tokens, as `count_tokens`
        std::size_t completion_tokens = 0;         ///< the tokens generated

        /// \brief Equality, member by member.
        friend constexpr bool operator==(const generation_summary&, const generation_summary&) noexcept = default;
    };

    /// \brief What a generator says about itself.
    /// \ingroup core
    struct generator_info {
        std::string model;               ///< its name, as a route lists it
        std::size_t context_length = 0;  ///< the most tokens of prompt and reply together
        bool chat = false;               ///< whether it takes chat turns (it has a chat template)

        /// \brief Equality, member by member.
        friend bool operator==(const generator_info&, const generator_info&) = default;
    };

    /// \brief Where `generate` sends each piece of the reply; returning `false` stops the generation.
    /// \ingroup core
    using generation_sink = function_ref<bool(std::string_view)>;

    namespace detail {
        // A float in [lo, hi], NaN refused; `open_lo` / `open_hi` exclude the end.
        constexpr bool in_range(float x, float lo, float hi, bool open_lo, bool open_hi) noexcept
        {
            if (!(x == x))
                return false;
            return (open_lo ? x > lo : x >= lo) && (open_hi ? x < hi : x <= hi);
        }
    } // namespace detail

    /// \brief The checks every generator applies before any work.
    /// \ingroup core
    /// \param r The request.
    /// \return Success, or `invalid_argument` with a fixed message naming the field (never its value).
    [[nodiscard]] constexpr capability_result<void> validate(const generation_request& r) noexcept
    {
        if (r.turns.empty() == r.prompt.empty())
            return fail(capability_errc::invalid_argument, {}, "a request is either chat turns or a prompt");
        if (!strings::is_valid_utf8(r.prompt))
            return fail(capability_errc::invalid_argument, {}, "the prompt is not UTF-8");
        for (const chat_turn& t : r.turns) {
            if (t.role != chat_role::system && t.role != chat_role::user && t.role != chat_role::assistant)
                return fail(capability_errc::invalid_argument, {}, "a turn has an unknown role");
            if (!strings::is_valid_utf8(t.content))
                return fail(capability_errc::invalid_argument, {}, "a turn is not UTF-8");
        }
        if (r.max_tokens == 0)
            return fail(capability_errc::invalid_argument, {}, "max_tokens is 0");
        const sampling_settings& s = r.sampling;
        if (!detail::in_range(s.temperature, 0.0f, 2.0f, false, false))
            return fail(capability_errc::invalid_argument, {}, "temperature is outside [0, 2]");
        if (!detail::in_range(s.top_p, 0.0f, 1.0f, true, false))
            return fail(capability_errc::invalid_argument, {}, "top_p is outside (0, 1]");
        if (!detail::in_range(s.min_p, 0.0f, 1.0f, false, true))
            return fail(capability_errc::invalid_argument, {}, "min_p is outside [0, 1)");
        if (r.stop.size() > max_stop_strings)
            return fail(capability_errc::invalid_argument, {}, "more than four stop strings");
        for (const std::string_view stop : r.stop)
            if (stop.empty() || stop.size() > max_stop_length || !strings::is_valid_utf8(stop))
                return fail(capability_errc::invalid_argument, {}, "a stop string is empty, too long or not UTF-8");
        return ok();
    }

    /// \brief Turns the bytes of each generated token into pieces a sink may receive: whole UTF-8 only, nothing that
    /// could be the start of a stop string, and nothing at or after the first stop string.
    /// \ingroup core
    ///
    /// Feed each token's bytes to `push`; send what it returns when that is not empty; stop generating when
    /// `stopped()`. When generation ends for another reason, send `finish()`. A byte that cannot be UTF-8 becomes
    /// U+FFFD, as tokenizers decode, and a sequence still unfinished at the end becomes one U+FFFD. The stop strings are borrowed and must outlive the filter.
    class text_stream_filter {
    public:
        /// \brief A filter for these stop strings (none is allowed).
        /// \param stops The stop strings, each non-empty (as `validate` requires).
        constexpr explicit text_stream_filter(std::span<const std::string_view> stops = {}) noexcept : stops_(stops) {}

        /// \brief Takes one token's bytes.
        /// \param bytes The bytes, any split of UTF-8.
        /// \return What may be sent now, possibly empty. Once a stop string matched, the text before it, then nothing.
        constexpr std::string push(std::string_view bytes)
        {
            if (stopped_)
                return {};
            tail_.append(bytes);
            const std::size_t keep = unfinished_length(tail_);
            append_cleaned(pending_, std::string_view(tail_).substr(0, tail_.size() - keep));
            tail_.erase(0, tail_.size() - keep);
            return release(false);
        }

        /// \brief Ends the stream: what is held back, an unfinished sequence as U+FFFD.
        /// \return The rest, possibly empty; nothing once a stop string matched.
        constexpr std::string finish()
        {
            if (stopped_)
                return {};
            if (!tail_.empty())
                pending_.append("\xEF\xBF\xBD");   // a sequence cut short is one U+FFFD (Unicode's maximal subpart)
            tail_.clear();
            return release(true);
        }

        /// \brief Whether a stop string matched.
        /// \return `true` once it did.
        [[nodiscard]] constexpr bool stopped() const noexcept { return stopped_; }

    private:
        std::span<const std::string_view> stops_;
        std::string tail_;     // bytes of an unfinished UTF-8 sequence
        std::string pending_;  // UTF-8 not yet released
        bool stopped_ = false;

        // The length of a trailing sequence that is a valid start of a longer one (0 to 3 bytes).
        static constexpr std::size_t unfinished_length(std::string_view s) noexcept
        {
            for (std::size_t back = 1; back <= 3 && back <= s.size(); ++back) {
                const auto b = static_cast<unsigned char>(s[s.size() - back]);
                if ((b & 0xC0u) == 0x80u)
                    continue;   // a continuation byte: keep looking for the lead
                const std::size_t need = b >= 0xF0u && b <= 0xF4u ? 4 : b >= 0xE0u ? 3 : b >= 0xC2u && b < 0xE0u ? 2 : 1;
                return need > back ? back : 0;
            }
            return 0;
        }

        // Appends `s`, every byte that is not UTF-8 as U+FFFD.
        static constexpr void append_cleaned(std::string& out, std::string_view s)
        {
            for (std::size_t i = 0; i < s.size();) {
                const strings::utf8_decoded d = strings::decode_utf8(s, i);
                if (d.valid)
                    out.append(s.substr(i, d.length));
                else
                    out.append("\xEF\xBF\xBD");
                i += d.length == 0 ? 1 : d.length;
            }
        }

        // Releases what no stop string can still claim; at the end, everything before a match.
        constexpr std::string release(bool at_end)
        {
            std::size_t first = std::string::npos;
            for (const std::string_view stop : stops_)
                first = std::min(first, pending_.find(stop));
            if (first != std::string::npos) {
                stopped_ = true;
                std::string out = pending_.substr(0, first);
                pending_.clear();
                return out;
            }
            std::size_t hold = 0;
            if (!at_end)
                for (const std::string_view stop : stops_)
                    for (std::size_t k = std::min(stop.size() - 1, pending_.size()); k > hold; --k)
                        if (std::string_view(pending_).substr(pending_.size() - k) == stop.substr(0, k)) {
                            hold = k;
                            break;
                        }
            std::string out = pending_.substr(0, pending_.size() - hold);
            pending_.erase(0, pending_.size() - hold);
            return out;
        }
    };

    /// \brief A text generator: `cg.info()`, `cg.count_tokens(r)` and `g.generate(r, sink)`.
    /// \ingroup core
    template <typename G>
    concept text_generator = requires(G& g, const G& cg, const generation_request& r, generation_sink sink) {
        { cg.info() } -> std::same_as<generator_info>;
        { cg.count_tokens(r) } -> std::same_as<capability_result<std::size_t>>;
        { g.generate(r, sink) } -> std::same_as<capability_result<generation_summary>>;
    };

} // namespace snicholls

#endif // snicholls_core_concepts_text_generator_hpp
