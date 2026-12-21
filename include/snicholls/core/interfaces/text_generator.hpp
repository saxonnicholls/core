//
//  text_generator.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::text_generator_interface`: the pure virtual twin of `text_generator`, and the adapters both ways.
/// \ingroup core
///
/// **Overview.** When the model is chosen at run time (a server's configuration names it, or several are served
/// side by side), code holds a `text_generator_interface&`. Its pure virtual functions are the operations of the
/// concept `text_generator` (`concepts/text_generator.hpp`, where the contract and its value types are documented),
/// so the interface models the concept itself. `text_generator_adapter<G>` puts any model behind the interface,
/// owning it (`G`) or referring to it (`G&`); `text_generator_ref` is a copyable, non-owning handle on the interface
/// that models the concept. A server's routes take a `text_generator_ref` and never see the model's type.
///
/// \snippet interfaces/text_generator_demo.cpp virtual
///
/// **Relationships.** `concepts/text_generator.hpp`, `interfaces/text_generator_reference.hpp`,
/// `interfaces/text_generator_conformance.hpp`. Group: \ref core.
///
/// **Implementations / variants.** `text_generator_adapter<G>` over any model; an engine above core may derive from
/// the interface directly.
///
/// **Guarantees.** The adapters add one virtual call and nothing else; thread safety is the wrapped
/// implementation's.
///
/// **Errors.** As the contract.
///
/// **Performance.** One virtual call per operation; the sink is called through `function_ref` in every form.
///
/// **Tests and demos.** `tests/interfaces/text_generator_test.cpp` (the kit through every form),
/// `demos/interfaces/text_generator_demo.cpp`.
///
/// **Dependencies.** `<cstddef>`, `<type_traits>`, `<utility>`, `concepts/text_generator.hpp`.
///
/// **Known issues.** None.
///
/// **Status.** New in 0.49.0. Experimental until two real implementations pass the kit.

#ifndef snicholls_core_interfaces_text_generator_hpp
#define snicholls_core_interfaces_text_generator_hpp

#include <snicholls/core/concepts/text_generator.hpp>

#include <cstddef>
#include <type_traits>
#include <utility>

namespace snicholls {

    /// \brief The pure virtual twin of `text_generator`.
    /// \ingroup core
    class text_generator_interface {
    public:
        /// \brief Destroys the generator.
        virtual ~text_generator_interface() = default;
        /// \brief What the generator says about itself.
        /// \return Its name, context length and whether it takes chat turns.
        [[nodiscard]] virtual generator_info info() const = 0;
        /// \brief The prompt's tokens.
        /// \param r The request.
        /// \return The count, or the error.
        [[nodiscard]] virtual capability_result<std::size_t> count_tokens(const generation_request& r) const = 0;
        /// \brief Generates the reply, piece by piece into `sink`.
        /// \param r    The request.
        /// \param sink Where each piece goes; returning `false` stops the generation.
        /// \return The summary, or the error.
        virtual capability_result<generation_summary> generate(const generation_request& r, generation_sink sink) = 0;

    protected:
        /// \brief Constructs the base.
        text_generator_interface() = default;
        /// \brief Copies the base (there is nothing to copy).
        text_generator_interface(const text_generator_interface&) = default;
        /// \brief Assigns the base (there is nothing to assign).
        /// \return `*this`.
        text_generator_interface& operator=(const text_generator_interface&) = default;
    };

    static_assert(text_generator<text_generator_interface>, "snicholls::text_generator_interface must model snicholls::text_generator");

    /// \brief Any model of `text_generator` behind the interface: owned (`G`) or referred to (`G&`).
    /// \ingroup core
    /// \tparam G The model, or a reference to one.
    template <typename G>
        requires text_generator<std::remove_reference_t<G>>
    class text_generator_adapter final : public text_generator_interface {
    public:
        /// \brief Takes (or, for a reference `G`, refers to) the generator.
        /// \param impl The generator.
        explicit text_generator_adapter(G impl) noexcept(std::is_nothrow_constructible_v<G, G&&>) : impl_(std::forward<G>(impl)) {}
        /// \brief Asks the model.
        /// \return As the model.
        [[nodiscard]] generator_info info() const override { return impl_.info(); }
        /// \brief Counts through the model.
        /// \param r The request.
        /// \return As the model.
        [[nodiscard]] capability_result<std::size_t> count_tokens(const generation_request& r) const override { return impl_.count_tokens(r); }
        /// \brief Generates through the model.
        /// \param r    The request.
        /// \param sink The sink.
        /// \return As the model.
        capability_result<generation_summary> generate(const generation_request& r, generation_sink sink) override
        {
            return impl_.generate(r, sink);
        }
        /// \brief The adapted generator.
        /// \return It.
        [[nodiscard]] std::remove_reference_t<G>& get() noexcept { return impl_; }

    private:
        G impl_;
    };

    /// \brief Deduces an owning adapter: `text_generator_adapter(std::move(generator))`.
    /// \ingroup core
    template <typename G>
    text_generator_adapter(G) -> text_generator_adapter<G>;

    /// \brief A copyable, non-owning handle on a `text_generator_interface`; it models the concept.
    /// \ingroup core
    class text_generator_ref {
    public:
        /// \brief Refers to `generator`, which must outlive the handle.
        /// \param generator The generator.
        explicit text_generator_ref(text_generator_interface& generator) noexcept : p_(&generator) {}
        /// \brief Asks the interface.
        /// \return As the interface.
        [[nodiscard]] generator_info info() const { return p_->info(); }
        /// \brief Counts through the interface.
        /// \param r The request.
        /// \return As the interface.
        [[nodiscard]] capability_result<std::size_t> count_tokens(const generation_request& r) const { return p_->count_tokens(r); }
        /// \brief Generates through the interface.
        /// \param r    The request.
        /// \param sink The sink.
        /// \return As the interface.
        capability_result<generation_summary> generate(const generation_request& r, generation_sink sink) { return p_->generate(r, sink); }

    private:
        text_generator_interface* p_;
    };

    static_assert(text_generator<text_generator_ref>, "snicholls::text_generator_ref must model snicholls::text_generator");

} // namespace snicholls

#endif // snicholls_core_interfaces_text_generator_hpp
