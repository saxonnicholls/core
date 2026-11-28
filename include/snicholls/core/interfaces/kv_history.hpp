//
//  kv_history.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The version and history capability, virtual form, with its adapter. Drafted by crtp for core 0.29.
//

/// \file
/// \brief The version and history capability, virtual form: `kv_history_interface` and `kv_history_adapter`.
/// \ingroup core
///
/// **Overview.** `kv_history_interface` is the four operations of `kv_history` (`concepts/kv_history.hpp`) as pure
/// virtuals, for code that chooses the store at run time; it models the concept. Like `kv_cas_interface` it is a
/// capability on its own: a component that needs both the store and its history takes a
/// `key_value_store_interface&` and a `kv_history_interface&` to the same object (one adapter of each over one model).
/// `kv_history_adapter<S>` puts any model behind it, owned (`S`) or referred to (`S&`), translating an exception into
/// `kv_errc` as the store adapters do. Use the concept in templates; this form only where the store is chosen at run
/// time.
///
/// **Relationships.** The concept `kv_history` (`concepts/kv_history.hpp`) and this interface are twins, with adapters
/// both ways: `kv_history_adapter<S>` takes any model to the interface, and the interface itself models the concept,
/// so generic code (the kit included) takes either. The store side is `key_value_store_interface`
/// (`interfaces/key_value_store.hpp`); the reference is `reference_kv_history_store`
/// (`interfaces/kv_history_reference.hpp`), the kit `run_kv_history_conformance`
/// (`interfaces/kv_history_conformance.hpp`). \see kv_cas_interface. Group: \ref core.
///
/// **Implementations / variants.** `kv_history_adapter<S>` over any model, owning or referring.
///
/// **Guarantees.** Each call is one virtual call to the model, with the model's guarantees (`concepts/kv_history.hpp`).
/// No exception crosses the adapter but the caller's visitor's, unchanged: the model's `std::bad_alloc` becomes
/// `kv_errc::out_of_memory`, anything else `kv_errc::backend`. Thread safety is the model's. A referring adapter must
/// not outlive its model.
///
/// **Errors.** As the model's (`read_as_of`: `invalid_argument` for a sequence not reached, `not_retained` for a pruned
/// one), plus the translated exceptions above.
///
/// **Examples.** An optimistic update through the virtual interface:
/// \snippet interfaces/kv_history_demo.cpp virtual
///
/// **Performance.** One virtual call over the model's cost; not benchmarked.
///
/// **Tests and demos.** `tests/interfaces/kv_history_test.cpp` (the kit through the virtual form, exception
/// translation), `demos/interfaces/kv_history_demo.cpp`.
///
/// **Dependencies.** `<cstddef>`, `<cstdint>`, `<optional>`, `<type_traits>`, `<utility>`, `concepts/kv_history.hpp`,
/// `interfaces/key_value_store.hpp`.
///
/// **Known issues and gotchas.** The interface carries only the history; writes go through the store's own interface,
/// so take both references to one object. An owning adapter needs a movable model: `reference_kv_history_store` is not
/// (its snapshots refer to it), so adapt it by reference.
///
/// **Status.** New in 0.29.0. Experimental until two real implementations pass the kit.

#ifndef snicholls_core_interfaces_kv_history_hpp
#define snicholls_core_interfaces_kv_history_hpp

#include <snicholls/core/concepts/kv_history.hpp>
#include <snicholls/core/interfaces/key_value_store.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>

namespace snicholls {

    /// \brief A store's versions and history, behind a virtual interface. Models `kv_history`.
    /// \ingroup core
    class kv_history_interface {
    public:
        /// \brief Destroys it.
        virtual ~kv_history_interface() = default;

        /// \brief The latest version of `key`; `0` if it was never written.
        /// \param key the key.
        /// \return the version, or the error.
        virtual result<std::uint64_t, kv_errc> version_of(kv_bytes key) const = 0;

        /// \brief `fn(revision)` over the retained revisions of `key`, ascending, until it answers `false`.
        /// \param key the key.
        /// \param fn the visitor.
        /// \return the number of revisions passed to `fn`, or the error.
        virtual result<std::size_t, kv_errc> history(kv_bytes key, kv_history_visitor fn) const = 0;

        /// \brief `fn(value)` with the value of `key` as of the store's sequence `sequence`.
        /// \param key the key.
        /// \param sequence a value the store's sequence has had.
        /// \param fn the visitor.
        /// \return whether the key was present then, or the error (`invalid_argument`: a sequence not reached yet;
        /// `not_retained`: older than the backend retains).
        virtual result<bool, kv_errc> read_as_of(kv_bytes key, std::uint64_t sequence, kv_read_visitor fn) const = 0;

        /// \brief Sets (or, for `std::nullopt`, erases) `key` only when its version is exactly `expected_version`.
        /// \param key the key.
        /// \param expected_version the version it must have (`0`: never written).
        /// \param desired the value, or `std::nullopt` to erase.
        /// \return whether it swapped, or the error.
        virtual result<bool, kv_errc> compare_and_swap_version(kv_bytes key, std::uint64_t expected_version,
                                                               std::optional<kv_bytes> desired) = 0;

    protected:
        /// \brief Constructs the base.
        kv_history_interface() = default;
        /// \brief Copies the base (there is nothing to copy).
        kv_history_interface(const kv_history_interface&) = default;
        /// \brief Assigns the base (there is nothing to assign).
        /// \return `*this`.
        kv_history_interface& operator=(const kv_history_interface&) = default;
    };

    static_assert(kv_history<kv_history_interface>, "snicholls::kv_history_interface must model snicholls::kv_history");

    /// \brief Any model of `kv_history` behind `kv_history_interface`: owned (`S`) or referred to (`S&`).
    /// \ingroup core
    /// \tparam S the model, or a reference to one.
    template <typename S>
        requires kv_history<std::remove_reference_t<S>>
    class kv_history_adapter final : public kv_history_interface {
    public:
        /// \brief Takes (or, for a reference `S`, refers to) the model.
        /// \param model the model.
        explicit kv_history_adapter(S model) : model_(std::forward<S>(model)) {}

        /// \brief The adapted model.
        /// \return it.
        [[nodiscard]] std::remove_reference_t<S>& get() noexcept { return model_; }

        /// \brief See `kv_history_interface::version_of`.
        /// \param key the key.
        /// \return as the model, its exceptions translated.
        result<std::uint64_t, kv_errc> version_of(kv_bytes key) const override
        {
            return detail::kv_guard<result<std::uint64_t, kv_errc>>(false, [&] { return model_.version_of(key); });
        }

        /// \brief See `kv_history_interface::history`.
        /// \param key the key.
        /// \param fn the visitor.
        /// \return as the model, its exceptions translated.
        result<std::size_t, kv_errc> history(kv_bytes key, kv_history_visitor fn) const override
        {
            bool threw = false;
            return detail::kv_guard<result<std::size_t, kv_errc>>(threw, [&] {
                return model_.history(key, [&](const kv_revision& r) -> bool { return detail::kv_visit(threw, fn, r); });
            });
        }

        /// \brief See `kv_history_interface::read_as_of`.
        /// \param key the key.
        /// \param sequence the sequence.
        /// \param fn the visitor.
        /// \return as the model, its exceptions translated.
        result<bool, kv_errc> read_as_of(kv_bytes key, std::uint64_t sequence, kv_read_visitor fn) const override
        {
            bool threw = false;
            return detail::kv_guard<result<bool, kv_errc>>(threw, [&] {
                return model_.read_as_of(key, sequence, [&](kv_bytes v) { detail::kv_visit(threw, fn, v); });
            });
        }

        /// \brief See `kv_history_interface::compare_and_swap_version`.
        /// \param key the key.
        /// \param expected_version the version.
        /// \param desired the value.
        /// \return as the model, its exceptions translated.
        result<bool, kv_errc> compare_and_swap_version(kv_bytes key, std::uint64_t expected_version,
                                                       std::optional<kv_bytes> desired) override
        {
            return detail::kv_guard<result<bool, kv_errc>>(
                false, [&] { return model_.compare_and_swap_version(key, expected_version, desired); });
        }

    private:
        S model_;
    };

    /// \brief Deduces an owning adapter.
    /// \ingroup core
    template <typename S>
    kv_history_adapter(S) -> kv_history_adapter<S>;
}

#endif /* snicholls_core_interfaces_kv_history_hpp */
