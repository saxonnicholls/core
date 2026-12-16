//
//  twin_bindings.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `twin_bindings` and `twin_table`: make an implementation of an interface by name, at compile time or run
///        time, with a default; `twin_handle` to hold one whose interface is known only at run time.
/// \ingroup core
///
/// **Overview.** The twins (a concept and its pure virtual interface) say how a capability is used. This header says
/// how an implementation is *made*. A program lists, at compile time, the implementations it can make of each
/// interface (`twin_bindings<Interface, named<"core", A>, named<"fast", B>>`; the first is the default), and gathers the
/// bindings of every interface it uses in a `twin_table`. Then an implementation is made at one of three levels:
///
/// | known at compile time | call | lookup at run time |
/// |---|---|---|
/// | interface and implementation | `table::make<"json_value", "core">()` | none; an unbound name is a compile error |
/// | the interface | `table::make<"json_value">(name)` | one perfect hash: two hashes, one compare |
/// | neither | `table::make(key)` (or `make_from_text`) | two: the interface, then its implementation |
///
/// An empty implementation name makes the interface's default. A name nobody bound is an error, never the default,
/// so a typo in a configuration file cannot run the wrong implementation.
///
/// \snippet twin/twin_bindings_demo.cpp bindings
///
/// **The set is closed.** There is no registration at start-up: no static-initialisation order, nothing the linker can
/// drop, and only what was compiled in can ever be made, which can be audited by reading one type. Loading
/// implementations at run time, if ever wanted, is operating-system work for the libraries above.
///
/// **No common base class.** Nothing here adds a base to an interface or an implementation. An implementation derives
/// from its own interface, as every implementation of a pure virtual interface does, and is bound by name with
/// `named<>` (`basic_type_registry.hpp`). `twin_handle` owns through type erasure: a `void*` with the deleter of the
/// interface it was made as, and its key.
///
/// **The kit over every binding.** `check_every_binding<Bindings>(kit)` makes each bound implementation by name and
/// hands it to the interface's kit, so every implementation a program can make is tested through the interface.
///
/// **Relationships.** `twin/twin_key.hpp` (names, keys), `twin/twin_selection.hpp` (choosing an implementation by what
/// it can do), `basic_type_registry.hpp` (`named<>`), `containers/perfect_map.hpp`, `interfaces/json_twin.hpp` (the first
/// user). Group: \ref core.
///
/// **Guarantees.** Bindings are checked at compile time: every name lower snake case and unique, every implementation
/// derived from the interface and default-constructible, the interface with a virtual destructor. Lookups do not
/// allocate; making one allocates the implementation. `twin_handle` is move-only and destroys what it holds as the
/// interface it was made as.
///
/// **Errors.** Values, never exceptions of their own: `result<..., twin_error>` with `unknown_interface`,
/// `unknown_implementation`, `bad_key_text`, `wrong_interface` or `empty_handle`. What an implementation's
/// constructor throws propagates.
///
/// **Performance.** `benchmarks/twin/twin_bindings_benchmark.cpp`, one of eight implementations made by a run-time name
/// (Apple Clang 17, Release, Intel Xeon macOS, 2026-12-15, a loaded machine): 115 ns a make, against 94 ns for a
/// hand-written `if` chain and 122 ns for a `std::unordered_map` of makers; the allocation is most of each.
///
/// **Tests and demos.** `tests/twin/twin_bindings_test.cpp`, `demos/twin/twin_bindings_demo.cpp`.
///
/// **Dependencies.** `basic_type_registry.hpp`, `containers/perfect_map.hpp`, `fixed_string.hpp`, `result.hpp`,
/// `twin/twin_key.hpp`; `<array>`, `<concepts>`, `<cstddef>`, `<memory>`, `<string>`, `<string_view>`,
/// `<type_traits>`, `<utility>`, `<vector>`.
///
/// **Known issues.** The handle checks its interface by the address of a per-type tag: two shared libraries that each
/// instantiate the tag for one interface may disagree, so a handle should not cross a shared-library boundary.
///
/// **Status.** New in 0.36.0.

#ifndef snicholls_core_twin_twin_bindings_hpp
#define snicholls_core_twin_twin_bindings_hpp

#include <snicholls/core/basic_type_registry.hpp>
#include <snicholls/core/containers/perfect_map.hpp>
#include <snicholls/core/fixed_string.hpp>
#include <snicholls/core/result.hpp>
#include <snicholls/core/twin/twin_key.hpp>

#include <array>
#include <concepts>
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace snicholls {

    namespace detail {
        template <typename T>
        struct is_named_binding : std::false_type {};
        template <basic_fixed_string Name, typename T>
        struct is_named_binding<named<Name, T>> : std::true_type {};

        // Names lower snake case, none twice.
        template <std::size_t N>
        consteval bool twin_names_valid(const std::array<std::string_view, N>& names)
        {
            for (std::size_t i = 0; i < N; ++i) {
                if (!is_twin_name(names[i]))
                    return false;
                for (std::size_t j = 0; j < i; ++j)
                    if (names[i] == names[j])
                        return false;
            }
            return true;
        }

        struct twin_none {
            using type = void;
        };

        // The first binding named Name (by Get), or twin_none.
        template <basic_fixed_string Name, template <typename> class Get, typename... Bs>
        struct twin_find {
            using type = twin_none;
        };
        template <basic_fixed_string Name, template <typename> class Get, typename B, typename... Bs>
        struct twin_find<Name, Get, B, Bs...> {
            using type = std::conditional_t<Get<B>::value == Name.view(), B, typename twin_find<Name, Get, Bs...>::type>;
        };
        template <typename B>
        struct twin_binding_name {
            static constexpr std::string_view value = B::name;
        };
        template <typename B>
        struct twin_interface_name {
            static constexpr std::string_view value = B::interface_name;
        };

        template <std::size_t I, typename B, typename... Bs>
        struct twin_nth {
            using type = typename twin_nth<I - 1, Bs...>::type;
        };
        template <typename B, typename... Bs>
        struct twin_nth<0, B, Bs...> {
            using type = B;
        };

        // A distinct address per interface type, for the handle's check (no RTTI).
        template <typename I>
        inline constexpr char twin_type_tag = 0;

        // Destroys what a handle holds as the interface it was made as.
        struct twin_deleter {
            void (*destroy)(void*) noexcept = nullptr;
            void operator()(void* p) const noexcept
            {
                if (destroy != nullptr)
                    destroy(p);
            }
        };
    } // namespace detail

    /// \brief An implementation of some interface, made by name: it owns what it holds, and knows its key.
    /// \ingroup core
    ///
    /// Made by `twin_table::make(key)` when the interface is known only at run time. Ask for the interface with
    /// `as<I>()`, or take ownership with `release_as<I>()`; both check that `I` is the interface it was made as.
    class twin_handle {
        using deleter = detail::twin_deleter;

    public:
        /// \brief A handle that holds nothing.
        twin_handle() noexcept = default;
        /// \brief A handle that owns `made`, an implementation of `I` named `implementation`.
        /// \tparam I The interface it was made as.
        /// \param made           The implementation; the handle owns it.
        /// \param implementation Its name; the handle keeps the view, so it must outlive the handle (a bound name does).
        template <has_twin_name I>
        twin_handle(std::unique_ptr<I> made, std::string_view implementation) noexcept
            : held_(made.release(), deleter{&destroy<I>}), tag_(&detail::twin_type_tag<I>), key_{twin_name_v<I>, implementation}
        {
        }

        /// \brief Its key: the interface it was made as, and the implementation's name.
        /// \return The key; empty for an empty handle.
        [[nodiscard]] const twin_key& key() const noexcept { return key_; }
        /// \brief Whether it holds something.
        /// \return Whether it does.
        explicit operator bool() const noexcept { return held_ != nullptr; }

        /// \brief The implementation, as interface `I`.
        /// \tparam I The interface.
        /// \return A pointer to it, owned by the handle; `wrong_interface` or `empty_handle` otherwise.
        template <has_twin_name I>
        [[nodiscard]] result<I*, twin_error> as() const noexcept
        {
            if (held_ == nullptr)
                return err(twin_error{twin_errc::empty_handle});
            if (tag_ != &detail::twin_type_tag<I>)
                return err(twin_error{twin_errc::wrong_interface});
            return ok(static_cast<I*>(held_.get()));
        }
        /// \brief Takes the implementation out, as interface `I`; the handle is then empty.
        /// \tparam I The interface.
        /// \return The implementation; `wrong_interface` or `empty_handle` otherwise, and the handle unchanged.
        template <has_twin_name I>
        [[nodiscard]] result<std::unique_ptr<I>, twin_error> release_as() noexcept
        {
            auto checked = as<I>();
            if (checked.is_err())
                return err(checked.unwrap_err_unchecked());
            (void)held_.release();
            key_ = {};
            tag_ = nullptr;
            return ok(std::unique_ptr<I>(checked.unwrap_unchecked()));
        }

    private:
        template <typename I>
        static void destroy(void* p) noexcept
        {
            delete static_cast<I*>(p);
        }

        std::unique_ptr<void, deleter> held_;
        const char* tag_ = nullptr;
        twin_key key_{};
    };

    /// \brief The implementations a program can make of one interface, each bound to a name; the first is the
    ///        default.
    /// \ingroup core
    /// \tparam Interface The interface: it names its twin (`static constexpr twin_name()`).
    /// \tparam Default   `named<"name", Impl>`: the implementation an empty name makes.
    /// \tparam Others    More `named<"name", Impl>` bindings.
    template <has_twin_name Interface, typename Default, typename... Others>
    class twin_bindings {
        static_assert(std::has_virtual_destructor_v<Interface>, "snicholls::twin_bindings: the interface needs a virtual destructor");
        static_assert(detail::is_named_binding<Default>::value && (detail::is_named_binding<Others>::value && ...),
                      "snicholls::twin_bindings: each binding is named<\"name\", Implementation>");
        static_assert(std::derived_from<typename Default::type, Interface> && (std::derived_from<typename Others::type, Interface> && ...),
                      "snicholls::twin_bindings: each implementation derives from the interface");
        static_assert(std::default_initializable<typename Default::type> && (std::default_initializable<typename Others::type> && ...),
                      "snicholls::twin_bindings: each implementation is default-constructible");

    public:
        /// \brief The interface.
        using interface_type = Interface;
        /// \brief The interface's twin name.
        static constexpr std::string_view interface_name = twin_name_v<Interface>;
        /// \brief How many implementations are bound.
        static constexpr std::size_t count = 1 + sizeof...(Others);
        /// \brief Their names, in the order bound: the default first.
        static constexpr std::array<std::string_view, count> names{Default::name, Others::name...};
        /// \brief The default's name.
        static constexpr std::string_view default_name = Default::name;
        static_assert(detail::twin_names_valid(names), "snicholls::twin_bindings: names are lower_snake and unique");

        /// \brief The implementation bound to `Name`; an unbound name is a compile error.
        /// \tparam Name The implementation's name.
        template <basic_fixed_string Name>
        using implementation_t = typename detail::twin_find<Name, detail::twin_binding_name, Default, Others...>::type::type;

        /// \brief The implementation bound at position `I` (0 is the default).
        /// \tparam I The position.
        template <std::size_t I>
        using implementation_at_t = typename detail::twin_nth<I, Default, Others...>::type::type;

        /// \brief Makes the implementation named at compile time: no lookup.
        /// \tparam Name The implementation's name; an unbound name is a compile error.
        /// \return It, as the interface.
        template <basic_fixed_string Name>
        [[nodiscard]] static std::unique_ptr<Interface> make()
        {
            using impl = implementation_t<Name>;
            static_assert(!std::is_void_v<impl>, "snicholls::twin_bindings::make<Name>: no implementation has that name");
            return std::make_unique<impl>();
        }
        /// \brief Makes the default implementation.
        /// \return It, as the interface.
        [[nodiscard]] static std::unique_ptr<Interface> make_default() { return std::make_unique<typename Default::type>(); }
        /// \brief Makes the implementation named at run time; an empty name makes the default.
        /// \param implementation The name.
        /// \return It, as the interface; `unknown_implementation` for a name nobody bound.
        [[nodiscard]] static result<std::unique_ptr<Interface>, twin_error> make(std::string_view implementation)
        {
            const entry* e = find(implementation);
            if (e == nullptr)
                return err(twin_error{twin_errc::unknown_implementation});
            return ok(e->make());
        }
        /// \brief Makes the implementation named at run time, in a handle that remembers its key.
        /// \param implementation The name; empty for the default.
        /// \return The handle (its key holds the bound name, never the caller's view); `unknown_implementation`
        ///         otherwise.
        [[nodiscard]] static result<twin_handle, twin_error> make_handle(std::string_view implementation)
        {
            const entry* e = find(implementation);
            if (e == nullptr)
                return err(twin_error{twin_errc::unknown_implementation});
            return ok(twin_handle(e->make(), names[e->index]));
        }
        /// \brief Whether an implementation of that name is bound (an empty name is the default, always bound).
        /// \param implementation The name.
        /// \return Whether it is.
        [[nodiscard]] static constexpr bool contains(std::string_view implementation) noexcept
        {
            return entries_.contains(implementation.empty() ? default_name : implementation);
        }

        /// \brief Calls `f(std::type_identity<Impl>{}, name)` for every binding, in the order bound.
        /// \tparam F The callable.
        /// \param f It.
        template <typename F>
        static constexpr void for_each(F&& f)
        {
            f(std::type_identity<typename Default::type>{}, Default::name);
            (f(std::type_identity<typename Others::type>{}, Others::name), ...);
        }

    private:
        using maker = std::unique_ptr<Interface> (*)();
        struct entry {
            maker make = nullptr;
            std::size_t index = 0;
        };
        template <typename Impl>
        static std::unique_ptr<Interface> make_one()
        {
            return std::make_unique<Impl>();
        }
        static consteval containers::perfect_map<std::string_view, entry, count> build()
        {
            std::array<std::pair<std::string_view, entry>, count> items{};
            std::size_t i = 0;
            items[i] = {Default::name, entry{&make_one<typename Default::type>, i}};
            ((++i, items[i] = {Others::name, entry{&make_one<typename Others::type>, i}}), ...);
            return containers::perfect_map<std::string_view, entry, count>(items);
        }
        static constexpr containers::perfect_map<std::string_view, entry, count> entries_ = build();

        static constexpr const entry* find(std::string_view implementation) noexcept
        {
            return entries_.find(implementation.empty() ? default_name : implementation);
        }
    };

    /// \brief The bindings of every interface a program makes by name: the run-time table of interfaces.
    /// \ingroup core
    /// \tparam Bindings `twin_bindings<...>`, one per interface, each interface once.
    template <typename... Bindings>
    class twin_table {
        static_assert(sizeof...(Bindings) > 0, "snicholls::twin_table: at least one interface");

    public:
        /// \brief How many interfaces.
        static constexpr std::size_t count = sizeof...(Bindings);
        /// \brief Their names, in the order given.
        static constexpr std::array<std::string_view, count> interface_names{Bindings::interface_name...};
        static_assert(detail::twin_names_valid(interface_names), "snicholls::twin_table: each interface once");

        /// \brief The bindings of the interface named `Interface`; an unknown name is a compile error.
        /// \tparam Interface The interface's twin name.
        template <basic_fixed_string Interface>
        using bindings_t = typename detail::twin_find<Interface, detail::twin_interface_name, Bindings...>::type;
        /// \brief The interface named `Interface`.
        /// \tparam Interface The interface's twin name.
        template <basic_fixed_string Interface>
        using interface_t = typename bindings_t<Interface>::interface_type;

        /// \brief Makes an implementation whose interface and name are both known at compile time: no lookup.
        /// \tparam Interface      The interface's twin name.
        /// \tparam Implementation The implementation's name.
        /// \return It, as the interface.
        template <basic_fixed_string Interface, basic_fixed_string Implementation>
        [[nodiscard]] static std::unique_ptr<interface_t<Interface>> make()
        {
            return bindings_t<Interface>::template make<Implementation>();
        }
        /// \brief Makes an implementation of an interface known at compile time, by a name known at run time.
        /// \tparam Interface The interface's twin name.
        /// \param implementation The name; empty for the default.
        /// \return It, as the interface; `unknown_implementation` otherwise.
        template <basic_fixed_string Interface>
        [[nodiscard]] static result<std::unique_ptr<interface_t<Interface>>, twin_error> make(std::string_view implementation)
        {
            return bindings_t<Interface>::make(implementation);
        }
        /// \brief Makes the implementation a key names, both halves known only at run time.
        /// \tparam S A string-like type.
        /// \param key `<interface, implementation>`; an empty implementation for the default.
        /// \return A handle; `unknown_interface` or `unknown_implementation` otherwise.
        template <typename S>
            requires std::convertible_to<const S&, std::string_view>
        [[nodiscard]] static result<twin_handle, twin_error> make(const basic_twin_key<S>& key)
        {
            const auto* by_interface = interfaces_.find(std::string_view(key.first));
            if (by_interface == nullptr)
                return err(twin_error{twin_errc::unknown_interface});
            return (*by_interface)(std::string_view(key.second));
        }
        /// \brief Makes the implementation that text in the form `interface[:implementation]` names.
        /// \param text The text.
        /// \return A handle; `bad_key_text`, `unknown_interface` or `unknown_implementation` otherwise.
        [[nodiscard]] static result<twin_handle, twin_error> make_from_text(std::string_view text)
        {
            const auto key = parse_twin_key(text);
            if (key.is_err())
                return err(key.unwrap_err_unchecked());
            return make(key.unwrap_unchecked());
        }
        /// \brief The interface named at compile time, from a handle.
        /// \tparam Interface The interface's twin name.
        /// \param handle The handle.
        /// \return A pointer to it; `wrong_interface` or `empty_handle` otherwise.
        template <basic_fixed_string Interface>
        [[nodiscard]] static result<interface_t<Interface>*, twin_error> as(const twin_handle& handle) noexcept
        {
            return handle.template as<interface_t<Interface>>();
        }

    private:
        using handle_maker = result<twin_handle, twin_error> (*)(std::string_view);
        static constexpr containers::perfect_map<std::string_view, handle_maker, count> interfaces_{
            std::array<std::pair<std::string_view, handle_maker>, count>{
                {std::pair<std::string_view, handle_maker>{Bindings::interface_name, &Bindings::make_handle}...}}};
    };

    /// \brief Runs an interface's kit over every bound implementation, each made by name through the interface.
    /// \ingroup core
    /// \tparam Bindings The bindings.
    /// \tparam Kit      Called as `kit(std::type_identity<Impl>{}, name, std::unique_ptr<Interface>)`, returning what
    ///                  failed as `std::vector<std::string>`.
    /// \param kit The kit.
    /// \return What failed, each line prefixed `name: `; empty when every implementation conforms.
    template <typename Bindings, typename Kit>
    [[nodiscard]] std::vector<std::string> check_every_binding(Kit&& kit)
    {
        std::vector<std::string> fail;
        Bindings::for_each([&]<typename Impl>(std::type_identity<Impl> impl, std::string_view name) {
            auto made = Bindings::make(name);
            if (made.is_err()) {
                fail.push_back(std::string(name) + ": cannot be made by its name");
                return;
            }
            for (const std::string& line : kit(impl, name, std::move(made).unwrap_unchecked()))
                fail.push_back(std::string(name) + ": " + line);
        });
        return fail;
    }

} // namespace snicholls

#endif // snicholls_core_twin_twin_bindings_hpp
