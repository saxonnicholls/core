//
//  value_codec.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The pure virtual form of the value codec contract, for a codec chosen at run time, with the adapters both ways.
//

/// \file
/// \brief `snicholls::value_codec_interface<T>`: the virtual twin of `value_codec<C, T>`, and the adapters both
/// ways.
/// \ingroup core
///
/// **Overview.** A program that chooses how its values are written where it is configured (JSON while debugging,
/// compact binary in production) holds the codec by pointer. A virtual function cannot be a template, so the
/// interface is a codec of one value type: `value_codec_interface<T>` has `encode(const T&, std::string&)` and
/// `decode_bytes(std::string_view)` as its pure virtual functions, and the member template `decode<U>` of the
/// concept on top of them, so it models `value_codec<..., T>` itself. The adapters:
/// - `value_codec_adapter<T, Impl>`: the interface implemented by forwarding to a model, held by value, or bound to
///   one when `Impl` is a reference;
/// - `any_value_codec<T>`: a value owning a `std::unique_ptr<value_codec_interface<T>>`, which models the concept.
///
/// \snippet interfaces/value_codec_demo.cpp virtual
///
/// **Relationships.** `concepts/value_codec.hpp` (the contract), `interfaces/value_codec_reference.hpp`,
/// `interfaces/value_codec_conformance.hpp`. Group: \ref core.
///
/// **Implementations / variants.** The adapter over any model.
///
/// **Guarantees.** The adapters add one virtual call. Through the interface a codec's `view` is not used: every
/// value is encoded into the buffer given. `any_value_codec` is moveable and owns what it holds; a moved-from one is
/// empty, and may be destroyed or assigned to.
///
/// **Errors.** The model's: `decode` throws for bytes that are not a `T`.
///
/// **Performance.** One virtual call an operation; not benchmarked.
///
/// **Tests and demos.** `tests/interfaces/value_codec_test.cpp` (the kit through every form),
/// `demos/interfaces/value_codec_demo.cpp`.
///
/// **Dependencies.** `<concepts>`, `<memory>`, `<string>`, `<string_view>`, `<type_traits>`, `<utility>`,
/// `concepts/value_codec.hpp`.
///
/// **Known issues.** None.
///
/// **Status.** New in 0.30.0. Experimental until two real implementations pass the kit.

#ifndef snicholls_core_interfaces_value_codec_hpp
#define snicholls_core_interfaces_value_codec_hpp

#include <snicholls/core/concepts/value_codec.hpp>

#include <concepts>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace snicholls {

    /// \brief A codec of `T`, chosen at run time: the virtual twin of `value_codec<C, T>`.
    /// \ingroup core
    /// \tparam T The value type.
    template <typename T>
    class value_codec_interface {
    public:
        /// \brief The value type.
        using value_type = T;

        /// \brief Destroys the codec.
        virtual ~value_codec_interface() = default;

        /// \brief Replaces `out` with the bytes of `value`.
        /// \param value The value.
        /// \param out   The buffer; what it held is gone.
        virtual void encode(const T& value, std::string& out) const = 0;
        /// \brief The value `bytes` are.
        /// \param bytes The bytes.
        /// \return The value.
        /// \throws std::exception (one derived from it) when `bytes` are not a `T`.
        [[nodiscard]] virtual T decode_bytes(std::string_view bytes) const = 0;

        /// \brief The concept's spelling of `decode_bytes`: `decode<T>(bytes)`.
        /// \tparam U `T`.
        /// \param bytes The bytes.
        /// \return The value.
        /// \throws std::exception (one derived from it) when `bytes` are not a `T`.
        template <std::same_as<T> U = T>
        [[nodiscard]] U decode(std::string_view bytes) const
        {
            return decode_bytes(bytes);
        }

    protected:
        /// \brief Constructs the base.
        value_codec_interface() = default;
        /// \brief Copies the base.
        value_codec_interface(const value_codec_interface&) = default;
        /// \brief Assigns the base.
        /// \return `*this`.
        value_codec_interface& operator=(const value_codec_interface&) = default;
    };

    /// \brief `value_codec_interface<T>` implemented by forwarding to a model: held by value, or bound to one when
    /// `Impl` is a reference.
    /// \ingroup core
    /// \tparam T    The value type.
    /// \tparam Impl The model, or a reference to one.
    template <typename T, typename Impl>
        requires value_codec<std::remove_reference_t<Impl>, T>
    class value_codec_adapter final : public value_codec_interface<T> {
    public:
        /// \brief The model's type.
        using implementation_type = std::remove_reference_t<Impl>;

        /// \brief Constructs (or binds) the model from `args`.
        /// \tparam Args The arguments' types.
        /// \param args The arguments.
        template <typename... Args>
            requires std::constructible_from<Impl, Args...>
        explicit value_codec_adapter(Args&&... args) : impl_(std::forward<Args>(args)...)
        {
        }

        /// \brief The model.
        /// \return It.
        implementation_type& implementation() noexcept { return impl_; }
        /// \brief The model.
        /// \return It.
        const implementation_type& implementation() const noexcept { return impl_; }

        /// \brief Forwards to the model.
        /// \param value The value.
        /// \param out   The buffer.
        void encode(const T& value, std::string& out) const override { std::as_const(impl_).encode(value, out); }
        /// \brief Forwards to the model's `decode<T>`.
        /// \param bytes The bytes.
        /// \return As the model.
        [[nodiscard]] T decode_bytes(std::string_view bytes) const override
        {
            return std::as_const(impl_).template decode<T>(bytes);
        }

    private:
        Impl impl_;
    };

    /// \brief A codec of `T` as a value: owns a `std::unique_ptr<value_codec_interface<T>>` and models the concept.
    /// \ingroup core
    /// \tparam T The value type.
    template <typename T>
    class any_value_codec {
    public:
        /// \brief The value type.
        using value_type = T;

        /// \brief Holds nothing: `operator bool` is `false`, and no operation may be called.
        any_value_codec() noexcept = default;
        /// \brief Takes ownership of `codec`.
        /// \param codec The codec.
        explicit any_value_codec(std::unique_ptr<value_codec_interface<T>> codec) noexcept : p_(std::move(codec)) {}

        /// \brief A codec made from a model, adapted and owned.
        /// \tparam Impl The model's type.
        /// \param impl The model.
        /// \return The value.
        template <value_codec<T> Impl>
        [[nodiscard]] static any_value_codec of(Impl impl)
        {
            return any_value_codec(std::make_unique<value_codec_adapter<T, Impl>>(std::move(impl)));
        }

        /// \brief Whether it holds a codec.
        /// \return `true` when it does.
        explicit operator bool() const noexcept { return p_ != nullptr; }
        /// \brief The interface.
        /// \return It.
        [[nodiscard]] const value_codec_interface<T>& get() const noexcept { return *p_; }

        /// \brief Forwards to the interface.
        /// \param value The value.
        /// \param out   The buffer.
        void encode(const T& value, std::string& out) const { p_->encode(value, out); }
        /// \brief Forwards to the interface.
        /// \tparam U `T`.
        /// \param bytes The bytes.
        /// \return As the interface.
        template <std::same_as<T> U = T>
        [[nodiscard]] U decode(std::string_view bytes) const
        {
            return p_->decode_bytes(bytes);
        }

    private:
        std::unique_ptr<value_codec_interface<T>> p_;
    };

    static_assert(value_codec<value_codec_interface<int>, int> && value_codec<any_value_codec<int>, int>,
                  "snicholls::value_codec_interface and any_value_codec no longer match the concept");
    static_assert(!value_codec<any_value_codec<int>, long>, "snicholls::any_value_codec<T> is a codec of T alone");

} // namespace snicholls

#endif // snicholls_core_interfaces_value_codec_hpp
