//
//  json.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  The pure virtual form of the JSON value contract, for code that must not be a template, with the adapters both ways.
//

/// \file
/// \brief `json_value_interface`: the JSON value contract behind virtual functions, `json_value_adapter<J>` over any
///        model, and `any_json_value`, a value that holds any of them and is itself a model.
/// \ingroup core
///
/// **Overview.** `concepts/json.hpp` is the contract for templates. This is the same contract for a boundary that
/// cannot be one: a plug-in, a function in a compiled library, a place where the JSON library is chosen at run time.
/// `json_value_adapter<J>` puts any model (core's `basic_json_value`, `nlohmann::json`) behind the interface;
/// `any_json_value` holds an interface and models the concept, so code written for the concept takes it too.
///
/// \snippet interfaces/json_demo.cpp interface
///
/// **What it costs.** A JSON value is a tree, and a virtual function cannot hand out a reference into a tree whose
/// type it does not know. So `member` and `element` return a new handle that holds a copy of the child: each access
/// allocates. Values of different models meet through their text (`dump`, then `parse`), which is exact for JSON.
/// This is for boundaries, where a document crosses once. It is not for a loop over a large document: use the
/// model itself, through the concept.
///
/// **Relationships.** The concept twin `concepts/json.hpp`; the reference `json/json_value.hpp`; the kit
/// `interfaces/json_conformance.hpp`. Group: \ref core.
///
/// **The twin's name.** `json_value_interface::twin_name()` is `"json_value"`: implementations are bound and made by
/// that name (`twin/twin_bindings.hpp`, `interfaces/json_twin.hpp`). A value made by name is null; `parse_same` reads
/// text with the same model, so a model chosen at run time can make every other value too.
///
/// **Guarantees.** The adapter checks before it calls the model: the kind before `get<T>`, the range before a
/// narrowing read, that a member or an element is there before `at`. `any_json_value` is copyable (a deep copy) and
/// never empty: default-constructed it is null, held by the reference model.
///
/// **Errors.** Only core's three types cross the interface, whatever the model: `json_parse_error` for text that is
/// not JSON, `json_access_error` for a member or an element that is not there and a value read as the wrong kind or
/// out of range (`uint64` max read as an `int64`, `2.7` read as an integer, `-1` read as unsigned), and
/// `json_conversion_error` for a value that cannot cross models (deeper than the model reads) or be written (bytes
/// that are not UTF-8). The adapter catches whatever the model throws and throws the type for the operation it called;
/// no shim, and no knowledge of any model. `std::bad_alloc` passes through. The cost: a parse error from a model with
/// no `try_parse` of its own says neither where nor why (`json_errc::rejected`, offset 0). Through the concept, with
/// no virtual call, a model's own exceptions reach the caller, by design.
///
/// **Performance.** A virtual call and, for a child, an allocation and a copy of that child.
///
/// **Tests and demos.** `tests/interfaces/json_test.cpp`, `demos/interfaces/json_demo.cpp`.
///
/// **Dependencies.** `concepts/json.hpp`, `json/json_value.hpp`; `<cstddef>`, `<cstdint>`, `<memory>`, `<string>`,
/// `<string_view>`, `<utility>`.
///
/// **Known issues.** As the concept: the members of an object cannot be listed through the interface.
///
/// **Status.** New in 0.32.0. The twin name, `parse_same`, the checked reads and core's errors only in 0.36.0.
/// Experimental until core-adapters 0.2.0 passes the kit on nlohmann (`check_json_twins`).

#ifndef snicholls_core_interfaces_json_hpp
#define snicholls_core_interfaces_json_hpp

#include <snicholls/core/concepts/json.hpp>
#include <snicholls/core/json/json_value.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <utility>

namespace snicholls {

    /// \brief A JSON value behind virtual functions. See the file description.
    /// \ingroup core
    class json_value_interface {
    public:
        virtual ~json_value_interface() = default;

        /// \brief The twin's name: implementations are bound and made by it.
        /// \return `"json_value"`.
        [[nodiscard]] static constexpr std::string_view twin_name() noexcept { return "json_value"; }
        /// \brief What models of this interface differ in: their capabilities, declared where each is bound.
        using capability = json_capability;

        /// \brief What the value is.
        /// \return Its kind.
        [[nodiscard]] virtual json_kind kind() const = 0;
        /// \brief How many elements or members; 0 for null, 1 for any other single value.
        /// \return The count.
        [[nodiscard]] virtual std::size_t size() const = 0;
        /// \brief Whether the value is an object with a member of that name.
        /// \param key The name.
        /// \return Whether there is one.
        [[nodiscard]] virtual bool contains(std::string_view key) const = 0;
        /// \brief A copy of the member of that name.
        /// \param key The name.
        /// \return A handle that owns the copy.
        /// \throws json_access_error when the value is not an object or has no such member.
        [[nodiscard]] virtual std::unique_ptr<json_value_interface> member(std::string_view key) const = 0;
        /// \brief A copy of the element at that place.
        /// \param index The place, from 0.
        /// \return A handle that owns the copy.
        /// \throws json_access_error when the value is not an array or is shorter.
        [[nodiscard]] virtual std::unique_ptr<json_value_interface> element(std::size_t index) const = 0;
        /// \brief The value as a `bool`.
        /// \return The boolean.
        /// \throws json_access_error when it is not a boolean.
        [[nodiscard]] virtual bool as_boolean() const = 0;
        /// \brief The value as a signed integer.
        /// \return The integer.
        /// \throws json_access_error when it is not an integer, or does not fit.
        [[nodiscard]] virtual std::int64_t as_integer() const = 0;
        /// \brief The value as an unsigned integer.
        /// \return The integer.
        /// \throws json_access_error when it is not an integer, or is negative.
        [[nodiscard]] virtual std::uint64_t as_unsigned() const = 0;
        /// \brief The value as a double: any number.
        /// \return The number.
        /// \throws json_access_error when it is not a number.
        [[nodiscard]] virtual double as_floating() const = 0;
        /// \brief The value as text.
        /// \return The string.
        /// \throws json_access_error when it is not a string.
        [[nodiscard]] virtual std::string as_string() const = 0;
        /// \brief Adds or replaces a member: `value[key] = v`. A null value becomes an object first.
        /// \param key The name.
        /// \param v   The member's value, of any model.
        /// \throws json_access_error when the value is neither null nor an object; json_conversion_error when `v`
        ///         cannot be held by this model.
        virtual void set(std::string_view key, const json_value_interface& v) = 0;
        /// \brief Appends an element. A null value becomes an array first.
        /// \param v The element, of any model.
        /// \throws json_access_error when the value is neither null nor an array; json_conversion_error when `v`
        ///         cannot be held by this model.
        virtual void append(const json_value_interface& v) = 0;
        /// \brief The value as text, with no white space.
        /// \return The JSON.
        /// \throws json_conversion_error when the value cannot be written as JSON (bytes that are not UTF-8).
        [[nodiscard]] virtual std::string dump() const = 0;
        /// \brief A copy of the value, of the same model.
        /// \return A handle that owns the copy.
        [[nodiscard]] virtual std::unique_ptr<json_value_interface> clone() const = 0;
        /// \brief Reads text with this value's model: how a model chosen at run time makes any value.
        /// \param text The text.
        /// \return A new value of the same model.
        /// \throws json_parse_error when the text is not JSON.
        [[nodiscard]] virtual std::unique_ptr<json_value_interface> parse_same(std::string_view text) const = 0;

    protected:
        json_value_interface() = default;
        /// \brief Copied by `clone()` only.
        json_value_interface(const json_value_interface&) = default;
        /// \brief Assigned by a model only.
        /// \return This value.
        json_value_interface& operator=(const json_value_interface&) = default;
    };

    namespace detail {
        // Which of core's errors a failure in an operation becomes.
        enum class json_failure : std::uint8_t { parse, access, conversion };

        // Runs f. Core's three errors and std::bad_alloc pass through; anything else the model throws becomes the
        // error of the operation: the one place a model's exception is translated, for every model.
        template <json_failure Failure, typename F>
        decltype(auto) json_guard(const char* what, F&& f)
        {
            try {
                return std::forward<F>(f)();
            } catch (const json_parse_error&) {
                throw;
            } catch (const json_access_error&) {
                throw;
            } catch (const json_conversion_error&) {
                throw;
            } catch (const std::bad_alloc&) {
                throw;
            } catch (...) {
                if constexpr (Failure == json_failure::parse)
                    throw json_parse_error(json_error{json_errc::rejected, 0});
                else if constexpr (Failure == json_failure::access)
                    throw json_access_error(what);
                else
                    throw json_conversion_error(what);
            }
        }
    } // namespace detail

    /// \brief Concept to interface: any model of `json_value`, held by value, behind `json_value_interface`.
    /// \ingroup core
    /// \tparam J The model.
    ///
    /// Checks before it calls the model, and throws only core's errors (see the file description).
    template <json_value J>
    class json_value_adapter final : public json_value_interface {
    public:
        /// \brief The model.
        using model_type = J;

        /// \brief An adapter that holds `value`.
        /// \param value The value; null when omitted.
        explicit json_value_adapter(J value = J{}) : value_(std::move(value)) {}

        /// \brief The model's value.
        /// \return A reference to it, good while the adapter is.
        [[nodiscard]] const J& value() const noexcept { return value_; }
        /// \copydoc value() const
        [[nodiscard]] J& value() noexcept { return value_; }

        [[nodiscard]] json_kind kind() const override
        {
            return access("snicholls::json_value_adapter::kind: not a JSON value", [&] { return json_kind_of(value_); });
        }
        [[nodiscard]] std::size_t size() const override
        {
            return access("snicholls::json_value_adapter::size", [&] { return static_cast<std::size_t>(value_.size()); });
        }
        [[nodiscard]] bool contains(std::string_view key) const override
        {
            return access("snicholls::json_value_adapter::contains", [&] { return value_.is_object() && bool(value_.contains(std::string(key))); });
        }
        [[nodiscard]] std::unique_ptr<json_value_interface> member(std::string_view key) const override
        {
            constexpr const char* what = "snicholls::json_value_adapter::member: no such member";
            return access(what, [&] {
                if (!value_.is_object() || !value_.contains(std::string(key)))
                    throw json_access_error(what);
                return std::unique_ptr<json_value_interface>(std::make_unique<json_value_adapter>(J(value_.at(std::string(key)))));
            });
        }
        [[nodiscard]] std::unique_ptr<json_value_interface> element(std::size_t index) const override
        {
            constexpr const char* what = "snicholls::json_value_adapter::element: no such element";
            return access(what, [&] {
                if (!value_.is_array() || index >= static_cast<std::size_t>(value_.size()))
                    throw json_access_error(what);
                return std::unique_ptr<json_value_interface>(std::make_unique<json_value_adapter>(J(value_.at(index))));
            });
        }
        [[nodiscard]] bool as_boolean() const override
        {
            constexpr const char* what = "snicholls::json_value_adapter::as_boolean: not a boolean";
            return access(what, [&] { return value_.is_boolean() ? value_.template get<bool>() : throw json_access_error(what); });
        }
        [[nodiscard]] std::int64_t as_integer() const override
        {
            constexpr const char* what = "snicholls::json_value_adapter::as_integer: not an integer, or does not fit";
            return access(what, [&]() -> std::int64_t {
                if (value_.is_number_unsigned()) {
                    const std::uint64_t u = value_.template get<std::uint64_t>();
                    if (u <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
                        return static_cast<std::int64_t>(u);
                } else if (value_.is_number_integer()) {
                    return value_.template get<std::int64_t>();
                }
                throw json_access_error(what);
            });
        }
        [[nodiscard]] std::uint64_t as_unsigned() const override
        {
            constexpr const char* what = "snicholls::json_value_adapter::as_unsigned: not an integer, or negative";
            return access(what, [&]() -> std::uint64_t {
                if (value_.is_number_unsigned())
                    return value_.template get<std::uint64_t>();
                if (value_.is_number_integer())
                    if (const std::int64_t v = value_.template get<std::int64_t>(); v >= 0)
                        return static_cast<std::uint64_t>(v);
                throw json_access_error(what);
            });
        }
        [[nodiscard]] double as_floating() const override
        {
            constexpr const char* what = "snicholls::json_value_adapter::as_floating: not a number";
            return access(what, [&] {
                return value_.is_number_integer() || value_.is_number_float() ? value_.template get<double>() : throw json_access_error(what);
            });
        }
        [[nodiscard]] std::string as_string() const override
        {
            constexpr const char* what = "snicholls::json_value_adapter::as_string: not a string";
            return access(what, [&] { return value_.is_string() ? value_.template get<std::string>() : throw json_access_error(what); });
        }
        void set(std::string_view key, const json_value_interface& v) override
        {
            constexpr const char* what = "snicholls::json_value_adapter::set: not an object";
            J member = from(v);
            access(what, [&] {
                if (!value_.is_null() && !value_.is_object())
                    throw json_access_error(what);
                value_[std::string(key)] = std::move(member);
            });
        }
        void append(const json_value_interface& v) override
        {
            constexpr const char* what = "snicholls::json_value_adapter::append: not an array";
            J element = from(v);
            access(what, [&] {
                if (!value_.is_null() && !value_.is_array())
                    throw json_access_error(what);
                value_.push_back(std::move(element));
            });
        }
        [[nodiscard]] std::string dump() const override
        {
            return detail::json_guard<detail::json_failure::conversion>("snicholls::json_value_adapter::dump: cannot be written as JSON",
                                                                        [&] { return std::string(value_.dump()); });
        }
        [[nodiscard]] std::unique_ptr<json_value_interface> clone() const override
        {
            return std::make_unique<json_value_adapter>(value_);
        }
        [[nodiscard]] std::unique_ptr<json_value_interface> parse_same(std::string_view text) const override
        {
            return std::make_unique<json_value_adapter>(parse(text));
        }

    private:
        template <typename F>
        static decltype(auto) access(const char* what, F&& f)
        {
            return detail::json_guard<detail::json_failure::access>(what, std::forward<F>(f));
        }

        // Text read with this model: where and why from the model's own try_parse, if it has one
        static J parse(std::string_view text)
        {
            return detail::json_guard<detail::json_failure::parse>("", [&] {
                auto r = try_parse<J>(text);
                if (r.is_err())
                    throw json_parse_error(r.unwrap_err_unchecked());
                return std::move(r).unwrap_unchecked();
            });
        }

        // A value of this model from any model: its own as it is, another's through its text
        static J from(const json_value_interface& v)
        {
            if (const auto* same = dynamic_cast<const json_value_adapter*>(&v))
                return same->value_;
            constexpr const char* what = "snicholls::json_value_adapter: the value cannot be held by this model";
            const std::string text = v.dump();
            return detail::json_guard<detail::json_failure::conversion>(what, [&] {
                try {
                    return J(J::parse(text));
                } catch (const json_parse_error&) {   // valid JSON this model will not read (too deep): a conversion
                    throw json_conversion_error(what);
                }
            });
        }

        J value_;
    };

    /// \brief Interface to concept: a copyable JSON value that holds any `json_value_interface`, and is itself a model
    ///        of `json_value`.
    /// \ingroup core
    class any_json_value {
    public:
        /// \brief Null, held by the reference model.
        any_json_value() : held_(std::make_unique<json_value_adapter<basic_json_value>>()) {}
        /// \brief A scalar or a string, held by the reference model.
        /// \tparam T `std::nullptr_t`, `bool`, an integer, a floating-point type, or text.
        /// \param v The value.
        template <typename T>
            requires(!std::same_as<std::remove_cvref_t<T>, any_json_value>) && std::constructible_from<basic_json_value, T>
        any_json_value(T&& v)   // NOLINT(google-explicit-constructor)
            : held_(std::make_unique<json_value_adapter<basic_json_value>>(basic_json_value(std::forward<T>(v))))
        {
        }
        /// \brief A value of any model.
        /// \param held The value, behind the interface; not null.
        explicit any_json_value(std::unique_ptr<json_value_interface> held) : held_(std::move(held)) {}
        /// \brief A deep copy.
        /// \param other The value copied.
        any_json_value(const any_json_value& other) : held_(other.held_->clone()) {}
        /// \brief Takes the other's value; the other is left to be assigned to or destroyed.
        any_json_value(any_json_value&&) noexcept = default;
        /// \brief A deep copy.
        /// \param other The value copied.
        /// \return This value.
        any_json_value& operator=(const any_json_value& other)
        {
            if (this != &other)
                held_ = other.held_->clone();
            return *this;
        }
        /// \brief Takes the other's value.
        /// \return This value.
        any_json_value& operator=(any_json_value&&) noexcept = default;

        /// \brief A value of a model, behind the interface.
        /// \tparam J The model.
        /// \param value The value.
        /// \return It, as an `any_json_value`.
        template <json_value J>
        [[nodiscard]] static any_json_value of(J value)
        {
            return any_json_value(std::make_unique<json_value_adapter<J>>(std::move(value)));
        }
        /// \brief An empty object, of the reference model.
        /// \return `{}`.
        [[nodiscard]] static any_json_value object() { return of(basic_json_value::object()); }
        /// \brief An empty array, of the reference model.
        /// \return `[]`.
        [[nodiscard]] static any_json_value array() { return of(basic_json_value::array()); }
        /// \brief Reads JSON with the reference model.
        /// \param text The text.
        /// \return The value.
        /// \throws json_parse_error when the text is not JSON.
        [[nodiscard]] static any_json_value parse(std::string_view text) { return of(basic_json_value::parse(text)); }
        /// \brief Reads text with this value's model, whichever that is: how values of a model chosen at run time
        ///        are made.
        /// \param text The text.
        /// \return The value, of the same model as this one.
        /// \throws json_parse_error when the text is not JSON.
        [[nodiscard]] any_json_value parse_like(std::string_view text) const { return any_json_value(held_->parse_same(text)); }

        /// \brief The value behind the interface.
        /// \return A reference to it, good while this value is.
        [[nodiscard]] const json_value_interface& get() const noexcept { return *held_; }
        /// \copydoc get() const
        [[nodiscard]] json_value_interface& get() noexcept { return *held_; }

        /// \brief Whether the value is null.
        /// \return Whether it is.
        [[nodiscard]] bool is_null() const { return held_->kind() == json_kind::null; }
        /// \brief Whether the value is a boolean.
        /// \return Whether it is.
        [[nodiscard]] bool is_boolean() const { return held_->kind() == json_kind::boolean; }
        /// \brief Whether the value is an integer, signed or unsigned.
        /// \return Whether it is.
        [[nodiscard]] bool is_number_integer() const
        {
            return held_->kind() == json_kind::integer || held_->kind() == json_kind::unsigned_integer;
        }
        /// \brief Whether the value is an unsigned integer.
        /// \return Whether it is.
        [[nodiscard]] bool is_number_unsigned() const { return held_->kind() == json_kind::unsigned_integer; }
        /// \brief Whether the value is a double.
        /// \return Whether it is.
        [[nodiscard]] bool is_number_float() const { return held_->kind() == json_kind::floating; }
        /// \brief Whether the value is a string.
        /// \return Whether it is.
        [[nodiscard]] bool is_string() const { return held_->kind() == json_kind::string; }
        /// \brief Whether the value is an array.
        /// \return Whether it is.
        [[nodiscard]] bool is_array() const { return held_->kind() == json_kind::array; }
        /// \brief Whether the value is an object.
        /// \return Whether it is.
        [[nodiscard]] bool is_object() const { return held_->kind() == json_kind::object; }
        /// \brief How many elements or members.
        /// \return The count.
        [[nodiscard]] std::size_t size() const { return held_->size(); }
        /// \brief Whether there is a member of that name.
        /// \param key The name.
        /// \return Whether there is one.
        [[nodiscard]] bool contains(std::string_view key) const { return held_->contains(key); }
        /// \brief A copy of the member of that name.
        /// \param key The name.
        /// \return The member.
        [[nodiscard]] any_json_value at(std::string_view key) const { return any_json_value(held_->member(key)); }
        /// \brief A copy of the element at that place.
        /// \tparam I An integer type.
        /// \param index The place, from 0.
        /// \return The element.
        template <std::integral I>
        [[nodiscard]] any_json_value at(I index) const
        {
            return any_json_value(held_->element(static_cast<std::size_t>(index)));
        }
        /// \brief The value as a C++ type.
        /// \tparam T `bool`, `std::int64_t`, `std::uint64_t`, `double` or `std::string`.
        /// \return The value.
        template <typename T>
        [[nodiscard]] T get() const
        {
            if constexpr (std::same_as<T, bool>)
                return held_->as_boolean();
            else if constexpr (std::same_as<T, std::int64_t>)
                return held_->as_integer();
            else if constexpr (std::same_as<T, std::uint64_t>)
                return held_->as_unsigned();
            else if constexpr (std::same_as<T, double>)
                return held_->as_floating();
            else if constexpr (std::same_as<T, std::string>)
                return held_->as_string();
            else
                static_assert(sizeof(T) == 0, "snicholls::any_json_value::get<T>: T is bool, std::int64_t, std::uint64_t, double or std::string");
        }

        /// \brief What `value[key]` gives: assigning to it sets the member.
        class member_setter {
        public:
            /// \brief Sets the member.
            /// \param v The member's value.
            /// \return This setter.
            const member_setter& operator=(const any_json_value& v) const   // NOLINT(misc-unconventional-assign-operator)
            {
                owner_->held_->set(key_, *v.held_);
                return *this;
            }

        private:
            friend class any_json_value;
            member_setter(any_json_value& owner, std::string_view key) : owner_(&owner), key_(key) {}
            any_json_value* owner_;
            std::string key_;
        };
        /// \brief The member of that name, to assign to: `value["a"] = 1`.
        /// \param key The name.
        /// \return A setter for it.
        [[nodiscard]] member_setter operator[](std::string_view key) { return {*this, key}; }
        /// \brief Appends an element.
        /// \param v The element.
        void push_back(const any_json_value& v) { held_->append(*v.held_); }

        /// \brief An array's elements, one at a time, each a copy.
        class iterator {
        public:
            /// \brief The element here.
            /// \return A copy of it.
            [[nodiscard]] any_json_value operator*() const { return owner_->at(index_); }
            /// \brief Moves to the next element.
            /// \return This iterator.
            iterator& operator++() noexcept
            {
                ++index_;
                return *this;
            }
            /// \brief Whether two iterators are at the same element.
            /// \return Whether they are.
            [[nodiscard]] friend bool operator==(const iterator&, const iterator&) noexcept = default;

        private:
            friend class any_json_value;
            iterator(const any_json_value& owner, std::size_t index) noexcept : owner_(&owner), index_(index) {}
            const any_json_value* owner_;
            std::size_t index_;
        };
        /// \brief The first element of an array.
        /// \return An iterator; `end()` for anything but an array.
        [[nodiscard]] iterator begin() const { return {*this, 0}; }
        /// \brief One past the last element of an array.
        /// \return The end.
        [[nodiscard]] iterator end() const { return {*this, is_array() ? size() : 0}; }

        /// \brief The value as text.
        /// \return The JSON.
        [[nodiscard]] std::string dump() const { return held_->dump(); }

        /// \brief Equal values, whatever their models: compared by the reference model, so 1 equals 1.0 and the
        ///        order of an object's members does not matter.
        /// \param a One value.
        /// \param b The other.
        /// \return Whether they are equal.
        [[nodiscard]] friend bool operator==(const any_json_value& a, const any_json_value& b)
        {
            return basic_json_value::parse(a.dump()) == basic_json_value::parse(b.dump());
        }

    private:
        std::unique_ptr<json_value_interface> held_;
    };

    static_assert(json_value<any_json_value>, "snicholls::any_json_value models json_value");

} // namespace snicholls

#endif // snicholls_core_interfaces_json_hpp
