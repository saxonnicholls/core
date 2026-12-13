//
//  json_value.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `basic_json_value`: core's own JSON value, a model of `json_value` with no third-party header, whose
///        `dump()` is byte for byte what `nlohmann::ordered_json` writes.
/// \ingroup core
///
/// **Overview.** A small, plain JSON value: null, a boolean, a signed integer, an unsigned integer, a double, a
/// string, an array, or an object that keeps its members in the order they were written. It reads strict RFC 8259
/// and writes with `json_writer`. Its interface is the part of `nlohmann::json`'s that `concepts/json.hpp` names,
/// with the same spellings, so code moves between the two by changing a type.
///
/// \snippet json/json_value_demo.cpp value
///
/// It works during compilation: `static_assert(basic_json_value::parse(R"({"a":[1,2]})").at("a").size() == 2)`.
/// A value made during compilation cannot be kept for run time (its storage is the heap's, which does not outlive
/// the constant expression): compute with it there, or parse again at run time.
///
/// **Against nlohmann.** For the same text: the same kinds (an integer without a sign is unsigned; `-0` is the
/// integer 0; an integer too large for 64 bits is a double; a number too large for a double is refused); the same value for
/// every number; duplicate keys keep
/// the first position and the last value; and `dump()` gives the same bytes as `nlohmann::ordered_json`, and as
/// `nlohmann::json` once members are in sorted order. core-adapters tests the two against each other.
///
/// **Relationships.** `concepts/json.hpp`, `interfaces/json.hpp`, `json/json_writer.hpp`,
/// `interfaces/json_conformance.hpp`. Group: \ref core.
///
/// **Guarantees.** Strict: no comments, no trailing commas, no leading zeros, no control characters in strings, only
/// well-formed UTF-8, nothing after the value but white space. Nesting is read to `max_depth` levels. `parse`,
/// `try_parse`, `dump` and every accessor are `constexpr` where the standard library's string and vector are.
///
/// **Errors.** `try_parse` returns a `json_error` (why, and at which byte). `parse` throws `json_parse_error`.
/// `at`, and `get<T>` on the wrong kind, throw `json_access_error`.
///
/// **Performance.** A reference, written to be read: each value holds a string and two vectors, used or not. For
/// speed use the writer when writing, and nlohmann (core-adapters) for large documents.
///
/// **Tests and demos.** `tests/json/json_value_test.cpp`, `demos/json/json_value_demo.cpp`.
///
/// **Dependencies.** `concepts/json.hpp`, `json/json_writer.hpp`, `result.hpp`; `<charconv>`, `<cstdlib>`,
/// `<stdexcept>`, `<string>`, `<string_view>`, `<utility>`, `<vector>`.
///
/// **Known issues.** Reading and writing during compilation works with GCC and Clang; MSVC's constant evaluator
/// does not yet accept it (at run time MSVC is as the others). A number with a fraction or an exponent is converted exactly during compilation only when it
/// has at most 15 significant digits and a power of ten of at most 22 (otherwise `json_errc::needs_run_time`); at
/// run time every number is converted exactly. Two objects are equal when they have the same members in any order.
/// A value nested deeper than the stack allows can be built by hand, and then cannot be dumped or destroyed.
///
/// **Status.** New in 0.32.0.

#ifndef snicholls_core_json_json_value_hpp
#define snicholls_core_json_json_value_hpp

#include <snicholls/core/concepts/json.hpp>
#include <snicholls/core/json/json_writer.hpp>
#include <snicholls/core/result.hpp>

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace snicholls {

    /// \brief Thrown by `basic_json_value::parse` for text that is not JSON.
    /// \ingroup core
    class json_parse_error : public std::runtime_error {
    public:
        /// \brief An error for `error`.
        /// \param e Where and why.
        explicit json_parse_error(json_error e) : std::runtime_error("snicholls: the text is not JSON"), error(e) {}
        json_error error;   ///< Where and why.
    };

    /// \brief Thrown by `at` for a member or an element that is not there, and by `get<T>` on the wrong kind.
    /// \ingroup core
    class json_access_error : public std::out_of_range {
    public:
        /// \brief An error with a message.
        /// \param what What was asked for.
        explicit json_access_error(const char* what) : std::out_of_range(what) {}
    };

    /// \brief Core's JSON value. See the file description.
    /// \ingroup core
    class basic_json_value {
    public:
        /// \brief The elements of an array, or the values of an object's members in the order written.
        using array_type = std::vector<basic_json_value>;
        /// \brief How deep arrays and objects may nest in text that is read.
        static constexpr std::size_t max_depth = 256;

        /// \brief Null.
        constexpr basic_json_value() noexcept = default;
        /// \brief Null.
        constexpr basic_json_value(std::nullptr_t) noexcept {}   // NOLINT(google-explicit-constructor)
        /// \brief A boolean.
        /// \param v The value.
        constexpr basic_json_value(bool v) noexcept : kind_(json_kind::boolean), bits_(v ? 1 : 0) {}   // NOLINT
        /// \brief An integer: `integer` from a signed type, `unsigned_integer` from an unsigned one.
        /// \tparam I An integer type other than `bool`.
        /// \param v The value.
        template <std::integral I>
            requires(!std::same_as<I, bool>)
        constexpr basic_json_value(I v) noexcept   // NOLINT(google-explicit-constructor)
            : kind_(std::is_signed_v<I> ? json_kind::integer : json_kind::unsigned_integer),
              bits_(std::is_signed_v<I> ? static_cast<std::uint64_t>(static_cast<std::int64_t>(v)) : static_cast<std::uint64_t>(v))
        {
        }
        /// \brief A double.
        /// \tparam F A floating-point type.
        /// \param v The value.
        template <std::floating_point F>
        constexpr basic_json_value(F v) noexcept   // NOLINT(google-explicit-constructor)
            : kind_(json_kind::floating), bits_(std::bit_cast<std::uint64_t>(static_cast<double>(v)))
        {
        }
        /// \brief A string.
        /// \param v The text.
        constexpr basic_json_value(std::string v) : kind_(json_kind::string), text_(std::move(v)) {}   // NOLINT
        /// \brief A string.
        /// \param v The text.
        constexpr basic_json_value(std::string_view v) : kind_(json_kind::string), text_(v) {}   // NOLINT
        /// \brief A string.
        /// \param v The text, terminated.
        constexpr basic_json_value(const char* v) : kind_(json_kind::string), text_(v) {}   // NOLINT

        /// \brief An empty object.
        /// \return `{}`.
        [[nodiscard]] static constexpr basic_json_value object()
        {
            basic_json_value j;
            j.kind_ = json_kind::object;
            return j;
        }
        /// \brief An empty array.
        /// \return `[]`.
        [[nodiscard]] static constexpr basic_json_value array()
        {
            basic_json_value j;
            j.kind_ = json_kind::array;
            return j;
        }

        /// \brief What this is.
        /// \return The kind.
        [[nodiscard]] constexpr json_kind kind() const noexcept { return kind_; }
        /// \brief Whether this is null.
        /// \return `kind() == json_kind::null`.
        [[nodiscard]] constexpr bool is_null() const noexcept { return kind_ == json_kind::null; }
        /// \brief Whether this is a boolean.
        /// \return `kind() == json_kind::boolean`.
        [[nodiscard]] constexpr bool is_boolean() const noexcept { return kind_ == json_kind::boolean; }
        /// \brief Whether this is an integer, signed or unsigned.
        /// \return Whether it is.
        [[nodiscard]] constexpr bool is_number_integer() const noexcept
        {
            return kind_ == json_kind::integer || kind_ == json_kind::unsigned_integer;
        }
        /// \brief Whether this is an unsigned integer.
        /// \return `kind() == json_kind::unsigned_integer`.
        [[nodiscard]] constexpr bool is_number_unsigned() const noexcept { return kind_ == json_kind::unsigned_integer; }
        /// \brief Whether this is a double.
        /// \return `kind() == json_kind::floating`.
        [[nodiscard]] constexpr bool is_number_float() const noexcept { return kind_ == json_kind::floating; }
        /// \brief Whether this is any number.
        /// \return Whether it is.
        [[nodiscard]] constexpr bool is_number() const noexcept { return is_number_integer() || is_number_float(); }
        /// \brief Whether this is a string.
        /// \return `kind() == json_kind::string`.
        [[nodiscard]] constexpr bool is_string() const noexcept { return kind_ == json_kind::string; }
        /// \brief Whether this is an array.
        /// \return `kind() == json_kind::array`.
        [[nodiscard]] constexpr bool is_array() const noexcept { return kind_ == json_kind::array; }
        /// \brief Whether this is an object.
        /// \return `kind() == json_kind::object`.
        [[nodiscard]] constexpr bool is_object() const noexcept { return kind_ == json_kind::object; }

        /// \brief How many elements or members; 0 for null, 1 for any other single value (as nlohmann).
        /// \return The count.
        [[nodiscard]] constexpr std::size_t size() const noexcept
        {
            return is_array() || is_object() ? elements_.size() : is_null() ? 0 : 1;
        }
        /// \brief Whether this is an object with a member of that name.
        /// \param key The name.
        /// \return Whether there is one.
        [[nodiscard]] constexpr bool contains(std::string_view key) const noexcept { return find(key) != nullptr; }

        /// \brief The member of that name.
        /// \param key The name.
        /// \return The member's value.
        /// \throws json_access_error when this is not an object or has no such member.
        [[nodiscard]] constexpr const basic_json_value& at(std::string_view key) const
        {
            const basic_json_value* v = find(key);
            if (v == nullptr)
                throw json_access_error("snicholls::basic_json_value::at: no such member");
            return *v;
        }
        /// \copydoc at(std::string_view) const
        [[nodiscard]] constexpr basic_json_value& at(std::string_view key)
        {
            return const_cast<basic_json_value&>(std::as_const(*this).at(key));
        }
        /// \brief The element at that place.
        /// \tparam I An integer type.
        /// \param index The place, from 0.
        /// \return The element.
        /// \throws json_access_error when this is not an array or is shorter.
        template <std::integral I>
        [[nodiscard]] constexpr const basic_json_value& at(I index) const
        {
            if (!is_array() || static_cast<std::size_t>(index) >= elements_.size())
                throw json_access_error("snicholls::basic_json_value::at: no such element");
            return elements_[static_cast<std::size_t>(index)];
        }
        /// \copydoc at(I) const
        template <std::integral I>
        [[nodiscard]] constexpr basic_json_value& at(I index)
        {
            return const_cast<basic_json_value&>(std::as_const(*this).at(index));
        }

        /// \brief The member of that name, made (as null) if it is not there. Null becomes an object first.
        /// \param key The name.
        /// \return The member's value, to read or assign.
        /// \throws json_access_error when this is neither null nor an object.
        constexpr basic_json_value& operator[](std::string_view key);
        /// \brief Appends to an array. Null becomes an array first.
        /// \param v The element.
        /// \throws json_access_error when this is neither null nor an array.
        constexpr void push_back(basic_json_value v)
        {
            if (is_null())
                kind_ = json_kind::array;
            if (!is_array())
                throw json_access_error("snicholls::basic_json_value::push_back: not an array");
            elements_.push_back(std::move(v));
        }

        /// \brief The value as a C++ type: `bool`, an integer type, a floating-point type, or `std::string`.
        /// \tparam T The type.
        /// \return The value: a `bool` from a boolean, an integer from an integer that fits, a floating-point
        ///         number from any number, a string from a string.
        /// \throws json_access_error when the kind does not match, or an integer does not fit.
        template <typename T>
        [[nodiscard]] constexpr T get() const
        {
            if constexpr (std::same_as<T, bool>) {
                if (is_boolean())
                    return bits_ != 0;
            } else if constexpr (std::integral<T>) {
                if (kind_ == json_kind::unsigned_integer && bits_ <= static_cast<std::uint64_t>(std::numeric_limits<T>::max()))
                    return static_cast<T>(bits_);
                if (kind_ == json_kind::integer) {
                    const auto v = static_cast<std::int64_t>(bits_);
                    if (std::is_signed_v<T> ? (v >= static_cast<std::int64_t>(std::numeric_limits<T>::min()) &&
                                               v <= static_cast<std::int64_t>(std::numeric_limits<T>::max()))
                                            : (v >= 0 && static_cast<std::uint64_t>(v) <= static_cast<std::uint64_t>(std::numeric_limits<T>::max())))
                        return static_cast<T>(v);
                }
            } else if constexpr (std::floating_point<T>) {
                if (is_number())
                    return static_cast<T>(as_double());
            } else if constexpr (std::same_as<T, std::string>) {
                if (is_string())
                    return text_;
            } else {
                static_assert(sizeof(T) == 0, "snicholls::basic_json_value::get<T>: T is bool, an integer, a floating-point type or std::string");
            }
            throw json_access_error("snicholls::basic_json_value::get: the value is not of that kind, or does not fit");
        }

        /// \brief The elements of an array, or the values of an object's members in the order written.
        /// \return The first; `end()` for a value that is neither.
        [[nodiscard]] constexpr const basic_json_value* begin() const noexcept { return elements_.data(); }
        /// \brief One past the last element or member.
        /// \return The end.
        [[nodiscard]] constexpr const basic_json_value* end() const noexcept { return elements_.data() + elements_.size(); }
        /// \brief The names of an object's members, in the order written: `keys()[i]` names the i-th value of
        ///        `begin()`.
        /// \return The names; empty for anything but an object.
        [[nodiscard]] constexpr const std::vector<std::string>& keys() const noexcept { return keys_; }

        /// \brief Reads strict RFC 8259 JSON.
        /// \param text The text, UTF-8, with or without a byte order mark.
        /// \return The value, or where and why the text is not JSON.
        [[nodiscard]] static constexpr result<basic_json_value, json_error> try_parse(std::string_view text);
        /// \brief Reads strict RFC 8259 JSON.
        /// \param text The text.
        /// \return The value.
        /// \throws json_parse_error when the text is not JSON.
        [[nodiscard]] static constexpr basic_json_value parse(std::string_view text);

        /// \brief Writes the value with no white space, in the bytes `nlohmann::ordered_json::dump()` writes.
        /// \return The text.
        [[nodiscard]] constexpr std::string dump() const
        {
            std::string out;
            json_writer w(out);
            write(w);
            return out;
        }
        /// \brief Writes the value into a writer: as one value of a larger document.
        /// \param w The writer.
        constexpr void write(json_writer& w) const;

        /// \brief Equal values: numbers by their value whatever their kind (1 equals 1.0), objects by their members
        ///        in any order.
        /// \param a One value.
        /// \param b The other.
        /// \return Whether they are equal.
        [[nodiscard]] friend constexpr bool operator==(const basic_json_value& a, const basic_json_value& b) noexcept
        {
            return a.equals(b);
        }

    private:
        [[nodiscard]] constexpr double as_double() const noexcept
        {
            return kind_ == json_kind::floating  ? std::bit_cast<double>(bits_)
                   : kind_ == json_kind::integer ? static_cast<double>(static_cast<std::int64_t>(bits_))
                                                 : static_cast<double>(bits_);
        }
        [[nodiscard]] constexpr const basic_json_value* find(std::string_view key) const noexcept;
        [[nodiscard]] constexpr bool equals(const basic_json_value& b) const noexcept;

        struct reader;

        json_kind kind_ = json_kind::null;
        std::uint64_t bits_ = 0;     // a boolean, an integer, or a double's bits
        std::string text_;
        array_type elements_;                // an array's elements, or an object's values
        std::vector<std::string> keys_;      // an object's names, beside its values
    };

    constexpr const basic_json_value* basic_json_value::find(std::string_view key) const noexcept
    {
        if (is_object())
            for (std::size_t i = 0; i != keys_.size(); ++i)
                if (keys_[i] == key)
                    return &elements_[i];
        return nullptr;
    }

    constexpr basic_json_value& basic_json_value::operator[](std::string_view key)
    {
        if (is_null())
            kind_ = json_kind::object;
        if (!is_object())
            throw json_access_error("snicholls::basic_json_value::operator[]: not an object");
        for (std::size_t i = 0; i != keys_.size(); ++i)
            if (keys_[i] == key)
                return elements_[i];
        keys_.emplace_back(key);
        elements_.emplace_back();
        return elements_.back();
    }

    constexpr bool basic_json_value::equals(const basic_json_value& b) const noexcept
    {
        if (is_number() && b.is_number()) {
            if (is_number_integer() && b.is_number_integer()) {
                const bool negative = kind_ == json_kind::integer && static_cast<std::int64_t>(bits_) < 0;
                const bool b_negative = b.kind_ == json_kind::integer && static_cast<std::int64_t>(b.bits_) < 0;
                return negative == b_negative && bits_ == b.bits_;
            }
            return as_double() == b.as_double();
        }
        if (kind_ != b.kind_)
            return false;
        switch (kind_) {
        case json_kind::null: return true;
        case json_kind::boolean: return bits_ == b.bits_;
        case json_kind::string: return text_ == b.text_;
        case json_kind::array:
            if (elements_.size() != b.elements_.size())
                return false;
            for (std::size_t i = 0; i != elements_.size(); ++i)
                if (!elements_[i].equals(b.elements_[i]))
                    return false;
            return true;
        default:
            if (keys_.size() != b.keys_.size())
                return false;
            for (std::size_t i = 0; i != keys_.size(); ++i) {
                const basic_json_value* other = b.find(keys_[i]);
                if (other == nullptr || !elements_[i].equals(*other))
                    return false;
            }
            return true;
        }
    }

    constexpr void basic_json_value::write(json_writer& w) const
    {
        switch (kind_) {
        case json_kind::null: w.null(); break;
        case json_kind::boolean: w.boolean(bits_ != 0); break;
        case json_kind::integer: w.integer(static_cast<std::int64_t>(bits_)); break;
        case json_kind::unsigned_integer: w.unsigned_integer(bits_); break;
        case json_kind::floating: w.number(std::bit_cast<double>(bits_)); break;
        case json_kind::string: w.string(text_); break;
        case json_kind::array:
            w.begin_array();
            for (const basic_json_value& e : elements_)
                e.write(w);
            w.end_array();
            break;
        case json_kind::object:
            w.begin_object();
            for (std::size_t i = 0; i != keys_.size(); ++i) {
                w.key(keys_[i]);
                elements_[i].write(w);
            }
            w.end_object();
            break;
        }
    }

    /// \cond
    struct basic_json_value::reader {
        std::string_view text;
        std::size_t at = 0;
        json_error error{};
        bool failed = false;

        constexpr bool fail(json_errc code, std::size_t where)
        {
            if (!failed)
                error = {code, where};
            failed = true;
            return false;
        }
        constexpr void skip_space() noexcept
        {
            while (at != text.size() && (text[at] == ' ' || text[at] == '\t' || text[at] == '\n' || text[at] == '\r'))
                ++at;
        }
        constexpr bool literal(std::string_view word)
        {
            if (text.substr(at, word.size()) != word)
                return fail(at + word.size() > text.size() ? json_errc::unexpected_end : json_errc::unexpected_character, at);
            at += word.size();
            return true;
        }
        static constexpr int hex(char c) noexcept
        {
            return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
        }
        constexpr bool four_hex(unsigned& out)
        {
            if (at + 4 > text.size())
                return fail(json_errc::unexpected_end, text.size());
            out = 0;
            for (int i = 0; i != 4; ++i) {
                const int d = hex(text[at + static_cast<std::size_t>(i)]);
                if (d < 0)
                    return fail(json_errc::invalid_unicode, at);
                out = out * 16 + static_cast<unsigned>(d);
            }
            at += 4;
            return true;
        }
        static constexpr void utf8(std::string& out, unsigned cp)
        {
            if (cp < 0x80) {
                out.push_back(static_cast<char>(cp));
            } else if (cp < 0x800) {
                out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else if (cp < 0x10000) {
                out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
                out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
        }
        // One well-formed UTF-8 sequence that is not ASCII, copied; false if the bytes are not one
        constexpr bool multibyte(std::string& out)
        {
            const auto b = [&](std::size_t i) { return at + i < text.size() ? static_cast<unsigned char>(text[at + i]) : 0u; };
            const unsigned c = b(0);
            const auto cont = [&](std::size_t i, unsigned lo = 0x80, unsigned hi = 0xBF) { return b(i) >= lo && b(i) <= hi; };
            std::size_t n = 0;
            if (c >= 0xC2 && c <= 0xDF && cont(1))
                n = 2;
            else if (c == 0xE0 && cont(1, 0xA0) && cont(2))
                n = 3;
            else if (((c >= 0xE1 && c <= 0xEC) || c == 0xEE || c == 0xEF) && cont(1) && cont(2))
                n = 3;
            else if (c == 0xED && cont(1, 0x80, 0x9F) && cont(2))
                n = 3;
            else if (c == 0xF0 && cont(1, 0x90) && cont(2) && cont(3))
                n = 4;
            else if (c >= 0xF1 && c <= 0xF3 && cont(1) && cont(2) && cont(3))
                n = 4;
            else if (c == 0xF4 && cont(1, 0x80, 0x8F) && cont(2) && cont(3))
                n = 4;
            if (n == 0)
                return fail(json_errc::invalid_utf8, at);
            out.append(text.substr(at, n));
            at += n;
            return true;
        }
        constexpr bool string(std::string& out)
        {
            ++at;                                                // the opening quote
            for (;;) {
                if (at == text.size())
                    return fail(json_errc::unexpected_end, at);
                const auto c = static_cast<unsigned char>(text[at]);
                if (c == '"') {
                    ++at;
                    return true;
                }
                if (c < 0x20)
                    return fail(json_errc::invalid_string, at);
                if (c >= 0x80) {
                    if (!multibyte(out))
                        return false;
                    continue;
                }
                if (c != '\\') {
                    out.push_back(static_cast<char>(c));
                    ++at;
                    continue;
                }
                if (++at == text.size())
                    return fail(json_errc::unexpected_end, at);
                const char e = text[at++];
                switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    unsigned cp = 0;
                    if (!four_hex(cp))
                        return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {          // a high surrogate: its pair must follow
                        unsigned low = 0;
                        if (text.substr(at, 2) != "\\u")
                            return fail(json_errc::invalid_unicode, at);
                        at += 2;
                        if (!four_hex(low))
                            return false;
                        if (low < 0xDC00 || low > 0xDFFF)
                            return fail(json_errc::invalid_unicode, at - 4);
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        return fail(json_errc::invalid_unicode, at - 4);
                    }
                    utf8(out, cp);
                    break;
                }
                default: return fail(json_errc::invalid_escape, at - 1);
                }
            }
        }
        // A number with a fraction or an exponent, or an integer too large for 64 bits
        constexpr bool floating(std::string_view number, std::size_t start, basic_json_value& out)
        {
            if (std::is_constant_evaluated()) {
                // exact when the digits fit a double's mantissa and the power of ten is itself exact
                std::uint64_t mantissa = 0;
                int digits = 0, exponent = 0;
                std::size_t i = number[0] == '-' ? 1 : 0;
                bool point = false;
                for (; i != number.size() && number[i] != 'e' && number[i] != 'E'; ++i) {
                    if (number[i] == '.') {
                        point = true;
                        continue;
                    }
                    if (mantissa != 0 || number[i] != '0')
                        ++digits;
                    if (digits > 15)
                        return fail(json_errc::needs_run_time, start);
                    mantissa = mantissa * 10 + static_cast<std::uint64_t>(number[i] - '0');
                    exponent -= point ? 1 : 0;
                }
                if (i != number.size()) {
                    ++i;
                    const bool negative = number[i] == '-';
                    if (number[i] == '-' || number[i] == '+')
                        ++i;
                    int e = 0;
                    for (; i != number.size(); ++i)
                        e = e > 1000 ? e : e * 10 + (number[i] - '0');
                    exponent += negative ? -e : e;
                }
                if (exponent < -22 || exponent > 22)
                    return fail(mantissa == 0 ? json_errc::needs_run_time : json_errc::needs_run_time, start);
                double value = static_cast<double>(mantissa), scale = 1;
                for (int k = 0; k != (exponent < 0 ? -exponent : exponent); ++k)
                    scale *= 10;
                value = exponent < 0 ? value / scale : value * scale;
                out = basic_json_value(number[0] == '-' ? -value : value);
                return true;
            }
            double value = 0;
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
            const std::from_chars_result r = std::from_chars(number.data(), number.data() + number.size(), value);
            if (r.ec == std::errc::result_out_of_range)           // nlohmann (strtod) gives an infinity, or zero
                value = std::strtod(std::string(number).c_str(), nullptr);
#else
            value = std::strtod(std::string(number).c_str(), nullptr);
#endif
            if (((std::bit_cast<std::uint64_t>(value) >> 52u) & 0x7FFu) == 0x7FFu)
                return fail(json_errc::invalid_number, start);       // too large for a double: refused, as nlohmann
            out = basic_json_value(value);
            return true;
        }
        constexpr bool number(basic_json_value& out)
        {
            const std::size_t start = at;
            const bool negative = text[at] == '-';
            if (negative)
                ++at;
            if (at == text.size())
                return fail(json_errc::unexpected_end, at);
            if (text[at] == '0') {
                ++at;
            } else if (text[at] >= '1' && text[at] <= '9') {
                while (at != text.size() && text[at] >= '0' && text[at] <= '9')
                    ++at;
            } else {
                return fail(json_errc::invalid_number, at);
            }
            bool integer = true;
            if (at != text.size() && text[at] == '.') {
                integer = false;
                ++at;
                if (at == text.size() || text[at] < '0' || text[at] > '9')
                    return fail(at == text.size() ? json_errc::unexpected_end : json_errc::invalid_number, at);
                while (at != text.size() && text[at] >= '0' && text[at] <= '9')
                    ++at;
            }
            if (at != text.size() && (text[at] == 'e' || text[at] == 'E')) {
                integer = false;
                ++at;
                if (at != text.size() && (text[at] == '+' || text[at] == '-'))
                    ++at;
                if (at == text.size() || text[at] < '0' || text[at] > '9')
                    return fail(at == text.size() ? json_errc::unexpected_end : json_errc::invalid_number, at);
                while (at != text.size() && text[at] >= '0' && text[at] <= '9')
                    ++at;
            }
            const std::string_view number = text.substr(start, at - start);
            if (integer) {
                // as nlohmann: unsigned when not negative, signed when negative, a double when neither fits
                std::uint64_t magnitude = 0;
                bool fits = true;
                for (const char c : number.substr(negative ? 1 : 0)) {
                    const auto d = static_cast<std::uint64_t>(c - '0');
                    if (magnitude > (std::numeric_limits<std::uint64_t>::max() - d) / 10) {
                        fits = false;
                        break;
                    }
                    magnitude = magnitude * 10 + d;
                }
                if (fits && !negative) {
                    out = basic_json_value(magnitude);
                    return true;
                }
                if (fits && magnitude <= std::uint64_t{1} << 63) {
                    out = basic_json_value(static_cast<std::int64_t>(std::uint64_t{0} - magnitude));
                    return true;
                }
            }
            return floating(number, start, out);
        }
        constexpr bool value(basic_json_value& out, std::size_t depth)
        {
            skip_space();
            if (at == text.size())
                return fail(json_errc::unexpected_end, at);
            const char c = text[at];
            if (c == '{' || c == '[') {
                if (depth == max_depth)
                    return fail(json_errc::depth_exceeded, at);
                ++at;
                out = c == '{' ? object() : array();
                const char close = c == '{' ? '}' : ']';
                skip_space();
                if (at != text.size() && text[at] == close) {
                    ++at;
                    return true;
                }
                for (;;) {
                    basic_json_value element;
                    if (c == '{') {
                        skip_space();
                        if (at == text.size())
                            return fail(json_errc::unexpected_end, at);
                        if (text[at] != '"')
                            return fail(json_errc::unexpected_character, at);
                        std::string key;
                        if (!string(key))
                            return false;
                        skip_space();
                        if (at == text.size())
                            return fail(json_errc::unexpected_end, at);
                        if (text[at] != ':')
                            return fail(json_errc::unexpected_character, at);
                        ++at;
                        if (!value(element, depth + 1))
                            return false;
                        out[key] = std::move(element);           // a name seen before: its first place, this value
                    } else {
                        if (!value(element, depth + 1))
                            return false;
                        out.elements_.push_back(std::move(element));
                    }
                    skip_space();
                    if (at == text.size())
                        return fail(json_errc::unexpected_end, at);
                    if (text[at] == close) {
                        ++at;
                        return true;
                    }
                    if (text[at] != ',')
                        return fail(json_errc::unexpected_character, at);
                    ++at;
                }
            }
            if (c == '"') {
                std::string s;
                if (!string(s))
                    return false;
                out = basic_json_value(std::move(s));
                return true;
            }
            if (c == 't') {
                out = basic_json_value(true);
                return literal("true");
            }
            if (c == 'f') {
                out = basic_json_value(false);
                return literal("false");
            }
            if (c == 'n') {
                out = basic_json_value();
                return literal("null");
            }
            if (c == '-' || (c >= '0' && c <= '9'))
                return number(out);
            return fail(json_errc::unexpected_character, at);
        }
    };
    /// \endcond

    constexpr result<basic_json_value, json_error> basic_json_value::try_parse(std::string_view text)
    {
        reader r{text};
        if (text.substr(0, 3) == "\xEF\xBB\xBF")
            r.at = 3;
        basic_json_value out;
        if (r.value(out, 0)) {
            r.skip_space();
            if (r.at != text.size())
                r.fail(json_errc::trailing_characters, r.at);
        }
        if (r.failed)
            return err(r.error);
        return ok(std::move(out));
    }

    constexpr basic_json_value basic_json_value::parse(std::string_view text)
    {
        auto r = try_parse(text);
        if (r.is_err())
            throw json_parse_error(r.unwrap_err_unchecked());
        return std::move(r).unwrap_unchecked();
    }

    static_assert(json_value<basic_json_value>, "snicholls::basic_json_value models json_value");

} // namespace snicholls

#endif // snicholls_core_json_json_value_hpp
