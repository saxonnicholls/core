//
//  json_writer.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `json_writer`: JSON written straight into a string, with no tree; and the number and string forms every
///        JSON in the family writes (`json_double`, `json_escape`).
/// \ingroup core
///
/// **Overview.** Most JSON a program sends is written once and never looked at again: a record, a reply, a line of a
/// log. Building a tree of values to print it is work thrown away. `json_writer` appends to a `std::string` as it is
/// told, and keeps only one bit of state (whether a comma is due), so it allocates nothing of its own and nests to
/// any depth.
///
/// \snippet json/json_writer_demo.cpp writer
///
/// **The forms.** The bytes are the ones `nlohmann::json::dump()` writes, so text from this writer and text from
/// nlohmann can be compared, hashed and signed as one:
///
/// - no white space; members and elements separated by a comma, a key from its value by a colon;
/// - strings: `"` and `\` escaped, `\b \f \n \r \t`, every other control below U+0020 as `\u00xx` in lower case, and
///   every other byte as it is (UTF-8 passes through);
/// - integers in decimal; a `bool` as `true` or `false`;
/// - doubles by Grisu2 (Loitsch, 2010), the shortest digits that read back as the same double in all but a few
///   values in a million, in nlohmann's layout: `1.0`, `0.001`, `1e+20`, `1.5e-07`, `-0.0`; a NaN or an infinity
///   as `null`.
///
/// **Relationships.** `json/json_value.hpp` (a tree, whose `dump()` is this writer), `concepts/json.hpp`,
/// `strings/escape.hpp` (the checked `json_string` escaper, for text that must be valid UTF-8). Group: \ref core.
///
/// **Guarantees.** `json_double` and `json_escape` are `constexpr` and allocate nothing. The writer is `constexpr`
/// where `std::string` is. A writer used correctly (a key before each value in an object, each `begin` ended)
/// writes valid JSON; it does not check that it is used correctly.
///
/// **Errors.** None: `std::bad_alloc` from the string only.
///
/// **Performance.** One pass, no allocation beyond the string's growth. Measured in
/// `benchmarks/json/json_writer_benchmark.cpp`.
///
/// **Tests and demos.** `tests/json/json_writer_test.cpp`, `demos/json/json_writer_demo.cpp`.
///
/// **Dependencies.** `<array>`, `<bit>`, `<concepts>`, `<cstddef>`, `<cstdint>`, `<limits>`, `<string>`,
/// `<string_view>`, `<type_traits>`.
///
/// **Known issues.** Strings are not checked to be UTF-8 (nlohmann refuses invalid UTF-8; use `strings/escape.hpp`
/// where the text is not trusted). No pretty printing.
///
/// **Status.** New in 0.32.0.

#ifndef snicholls_core_json_json_writer_hpp
#define snicholls_core_json_json_writer_hpp

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>

namespace snicholls {

    namespace detail::json_number {

        // Grisu2 (Florian Loitsch, "Printing Floating-Point Numbers Quickly and Accurately with Integers", 2010), with
        // the same boundaries, cached powers and rounding as nlohmann::json's, so the digits are the same.
        struct diyfp {
            std::uint64_t f = 0;
            int e = 0;
        };
        constexpr diyfp multiply(diyfp x, diyfp y) noexcept
        {
            const std::uint64_t u_lo = x.f & 0xFFFFFFFFu, u_hi = x.f >> 32u, v_lo = y.f & 0xFFFFFFFFu, v_hi = y.f >> 32u;
            const std::uint64_t p0 = u_lo * v_lo, p1 = u_lo * v_hi, p2 = u_hi * v_lo, p3 = u_hi * v_hi;
            std::uint64_t q = (p0 >> 32u) + (p1 & 0xFFFFFFFFu) + (p2 & 0xFFFFFFFFu);
            q += std::uint64_t{1} << 31u;                       // round, ties up
            return {p3 + (p2 >> 32u) + (p1 >> 32u) + (q >> 32u), x.e + y.e + 64};
        }
        constexpr diyfp normalize(diyfp x) noexcept
        {
            while ((x.f >> 63u) == 0) {
                x.f <<= 1u;
                --x.e;
            }
            return x;
        }
        struct cached_power {
            std::uint64_t f;
            int e;
            int k;
        };
        // c = f * 2^e, close to 10^k, for k = -300, -292, ... 324
        inline constexpr std::array<cached_power, 79> cached_powers = {{
            {0xAB70FE17C79AC6CA, -1060, -300}, {0xFF77B1FCBEBCDC4F, -1034, -292}, {0xBE5691EF416BD60C, -1007, -284},
            {0x8DD01FAD907FFC3C, -980, -276},  {0xD3515C2831559A83, -954, -268},  {0x9D71AC8FADA6C9B5, -927, -260},
            {0xEA9C227723EE8BCB, -901, -252},  {0xAECC49914078536D, -874, -244},  {0x823C12795DB6CE57, -847, -236},
            {0xC21094364DFB5637, -821, -228},  {0x9096EA6F3848984F, -794, -220},  {0xD77485CB25823AC7, -768, -212},
            {0xA086CFCD97BF97F4, -741, -204},  {0xEF340A98172AACE5, -715, -196},  {0xB23867FB2A35B28E, -688, -188},
            {0x84C8D4DFD2C63F3B, -661, -180},  {0xC5DD44271AD3CDBA, -635, -172},  {0x936B9FCEBB25C996, -608, -164},
            {0xDBAC6C247D62A584, -582, -156},  {0xA3AB66580D5FDAF6, -555, -148},  {0xF3E2F893DEC3F126, -529, -140},
            {0xB5B5ADA8AAFF80B8, -502, -132},  {0x87625F056C7C4A8B, -475, -124},  {0xC9BCFF6034C13053, -449, -116},
            {0x964E858C91BA2655, -422, -108},  {0xDFF9772470297EBD, -396, -100},  {0xA6DFBD9FB8E5B88F, -369, -92},
            {0xF8A95FCF88747D94, -343, -84},   {0xB94470938FA89BCF, -316, -76},   {0x8A08F0F8BF0F156B, -289, -68},
            {0xCDB02555653131B6, -263, -60},   {0x993FE2C6D07B7FAC, -236, -52},   {0xE45C10C42A2B3B06, -210, -44},
            {0xAA242499697392D3, -183, -36},   {0xFD87B5F28300CA0E, -157, -28},   {0xBCE5086492111AEB, -130, -20},
            {0x8CBCCC096F5088CC, -103, -12},   {0xD1B71758E219652C, -77, -4},     {0x9C40000000000000, -50, 4},
            {0xE8D4A51000000000, -24, 12},     {0xAD78EBC5AC620000, 3, 20},       {0x813F3978F8940984, 30, 28},
            {0xC097CE7BC90715B3, 56, 36},      {0x8F7E32CE7BEA5C70, 83, 44},      {0xD5D238A4ABE98068, 109, 52},
            {0x9F4F2726179A2245, 136, 60},     {0xED63A231D4C4FB27, 162, 68},     {0xB0DE65388CC8ADA8, 189, 76},
            {0x83C7088E1AAB65DB, 216, 84},     {0xC45D1DF942711D9A, 242, 92},     {0x924D692CA61BE758, 269, 100},
            {0xDA01EE641A708DEA, 295, 108},    {0xA26DA3999AEF774A, 322, 116},    {0xF209787BB47D6B85, 348, 124},
            {0xB454E4A179DD1877, 375, 132},    {0x865B86925B9BC5C2, 402, 140},    {0xC83553C5C8965D3D, 428, 148},
            {0x952AB45CFA97A0B3, 455, 156},    {0xDE469FBD99A05FE3, 481, 164},    {0xA59BC234DB398C25, 508, 172},
            {0xF6C69A72A3989F5C, 534, 180},    {0xB7DCBF5354E9BECE, 561, 188},    {0x88FCF317F22241E2, 588, 196},
            {0xCC20CE9BD35C78A5, 614, 204},    {0x98165AF37B2153DF, 641, 212},    {0xE2A0B5DC971F303A, 667, 220},
            {0xA8D9D1535CE3B396, 694, 228},    {0xFB9B7CD9A4A7443C, 720, 236},    {0xBB764C4CA7A44410, 747, 244},
            {0x8BAB8EEFB6409C1A, 774, 252},    {0xD01FEF10A657842C, 800, 260},    {0x9B10A4E5E9913129, 827, 268},
            {0xE7109BFBA19C0C9D, 853, 276},    {0xAC2820D9623BF429, 880, 284},    {0x80444B5E7AA7CF85, 907, 292},
            {0xBF21E44003ACDD2D, 933, 300},    {0x8E679C2F5E44FF8F, 960, 308},    {0xD433179D9C8CB841, 986, 316},
            {0x9E19DB92B4E31BA9, 1013, 324},
        }};
        constexpr cached_power cached_power_for(int e) noexcept
        {
            const int f = -60 - e - 1;
            const int k = ((f * 78913) / (1 << 18)) + static_cast<int>(f > 0);
            return cached_powers[static_cast<std::size_t>((300 + k + 7) / 8)];
        }
        constexpr void round_last(char* buf, int len, std::uint64_t dist, std::uint64_t delta, std::uint64_t rest,
                                  std::uint64_t ten_k) noexcept
        {
            while (rest < dist && delta - rest >= ten_k && (rest + ten_k < dist || dist - rest > rest + ten_k - dist)) {
                --buf[len - 1];
                rest += ten_k;
            }
        }
        // The digits of v, and the power of ten they are multiplied by. v is finite and greater than zero.
        constexpr void digits_of(double value, char* buf, int& len, int& decimal_exponent) noexcept
        {
            constexpr int precision = 53, bias = 1023 + 52, min_exp = 1 - bias;
            constexpr std::uint64_t hidden = std::uint64_t{1} << 52u;
            const std::uint64_t bits = std::bit_cast<std::uint64_t>(value);
            const std::uint64_t E = bits >> (precision - 1), F = bits & (hidden - 1);
            const diyfp v = E == 0 ? diyfp{F, min_exp} : diyfp{F + hidden, static_cast<int>(E) - bias};
            const bool lower_is_closer = F == 0 && E > 1;
            const diyfp m_plus{(2 * v.f) + 1, v.e - 1};
            const diyfp m_minus = lower_is_closer ? diyfp{(4 * v.f) - 1, v.e - 2} : diyfp{(2 * v.f) - 1, v.e - 1};
            const diyfp w_plus = normalize(m_plus);
            const diyfp w_minus{m_minus.f << (m_minus.e - w_plus.e), w_plus.e};

            const cached_power cached = cached_power_for(w_plus.e);
            const diyfp c{cached.f, cached.e};
            const diyfp w = multiply(normalize(v), c);
            const diyfp scaled_minus = multiply(w_minus, c), scaled_plus = multiply(w_plus, c);
            const diyfp M_minus{scaled_minus.f + 1, scaled_minus.e}, M_plus{scaled_plus.f - 1, scaled_plus.e};
            decimal_exponent = -cached.k;

            std::uint64_t delta = M_plus.f - M_minus.f, dist = M_plus.f - w.f;
            const int shift = -M_plus.e;
            const std::uint64_t one = std::uint64_t{1} << shift;
            auto p1 = static_cast<std::uint32_t>(M_plus.f >> shift);
            std::uint64_t p2 = M_plus.f & (one - 1);
            std::uint32_t tens = 1;
            int n = 1;
            while (n < 10 && p1 >= tens * std::uint64_t{10}) {
                tens *= 10;
                ++n;
            }
            while (n > 0) {
                const std::uint32_t d = p1 / tens;
                p1 %= tens;
                buf[len++] = static_cast<char>('0' + d);
                --n;
                const std::uint64_t rest = (std::uint64_t{p1} << shift) + p2;
                if (rest <= delta) {
                    decimal_exponent += n;
                    round_last(buf, len, dist, delta, rest, std::uint64_t{tens} << shift);
                    return;
                }
                tens /= 10;
            }
            int m = 0;
            for (;;) {
                p2 *= 10;
                const std::uint64_t d = p2 >> shift;
                p2 &= one - 1;
                buf[len++] = static_cast<char>('0' + d);
                ++m;
                delta *= 10;
                dist *= 10;
                if (p2 <= delta)
                    break;
            }
            decimal_exponent -= m;
            round_last(buf, len, dist, delta, p2, one);
        }

    } // namespace detail::json_number

    /// \brief A double as JSON writes it, in a buffer of its own: `view()` is the text.
    /// \ingroup core
    struct json_double_text {
        std::array<char, 32> chars{};   ///< The characters; not terminated.
        std::size_t size = 0;           ///< How many of them.

        /// \brief The text.
        /// \return A view of the characters, good while this object is.
        [[nodiscard]] constexpr std::string_view view() const noexcept { return {chars.data(), size}; }
    };

    /// \brief A double as JSON, in the bytes `nlohmann::json` writes: `1.0`, `0.001`, `1e+20`, `-0.0`.
    /// \ingroup core
    /// \param value The value.
    /// \return Its text: digits by Grisu2, fixed notation from 1e-4 up to (not including) 1e15, an exponent of at least two digits
    ///         outside that; `null` for a NaN or an infinity, which JSON cannot write.
    [[nodiscard]] constexpr json_double_text json_double(double value) noexcept
    {
        json_double_text out;
        char* const buf = out.chars.data();
        const std::uint64_t bits = std::bit_cast<std::uint64_t>(value);
        if (((bits >> 52u) & 0x7FFu) == 0x7FFu) {                // a NaN or an infinity
            out.chars[0] = 'n', out.chars[1] = 'u', out.chars[2] = 'l', out.chars[3] = 'l';
            out.size = 4;
            return out;
        }
        std::size_t at = 0;
        if ((bits >> 63u) != 0) {
            buf[at++] = '-';
            value = -value;
        }
        if ((bits << 1u) == 0) {                                 // zero, of either sign
            buf[at++] = '0', buf[at++] = '.', buf[at++] = '0';
            out.size = at;
            return out;
        }
        char digits[20] = {};
        int k = 0, decimal_exponent = 0;
        detail::json_number::digits_of(value, digits, k, decimal_exponent);
        const int n = k + decimal_exponent;                      // where the decimal point is
        constexpr int min_exp = -4, max_exp = std::numeric_limits<double>::digits10;
        if (k <= n && n <= max_exp) {                            // 12300.0
            for (int i = 0; i != n; ++i)
                buf[at++] = i < k ? digits[i] : '0';
            buf[at++] = '.', buf[at++] = '0';
        } else if (0 < n && n <= max_exp) {                      // 12.34
            for (int i = 0; i != k; ++i) {
                if (i == n)
                    buf[at++] = '.';
                buf[at++] = digits[i];
            }
        } else if (min_exp < n && n <= 0) {                      // 0.001234
            buf[at++] = '0', buf[at++] = '.';
            for (int i = 0; i != -n; ++i)
                buf[at++] = '0';
            for (int i = 0; i != k; ++i)
                buf[at++] = digits[i];
        } else {                                                 // 1.234e+20
            buf[at++] = digits[0];
            if (k != 1) {
                buf[at++] = '.';
                for (int i = 1; i != k; ++i)
                    buf[at++] = digits[i];
            }
            buf[at++] = 'e';
            int e = n - 1;
            buf[at++] = e < 0 ? '-' : '+';
            if (e < 0)
                e = -e;
            if (e >= 100)
                buf[at++] = static_cast<char>('0' + e / 100);
            buf[at++] = static_cast<char>('0' + (e / 10) % 10);
            buf[at++] = static_cast<char>('0' + e % 10);
        }
        out.size = at;
        return out;
    }

    /// \brief Appends `text` as the body of a JSON string (without the quotes around it).
    /// \ingroup core
    /// \param out  The string to append to.
    /// \param text The text; not checked to be UTF-8.
    constexpr void json_escape(std::string& out, std::string_view text)
    {
        constexpr char hex_digits[] = "0123456789abcdef";
        std::size_t clean = 0;                                   // the run of bytes that need nothing
        for (std::size_t i = 0; i != text.size(); ++i) {
            const auto c = static_cast<unsigned char>(text[i]);
            if (c >= 0x20 && c != '"' && c != '\\')
                continue;
            out.append(text.substr(clean, i - clean));
            clean = i + 1;
            out.push_back('\\');
            switch (c) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '\b': out.push_back('b'); break;
            case '\f': out.push_back('f'); break;
            case '\n': out.push_back('n'); break;
            case '\r': out.push_back('r'); break;
            case '\t': out.push_back('t'); break;
            default:
                out.append("u00");
                out.push_back(hex_digits[c >> 4u]);
                out.push_back(hex_digits[c & 0xFu]);
            }
        }
        out.append(text.substr(clean));
    }

    /// \brief JSON written straight into a string: values, arrays and objects as they are named, commas by itself.
    /// \ingroup core
    class json_writer {
    public:
        /// \brief A writer that appends to `out`.
        /// \param out The string; it must outlive the writer. What it already holds is kept.
        constexpr explicit json_writer(std::string& out) noexcept : out_(&out) {}

        /// \brief Writes `null`.
        /// \return This writer.
        constexpr json_writer& null()
        {
            return literal("null");
        }
        /// \brief Writes `true` or `false`.
        /// \param v The value.
        /// \return This writer.
        constexpr json_writer& boolean(bool v)
        {
            return literal(v ? "true" : "false");
        }
        /// \brief Writes a signed integer in decimal.
        /// \param v The value.
        /// \return This writer.
        constexpr json_writer& integer(std::int64_t v)
        {
            comma();
            if (v < 0)
                out_->push_back('-');
            digits(v < 0 ? std::uint64_t{0} - static_cast<std::uint64_t>(v) : static_cast<std::uint64_t>(v));
            return done();
        }
        /// \brief Writes an unsigned integer in decimal.
        /// \param v The value.
        /// \return This writer.
        constexpr json_writer& unsigned_integer(std::uint64_t v)
        {
            comma();
            digits(v);
            return done();
        }
        /// \brief Writes a double as `json_double` gives it.
        /// \param v The value; a NaN or an infinity is written as `null`.
        /// \return This writer.
        constexpr json_writer& number(double v)
        {
            comma();
            out_->append(json_double(v).view());
            return done();
        }
        /// \brief Writes a string, quoted and escaped.
        /// \param v The text.
        /// \return This writer.
        constexpr json_writer& string(std::string_view v)
        {
            comma();
            quoted(v);
            return done();
        }
        /// \brief Writes text that is already JSON, as it is: a value another writer made.
        /// \param json One whole JSON value.
        /// \return This writer.
        constexpr json_writer& raw(std::string_view json)
        {
            comma();
            out_->append(json);
            return done();
        }

        /// \brief Writes a value by its type: `nullptr`, a `bool`, an integer, a floating-point number, or text.
        /// \tparam T The value's type.
        /// \param v The value.
        /// \return This writer.
        template <typename T>
            requires std::same_as<T, std::nullptr_t> || std::is_arithmetic_v<T> || std::convertible_to<const T&, std::string_view>
        constexpr json_writer& value(const T& v)
        {
            if constexpr (std::same_as<T, std::nullptr_t>)
                return null();
            else if constexpr (std::same_as<T, bool>)
                return boolean(v);
            else if constexpr (std::floating_point<T>)
                return number(static_cast<double>(v));
            else if constexpr (std::signed_integral<T>)
                return integer(static_cast<std::int64_t>(v));
            else if constexpr (std::unsigned_integral<T>)
                return unsigned_integer(static_cast<std::uint64_t>(v));
            else
                return string(std::string_view(v));
        }

        /// \brief Opens an object: `{`. Each member is `key(name)` and then one value.
        /// \return This writer.
        constexpr json_writer& begin_object()
        {
            return open('{');
        }
        /// \brief Closes the object: `}`.
        /// \return This writer.
        constexpr json_writer& end_object()
        {
            return close('}');
        }
        /// \brief Opens an array: `[`.
        /// \return This writer.
        constexpr json_writer& begin_array()
        {
            return open('[');
        }
        /// \brief Closes the array: `]`.
        /// \return This writer.
        constexpr json_writer& end_array()
        {
            return close(']');
        }
        /// \brief Writes a member's name; the next thing written is its value.
        /// \param name The name.
        /// \return This writer.
        constexpr json_writer& key(std::string_view name)
        {
            comma();
            quoted(name);
            out_->push_back(':');
            comma_due_ = false;
            return *this;
        }
        /// \brief Writes one member: `key(name)` and `value(v)`.
        /// \tparam T The value's type, as `value` takes.
        /// \param name The name.
        /// \param v    The value.
        /// \return This writer.
        template <typename T>
        constexpr json_writer& member(std::string_view name, const T& v)
        {
            return key(name).value(v);
        }

    private:
        constexpr void comma()
        {
            if (comma_due_)
                out_->push_back(',');
        }
        constexpr json_writer& done() noexcept
        {
            comma_due_ = true;
            return *this;
        }
        constexpr json_writer& literal(std::string_view text)
        {
            comma();
            out_->append(text);
            return done();
        }
        constexpr json_writer& open(char c)
        {
            comma();
            out_->push_back(c);
            comma_due_ = false;
            return *this;
        }
        constexpr json_writer& close(char c)
        {
            out_->push_back(c);
            return done();
        }
        constexpr void quoted(std::string_view text)
        {
            out_->push_back('"');
            json_escape(*out_, text);
            out_->push_back('"');
        }
        constexpr void digits(std::uint64_t v)
        {
            char buf[20] = {};
            std::size_t at = 20;
            do {
                buf[--at] = static_cast<char>('0' + v % 10);
                v /= 10;
            } while (v != 0);
            out_->append(buf + at, 20 - at);
        }

        std::string* out_;
        bool comma_due_ = false;
    };

} // namespace snicholls

#endif // snicholls_core_json_json_writer_hpp
