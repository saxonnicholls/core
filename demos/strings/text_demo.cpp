//
//  text_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/strings/text.hpp>: one transformation (snake_case) taken out three ways, as a std::string,
//  into an inplace_string without allocating, and as a fixed_string the compiler made. Exits non-zero if a result is
//  not the one documented.
//

#include <snicholls/core/strings/text.hpp>

#include <snicholls/core/strings/case.hpp>
#include <snicholls/core/strings/inplace.hpp>
#include <snicholls/core/strings/pad.hpp>

#include <cstdio>
#include <string>
#include <string_view>

namespace {
int failures = 0;
void check(bool ok, const char* what)
{
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}
} // namespace

int main()
{
    namespace strings = snicholls::strings;
    std::printf("snicholls-core strings/text demo\n");

    //! [text]
    // A JSON field name, converted by the compiler: a fixed_string of exactly 15 characters.
    constexpr auto column = strings::fixed_v<strings::snake_case, "clientOrderId">;
    static_assert(column == "client_order_id" && column.size() == 15);
    // With parameters: into<N> by the compiler, then its exact fixed_string.
    constexpr auto account = strings::fixed_from_v<strings::into<8>(strings::pad_start, "4711", 8, "0").unwrap()>;
    static_assert(account == "00004711");
    // At run time: a std::string, or an inplace_string<N> with no allocation, refused when too long.
    const std::string field = strings::snake_case(std::string("venueSymbol"));
    const auto fits = strings::into<16>(strings::snake_case, std::string_view("venueSymbol"));
    const auto too_long = strings::into<4>(strings::snake_case, std::string_view("venueSymbol"));
    //! [text]
    std::printf("  %s, %s, %s; %zu characters before writing any\n", column.c_str(), account.c_str(), field.c_str(),
                strings::snake_case.size("venueSymbol"));
    check(field == "venue_symbol" && fits.is_ok() && fits.unwrap() == "venue_symbol", "snake_case three ways");
    check(too_long.is_err() && too_long.unwrap_err() == snicholls::inplace_string_errc::too_long, "refused, never cut");
    std::string streamed;
    strings::kebab_case.write([&streamed](char c) { streamed += c; }, std::string_view("venueSymbol"));
    check(streamed == "venue-symbol", "write to a sink of the caller's");
    check(strings::view_of("abc") == "abc", "view_of a literal");

    std::printf("%s\n", failures == 0 ? "all ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
