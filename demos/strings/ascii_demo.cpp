//
//  ascii_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/strings/ascii.hpp>: ticker symbols and header names compared ignoring ASCII case, and
//  sorted that way. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/strings/ascii.hpp>

#include <algorithm>
#include <array>
#include <cstdio>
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
    std::printf("snicholls-core strings/ascii demo\n");

    //! [ascii]
    static_assert(strings::iequals("eth-perp", "ETH-PERP"));                  // the same instrument
    static_assert(strings::icompare("btc", "ETH") < 0);                       // ordered ignoring case
    static_assert(strings::istarts_with("Bearer eyJ...", "bearer "));         // an Authorization scheme
    static_assert(strings::iends_with("fills.CSV", ".csv"));
    static_assert(strings::lower_char('Q') == 'q' && strings::is_digit('7') && strings::is_space('\t'));
    //! [ascii]

    std::array<std::string_view, 4> symbols{"sol", "ETH", "btc", "Arb"};
    std::sort(symbols.begin(), symbols.end(), [](std::string_view a, std::string_view b) { return strings::icompare(a, b) < 0; });
    std::printf("  sorted ignoring case: %.*s %.*s %.*s %.*s\n", static_cast<int>(symbols[0].size()), symbols[0].data(),
                static_cast<int>(symbols[1].size()), symbols[1].data(), static_cast<int>(symbols[2].size()), symbols[2].data(),
                static_cast<int>(symbols[3].size()), symbols[3].data());
    check(symbols[0] == "Arb" && symbols[3] == "sol", "Arb, btc, ETH, sol");
    check(strings::is_upper('E') && strings::is_lower('e') && strings::is_alpha('x') && strings::is_alnum('9'), "classes");
    check(strings::upper_char('e') == 'E' && !strings::iequals("ETH", "ETC"), "folding");
    check(strings::whitespace.find('\n') != std::string_view::npos, "whitespace holds the line feed");

    std::printf("%s\n", failures == 0 ? "all ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
