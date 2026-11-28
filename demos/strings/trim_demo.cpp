//
//  trim_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/strings/trim.hpp>: lines of a fills file trimmed of white space, quotes and padding
//  zeros, without a copy. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/strings/trim.hpp>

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
    std::printf("snicholls-core strings/trim demo\n");

    //! [trim]
    static_assert(strings::trim("  ETH-PERP\r\n") == "ETH-PERP");            // ASCII white space by default
    static_assert(strings::trim("\"BTC-USD\"", "\"") == "BTC-USD");          // a set of the caller's
    static_assert(strings::trim_start("0000123.45", "0") == "123.45");       // one end only
    static_assert(strings::trim_end("1.2500", "0") == "1.25");
    const std::string line = "   fill 42   ";
    const std::string_view middle = strings::trim(line);                     // a view into `line`: no copy
    //! [trim]
    std::printf("  [%.*s]\n", static_cast<int>(middle.size()), middle.data());
    check(middle == "fill 42" && middle.data() == line.data() + 3, "a view of the middle");
    check(strings::trim_start(line) == "fill 42   " && strings::trim_end(line) == "   fill 42", "either end");

    std::printf("%s\n", failures == 0 ? "all ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
