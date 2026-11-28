//
//  escape_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/strings/escape.hpp>: a counterparty's name put safely into an HTML report cell, and
//  read back. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/strings/escape.hpp>

#include <cstdio>
#include <string>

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
    std::printf("snicholls-core strings/escape demo\n");

    //! [escape]
    const std::string name = "Smith & Sons <\"Prime\">";
    const std::string cell = "<td>" + strings::escape_html(name) + "</td>";
    // <td>Smith &amp; Sons &lt;&quot;Prime&quot;&gt;</td>
    static_assert(strings::unescape_html("O&#39;Brien &amp; Co") == "O'Brien & Co");
    //! [escape]
    std::printf("  %s\n", cell.c_str());
    check(cell == "<td>Smith &amp; Sons &lt;&quot;Prime&quot;&gt;</td>", "escaped for HTML");
    check(strings::unescape_html(strings::escape_html(name)) == name, "and back");

    std::printf("%s\n", failures == 0 ? "all ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
