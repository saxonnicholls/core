//
//  escape_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/strings/escape.hpp>: a counterparty's name put safely into HTML, JSON, a URL, CSV and XML,
//  read back, and an SQL identifier quoted. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/strings/escape.hpp>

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
    std::printf("snicholls-core strings/escape demo\n");

    //! [escape]
    // One counterparty name, into each place it is written. The place is a type.
    const std::string name = "Smith & Sons <\"Prime\">";
    const std::string cell = "<td>" + strings::escape_html(name) + "</td>";           // escape<html_text>
    const auto json = strings::escape<strings::json_string>(name);                     // result: checked UTF-8
    const auto query = strings::escape<strings::url_component>(std::string_view("Smith & Sons"));
    const std::string csv = strings::escape<strings::csv_field>(std::string_view("Smith, Sons"));
    // <td>Smith &amp; Sons &lt;&quot;Prime&quot;&gt;</td>, Smith & Sons <\"Prime\">, Smith%20%26%20Sons, "Smith, Sons"
    static_assert(strings::unescape_html("O&#39;Brien &amp; Co") == "O'Brien & Co");
    // Made by the compiler: an XML attribute constant.
    static_assert(strings::fixed_v<strings::escape<strings::xml_attribute>, "a \"quoted\" value"> == "a &quot;quoted&quot; value");
    //! [escape]
    std::printf("  %s\n", cell.c_str());
    check(cell == "<td>Smith &amp; Sons &lt;&quot;Prime&quot;&gt;</td>", "escaped for HTML");
    check(strings::unescape_html(strings::escape_html(name)) == name, "and back");
    check(json.is_ok() && json.unwrap() == "Smith & Sons <\\\"Prime\\\">", "a JSON string body");
    check(query.is_ok() && query.unwrap() == "Smith%20%26%20Sons" && csv == "\"Smith, Sons\"", "a URL component and a CSV field");
    check(strings::escape<strings::json_string>(std::string_view("caf\xE9")).is_err(), "Latin-1 is refused, never passed through");
    check(strings::escape<strings::xml_text>(std::string_view("a<b")).unwrap() == "a&lt;b", "XML text");
    check(strings::unescape<strings::json_string>(std::string_view("\\u20ac")).unwrap() == "\xE2\x82\xAC", "JSON read back");
    check(strings::unescape<strings::url_component>(std::string_view("a%20b")).unwrap() == "a b", "URL read back");
    check(strings::unescape<strings::csv_field>(std::string_view("\"a\"\"b\"")).unwrap() == "a\"b", "CSV read back");
    check(strings::escape<strings::html_attribute>(std::string_view("`")) == "&#96;" &&
              strings::unescape<strings::html_attribute>(std::string_view("&#96;")) == "`",
          "an HTML attribute");

    //! [sql]
    // SQL: identifiers are quoted; values are never escaped, they are bound parameters.
    static_assert(strings::quote_identifier("order \"book\"") == "\"order \"\"book\"\"\"");   // standard SQL
    static_assert(strings::quote_identifier("order", '`', '`') == "`order`");                   // MySQL
    //! [sql]
    check(strings::quote_identifier(std::string_view("a]b"), '[', ']') == "[a]]b]", "SQL Server");

    std::printf("%s\n", failures == 0 ? "all ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
