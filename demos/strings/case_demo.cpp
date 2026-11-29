//
//  case_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/strings/case.hpp>: one field name in every convention it crosses (JSON, SQL, an
//  environment variable, a URL, a report header), the compile-time ones made by the compiler. Exits non-zero if a
//  result is not the one documented.
//

#include <snicholls/core/strings/case.hpp>

#include <cstdio>
#include <string>
#include <string_view>
#include <type_traits>

namespace {
int failures = 0;
void check(bool ok, const char* what)
{
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

//! [ct]
// A column known by its name at compile time: each name is a type of its own, whatever convention it was written in.
template <snicholls::basic_fixed_string Name>
struct column_of {
    static constexpr std::string_view name = Name.view();
};
using settlement = column_of<snicholls::strings::ct::snake_case<"settlementDate">>;
static_assert(settlement::name == "settlement_date");
static_assert(std::is_same_v<settlement, column_of<snicholls::strings::ct::snake_case<"Settlement-Date">>>);
//! [ct]
} // namespace

int main()
{
    namespace strings = snicholls::strings;
    std::printf("snicholls-core strings/case demo\n");

    //! [case]
    // The column for a JSON field, and the environment variable for a setting, decided by the compiler.
    constexpr auto column = strings::fixed_v<strings::snake_case, "settlementDate">;
    constexpr auto env = strings::fixed_v<strings::constant_case, "maxOrderNotional">;
    static_assert(column == "settlement_date" && env == "MAX_ORDER_NOTIONAL");
    // At run time, from a name read off the wire.
    const std::string wire = "XMLHttp request_id";
    const std::string json = strings::camel_case(wire);      // xmlHttpRequestId
    const std::string type = strings::pascal_case(wire);     // XmlHttpRequestId
    const std::string url = strings::kebab_case(wire);       // xml-http-request-id
    const std::string header = strings::start_case(wire);    // XML Http Request Id
    //! [case]
    std::printf("  %s, %s; %s %s %s / %s\n", column.c_str(), env.c_str(), json.c_str(), type.c_str(), url.c_str(), header.c_str());
    check(json == "xmlHttpRequestId" && type == "XmlHttpRequestId", "camel and pascal");
    check(url == "xml-http-request-id" && header == "XML Http Request Id", "kebab and start");
    check(strings::lower_case(wire) == "xml http request id" && strings::upper_case(wire) == "XML HTTP REQUEST ID", "lower and upper");
    check(strings::to_lower(wire) == "xmlhttp request_id" && strings::to_upper(wire) == "XMLHTTP REQUEST_ID", "to_lower and to_upper");
    check(strings::capitalize("eTH") == "Eth" && strings::upper_first("eTH") == "ETH" && strings::lower_first("ETH") == "eTH",
          "capitalize, upper_first, lower_first");

    std::printf("  column %s\n", std::string(settlement::name).c_str());
    check(settlement::name == "settlement_date", "a converted name as a template argument");
    namespace ct = strings::ct;
    check(ct::camel_case<"user_id"> == "userId" && ct::pascal_case<"user_id"> == "UserId" && ct::kebab_case<"userId"> == "user-id" &&
              ct::constant_case<"userId"> == "USER_ID" && ct::start_case<"userId"> == "User Id",
          "ct: camel, pascal, kebab, constant, start");
    check(ct::lower_case<"userId"> == "user id" && ct::upper_case<"userId"> == "USER ID" && ct::to_lower<"Id"> == "id" &&
              ct::to_upper<"Id"> == "ID" && ct::capitalize<"eTH"> == "Eth" && ct::upper_first<"eTH"> == "ETH" &&
              ct::lower_first<"ETH"> == "eTH",
          "ct: lower, upper and the letter changes");

    //! [words]
    // The words under every conversion: letters and digits, split where the case or the kind changes.
    std::printf("  words of \"utf8Encoder and XMLHttp\":");
    strings::for_each_word(std::string_view("utf8Encoder and XMLHttp"), [](std::string_view w) {
        std::printf(" [%.*s]", static_cast<int>(w.size()), w.data());   // [utf] [8] [Encoder] [and] [XML] [Http]
    });
    std::printf("\n");
    static_assert(strings::word_count("utf8Encoder and XMLHttp") == 6);
    //! [words]
    const std::string_view text = "don't stop";
    check(strings::words(text).size() == 2 && strings::words(text)[0] == "don't", "an apostrophe inside a word");

    std::printf("%s\n", failures == 0 ? "all ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
