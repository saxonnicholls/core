//
//  json_value_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/json/json_value.hpp>: read, look, build, write, and an error with its place. Exits non-zero if
//

//  any figure is not the one documented.

#include <snicholls/core/json/json_value.hpp>

#include <cstdio>
#include <string>

namespace {

using namespace snicholls;

//! [value]
// nlohmann's spellings: the same code works with nlohmann::json by changing the type
double mid(const basic_json_value& quote) { return (quote.at("bid").get<double>() + quote.at("ask").get<double>()) / 2; }

basic_json_value order(std::string_view symbol, std::int64_t quantity)
{
    basic_json_value j;
    j["symbol"] = symbol;
    j["quantity"] = quantity;
    j["tags"].push_back("demo");
    return j;
}
//! [value]

#if defined(__cpp_lib_constexpr_string) && __cpp_lib_constexpr_string >= 201907L && defined(__cpp_lib_constexpr_vector) && !defined(_MSC_VER)
// During compilation too: a configuration checked before the program exists
static_assert(basic_json_value::parse(R"({"levels":[1,2,5],"name":"book"})").at("levels").size() == 3);
#endif

} // namespace

int main()
{
    std::printf("snicholls-core json value demo\n");
    const basic_json_value quote = basic_json_value::parse(R"({"symbol":"AUDUSD","bid":0.6512,"ask":0.6514,"sequence":42})");
    std::printf("  mid of %s: %.4f; sequence is %s\n", quote.at("symbol").get<std::string>().c_str(), mid(quote),
                quote.at("sequence").is_number_unsigned() ? "an unsigned integer" : "something else");
    const std::string built = order("BHP", -500).dump();
    std::printf("  built: %s\n", built.c_str());
    const auto bad = basic_json_value::try_parse(R"({"a":[1,2,],"b":3})");
    std::printf("  not JSON: error %d at byte %zu\n", int(bad.unwrap_err_unchecked().code), bad.unwrap_err_unchecked().offset);

    const bool ok = mid(quote) > 0.6512 && mid(quote) < 0.6514 && built == R"({"symbol":"BHP","quantity":-500,"tags":["demo"]})" &&
                    bad.is_err() && bad.unwrap_err_unchecked() == json_error{json_errc::unexpected_character, 10} &&
                    quote.dump() == R"({"symbol":"AUDUSD","bid":0.6512,"ask":0.6514,"sequence":42})";
    std::printf(ok ? "json value demo: ok\n" : "json value demo: FAILED\n");
    return ok ? 0 : 1;
}
