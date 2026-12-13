//
//  json_value_codec_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/json/json_value_codec.hpp>: a struct to JSON and back, by name. Exits non-zero if the text is
//

//  not the text documented.

#include <snicholls/core/json/json_value_codec.hpp>

#include <array>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

//! [codec]
struct fill {
    std::string symbol;
    std::int64_t quantity = 0;
    double price = 0;
    std::vector<std::string> venues;
    bool operator==(const fill&) const = default;
};
// The members' names, once, beside the struct: with them it is an object, without them an array
template <>
inline constexpr std::array<std::string_view, 4> snicholls::json_member_names<fill> = {"symbol", "quantity", "price", "venues"};

std::string as_json(const fill& f)
{
    std::string out;
    snicholls::json_value_codec().encode(f, out);       // a value codec: any transport or store takes it
    return out;
}
fill from_json(std::string_view text) { return snicholls::json_value_codec().decode<fill>(text); }
//! [codec]

int main()
{
    std::printf("snicholls-core json value codec demo\n");
    const fill f{"BHP", -500, 45.1, {"XASX", "CXA"}};
    const std::string text = as_json(f);
    std::printf("  %s\n", text.c_str());
    bool refused = false;
    try {
        (void)from_json(R"({"symbol":"BHP","quantity":"many"})");
    } catch (const std::exception& e) {
        refused = true;
        std::printf("  refused: %s\n", e.what());
    }
    const bool ok = text == R"({"symbol":"BHP","quantity":-500,"price":45.1,"venues":["XASX","CXA"]})" && from_json(text) == f && refused;
    std::printf(ok ? "json value codec demo: ok\n" : "json value codec demo: FAILED\n");
    return ok ? 0 : 1;
}
