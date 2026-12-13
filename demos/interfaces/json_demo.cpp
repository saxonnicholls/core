//
//  json_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/interfaces/json.hpp>: a function that is not a template, taking any JSON library's value.
//

//  Exits non-zero if any figure is not the one documented.

#include <snicholls/core/interfaces/json.hpp>

#include <cstdio>
#include <memory>
#include <string>

namespace {

using namespace snicholls;

//! [interface]
// Not a template: this could be compiled once into a library, and never see the JSON library its caller uses
std::string describe(const json_value_interface& j)
{
    if (j.kind() != json_kind::object || !j.contains("symbol"))
        return "not a quote";
    return j.member("symbol")->as_string() + " x " + std::to_string(j.member("levels")->size());
}

// A model behind the interface, and a value that holds any model and is one itself
const json_value_adapter<basic_json_value> behind(basic_json_value::parse(R"({"symbol":"BHP","levels":[45.1,45.2,45.3]})"));
//! [interface]

} // namespace

int main()
{
    std::printf("snicholls-core json interface demo\n");
    const std::string text = describe(behind);
    std::printf("  %s\n", text.c_str());

    any_json_value j = any_json_value::parse(R"({"symbol":"CSL"})");
    j["levels"] = any_json_value::parse("[300.5]");
    const std::string other = describe(j.get());
    std::printf("  %s, from %s\n", other.c_str(), j.dump().c_str());

    // a child is a copy: changing it leaves its parent as it was
    auto levels = behind.member("levels");
    levels->append(json_value_adapter<basic_json_value>(basic_json_value(45.4)));
    const bool ok = text == "BHP x 3" && other == "CSL x 1" && levels->size() == 4 && behind.member("levels")->size() == 3 &&
                    describe(json_value_adapter<basic_json_value>(basic_json_value(5))) == "not a quote";
    std::printf(ok ? "json interface demo: ok\n" : "json interface demo: FAILED\n");
    return ok ? 0 : 1;
}
