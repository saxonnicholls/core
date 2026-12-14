//
//  json_twin_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/interfaces/json_twin.hpp>: a JSON model made by name from a configuration line, chosen by
//  what it can do, and every bound model checked. Exits non-zero if anything is not as documented.
//

#include <snicholls/core/interfaces/json_twin.hpp>

#include <cstdio>
#include <string>

int main()
{
    using namespace snicholls;
    std::printf("snicholls-core json_twin demo\n");

    //! [twin]
    // Core binds its own model as "core"; a program with nlohmann binds it beside (core-adapters provides that)
    using twins = twin_table<core_json_bindings>;
    auto handle = twins::make_from_text("json_value").unwrap();               // the default: core's model
    const any_json_value model(handle.release_as<json_value_interface>().unwrap());
    const any_json_value quote = model.parse_like(R"({"symbol":"BHP","bid":45.1})");   // values of the same model

    // Or chosen by what it can do: member order kept
    const auto chosen = twin_select<core_json_bindings>({.needs = {json_capability::keeps_member_order}});

    // Every model this program can make, checked directly, through the interface, and on every claim
    const auto failures = check_json_twins<core_json_bindings>();
    //! [twin]

    std::printf("  %s, bid %.2f\n", quote.at("symbol").get<std::string>().c_str(), quote.at("bid").get<double>());
    std::printf("  member order kept: %s\n", to_text(chosen.unwrap()).c_str());
    std::printf("  every bound model: %zu failures\n", failures.size());
    for (const std::string& f : failures)
        std::printf("    %s\n", f.c_str());
    const bool ok = quote.dump() == R"({"symbol":"BHP","bid":45.1})" && chosen.unwrap().second == "core" && failures.empty() &&
                    twin_select<core_json_bindings>({.needs = {json_capability::deep_nesting}}).is_err();
    std::printf(ok ? "json_twin demo: ok\n" : "json_twin demo: FAILED\n");
    return ok ? 0 : 1;
}
