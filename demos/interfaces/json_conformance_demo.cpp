//
//  json_conformance_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/interfaces/json_conformance.hpp>: the kit on the reference, and on a model with a fault.
//

//  Exits non-zero if the kit does not say what is documented.

#include <snicholls/core/interfaces/json_conformance.hpp>

#include <snicholls/core/interfaces/json.hpp>
#include <snicholls/core/json/json_value.hpp>

#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace snicholls;

// A model that is lax about one thing: it reads a trailing comma
struct lax : basic_json_value {
    using basic_json_value::basic_json_value;
    lax() = default;
    lax(basic_json_value v) : basic_json_value(std::move(v)) {}   // NOLINT(google-explicit-constructor)
    static lax object() { return lax(basic_json_value::object()); }
    static lax array() { return lax(basic_json_value::array()); }
    static lax parse(const std::string& text) { return lax(basic_json_value::parse(text == "[1,]" ? "[1]" : text)); }
};

//! [kit]
// One call, no test framework: an empty list is a model that conforms
template <json_value J>
bool conforms(const char* name)
{
    const std::vector<std::string> failures = check_json_value<J>();
    std::printf("  %-18s %s\n", name, failures.empty() ? "conforms" : "does not conform:");
    for (const std::string& failure : failures)
        std::printf("      %s\n", failure.c_str());
    return failures.empty();
}
//! [kit]

} // namespace

int main()
{
    std::printf("snicholls-core json conformance demo\n");
    const bool reference = conforms<basic_json_value>("basic_json_value");
    const bool erased = conforms<any_json_value>("any_json_value");
    const bool caught = !conforms<lax>("a lax model");
    const bool ok = reference && erased && caught;
    std::printf(ok ? "json conformance demo: ok\n" : "json conformance demo: FAILED\n");
    return ok ? 0 : 1;
}
