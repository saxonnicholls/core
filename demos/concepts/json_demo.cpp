//
//  json_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/concepts/json.hpp>: one function for any JSON library. Exits non-zero if any figure is not the
//

//  one documented.

#include <snicholls/core/concepts/json.hpp>

#include <snicholls/core/interfaces/json.hpp>
#include <snicholls/core/json/json_value.hpp>

#include <cstdio>
#include <string>

namespace {

using namespace snicholls;

//! [concept]
// Written once against the concept: it takes core's value, nlohmann::json, or any other model
template <json_value J>
J envelope(std::string_view kind, const J& payload)
{
    J out = J::object();
    out[std::string("v")] = J(std::uint64_t{1});
    out[std::string("kind")] = J(std::string(kind));
    out[std::string("payload")] = payload;
    return out;
}

template <json_value J>
std::uint64_t version_of(const J& message)
{
    return message.contains(std::string("v")) ? message.at(std::string("v")).template get<std::uint64_t>() : 0;
}

static_assert(json_value<basic_json_value> && json_value<any_json_value> && !json_value<std::string>);
//! [concept]

} // namespace

int main()
{
    std::printf("snicholls-core json concept demo\n");
    const basic_json_value a = envelope("quote", basic_json_value::parse(R"({"bid":0.6512})"));
    const any_json_value b = envelope("quote", any_json_value::parse(R"({"bid":0.6512})"));
    std::printf("  core's value:    %s\n", a.dump().c_str());
    std::printf("  behind virtuals: %s\n", b.dump().c_str());
    const auto bad = try_parse<basic_json_value>("{\"v\":");
    std::printf("  try_parse of half a document: %s\n", bad.is_err() ? "an error, no exception" : "read?");
    const bool ok = a.dump() == R"({"v":1,"kind":"quote","payload":{"bid":0.6512}})" && b.dump() == a.dump() && version_of(a) == 1 && version_of(b) == 1 &&
                    bad.is_err() && json_kind_of(a.at("payload")) == json_kind::object;
    std::printf(ok ? "json concept demo: ok\n" : "json concept demo: FAILED\n");
    return ok ? 0 : 1;
}
