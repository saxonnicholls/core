//
//  twin_key_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/twin/twin_key.hpp>: the key of an implementation read from a configuration line and
//  written back. Exits non-zero if a key is not the one documented.
//

#include <snicholls/core/twin/twin_key.hpp>

#include <cstdio>
#include <string>
#include <string_view>

namespace {

struct json_value_like {
    static constexpr std::string_view twin_name() noexcept { return "json_value"; }
};

} // namespace

int main()
{
    using namespace snicholls;
    std::printf("snicholls-core twin_key demo\n");
    bool ok = true;

    //! [key]
    // An interface names its twin; a configuration line names the implementation
    static_assert(has_twin_name<json_value_like> && twin_name_v<json_value_like> == "json_value");
    const auto key = parse_twin_key("json_value:nlohmann");                  // <interface, implementation>
    const auto fallback = parse_twin_key("json_value");                      // an empty implementation: the default
    const basic_twin_key<std::string> owned{"json_value", "core"};          // any string type
    //! [key]

    std::printf("  %s -> interface %.*s, implementation %.*s\n", to_text(key.unwrap_unchecked()).c_str(),
                static_cast<int>(key.unwrap_unchecked().first.size()), key.unwrap_unchecked().first.data(),
                static_cast<int>(key.unwrap_unchecked().second.size()), key.unwrap_unchecked().second.data());
    std::printf("  json_value -> the default (%s)\n", fallback.unwrap_unchecked().second.empty() ? "empty implementation" : "?");
    std::printf("  owned: %s\n", to_text(owned).c_str());
    const auto bad = parse_twin_key("JSON:x");
    std::printf("  JSON:x -> %.*s\n", static_cast<int>(twin_error_text(bad.unwrap_err_unchecked().code).size()),
                twin_error_text(bad.unwrap_err_unchecked().code).data());

    ok = ok && key.unwrap_unchecked() == twin_key{"json_value", "nlohmann"} && fallback.unwrap_unchecked().second.empty();
    ok = ok && to_text(owned) == "json_value:core" && bad.is_err() && is_twin_name("json_value") && !is_twin_name("JSON");
    std::printf(ok ? "twin_key demo: ok\n" : "twin_key demo: FAILED\n");
    return ok ? 0 : 1;
}
