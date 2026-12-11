//
//  value_codec_conformance_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/interfaces/value_codec_conformance.hpp>: the kit run on the raw codec, through the interface,
//  and on a codec that appends instead of replacing. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/interfaces/value_codec.hpp>
#include <snicholls/core/interfaces/value_codec_conformance.hpp>
#include <snicholls/core/interfaces/value_codec_reference.hpp>

#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

using namespace snicholls;

namespace {
int failures = 0;
void check(bool ok, const char* what)
{
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok)
        ++failures;
}
} // namespace

namespace {
// Breaks the contract: encode adds to the buffer instead of replacing it
struct appending_codec {
    void encode(const int& value, std::string& out) const { out.append(raw_value_codec{}.view(value)); }
    template <typename T>
    T decode(std::string_view bytes) const
    {
        return raw_value_codec{}.decode<T>(bytes);
    }
};
} // namespace

int main()
{
    std::printf("snicholls-core interfaces/value_codec_conformance.hpp demo\n");
    //! [kit]
    const std::vector<int> values{0, 1, -1, 31337};                 // the type's edge cases are the caller's to give
    const std::vector<std::string> not_values{"", "abc", "12345"};  // bytes that are not an int
    const std::vector<std::string> failures_found = check_value_codec(raw_value_codec{}, values, not_values);
    for (const std::string& failure : failures_found)
        std::printf("    %s\n", failure.c_str());                   // none: the codec keeps the contract
    //! [kit]
    check(failures_found.empty(), "the reference passes");
    check(check_value_codec(any_value_codec<int>::of(raw_value_codec{}), values, not_values).empty(), "and through the interface");
    const std::vector<std::string> broken = check_value_codec(appending_codec{}, values);
    for (const std::string& failure : broken)
        std::printf("    broken: %s\n", failure.c_str());
    check(broken.size() == 4 && broken[0] == "value 0: encode replaces what the buffer held", "a codec that appends is told so, for each value");
    return failures == 0 ? 0 : 1;
}
