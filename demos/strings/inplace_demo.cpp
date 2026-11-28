//
//  inplace_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/strings/inplace.hpp>: field names converted on a hot path into inplace_strings, with no
//  allocation, and one refused because it does not fit. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/strings/inplace.hpp>

#include <snicholls/core/strings/case.hpp>
#include <snicholls/core/strings/pad.hpp>

#include <array>
#include <cstdio>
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
    std::printf("snicholls-core strings/inplace demo\n");

    //! [inplace]
    constexpr std::array<std::string_view, 3> fields{"orderId", "clientOrderId", "venueExecutionReferenceId"};
    int refused = 0;
    for (const std::string_view f : fields) {
        const auto column = strings::into<16>(strings::snake_case, f);   // no allocation
        if (column.is_ok())
            std::printf("  %.*s -> %.*s\n", static_cast<int>(f.size()), f.data(), static_cast<int>(column.unwrap().size()),
                        column.unwrap().data());
        else
            ++refused;   // venue_execution_reference_id has 28 characters: too long, never cut
    }
    static_assert(strings::into<8>(strings::pad_start, "42", 8, "0").unwrap() == "00000042");   // with parameters
    //! [inplace]
    check(refused == 1, "one field refused");

    std::printf("%s\n", failures == 0 ? "all ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
