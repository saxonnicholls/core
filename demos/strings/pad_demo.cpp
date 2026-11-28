//
//  pad_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/strings/pad.hpp>: a fixed-width blotter, account numbers with leading zeros, long names
//  cut with an omission marker. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/strings/pad.hpp>

#include <snicholls/core/strings/inplace.hpp>

#include <array>
#include <cstdio>
#include <string>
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
    std::printf("snicholls-core strings/pad demo\n");

    //! [pad]
    static_assert(strings::pad_start("4711", 8, "0") == "00004711");                       // an account number
    static_assert(strings::truncate("Interactive Brokers", 12) == "Interacti...");          // fits a 12-wide cell
    static_assert(strings::pad("ETH", 9, "-") == "---ETH---");                              // a centred heading
    // A column of the blotter, each cell 12 wide, into inplace_strings: nothing allocates.
    constexpr std::array<std::string_view, 3> venues{"LMAX", "Interactive Brokers", "CME"};
    for (const std::string_view v : venues) {
        const auto cell = strings::into<12>(strings::pad_end, strings::into<12>(strings::truncate, v, 12).unwrap(), 12);
        std::printf("  |%.*s|\n", static_cast<int>(cell.unwrap().size()), cell.unwrap().data());
    }
    //! [pad]
    check(strings::pad_end("CME", 6) == "CME   " && strings::pad("ab", 5) == " ab  ", "pad_end and pad");
    check(strings::repeat("=", 5) == "=====", "repeat");
    check(strings::into<3>(strings::pad_start, "4711", 8, "0").is_err(), "too long for the capacity is refused");

    std::printf("%s\n", failures == 0 ? "all ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
