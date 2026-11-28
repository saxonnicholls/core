//
//  checked_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/strings/checked.hpp>: a checked transformation (JSON's) refusing a name that is not
//  UTF-8, with the offset, and writing nothing. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/strings/checked.hpp>

#include <snicholls/core/strings/escape.hpp>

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
    std::printf("snicholls-core strings/checked demo\n");

    //! [checked]
    constexpr auto& json = strings::escape<strings::json_string>;   // a checked_text_fn
    const auto good = json(std::string_view("say \"hi\""));          // result<std::string, text_error>
    const auto bad = json(std::string_view("caf\xE9"));              // Latin-1, not UTF-8
    // refused, with what and where; nothing was written
    static_assert(json.check("caf\xE9").unwrap_err() == strings::text_error{strings::text_errc::invalid_utf8, 3});
    //! [checked]
    check(good.is_ok() && good.unwrap() == "say \\\"hi\\\"", "escaped");
    check(bad.is_err() && bad.unwrap_err().offset == 3, "refused at byte 3");
    std::string sink;
    check(json.write([&sink](char c) { sink += c; }, std::string_view("caf\xE9")).is_err() && sink.empty(), "the sink saw nothing");
    check(json.size("ab").unwrap() == 2 && json.exact_size("a\"") == 3, "sizes");
    json.write_valid([&sink](char c) { sink += c; }, std::string_view("ok"));
    check(sink == "ok", "write_valid for checked input");

    std::printf("%s\n", failures == 0 ? "all ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
