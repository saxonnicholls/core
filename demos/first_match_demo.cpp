//
//  first_match_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  <snicholls/core/first_match.hpp> on its own: dispatch on a type with overlapping cases, settled by order.
//

#include <snicholls/core/first_match.hpp>

#include <concepts>
#include <iostream>
#include <string>
#include <string_view>

//! [dispatch]
std::string describe(const auto& value)
{
    return snicholls::first_match{
        [](std::same_as<bool> auto b) { return std::string(b ? "yes" : "no"); },   // before integral: bool is one
        [](std::integral auto n) { return "whole " + std::to_string(n); },
        [](const std::convertible_to<std::string_view> auto& s) { return std::string(std::string_view(s)); },
        [](const auto&) { return std::string("something else"); },                  // the else
    }(value);
}
//! [dispatch]

int main()
{
    int failures = 0;
    const auto check = [&](const std::string& got, std::string_view want) {
        std::cout << got << '\n';
        failures += got != want;
    };
    check(describe(true), "yes");
    check(describe(7), "whole 7");
    check(describe("text"), "text");
    check(describe(2.5), "something else");
    return failures == 0 ? 0 : 1;
}
