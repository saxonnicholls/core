//
//  symbols_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/sequence/symbols.hpp>: a string, a literal and a vector of token ids read the same way,
//  as unsigned symbols by position, and the default alphabet of each symbol type.
//  Exits non-zero if a result is not what it documents.
//

#include <snicholls/core/sequence/symbols.hpp>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace sq = snicholls::sequence;

int failures = 0;
void expect(bool ok, const char* what)
{
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAILED");
    if (!ok)
        ++failures;
}

} // namespace

int main()
{
    std::printf("symbols: any text as a sequence of unsigned symbols\n");

    //! [symbols]
    const std::string dna = "ACGTN";
    const std::vector<std::uint16_t> tokens{4021, 17, 4021};
    const auto d = sq::symbols(dna);       // a std::string_view: no copy
    const auto k = sq::symbols(tokens);    // a view of the vector
    const auto literal = sq::symbols("acgt");   // a literal's NUL is not a symbol
    //! [symbols]

    expect(std::ranges::size(d) == 5 && sq::symbol_at(d, 4) == 'N', "a string: five symbols, the last N");
    expect(std::ranges::size(k) == 3 && sq::symbol_at(k, 0) == 4021, "token ids: read as they are");
    expect(std::ranges::size(literal) == 4, "a literal: four symbols, not five");
    expect(sq::symbol_at(sq::symbols("\xe9"), 0) == 0xe9, "a char above 127 is a symbol above 127, never negative");
    expect(sq::default_alphabet_v<char> == 256 && sq::default_alphabet_v<std::uint16_t> == 65536,
           "default alphabets: 256 for text, 65536 for 16-bit tokens");
    expect(sq::default_alphabet_v<std::uint32_t> == 0, "32-bit symbols: the caller states the alphabet");

    std::printf(failures == 0 ? "symbols demo: ok\n" : "symbols demo: %d FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
