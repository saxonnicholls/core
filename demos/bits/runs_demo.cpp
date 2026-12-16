//
//  runs_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/bits/runs.hpp>: the suffix types of "mississippi" eight positions at a time, a type
//  carried through a run of equal letters by one addition, and the LMS positions written out from the type word.
//  Exits non-zero if a result is not what it documents.
//

#include <snicholls/core/bits/runs.hpp>

#include <snicholls/core/bits/lanes.hpp>
#include <snicholls/core/bits/swar.hpp>

#include <array>
#include <cstdint>
#include <cstdio>
#include <string_view>

namespace {

namespace bits = snicholls::bits;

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
    std::printf("runs: a flag carried through runs of equal neighbours\n");

    //! [runs]
    // Suffix types (S = 1): S if a letter is less than the next, L if greater, the next one's type if equal.
    // Lay positions out so that each one's neighbour is the bit below: bit j is position 10 - j
    constexpr std::string_view t = "mississippi";
    std::uint64_t less = 0, equal = 0;
    for (unsigned j = 1; j < t.size(); ++j) {
        const std::size_t p = t.size() - 1 - j;
        less |= std::uint64_t{t[p] < t[p + 1]} << j;
        equal |= std::uint64_t{t[p] == t[p + 1]} << j;
    }
    const std::uint64_t types = bits::inherit_through_runs(less, equal, false);   // the last suffix is L
    // LMS: an S whose predecessor (the bit above) is L. Written as positions from the end, lowest bit first
    std::array<std::uint32_t, 8> from_end{};
    const auto end = bits::write_positions(types & ~(types >> 1), std::uint32_t{0}, from_end.begin());
    //! [runs]
    const auto count = end - from_end.begin();
    std::printf("  types from the end: ");
    for (unsigned j = 0; j < t.size(); ++j)
        std::printf("%c", (types >> j) & 1 ? 'S' : 'L');
    std::printf("\n");
    expect(count == 3 && t.size() - 1 - from_end[0] == 7 && t.size() - 1 - from_end[1] == 4 && t.size() - 1 - from_end[2] == 1,
           "LMS suffixes at 7, 4 and 1");

    // "pp" is a run: the second p takes the type of the first p's neighbour, decided in the same addition
    expect(((types >> 1) & 1) == 0 && ((types >> 2) & 1) == 0, "both ps are L, through the run");

    // Eight positions a word with swar.hpp: bytes compared at once, flags gathered with lane_flags_to_mask
    const std::uint64_t x = 0x0101010101010101ULL * 'a', y = 0x0101010101010101ULL * 'b';
    expect(bits::lane_flags_to_mask<8>(bits::bytes_less(x, y).bits) == 0xff, "eight comparisons, one mask");

    std::printf(failures == 0 ? "runs demo: ok\n" : "runs demo: %d FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
