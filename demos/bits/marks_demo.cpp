//
//  marks_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/bits/marks.hpp>: a "done" flag kept in the top bit of the indices of a permutation, so
//  following its cycles needs no array of flags; and a mark at bit 39 of a 40-bit index in a 64-bit word. Every
//  function is used. Exits non-zero if a result is not what it documents.
//

#include <snicholls/core/bits/marks.hpp>

#include <array>
#include <cstdint>
#include <cstdio>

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
    std::printf("marks: a flag in the top bit of an index\n");

    //! [marks]
    // Count the cycles of a permutation, marking each index visited in place, then strip the marks
    std::array<std::uint32_t, 8> next{3, 0, 4, 1, 2, 6, 5, 7};
    int cycles = 0;
    for (std::uint32_t start = 0; start < next.size(); ++start) {
        if (bits::is_marked(next[start]))
            continue;
        ++cycles;
        for (std::uint32_t i = start; !bits::is_marked(next[i]);) {
            const std::uint32_t j = next[i];
            next[i] = bits::with_mark(j);
            i = j;
        }
    }
    for (auto& x : next)
        x = bits::without_mark(x);
    //! [marks]
    expect(cycles == 4 && next[0] == 3 && next[7] == 7, "four cycles; the permutation is unchanged once the marks are stripped");

    // An induced-sorting slot: the index with "induce from here" set on a condition, consumed by a toggle
    const std::uint32_t slot = bits::mark_if(std::uint32_t{1234}, 'a' < 'b');
    expect(bits::is_marked(slot) && bits::toggle_mark(slot) == 1234, "mark_if sets on a condition, toggle_mark consumes it");
    expect(bits::mark_if(std::uint32_t{1234}, false) == 1234, "mark_if leaves the index alone when the condition fails");

    // A 40-bit index in a 64-bit word: the mark is bit 39, and the bits above are left as they are
    const std::uint64_t packed = (std::uint64_t{0xab} << 56) | 1000;
    const std::uint64_t marked = bits::with_mark<40>(packed);
    expect(marked == (packed | bits::mark_v<40, std::uint64_t>) && bits::is_marked<40>(marked), "a 40-bit mark is bit 39");
    expect(bits::without_mark<40>(marked) == packed, "the high byte survives marking and unmarking");

    std::printf(failures == 0 ? "marks demo: ok\n" : "marks demo: %d FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
