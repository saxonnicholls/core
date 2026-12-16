//
//  suffix_array_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/sequence/suffix_array.hpp>: the suffix array of a DNA string by SA-IS, the suffixes it
//  orders, the range of suffixes that start with a pattern, and the final induced sort run block by block as a
//  parallel driver would, with the same result. Exits non-zero if a result is not what it documents.
//

#include <snicholls/core/sequence/suffix_array.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string_view>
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
    std::printf("suffix_array: SA-IS into the caller's storage\n");

    //! [sa_is]
    constexpr std::string_view dna = "GATTACAGATTACA";
    std::vector<std::uint32_t> sa(dna.size());
    std::vector<std::uint32_t> work(sq::sa_is_work_size(dna.size(), 256));
    const auto built = sq::sa_is(dna, std::span(sa), std::span(work));   // the alphabet: all 256 bytes
    //! [sa_is]
    expect(built.is_ok(), "built");
    for (std::size_t i = 0; i < 4; ++i)
        std::printf("    sa[%zu] = %2u  %.*s\n", i, sa[i], static_cast<int>(dna.size() - sa[i]), dna.data() + sa[i]);

    std::vector<std::uint32_t> naive(dna.size());
    sq::naive_suffix_array(dna, std::span(naive));
    expect(sa == naive, "equal to sorting the suffixes");
    expect(sa[0] == 13 && sa[1] == 11, "smallest: A, then ACA (the shorter suffix first)");

    // Every occurrence of a pattern is one contiguous range of the suffix array.
    const std::string_view pattern = "ATTA";
    auto starts = [&](std::uint32_t p) { return dna.substr(p).starts_with(pattern); };
    const auto first = std::find_if(sa.begin(), sa.end(), starts);
    const auto last = std::find_if_not(first, sa.end(), starts);
    expect(last - first == 2 && *first == 8 && *(first + 1) == 1, "ATTA at 8 and 1, neighbours in sa");

    // The final induced sort as a parallel driver runs it: rounds of four entries, each gathered (here in one
    // piece; workers could split it) and placed in order.
    std::vector<std::uint32_t> by_blocks(dna.size()), heads(256);
    std::vector<sq::induced<std::uint32_t>> cache(4);
    expect(sq::sort_lms(dna, 256, std::span(by_blocks), std::span(work)).is_ok(), "sort_lms");
    sq::bucket_heads(dna, std::span(heads));
    sq::induce_seed(dna, std::span(by_blocks), std::span(heads));
    for (std::size_t f = 0; f < dna.size(); f += 4) {
        const std::size_t l = std::min(dna.size(), f + 4);
        sq::gather_l(dna, std::span(by_blocks), f, l, std::span(cache));
        sq::place_l(dna, std::span(by_blocks), f, l, std::span(cache), std::span(heads));
    }
    sq::bucket_tails(dna, std::span(heads));
    for (std::size_t l = dna.size(); l > 0;) {
        const std::size_t f = l > 4 ? l - 4 : 0;
        sq::gather_s(dna, std::span(by_blocks), f, l, std::span(cache));
        sq::place_s(dna, std::span(by_blocks), f, l, std::span(cache), std::span(heads));
        l = f;
    }
    expect(by_blocks == sa, "block by block: the same suffix array");

    std::vector<std::uint32_t> short_sa(3);
    expect(sq::sa_is(dna, std::span(short_sa), std::span(work)).unwrap_err() == sq::suffix_array_error::short_output,
           "a short output is an error, not an overrun");

    std::printf(failures == 0 ? "suffix_array demo: ok\n" : "suffix_array demo: %d FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
