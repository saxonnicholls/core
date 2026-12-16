//
//  lcp_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/sequence/lcp.hpp>: the LCP array of a text by Kasai and by Phi, the longest repeat read
//  from it, and the number of distinct substrings. Exits non-zero if a result is not what it documents.
//

#include <snicholls/core/sequence/lcp.hpp>

#include <snicholls/core/sequence/suffix_array.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <numeric>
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
    std::printf("lcp: longest common prefixes of neighbouring suffixes\n");

    constexpr std::string_view text = "to be or not to be";
    std::vector<std::uint32_t> sa(text.size()), work(256);
    expect(sq::sa_is(text, std::span(sa), std::span(work)).is_ok(), "suffix array");

    //! [lcp]
    std::vector<std::uint32_t> lcp(text.size()), rank(text.size());
    sq::kasai(text, std::span<const std::uint32_t>(sa), std::span(lcp), std::span(rank));

    // Phi: the permuted LCP in one array, then in suffix-array order
    std::vector<std::uint32_t> plcp(text.size()), lcp2(text.size());
    sq::plcp_phi(text, std::span<const std::uint32_t>(sa), std::span(plcp));
    sq::lcp_from_plcp(std::span<const std::uint32_t>(sa), std::span<const std::uint32_t>(plcp), std::span(lcp2));
    //! [lcp]
    expect(lcp == lcp2, "Kasai and Phi agree");

    const auto top = std::max_element(lcp.begin(), lcp.end());
    const std::size_t at = sa[static_cast<std::size_t>(top - lcp.begin())];
    std::printf("    longest repeat: \"%.*s\"\n", static_cast<int>(*top), text.data() + at);
    expect(text.substr(at, *top) == "to be", "the longest repeat is \"to be\"");

    // Each suffix adds its length less its LCP with its neighbour as new substrings.
    const std::size_t n = text.size();
    const std::size_t distinct = n * (n + 1) / 2 - std::accumulate(lcp.begin(), lcp.end(), std::size_t{0});
    std::size_t brute = 0;
    {
        std::vector<std::string_view> all;
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t len = 1; i + len <= n; ++len)
                all.push_back(text.substr(i, len));
        std::sort(all.begin(), all.end());
        brute = static_cast<std::size_t>(std::unique(all.begin(), all.end()) - all.begin());
    }
    std::printf("    distinct substrings: %zu\n", distinct);
    expect(distinct == brute, "distinct substrings from the LCP equal a brute-force count");
    expect(sq::lcp_of(text, 0, 13) == 5, "lcp_of: positions 0 and 13 share \"to be\"");

    std::printf(failures == 0 ? "lcp demo: ok\n" : "lcp demo: %d FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
