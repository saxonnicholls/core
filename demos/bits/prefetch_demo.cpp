//
//  prefetch_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/bits/prefetch.hpp>: a gather a[b[i]] that asks for a[b[i + d]] d steps ahead, for
//  reading and, in a scatter, for writing. The answers are the same with and without the hints; how much faster
//  is a matter for the access pattern and the machine. Exits non-zero if a result is not what it documents.
//

#include <snicholls/core/bits/prefetch.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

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
    std::printf("prefetch: ask for memory before it is needed\n");
    const std::size_t n = 1 << 16;
    std::vector<std::uint32_t> a(n), b(n), out(n);
    std::uint64_t x = 88172645463325252ULL;
    for (std::size_t i = 0; i < n; ++i) {
        a[i] = static_cast<std::uint32_t>(i * 7);
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        b[i] = static_cast<std::uint32_t>(x % n);
    }

    //! [prefetch]
    // Gather a[b[i]], asking for the element 16 steps ahead; the last 16 steps ask for nothing
    constexpr std::size_t ahead = 16;
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (i + ahead < n)
            bits::prefetch_read(&a[b[i + ahead]]);
        sum += a[b[i]];
    }
    // Scatter: out[b[i]] = i, the line wanted for writing and used once
    for (std::size_t i = 0; i < n; ++i) {
        if (i + ahead < n)
            bits::prefetch_write<bits::locality::none>(&out[b[i + ahead]]);
        out[b[i]] = static_cast<std::uint32_t>(i);
    }
    //! [prefetch]

    std::uint64_t plain = 0;
    for (std::size_t i = 0; i < n; ++i)
        plain += a[b[i]];
    expect(sum == plain, "the gather's sum is the same as without the hints");
    bool scattered = true;
    for (std::size_t i = 0; i < n; ++i)
        scattered = scattered && b[out[b[i]]] == b[i];
    expect(scattered, "the scatter wrote every slot it should");
    bits::prefetch_read<bits::locality::moderate>(nullptr);
    bits::prefetch_read<bits::locality::low>(a.data() + n);
    expect(true, "a prefetch of null or past the end does not fault");

    std::printf(failures == 0 ? "prefetch demo: ok\n" : "prefetch demo: %d FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
