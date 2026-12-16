//
//  parallel_suffix_array_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/sequence/parallel_suffix_array.hpp>: the suffix array of a text by SA-IS with its passes
//  run as blocks by a runner. Core starts no threads; this demo's runner runs the blocks one after another, then last
//  to first, and the suffix array is sa_is's either way. Exits non-zero if a result is not what it documents.
//

#include <snicholls/core/sequence/parallel_suffix_array.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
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

// A runner may run the blocks in any order, or at once; a thread pool goes here.
struct last_to_first {
    template <typename F>
    void operator()(std::size_t count, F&& f) const
    {
        for (std::size_t i = count; i-- > 0;)
            f(i);
    }
};

} // namespace

int main()
{
    std::printf("parallel_suffix_array: SA-IS with its passes run as blocks\n");

    std::string text;
    for (int i = 0; i < 400; ++i)
        text += i % 3 == 0 ? "GATTACA" : i % 3 == 1 ? "GATTCCA" : "TACAGAT";

    //! [sa_is_parallel]
    const sq::parallel_layout layout{4, 256};  // four blocks a round, as for four threads
    std::vector<std::uint32_t> sa(text.size());
    std::vector<std::uint32_t> work(sq::sa_is_work_size(text.size(), 256));
    std::vector<std::uint32_t> scratch(sq::parallel_scratch_size(256, layout));
    const auto built = sq::sa_is_parallel(text, 256, std::span(sa), std::span(work), std::span(scratch), layout,
                                          sq::sequential_runner{});
    //! [sa_is_parallel]
    expect(built.is_ok(), "built with the sequential runner");

    std::vector<std::uint32_t> reference(text.size());
    expect(sq::sa_is(text, std::span(reference), std::span(work)).is_ok() && sa == reference,
           "equal to sa_is");

    std::vector<std::uint32_t> backwards(text.size());
    expect(sq::sa_is_parallel(text, 256, std::span(backwards), std::span(work), std::span(scratch), layout,
                              last_to_first{})
                   .is_ok() &&
               backwards == reference,
           "blocks run last to first: the same suffix array");

    std::vector<std::uint32_t> little(1);
    const auto refused = sq::sa_is_parallel(text, 256, std::span(sa), std::span(work), std::span(little), layout,
                                            sq::sequential_runner{});
    expect(!refused.is_ok() && refused.unwrap_err() == sq::suffix_array_error::short_scratch,
           "too little scratch: short_scratch");

    std::printf("%s\n", failures == 0 ? "parallel_suffix_array: all ok" : "parallel_suffix_array: FAILED");
    return failures == 0 ? 0 : 1;
}
