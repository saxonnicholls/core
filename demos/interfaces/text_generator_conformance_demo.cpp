//
//  text_generator_conformance_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/interfaces/text_generator_conformance.hpp>: the kit run over the reference through a probe, as an engine above core runs it over a model. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/interfaces/text_generator_conformance.hpp>
#include <snicholls/core/interfaces/text_generator_reference.hpp>

#include <cstdio>

using namespace snicholls;

namespace {
int failures = 0;
void check(bool ok, const char* what)
{
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok)
        ++failures;
}

// A probe: the implementation, made fresh for every check.
struct probe {
    scripted_text_generator impl{"scripted", 128, "jumps over the lazy dog."};
    auto& generator() { return impl; }
};
} // namespace

int main()
{
    std::printf("snicholls-core interfaces/text_generator_conformance.hpp demo\n");
    //! [kit]
    const capability_conformance_report report = run_text_generator_conformance<probe>();
    //! [kit]
    check(report.ok() && report.checks == 9, "the reference passes all nine checks");
    return failures == 0 ? 0 : 1;
}
