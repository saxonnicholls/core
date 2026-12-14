//
//  twin_bindings_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/twin/twin_bindings.hpp>: a price feed made by name at each of the three levels, the
//  default, an unknown name refused, a handle and the kit over every binding. Exits non-zero if anything is not as
//  documented.
//

#include <snicholls/core/twin/twin_bindings.hpp>

#include <cstdio>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {

//! [bindings]
// An interface names its twin; each implementation derives from it, and nothing else
struct price_feed {
    virtual ~price_feed() = default;
    static constexpr std::string_view twin_name() noexcept { return "price_feed"; }
    [[nodiscard]] virtual double price() const = 0;
};
struct replay final : price_feed {
    [[nodiscard]] double price() const override { return 100.0; }
};
struct live final : price_feed {
    [[nodiscard]] double price() const override { return 101.5; }
};

// What this program can make, fixed at compile time; the first is the default
using feeds = snicholls::twin_bindings<price_feed, snicholls::named<"replay", replay>, snicholls::named<"live", live>>;
using twins = snicholls::twin_table<feeds>;
//! [bindings]

} // namespace

int main()
{
    using namespace snicholls;
    std::printf("snicholls-core twin_bindings demo\n");

    const auto both = twins::make<"price_feed", "live">();                   // both names at compile time: no lookup
    const auto by_name = twins::make<"price_feed">("replay");                // the implementation from a config file
    const auto by_default = feeds::make("");                                  // nothing named: the default
    const auto typo = twins::make<"price_feed">("Live");                      // never the default instead
    auto handle = twins::make_from_text("price_feed:live").unwrap();         // neither known until run time
    std::printf("  live %.1f, replay %.1f, default %.1f\n", both->price(), (*by_name)->price(), (*by_default)->price());
    std::printf("  \"Live\": %s\n", std::string(twin_error_text(typo.unwrap_err_unchecked().code)).c_str());
    std::printf("  handle %s: %.1f\n", to_text(handle.key()).c_str(), twins::as<"price_feed">(handle).unwrap()->price());

    const auto fail = check_every_binding<feeds>([]<typename Impl>(std::type_identity<Impl>, std::string_view, std::unique_ptr<price_feed> f) {
        return f->price() > 0 ? std::vector<std::string>{} : std::vector<std::string>{"price not positive"};
    });
    std::printf("  every binding: %zu failures\n", fail.size());

    const bool ok = both->price() == 101.5 && (*by_name)->price() == 100.0 && (*by_default)->price() == 100.0 &&
                    typo.unwrap_err_unchecked().code == twin_errc::unknown_implementation && handle.key() == twin_key{"price_feed", "live"} &&
                    handle.release_as<price_feed>().is_ok() && !handle && fail.empty() && feeds::contains("live") && feeds::make_default()->price() == 100.0;
    std::printf(ok ? "twin_bindings demo: ok\n" : "twin_bindings demo: FAILED\n");
    return ok ? 0 : 1;
}
