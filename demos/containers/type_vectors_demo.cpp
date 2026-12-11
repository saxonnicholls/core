//
//  type_vectors_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/containers/type_vectors.hpp>: a batch of mixed market events, one array per kind,
//  handed over kind by kind as a GPU batch would be. Exits non-zero if a result is not the one documented.
//

#include <snicholls/core/containers/type_vectors.hpp>

#include <snicholls/core/overloaded.hpp>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <type_traits>
#include <utility>

namespace {

struct trade {
    double price = 0;
    double quantity = 0;
    friend constexpr bool operator==(const trade&, const trade&) = default;
};
struct quote {
    double bid = 0;
    double ask = 0;
    friend constexpr bool operator==(const quote&, const quote&) = default;
};
struct cancel {
    std::uint64_t order_id = 0;
    friend constexpr bool operator==(const cancel&, const cancel&) = default;
};

// What a device would do with one kind: here, on the host, a loop over plain contiguous data.
double kernel(std::span<const trade> t)
{
    double notional = 0;
    for (const trade& x : t)
        notional += x.price * x.quantity;
    return notional;
}
double kernel(std::span<const quote> q)
{
    double spread = 0;
    for (const quote& x : q)
        spread += x.ask - x.bid;
    return spread;
}
double kernel(std::span<const cancel> c) { return static_cast<double>(c.size()); }

} // namespace

int main()
{
    using snicholls::overloaded;
    using namespace snicholls::containers;
    std::printf("snicholls-core type_vectors demo\n");
    bool ok = true;

    //! [type_vectors]
    // Mixed events, one contiguous array per kind; the kind of each call is settled by the compiler.
    type_vectors<trade, quote, cancel> events;
    events.reserve(1024);
    events.push_back(trade{100.0, 2.0});
    events.push_back(quote{99.5, 100.5});
    events.emplace_back<trade>(101.0, 1.0);
    events.push_back(cancel{42});

    // One callable per kind: overloaded{...} picks by type, no tag and no branch per element.
    double notional = 0;
    events.for_each(overloaded{
        [&](const trade& t) { notional += t.price * t.quantity; },
        [](const auto&) {},
    });

    // Batching to a device: each kind once, as a span of plain data (one kernel launch per kind).
    double results[3] = {};
    int launch = 0;
    std::as_const(events).for_each_span([&](auto batch) { results[launch++] = kernel(batch); });
    //! [type_vectors]

    std::printf("  %zu events: %zu trades, %zu quotes, %zu cancels; notional %.1f\n", events.size(),
                events.of<trade>().size(), events.of<quote>().size(), events.of<cancel>().size(), notional);
    std::printf("  kernels: notional %.1f, spread %.1f, cancels %.0f\n", results[0], results[1], results[2]);
    ok = ok && events.size() == 4 && notional == 301.0 && results[0] == 301.0 && results[1] == 1.0 && results[2] == 1.0;

    // for_each can change elements, and so can for_each_span.
    events.for_each(overloaded{[](trade& t) { t.quantity *= 10; }, [](auto&) {}});
    events.for_each_span(overloaded{[](std::span<quote> q) { for (quote& x : q) x.ask -= 0.25; }, [](auto) {}});
    std::printf("  scaled: first trade quantity %.0f, quote ask %.2f\n", events.of<trade>()[0].quantity,
                events.of<quote>()[0].ask);
    ok = ok && events.of<trade>()[0].quantity == 20.0 && events.of<quote>()[0].ask == 100.25;

    // erase_if with one predicate per kind; the survivors keep their order.
    const std::size_t removed = events.erase_if(overloaded{
        [](const trade& t) { return t.price > 100.5; },
        [](const cancel&) { return true; },
        [](const quote&) { return false; },
    });
    std::printf("  erased %zu, %zu left\n", removed, events.size());
    ok = ok && removed == 2 && events.size() == 2;

    // The fixed-capacity form: no allocation, and trivially copyable, so one copy moves the batch to a device.
    inplace_type_vectors<64, trade, quote, cancel> fixed;
    fixed.push_back(trade{100.0, 2.0});
    fixed.push_back(cancel{7});
    decltype(fixed) on_device;
    std::memcpy(static_cast<void*>(&on_device), &fixed, sizeof fixed);
    static_assert(std::is_trivially_copyable_v<decltype(fixed)>);
    std::printf("  inplace batch: %zu bytes, copied as bytes and equal %d\n", sizeof fixed, on_device == fixed);
    ok = ok && on_device == fixed && !fixed.empty();

    // A type_list names the kinds as well, and holds<T> asks whether a type is one of them.
    using kinds = snicholls::meta::type_list<trade, quote>;
    snicholls::meta::rename_t<kinds, type_vectors> two;
    static_assert(decltype(two)::holds<trade> && !decltype(two)::holds<cancel>);
    static_assert(std::is_same_v<decltype(two)::types, kinds>);

    events.clear();
    std::printf("  after clear: empty %d\n", events.empty());
    ok = ok && events.empty() && two.empty();

    std::printf(ok ? "type_vectors demo: ok\n" : "type_vectors demo: FAILED\n");
    return ok ? 0 : 1;
}
