//
//  prefetch_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/bits/prefetch.hpp>: callable in constant evaluation (where it does nothing), noexcept,
//  every locality, any address including null and one past the end, and no effect on the values around it.
//

#include <snicholls/core/bits/prefetch.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <numeric>

namespace {

namespace bits = snicholls::bits;

constexpr int sum_with_prefetch()
{
    std::array<int, 8> a{1, 2, 3, 4, 5, 6, 7, 8};
    int s = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        bits::prefetch_read(a.data() + i + 1);
        bits::prefetch_write<bits::locality::none>(a.data() + i);
        s += a[i];
    }
    return s;
}
static_assert(sum_with_prefetch() == 36);
static_assert(noexcept(bits::prefetch_read(nullptr)) && noexcept(bits::prefetch_write<bits::locality::low>(nullptr)));

TEST(BitsPrefetch, ChangesNothingForAnyAddressOrLocality)
{
    std::array<int, 64> a{};
    std::iota(a.begin(), a.end(), 0);
    const auto before = a;
    bits::prefetch_read(nullptr);
    bits::prefetch_write(nullptr);
    bits::prefetch_read<bits::locality::none>(a.data());
    bits::prefetch_read<bits::locality::low>(a.data() + 16);
    bits::prefetch_read<bits::locality::moderate>(a.data() + 32);
    bits::prefetch_write<bits::locality::high>(a.data() + a.size());   // one past the end: a prefetch never faults
    EXPECT_EQ(a, before);
    EXPECT_EQ(sum_with_prefetch(), 36);
}

} // namespace
