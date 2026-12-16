//
//  prefetch.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief A hint to fetch memory before it is used: `bits::prefetch_read` and `prefetch_write`.
/// \ingroup core
///
/// **Overview.** A scan that reads `a[b[i]]` waits on memory at every step, because `b[i]` is known only just
/// before `a[b[i]]` is read. Reading `b[i + d]` early and asking for `a[b[i + d]]` to be fetched lets `d` such
/// misses overlap. These functions are that request, in one place for the whole library: a hash map's lookup in
/// batches (`containers/byte_map.hpp`), the induced-sorting scans of a suffix array. They change no value: a
/// program is correct with or without them.
///
/// \snippet bits/prefetch_demo.cpp prefetch
///
/// The locality says how long the line should stay: `none` (use once, do not keep), `low`, `moderate`, `high`
/// (keep in every cache level, the default).
///
/// **Relationships.** `containers/byte_map.hpp`, `bits/marks.hpp`; the suffix array builders in `sequence/`. Group:
/// \ref core.
///
/// **Guarantees.** `constexpr` (nothing happens in constant evaluation), `noexcept`, no effect on any value. Any
/// address may be given, including one past an array's end or null: a prefetch never faults.
///
/// **Errors.** None.
///
/// **Performance.** Not benchmarked alone: whether it pays depends on the access pattern, and is measured where it is
/// used (`benchmarks/containers/byte_map_benchmark.cpp`).
///
/// **Tests and demos.** `tests/bits/prefetch_test.cpp`, `demos/bits/prefetch_demo.cpp`.
///
/// **Dependencies.** `<type_traits>` (`std::is_constant_evaluated`).
///
/// **Known issues.** GCC's and Clang's `__builtin_prefetch`. Elsewhere (MSVC) a no-op: its intrinsic needs a
/// platform header, which core does not include.
///
/// **Status.** New in 0.40.0; `byte_map`'s own prefetch moved here.

#ifndef snicholls_core_bits_prefetch_hpp
#define snicholls_core_bits_prefetch_hpp

#include <type_traits>

namespace snicholls::bits {

    /// \brief How long a prefetched line should stay in the caches.
    /// \ingroup core
    enum class locality : int {
        none = 0,      ///< Used once: do not keep it.
        low = 1,       ///< Keep it briefly.
        moderate = 2,  ///< Keep it a while.
        high = 3,      ///< Keep it in every level.
    };

    /// \brief Asks for the line holding `p` to be fetched, for reading.
    /// \ingroup core
    /// \tparam L How long to keep it.
    /// \param p Any address.
    template <locality L = locality::high>
    constexpr void prefetch_read([[maybe_unused]] const void* p) noexcept
    {
#if defined(__GNUC__) || defined(__clang__)
        if (!std::is_constant_evaluated())
            __builtin_prefetch(p, 0, static_cast<int>(L));
#endif
    }

    /// \brief Asks for the line holding `p` to be fetched, for writing.
    /// \ingroup core
    /// \tparam L How long to keep it.
    /// \param p Any address.
    template <locality L = locality::high>
    constexpr void prefetch_write([[maybe_unused]] const void* p) noexcept
    {
#if defined(__GNUC__) || defined(__clang__)
        if (!std::is_constant_evaluated())
            __builtin_prefetch(p, 1, static_cast<int>(L));
#endif
    }

} // namespace snicholls::bits

#endif /* snicholls_core_bits_prefetch_hpp */
