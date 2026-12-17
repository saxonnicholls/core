//
//  mul_div.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `snicholls::detail::mul_div`: the exact quotient and remainder of a 256 x 256-bit product by a 256-bit divisor.
///
/// Since 0.46.0 a forward to `uint256::mul_divmod`, the public form, which holds the one 512-bit product and Knuth
/// division in core. Kept for `money/rate.hpp` and for code written against it before 0.46.0; new code calls
/// `uint256::mul_div`, `mul_div_rounding_up` or `mul_divmod`. Internal.

#ifndef snicholls_core_detail_mul_div_hpp
#define snicholls_core_detail_mul_div_hpp

#include <snicholls/core/uint256.hpp>

#include <optional>
#include <utility>

namespace snicholls::detail {

    /// The quotient and remainder of `a * b / d`, or `std::nullopt` when `d` is zero or the quotient needs more than
    /// 256 bits: `uint256::mul_divmod`.
    [[nodiscard]] constexpr std::optional<std::pair<uint256, uint256>> mul_div(const uint256& a, const uint256& b,
                                                                             const uint256& d) noexcept
    {
        return uint256::mul_divmod(a, b, d);
    }

} // namespace snicholls::detail

#endif // snicholls_core_detail_mul_div_hpp
