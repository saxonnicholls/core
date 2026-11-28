//
//  option_kind.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief `finance::option_kind` and `finance::exercise_style`: call or put, European or American.
/// \ingroup core
///
/// **Overview.** The two enumerations every option model names, in a header of their own so that a closed form
/// (`black76.hpp`, `bachelier.hpp`) does not pull in the lattice of `option_pricing.hpp`. A tier A formula takes the
/// kind as a template argument (`black76<option_kind::call>(...)`); a struct form or a solver takes it as a value.
///
/// \snippet finance/option_kind_demo.cpp option_kind
///
/// **Relationships.** `finance/option_pricing.hpp`, `finance/black76.hpp`, `finance/bachelier.hpp`. Group: \ref core.
///
/// **Guarantees.** One byte each; the values are stable.
///
/// **Errors.** None.
///
/// **Performance.** No run-time footprint beyond a byte.
///
/// **Tests and demos.** `tests/finance/option_kind_test.cpp`, `demos/finance/option_kind_demo.cpp`.
///
/// **Dependencies.** `<cstdint>`.
///
/// **Known issues.** None.
///
/// **Status.** Moved out of `option_pricing.hpp` in 0.29.0 (the same names, in the same namespace), stable.

#ifndef snicholls_core_finance_option_kind_hpp
#define snicholls_core_finance_option_kind_hpp

#include <cstdint>

namespace snicholls::finance {

    /// \brief A call or a put.
    /// \ingroup core
    enum class option_kind : std::uint8_t { call, put };

    /// \brief When the holder may exercise: at expiry only, or at any time up to it.
    /// \ingroup core
    enum class exercise_style : std::uint8_t { european, american };

} // namespace snicholls::finance

#endif // snicholls_core_finance_option_kind_hpp
