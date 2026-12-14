//
//  json_twin.hpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//

/// \file
/// \brief JSON as a named twin: `core_json_bindings`, what each model says about itself (`json_model_selection`), and
///        `check_json_twins`, the kit over every bound model, directly and made by name through the interface.
/// \ingroup core
///
/// **Overview.** The JSON contract (`concepts/json.hpp`, `interfaces/json.hpp`) is the first to be made by name. Its
/// twin is `"json_value"`; core binds its own model as `"core"`, the default. A program that also has nlohmann binds it
/// beside core's (core-adapters, from 0.2.0, provides those bindings) and makes whichever a key, a configuration file or
/// `twin_select` names. Each model says what it can do in `json_model_selection<J>`, a specialisation next to the
/// model, and `check_json_twins` checks every model a program can make: the kit on the model itself, the strict kit
/// through the interface on a value made by name, and every capability it claims.
///
/// \snippet interfaces/json_twin_demo.cpp twin
///
/// **Core's model** keeps an object's members in the order written and parses during constant evaluation; it reads
/// 256 levels, not 1024, so it does not claim `deep_nesting`.
///
/// **Relationships.** `twin/twin_bindings.hpp`, `twin/twin_selection.hpp`, `interfaces/json.hpp`,
/// `interfaces/json_conformance.hpp`. Group: \ref core.
///
/// **Guarantees.** As the parts: bindings checked at compile time; the kit returns, reporting what a model throws.
///
/// **Errors.** `check_json_twins` reports; it does not throw.
///
/// **Performance.** Not applicable: a test.
///
/// **Tests and demos.** `tests/interfaces/json_twin_test.cpp`, `demos/interfaces/json_twin_demo.cpp`.
///
/// **Dependencies.** `basic_type_registry.hpp`, `concepts/json.hpp`, `interfaces/json.hpp`,
/// `interfaces/json_conformance.hpp`, `json/json_value.hpp`, `twin/twin_bindings.hpp`, `twin/twin_selection.hpp`;
/// `<string>`, `<string_view>`, `<type_traits>`, `<vector>`.
///
/// **Known issues.** None.
///
/// **Status.** New in 0.36.0.

#ifndef snicholls_core_interfaces_json_twin_hpp
#define snicholls_core_interfaces_json_twin_hpp

#include <snicholls/core/basic_type_registry.hpp>
#include <snicholls/core/concepts/json.hpp>
#include <snicholls/core/interfaces/json.hpp>
#include <snicholls/core/interfaces/json_conformance.hpp>
#include <snicholls/core/json/json_value.hpp>
#include <snicholls/core/twin/twin_bindings.hpp>
#include <snicholls/core/twin/twin_selection.hpp>

#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace snicholls {

    /// \brief What a JSON model says about itself; specialise it next to the model.
    /// \ingroup core
    /// \tparam J The model.
    template <json_value J>
    struct json_model_selection {
        /// \brief Nothing claimed, available, rank 0.
        static constexpr twin_selection<json_capability> value{};
    };

    /// \brief Core's model: keeps member order, parses during constant evaluation.
    /// \ingroup core
    template <>
    struct json_model_selection<basic_json_value> {
        /// \brief Its description.
        static constexpr twin_selection<json_capability> value{
            .provides = {json_capability::keeps_member_order, json_capability::compile_time_parse}};
    };

    /// \brief The adapter over a model is described by the model.
    /// \ingroup core
    /// \tparam J The model.
    template <json_value J>
    struct twin_selection_traits<json_value_adapter<J>> {
        /// \brief The model's description.
        static constexpr twin_selection<json_capability> value = json_model_selection<J>::value;
    };

    /// \brief Core's bindings of the JSON twin: its own model, `"core"`, the default.
    /// \ingroup core
    using core_json_bindings = twin_bindings<json_value_interface, named<"core", json_value_adapter<basic_json_value>>>;

    namespace detail {
        template <typename Impl>
        struct json_adapter_model {
            using type = void;
        };
        template <typename J>
        struct json_adapter_model<json_value_adapter<J>> {
            using type = J;
        };
    } // namespace detail

    /// \brief The kit over every bound JSON model: for each, the kit on the model itself (when it is an adapter over a
    ///        model), the strict kit through the interface on a value made by its name, and every capability it claims.
    /// \ingroup core
    /// \tparam Bindings The bindings of `json_value_interface`.
    /// \return What failed, each line prefixed with the model's name; empty when every model conforms.
    template <typename Bindings>
    [[nodiscard]] std::vector<std::string> check_json_twins()
    {
        static_assert(std::is_same_v<typename Bindings::interface_type, json_value_interface>, "snicholls::check_json_twins: bindings of json_value_interface");
        return check_every_binding<Bindings>([]<typename Impl>(std::type_identity<Impl>, std::string_view, std::unique_ptr<json_value_interface> made) {
            constexpr twin_selection<json_capability> s = twin_selection_of<Impl, json_capability>();
            std::vector<std::string> fail;
            const auto add = [&](std::string_view path, const std::vector<std::string>& lines) {
                for (const std::string& line : lines)
                    fail.push_back(std::string(path) + line);
            };
            using model = typename detail::json_adapter_model<Impl>::type;
            if constexpr (!std::is_void_v<model>) {
                add("model: ", check_json_value<model>());
                add("model: ", check_json_claims<model>(s.provides));
            } else if (s.provides.contains(json_capability::compile_time_parse)) {
                fail.emplace_back("claims compile_time_parse, which cannot be checked without a model");
            }
            const any_json_value prototype(std::move(made));
            add("interface: ", check_json_interface(prototype));
            add("interface: ", check_json_claims_with<any_json_value>(json_interface_maker{prototype}, s.provides));
            return fail;
        });
    }

} // namespace snicholls

#endif // snicholls_core_interfaces_json_twin_hpp
