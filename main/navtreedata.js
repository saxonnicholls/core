/*
 @licstart  The following is the entire license notice for the JavaScript code in this file.

 The MIT License (MIT)

 Copyright (C) 1997-2020 by Dimitri van Heesch

 Permission is hereby granted, free of charge, to any person obtaining a copy of this software
 and associated documentation files (the "Software"), to deal in the Software without restriction,
 including without limitation the rights to use, copy, modify, merge, publish, distribute,
 sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions:

 The above copyright notice and this permission notice shall be included in all copies or
 substantial portions of the Software.

 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
 BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
 DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

 @licend  The above is the entire license notice for the JavaScript code in this file
*/
var NAVTREE =
[
  [ "snicholls-core", "index.html", [
    [ "Why", "index.html#autotoc_md1", null ],
    [ "What is here", "index.html#autotoc_md2", [
      [ "Foundations", "index.html#autotoc_md3", null ],
      [ "Money, time and markets", "index.html#autotoc_md4", null ],
      [ "State machines and functional programming", "index.html#autotoc_md5", null ],
      [ "Mathematics and numerics", "index.html#autotoc_md6", null ],
      [ "Tracking, geometry and distances", "index.html#autotoc_md7", null ],
      [ "Capability contracts", "index.html#autotoc_md8", null ],
      [ "Machine learning (experimental)", "index.html#autotoc_md9", null ],
      [ "Tokenizer throughput", "index.html#autotoc_md10", null ]
    ] ],
    [ "Using it", "index.html#autotoc_md11", [
      [ "Two copies in one build", "index.html#autotoc_md12", null ]
    ] ],
    [ "Building and testing", "index.html#autotoc_md13", null ],
    [ "Licence", "index.html#autotoc_md14", null ],
    [ "snicholls::result - Rust's <span class=\"tt\">Result&lt;V, E&gt;</span>, zero overhead, rethrowable, with traced errors", "md__2home_2runner_2work_2core_2core_2RESULT__PLAN.html", [
      [ "Decisions", "md__2home_2runner_2work_2core_2core_2RESULT__PLAN.html#autotoc_md16", null ],
      [ "Per-call choices", "md__2home_2runner_2work_2core_2core_2RESULT__PLAN.html#autotoc_md17", null ],
      [ "API at a glance", "md__2home_2runner_2work_2core_2core_2RESULT__PLAN.html#autotoc_md18", null ],
      [ "Layout guarantees (tests/result_test.cpp)", "md__2home_2runner_2work_2core_2core_2RESULT__PLAN.html#autotoc_md19", null ],
      [ "Performance", "md__2home_2runner_2work_2core_2core_2RESULT__PLAN.html#autotoc_md20", null ],
      [ "Interop", "md__2home_2runner_2work_2core_2core_2RESULT__PLAN.html#autotoc_md21", null ],
      [ "Open items", "md__2home_2runner_2work_2core_2core_2RESULT__PLAN.html#autotoc_md22", null ]
    ] ],
    [ "Patterns", "patterns.html", [
      [ "Principles behind every pattern", "patterns.html#autotoc_md23", null ],
      [ "Errors", "patterns.html#autotoc_md25", [
        [ "Expected failure is a value: <span class=\"tt\">result&lt;V, E&gt;</span>", "patterns.html#autotoc_md26", null ],
        [ "Errors for logs: <span class=\"tt\">traced&lt;E&gt;</span>", "patterns.html#autotoc_md27", null ]
      ] ],
      [ "Capabilities: a contract, its twin, a reference and a kit", "patterns.html#autotoc_md29", [
        [ "Made by name, chosen by what it can do: named twins", "patterns.html#autotoc_md30", null ]
      ] ],
      [ "Messages: a transport, a codec, and a handler with no type erasure", "patterns.html#autotoc_md32", null ],
      [ "State machines", "patterns.html#autotoc_md34", [
        [ "A machine is a table", "patterns.html#autotoc_md35", null ],
        [ "Save, load and draw it", "patterns.html#autotoc_md36", null ],
        [ "Lifecycles that read as the domain", "patterns.html#autotoc_md37", null ],
        [ "Machines, functionally", "patterns.html#autotoc_md38", null ]
      ] ],
      [ "Presentation is an attribute of the type", "patterns.html#autotoc_md40", null ],
      [ "Printing", "patterns.html#autotoc_md42", [
        [ "One message, one write", "patterns.html#autotoc_md43", null ],
        [ "A type that prints itself", "patterns.html#autotoc_md44", null ]
      ] ],
      [ "Dispatch over types and values", "patterns.html#autotoc_md46", [
        [ "Overload sets, never <span class=\"tt\">if constexpr</span> chains", "patterns.html#autotoc_md47", null ],
        [ "Values with <span class=\"tt\">constexpr_for</span>, types with <span class=\"tt\">type_list</span>", "patterns.html#autotoc_md48", null ],
        [ "Arguments that exist only at run time", "patterns.html#autotoc_md49", null ]
      ] ],
      [ "Reflection over plain aggregates", "patterns.html#autotoc_md51", null ],
      [ "Tables built by the compiler", "patterns.html#autotoc_md53", null ],
      [ "Exact numbers, time and identity", "patterns.html#autotoc_md55", [
        [ "Money is exact", "patterns.html#autotoc_md56", null ],
        [ "Time is explicit", "patterns.html#autotoc_md57", null ],
        [ "Identity is a type", "patterns.html#autotoc_md58", null ],
        [ "Secrets do not leak", "patterns.html#autotoc_md59", null ]
      ] ],
      [ "Dated money: one cash flow", "patterns.html#autotoc_md61", null ],
      [ "Statistics that merge", "patterns.html#autotoc_md63", [
        [ "Randomness that reproduces", "patterns.html#autotoc_md64", null ]
      ] ],
      [ "Attribution: who moved the number", "patterns.html#autotoc_md66", null ],
      [ "One formula for every number: <span class=\"tt\">math::op</span>, duals and the symbolic tier", "patterns.html#autotoc_md68", null ],
      [ "Jacobians from the model, metrics that differentiate", "patterns.html#autotoc_md70", null ],
      [ "Functional programming, at compile time", "patterns.html#autotoc_md72", [
        [ "Functions that return functions", "patterns.html#autotoc_md73", null ],
        [ "Folds, unfolds and laziness", "patterns.html#autotoc_md74", null ],
        [ "Type classes and effects", "patterns.html#autotoc_md75", null ],
        [ "OCaml's pipes and functors", "patterns.html#autotoc_md76", null ],
        [ "Parsers from combinators", "patterns.html#autotoc_md77", null ],
        [ "Classics, written in C++", "patterns.html#autotoc_md78", null ],
        [ "An interpreter: algebraic data types and pattern matching", "patterns.html#autotoc_md79", null ],
        [ "Effects: railway, state, reader and writer", "patterns.html#autotoc_md80", null ],
        [ "Rust's vocabulary", "patterns.html#autotoc_md81", null ],
        [ "Rewriting and point-wise functions", "patterns.html#autotoc_md82", null ]
      ] ],
      [ "Signals at compile time", "patterns.html#autotoc_md84", null ],
      [ "Fixed sizes for the device", "patterns.html#autotoc_md86", null ],
      [ "Containers keyed by identity", "patterns.html#autotoc_md88", null ],
      [ "Hashing: the right hash for the job", "patterns.html#autotoc_md90", null ],
      [ "Linear algebra: one interface, a backend chosen by type", "patterns.html#autotoc_md92", null ],
      [ "Machine learning as small, composable kernels", "patterns.html#autotoc_md94", null ],
      [ "Optimisation, sparse systems and distances", "patterns.html#autotoc_md96", null ],
      [ "Estimation: tracking a moving thing", "patterns.html#autotoc_md98", null ],
      [ "Stochastic control and pricing", "patterns.html#autotoc_md100", null ],
      [ "Orderings, subsets and assignments", "patterns.html#autotoc_md102", null ],
      [ "Bits: one word, typed", "patterns.html#autotoc_md104", null ],
      [ "Pipelines of stages", "patterns.html#autotoc_md106", null ],
      [ "Retrying", "patterns.html#autotoc_md108", null ],
      [ "Preferences tried in order: a waterfall", "patterns.html#autotoc_md110", null ],
      [ "Debouncing and throttling", "patterns.html#autotoc_md112", null ],
      [ "Text: one writer, three outputs", "patterns.html#autotoc_md114", null ],
      [ "Escaping and encoding", "patterns.html#autotoc_md116", null ],
      [ "Showcase: the whole library at work", "patterns.html#patterns_showcase", null ]
    ] ],
    [ "lodash to snicholls-core", "lodash.html", [
      [ "Array", "lodash.html#autotoc_md118", null ],
      [ "Collection", "lodash.html#autotoc_md119", null ],
      [ "Date", "lodash.html#autotoc_md120", null ],
      [ "Function", "lodash.html#autotoc_md121", null ],
      [ "Lang", "lodash.html#autotoc_md122", null ],
      [ "Math", "lodash.html#autotoc_md123", null ],
      [ "Number", "lodash.html#autotoc_md124", null ],
      [ "Object", "lodash.html#autotoc_md125", null ],
      [ "Seq", "lodash.html#autotoc_md126", null ],
      [ "String", "lodash.html#autotoc_md127", null ],
      [ "Util", "lodash.html#autotoc_md128", null ],
      [ "Planned: object paths", "lodash.html#autotoc_md129", null ]
    ] ],
    [ "Topics", "topics.html", "topics" ],
    [ "Namespaces", "namespaces.html", [
      [ "Namespace List", "namespaces.html", "namespaces_dup" ],
      [ "Namespace Members", "namespacemembers.html", [
        [ "All", "namespacemembers.html", "namespacemembers_dup" ],
        [ "Functions", "namespacemembers_func.html", "namespacemembers_func" ],
        [ "Variables", "namespacemembers_vars.html", "namespacemembers_vars" ],
        [ "Typedefs", "namespacemembers_type.html", null ],
        [ "Enumerations", "namespacemembers_enum.html", null ]
      ] ]
    ] ],
    [ "Concepts", "concepts.html", "concepts" ],
    [ "Classes", "annotated.html", [
      [ "Class List", "annotated.html", "annotated_dup" ],
      [ "Class Index", "classes.html", null ],
      [ "Class Hierarchy", "hierarchy.html", "hierarchy" ],
      [ "Class Members", "functions.html", [
        [ "All", "functions.html", "functions_dup" ],
        [ "Functions", "functions_func.html", "functions_func" ],
        [ "Variables", "functions_vars.html", "functions_vars" ],
        [ "Typedefs", "functions_type.html", "functions_type" ],
        [ "Enumerations", "functions_enum.html", null ],
        [ "Related Symbols", "functions_rela.html", "functions_rela" ]
      ] ]
    ] ],
    [ "Files", "files.html", [
      [ "File List", "files.html", "files_dup" ],
      [ "File Members", "globals.html", [
        [ "All", "globals.html", null ],
        [ "Macros", "globals_defs.html", null ]
      ] ]
    ] ]
  ] ]
];

var NAVTREEINDEX =
[
"accumulators_8hpp.html",
"classsnicholls_1_1basic__memory__onramp__provider.html#a0235cc17e4c18b6fa1b3994bf76c8c85",
"classsnicholls_1_1containers_1_1byte__map.html#acc64b58444091935504ca34e10bd9361",
"classsnicholls_1_1containers_1_1offset__ptr.html#a6f873f64e495f01daabb1b8037a7ff52",
"classsnicholls_1_1fsm_1_1sm.html#acd347cb7e8f40f6d4dacb7b767d1198e",
"classsnicholls_1_1key__store__adapter.html#add83412618e3e34fd189d265d8c20251",
"classsnicholls_1_1memory__message__sender.html",
"classsnicholls_1_1onramp__provider__interface.html#a96a898b6308fb6f66684ff6c83383a5a",
"classsnicholls_1_1result__terminates_1_1result.html#a5d8bcb466466982a360cee6a54bf7ed9",
"classsnicholls_1_1signer__interface.html#a03be2d2ff0361040da7128963a152f5f",
"classsnicholls_1_1token__verifier__interface.html#a6d60eab606156f48c3d672437963ee90",
"classsnicholls_1_1uuid__generator__adapter.html",
"conceptsnicholls_1_1pipeline_1_1stage__spec.html",
"functions_p.html",
"group__core.html#ga16b0d838ea3260d7a8f3f8b39b446476",
"group__core.html#ga33d28592eea148f5da31cd6c987278c5",
"group__core.html#ga55f2c1d9e8b0c841ff391af0f3ce75ac",
"group__core.html#ga781af28894339f2eed267f476a4c2645",
"group__core.html#ga9a81f3fdc00d462774003f5e6db57d2a",
"group__core.html#gab8296c360a5b109a79381ab168549fc9",
"group__core.html#gad824e986a5d855d8030f63a9f21ab5fa",
"group__core.html#gaf88dc24483d2346a863f836cc13f22d8",
"group__core.html#gga3491e0da79b7df84b82c9feba710e8d4ab2e4866f22e9c93e4a1ce2125e03fc39",
"group__core.html#gga9c327897414ff9ad46ed541f2ad0237aa62cd275989e78ee56a81f0265a87562e",
"group__core.html#ggaebe9b203bc36d752130e3306d6683dc7a944ba223a5c1b5f4b495708e7cd5ee37",
"mapped__header_8hpp.html",
"namespacesnicholls.html#acc5f6be74c716ed2930e8177eb9d6121",
"namespacesnicholls_1_1signal.html#a406092ad50477d72006001129e679f3d",
"rust__iter_8hpp.html",
"structsnicholls_1_1capability__conformance__report.html#ae82a42bc531d0f313992754ee9c54d29",
"structsnicholls_1_1country_1_1FR.html",
"structsnicholls_1_1currency_1_1BGL.html",
"structsnicholls_1_1currency_1_1MDL.html",
"structsnicholls_1_1currency_1_1XOF.html",
"structsnicholls_1_1finance_1_1instruments_1_1derivative.html#ab258037cc373827bbfd09779bad7cc7a",
"structsnicholls_1_1fn_1_1sum__of.html#ae1e12512609bb4d1929371dcd62ff940",
"structsnicholls_1_1geometry_1_1transform__2d.html#a67acab411b9dce7317882af56b043c77",
"structsnicholls_1_1linalg_1_1reference__backend.html#a2b0f15807d0bab36960e8d82fc3e8313",
"structsnicholls_1_1metric_1_1gospa__result.html#adf65bf9f3b527708d1240c94110006fb",
"structsnicholls_1_1ml_1_1block__q4__0.html#a38f33642ec6db280ef8787ac273b6c46",
"structsnicholls_1_1ml_1_1gla__inputs.html",
"structsnicholls_1_1ml_1_1mlp__gradients.html#a6cac9cc079746519f83622efbd5cc266",
"structsnicholls_1_1ml_1_1rope__mode__table.html#a19fb4204b179c1341437560e3d495854",
"structsnicholls_1_1ml_1_1transformer__config.html#af9859e68c624e4927459e47ab9b0331d",
"structsnicholls_1_1payment__fact.html#abb76d0eafc5f0a77f19ea309970ac574",
"structsnicholls_1_1sequence_1_1induced.html#acf67827fed9c03d284471ac30c0aa1e9",
"structsnicholls_1_1stats_1_1bootstrap__distribution.html#a72ad109fdc999165295031f8f7c504d1",
"structsnicholls_1_1strong.html#a3a28c3ae76a9d956b8687f8241662690",
"structsnicholls_1_1tracking_1_1singer__approximate.html#a12a2ff149165e50eb9d11a65e7e52a77",
"structsnicholls_1_1withdraw__request.html#a17f9da35b1bccb6274df10b93c9db548"
];

var SYNCONMSG = 'click to disable panel synchronization';
var SYNCOFFMSG = 'click to enable panel synchronization';
var LISTOFALLMEMBERS = 'List of all members';