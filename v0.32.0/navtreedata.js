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
      [ "Capabilities: a contract, its twin, a reference and a kit", "patterns.html#autotoc_md29", null ],
      [ "Messages: a transport, a codec, and a handler with no type erasure", "patterns.html#autotoc_md31", null ],
      [ "State machines", "patterns.html#autotoc_md33", [
        [ "A machine is a table", "patterns.html#autotoc_md34", null ],
        [ "Save, load and draw it", "patterns.html#autotoc_md35", null ],
        [ "Lifecycles that read as the domain", "patterns.html#autotoc_md36", null ],
        [ "Machines, functionally", "patterns.html#autotoc_md37", null ]
      ] ],
      [ "Presentation is an attribute of the type", "patterns.html#autotoc_md39", null ],
      [ "Printing", "patterns.html#autotoc_md41", [
        [ "One message, one write", "patterns.html#autotoc_md42", null ],
        [ "A type that prints itself", "patterns.html#autotoc_md43", null ]
      ] ],
      [ "Dispatch over types and values", "patterns.html#autotoc_md45", [
        [ "Overload sets, never <span class=\"tt\">if constexpr</span> chains", "patterns.html#autotoc_md46", null ],
        [ "Values with <span class=\"tt\">constexpr_for</span>, types with <span class=\"tt\">type_list</span>", "patterns.html#autotoc_md47", null ],
        [ "Arguments that exist only at run time", "patterns.html#autotoc_md48", null ]
      ] ],
      [ "Reflection over plain aggregates", "patterns.html#autotoc_md50", null ],
      [ "Tables built by the compiler", "patterns.html#autotoc_md52", null ],
      [ "Exact numbers, time and identity", "patterns.html#autotoc_md54", [
        [ "Money is exact", "patterns.html#autotoc_md55", null ],
        [ "Time is explicit", "patterns.html#autotoc_md56", null ],
        [ "Identity is a type", "patterns.html#autotoc_md57", null ],
        [ "Secrets do not leak", "patterns.html#autotoc_md58", null ]
      ] ],
      [ "Dated money: one cash flow", "patterns.html#autotoc_md60", null ],
      [ "Statistics that merge", "patterns.html#autotoc_md62", [
        [ "Randomness that reproduces", "patterns.html#autotoc_md63", null ]
      ] ],
      [ "Attribution: who moved the number", "patterns.html#autotoc_md65", null ],
      [ "One formula for every number: <span class=\"tt\">math::op</span>, duals and the symbolic tier", "patterns.html#autotoc_md67", null ],
      [ "Jacobians from the model, metrics that differentiate", "patterns.html#autotoc_md69", null ],
      [ "Functional programming, at compile time", "patterns.html#autotoc_md71", [
        [ "Functions that return functions", "patterns.html#autotoc_md72", null ],
        [ "Folds, unfolds and laziness", "patterns.html#autotoc_md73", null ],
        [ "Type classes and effects", "patterns.html#autotoc_md74", null ],
        [ "OCaml's pipes and functors", "patterns.html#autotoc_md75", null ],
        [ "Parsers from combinators", "patterns.html#autotoc_md76", null ],
        [ "Classics, written in C++", "patterns.html#autotoc_md77", null ],
        [ "An interpreter: algebraic data types and pattern matching", "patterns.html#autotoc_md78", null ],
        [ "Effects: railway, state, reader and writer", "patterns.html#autotoc_md79", null ],
        [ "Rust's vocabulary", "patterns.html#autotoc_md80", null ],
        [ "Rewriting and point-wise functions", "patterns.html#autotoc_md81", null ]
      ] ],
      [ "Signals at compile time", "patterns.html#autotoc_md83", null ],
      [ "Fixed sizes for the device", "patterns.html#autotoc_md85", null ],
      [ "Containers keyed by identity", "patterns.html#autotoc_md87", null ],
      [ "Hashing: the right hash for the job", "patterns.html#autotoc_md89", null ],
      [ "Linear algebra: one interface, a backend chosen by type", "patterns.html#autotoc_md91", null ],
      [ "Machine learning as small, composable kernels", "patterns.html#autotoc_md93", null ],
      [ "Optimisation, sparse systems and distances", "patterns.html#autotoc_md95", null ],
      [ "Estimation: tracking a moving thing", "patterns.html#autotoc_md97", null ],
      [ "Stochastic control and pricing", "patterns.html#autotoc_md99", null ],
      [ "Orderings, subsets and assignments", "patterns.html#autotoc_md101", null ],
      [ "Pipelines of stages", "patterns.html#autotoc_md103", null ],
      [ "Retrying", "patterns.html#autotoc_md105", null ],
      [ "Preferences tried in order: a waterfall", "patterns.html#autotoc_md107", null ],
      [ "Debouncing and throttling", "patterns.html#autotoc_md109", null ],
      [ "Text: one writer, three outputs", "patterns.html#autotoc_md111", null ],
      [ "Escaping and encoding", "patterns.html#autotoc_md113", null ],
      [ "Showcase: the whole library at work", "patterns.html#patterns_showcase", null ]
    ] ],
    [ "lodash to snicholls-core", "lodash.html", [
      [ "Array", "lodash.html#autotoc_md115", null ],
      [ "Collection", "lodash.html#autotoc_md116", null ],
      [ "Date", "lodash.html#autotoc_md117", null ],
      [ "Function", "lodash.html#autotoc_md118", null ],
      [ "Lang", "lodash.html#autotoc_md119", null ],
      [ "Math", "lodash.html#autotoc_md120", null ],
      [ "Number", "lodash.html#autotoc_md121", null ],
      [ "Object", "lodash.html#autotoc_md122", null ],
      [ "Seq", "lodash.html#autotoc_md123", null ],
      [ "String", "lodash.html#autotoc_md124", null ],
      [ "Util", "lodash.html#autotoc_md125", null ],
      [ "Planned: object paths", "lodash.html#autotoc_md126", null ]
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
"classsnicholls_1_1basic__memory__onramp__provider.html#a3cf57df586dd287361125ff543558f12",
"classsnicholls_1_1containers_1_1inplace__vector.html#ac098cc39434b918cacae17d2723cc9a6",
"classsnicholls_1_1day__count__model.html#ac8829f15a93ee3bf7d8513430ed61375",
"classsnicholls_1_1json__value__adapter.html#ac7484b1a06c2d17150a7ea15523e4dc6",
"classsnicholls_1_1linalg_1_1md__span.html#ae19f030d025d73d35fa208eec2400fa9",
"classsnicholls_1_1money.html#ac7b0b3a38324389c4411b7b6c7b54f0a",
"classsnicholls_1_1replay__https__client.html#a309323091950a73c6a085c08fb49eaf4",
"classsnicholls_1_1signal_1_1static__fft__plan.html#a9070dd87fdc9029c5d99856da86abe34",
"classsnicholls_1_1token__model.html",
"classsnicholls_1_1uuid__generator__adapter.html#a25377abdcbe6f5e50eb149adfd943a83",
"conceptsnicholls_1_1remote__files.html",
"functions_type_d.html",
"group__core.html#ga1e458a2f1d17b9fd43b8a13d81cd1c65",
"group__core.html#ga4336e3d2aab10f8f99b8555b795bc7a1",
"group__core.html#ga6d4904d03735012430f69815baed610c",
"group__core.html#ga93b9d2a10cce3c444e9877f14e044a22",
"group__core.html#gab8a87c5fa0d75473441feaa477a637ad",
"group__core.html#gadef1843e87d42de2256cd638acdf8212",
"group__core.html#gga0c78d6e7cff5a43c80d42787657fbf23a43037d815f37811d9c8520506705a220",
"group__core.html#gga5da4ade106232b27cee67f164b53dbd5a7900eea4c53fb2d1db1dc2ffa23b3daf",
"group__core.html#ggabecc5bf55e610adea310edf529547519aacf0d09710ee2f2dd6c1124d35d8d842",
"interfaces_2https__client_8hpp.html",
"namespacesnicholls.html#a4bcd641af3bf748c5f6f56d142c55a7e",
"namespacesnicholls_1_1literals.html",
"patterns.html#autotoc_md91",
"structsnicholls_1_1chain_1_1tron.html",
"structsnicholls_1_1country_1_1JP.html",
"structsnicholls_1_1currency_1_1BYB.html#a0392fdd39a972d92eff8b370e500c038",
"structsnicholls_1_1currency_1_1MYR.html#aae0f0d6837bd1cce32694ed7c22eccc2",
"structsnicholls_1_1currency_1_1ZRZ.html#a92868b7c77ce95e8c80fe61fbc8f1e95",
"structsnicholls_1_1finance_1_1market__move.html",
"structsnicholls_1_1fsm_1_1trade__event_1_1fill.html",
"structsnicholls_1_1kv__verify__report.html",
"structsnicholls_1_1memory__transport__faults.html#ae247aafc95d0d441c359add81b9e3040",
"structsnicholls_1_1ml_1_1block__iq1__m.html#a2dc816c345d68b1224ae05b2fabd32ad",
"structsnicholls_1_1ml_1_1digits__pattern.html",
"structsnicholls_1_1ml_1_1mask__counts.html#ab5fe115e93eb93376c6e2930b5f16036",
"structsnicholls_1_1ml_1_1pool__shape.html#a5d251a2da0246477f6a8fbc5de35658f",
"structsnicholls_1_1ml_1_1top__k__result.html#ab2aa959b07a1defb85ca890bd0fd9798",
"structsnicholls_1_1optim_1_1lbfgs__result.html#a689d42f5133786e63e80c2ff1e93c20f",
"structsnicholls_1_1security__capabilities.html#a0c5d88d8f2e0f4b64c6a165a907cf0ec",
"structsnicholls_1_1sql__column.html",
"structsnicholls_1_1strings_1_1url__component.html",
"structsnicholls_1_1tracking_1_1unscented__parameters.html#afe43c3cb97ddece04dc8dca34d54c945",
"task__pool__reference_8hpp.html"
];

var SYNCONMSG = 'click to disable panel synchronization';
var SYNCOFFMSG = 'click to enable panel synchronization';
var LISTOFALLMEMBERS = 'List of all members';