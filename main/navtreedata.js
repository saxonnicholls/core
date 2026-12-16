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
"classsnicholls_1_1containers_1_1flat__id__map.html#a7398f158ba3b3b9a3c688ceb4f763692",
"classsnicholls_1_1country__interface.html#a016b3103c6816e17d5f5fd9fa88f09c8",
"classsnicholls_1_1http__client__interface.html",
"classsnicholls_1_1kv__reader__interface.html#af5522c96f3d40b25ef6fb6db9409e443",
"classsnicholls_1_1ml_1_1grammar__matcher.html#a86f40697e8e57e8cbdc91872cfffa384",
"classsnicholls_1_1reference__key__value__store.html#a511a8bb41990b0beebc30a504b34f71c",
"classsnicholls_1_1security__provider__ref.html",
"classsnicholls_1_1stats_1_1uniform__int.html#a2fd5c3336a49e342375771c40fb7f0cf",
"classsnicholls_1_1typed__sender.html#ab4f6692963c2f243fff99be0a14964d2",
"conceptsnicholls_1_1fn_1_1semigroup.html",
"dir_b3f23e49f7d3895aff3dc96afbb03eb1.html",
"group__core.html#ga0c83d612e90d91a97851b98827acb2d9",
"group__core.html#ga2aea961ab990bf13573c5a1ca887bdc5",
"group__core.html#ga4d7db73c9cddf303c1b5fb95d37368d7",
"group__core.html#ga6f2c60a65e422383ea14bc6b4817f8a5",
"group__core.html#ga92257e4a63dab775dadbf05e446810b3",
"group__core.html#gab12367b62e4d5a76cdd918f15fa2f641",
"group__core.html#gad1f29bcd643851b105f59941712c381c",
"group__core.html#gaf346d6e2688a492e54477ea05f94fb24",
"group__core.html#gga2c93cce5296eccc14d00ccd8b4b7b522a17a4646a981059855cd3e6756fc65cb8",
"group__core.html#gga9169b87cd29a65326bf41a32255ed24da42d38ee80432181660f732e97703e887",
"group__core.html#ggae0b4ee988826a8795617573afb5c6160a6273eb68ea8e0a89d7119aa5bd50c00e",
"lifecycle_8hpp.html",
"namespacesnicholls.html#aa9beb166bd6c96613d69b8bf1e13cfc6a334c4a4c42fdb79d7ebc3e73b517e6f8",
"namespacesnicholls_1_1signal.html#a168842b1d8a07e751f9b8cb244d958a6",
"remote__files__reference_8hpp.html",
"structsnicholls_1_1callable__traits_3_01F_01_4.html#a1110408323d522171a4297531222a582",
"structsnicholls_1_1country_1_1EG.html",
"structsnicholls_1_1currency_1_1BEC.html",
"structsnicholls_1_1currency_1_1LUL.html",
"structsnicholls_1_1currency_1_1XCG.html",
"structsnicholls_1_1finance_1_1instruments_1_1derivative.html#a43851d7d440f62cbf8e10c75f24ab366",
"structsnicholls_1_1fn_1_1reader.html#ab7f4f88b8a3102e4670d3ce535e3c64f",
"structsnicholls_1_1geometry_1_1transform__3d.html#a36b3d3293fffdb301e28130c02dbf323",
"structsnicholls_1_1linalg_1_1reference__backend.html#a6d1fff3becee0d352f8fd66774ba9c3f",
"structsnicholls_1_1metric_1_1hellinger.html",
"structsnicholls_1_1ml_1_1block__q4__1.html#ab07cde5c437a4f7e4bd8294a72022928",
"structsnicholls_1_1ml_1_1glu__parameters.html#a8ad142181b23bef675cc654f4a49ea9c",
"structsnicholls_1_1ml_1_1moe__activations.html",
"structsnicholls_1_1ml_1_1rope__scaling.html#a46bbaf501e000da1734cb96d02854e51",
"structsnicholls_1_1ml_1_1unigram__lattice__entry.html",
"structsnicholls_1_1payout__request.html#a92feb3f952be9d068e6d0972477c22a4",
"structsnicholls_1_1signal_1_1biquad.html#a0122ef66ab0b570ac31cc39f0718134c",
"structsnicholls_1_1stats_1_1collect.html#a9c006e0f686d4c2b9e3c6ba861aaf38a",
"structsnicholls_1_1token_1_1optimism_1_1USDC.html",
"structsnicholls_1_1twin__facts.html#a615fa80df31581f13a798455fbcd7062",
"uuid__generator__conformance_8hpp.html"
];

var SYNCONMSG = 'click to disable panel synchronization';
var SYNCOFFMSG = 'click to enable panel synchronization';
var LISTOFALLMEMBERS = 'List of all members';