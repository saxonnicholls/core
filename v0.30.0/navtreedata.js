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
"classsnicholls_1_1blake2__hash.html#a196eb3962f0d9b6907c29f2cabee8a0b",
"classsnicholls_1_1containers_1_1layout__right_1_1mapping.html#ac1e6d8ffc86482edab73fd6260cc3e7b",
"classsnicholls_1_1fixed__offset__zone.html#a40e4322770115b26d625e595373234b6",
"classsnicholls_1_1kv__history__interface.html#a7f151f6149c1616066bd872c68a78f3f",
"classsnicholls_1_1message__sender__adapter.html#adb00d33c4b69b2663133f981be6a8a39",
"classsnicholls_1_1provider__code.html#afc1542b9f3216994f2e1cde0960d0e33",
"classsnicholls_1_1secret.html#a474d3958f25986a04b9f2a5cdc0fd4f4",
"classsnicholls_1_1stats_1_1pivot_3_01Row_00_01meta_1_1type__list_3_01Rs_8_8_8_01_4_00_01meta_1_1a316d25754552e8725c216ccc32fc204.html#a267c083a22afec071d2cc7b15d7c19c5",
"classsnicholls_1_1typed__receiver.html#adbb37ecd80357133e4a96ef1666786a6",
"conceptsnicholls_1_1finance_1_1leg__sequence.html",
"dir_bbbdc034c7356f4c7dffb16740709ee1.html",
"group__core.html#ga100bd77bff6123aac95d9e132bb8cb79",
"group__core.html#ga33f0c370de756e03527f1f53c4a5a148",
"group__core.html#ga5ea95560ac45ae5711708620c7fb8389",
"group__core.html#ga861ea6ebf866692b91f1f1de1dd759be",
"group__core.html#gaac8f181eb3fffe8fadeeb3a113bf2a87",
"group__core.html#gad102cd22b14fa3efaa16c673c7f8269a",
"group__core.html#gaf8af9cc428d1b83f655a69d38573eb2e",
"group__core.html#gga45fd4185752724f72d05367df5e61921a9f7d0ee82b6a6ca7ddeae841f3253059",
"group__core.html#ggaa1c5e6722e5f9abd1edf2eb6e706e1d8a6db6d96ab02b4374c8db6dbf2cb78c42",
"hierarchical__bitset_8hpp.html",
"namespacesnicholls.html#a0a172271c8b01905b1312396bad62341",
"namespacesnicholls_1_1fn_1_1rust_1_1option.html#ab82afd1b9f3e24c466c2ef15c6d2cc91",
"patterns.html#autotoc_md37",
"structsnicholls_1_1callable__traits_3_01R_07Args_8_8_8_08_01noexcept_01_4.html",
"structsnicholls_1_1country_1_1GE.html",
"structsnicholls_1_1currency_1_1BHD.html",
"structsnicholls_1_1currency_1_1MGF.html",
"structsnicholls_1_1currency_1_1XPF.html",
"structsnicholls_1_1finance_1_1weekends__and__holidays.html#a83e0f60c1d231c425f8a825d3f566ffe",
"structsnicholls_1_1game_1_1superadditivity__violation.html",
"structsnicholls_1_1linalg_1_1layout__stride.html",
"structsnicholls_1_1metric_1_1levenshtein.html",
"structsnicholls_1_1ml_1_1block__q5__0.html#a3cf402f4ca5cfd8abb21a5865a490a2a",
"structsnicholls_1_1ml_1_1grammar.html#adb1dd99eb29be8584b6916133b3a73fb",
"structsnicholls_1_1ml_1_1moe__activations.html#a84150b2b612d98580a0dc68f31c2cfcc",
"structsnicholls_1_1ml_1_1rope__sections.html#a6b62e16b3e24923b4095dbe16036128d",
"structsnicholls_1_1ml_1_1unigram__unknown.html#a0be41dab6f05912d30a5be00a443540d",
"structsnicholls_1_1phone__number.html#a761c9af72c46da8535bd045b0823085c",
"structsnicholls_1_1signal_1_1blackman__harris.html",
"structsnicholls_1_1stats_1_1covariance.html#a0734f574597da3bb31f87d55b619ee88",
"structsnicholls_1_1token__claims.html#a85262b33a3625914f5e9c4545615b1e2",
"structsnicholls_1_1verify__request.html"
];

var SYNCONMSG = 'click to disable panel synchronization';
var SYNCOFFMSG = 'click to enable panel synchronization';
var LISTOFALLMEMBERS = 'List of all members';