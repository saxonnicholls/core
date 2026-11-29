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
      [ "State machines", "patterns.html#autotoc_md31", [
        [ "A machine is a table", "patterns.html#autotoc_md32", null ],
        [ "Save, load and draw it", "patterns.html#autotoc_md33", null ],
        [ "Lifecycles that read as the domain", "patterns.html#autotoc_md34", null ],
        [ "Machines, functionally", "patterns.html#autotoc_md35", null ]
      ] ],
      [ "Presentation is an attribute of the type", "patterns.html#autotoc_md37", null ],
      [ "Printing", "patterns.html#autotoc_md39", [
        [ "One message, one write", "patterns.html#autotoc_md40", null ],
        [ "A type that prints itself", "patterns.html#autotoc_md41", null ]
      ] ],
      [ "Dispatch over types and values", "patterns.html#autotoc_md43", [
        [ "Overload sets, never <span class=\"tt\">if constexpr</span> chains", "patterns.html#autotoc_md44", null ],
        [ "Values with <span class=\"tt\">constexpr_for</span>, types with <span class=\"tt\">type_list</span>", "patterns.html#autotoc_md45", null ],
        [ "Arguments that exist only at run time", "patterns.html#autotoc_md46", null ]
      ] ],
      [ "Reflection over plain aggregates", "patterns.html#autotoc_md48", null ],
      [ "Tables built by the compiler", "patterns.html#autotoc_md50", null ],
      [ "Exact numbers, time and identity", "patterns.html#autotoc_md52", [
        [ "Money is exact", "patterns.html#autotoc_md53", null ],
        [ "Time is explicit", "patterns.html#autotoc_md54", null ],
        [ "Identity is a type", "patterns.html#autotoc_md55", null ],
        [ "Secrets do not leak", "patterns.html#autotoc_md56", null ]
      ] ],
      [ "Dated money: one cash flow", "patterns.html#autotoc_md58", null ],
      [ "Statistics that merge", "patterns.html#autotoc_md60", [
        [ "Randomness that reproduces", "patterns.html#autotoc_md61", null ]
      ] ],
      [ "Attribution: who moved the number", "patterns.html#autotoc_md63", null ],
      [ "One formula for every number: <span class=\"tt\">math::op</span>, duals and the symbolic tier", "patterns.html#autotoc_md65", null ],
      [ "Jacobians from the model, metrics that differentiate", "patterns.html#autotoc_md67", null ],
      [ "Functional programming, at compile time", "patterns.html#autotoc_md69", [
        [ "Functions that return functions", "patterns.html#autotoc_md70", null ],
        [ "Folds, unfolds and laziness", "patterns.html#autotoc_md71", null ],
        [ "Type classes and effects", "patterns.html#autotoc_md72", null ],
        [ "OCaml's pipes and functors", "patterns.html#autotoc_md73", null ],
        [ "Parsers from combinators", "patterns.html#autotoc_md74", null ],
        [ "Classics, written in C++", "patterns.html#autotoc_md75", null ],
        [ "An interpreter: algebraic data types and pattern matching", "patterns.html#autotoc_md76", null ],
        [ "Effects: railway, state, reader and writer", "patterns.html#autotoc_md77", null ],
        [ "Rust's vocabulary", "patterns.html#autotoc_md78", null ],
        [ "Rewriting and point-wise functions", "patterns.html#autotoc_md79", null ]
      ] ],
      [ "Signals at compile time", "patterns.html#autotoc_md81", null ],
      [ "Fixed sizes for the device", "patterns.html#autotoc_md83", null ],
      [ "Containers keyed by identity", "patterns.html#autotoc_md85", null ],
      [ "Hashing: the right hash for the job", "patterns.html#autotoc_md87", null ],
      [ "Linear algebra: one interface, a backend chosen by type", "patterns.html#autotoc_md89", null ],
      [ "Machine learning as small, composable kernels", "patterns.html#autotoc_md91", null ],
      [ "Optimisation, sparse systems and distances", "patterns.html#autotoc_md93", null ],
      [ "Estimation: tracking a moving thing", "patterns.html#autotoc_md95", null ],
      [ "Stochastic control and pricing", "patterns.html#autotoc_md97", null ],
      [ "Orderings, subsets and assignments", "patterns.html#autotoc_md99", null ],
      [ "Pipelines of stages", "patterns.html#autotoc_md101", null ],
      [ "Retrying", "patterns.html#autotoc_md103", null ],
      [ "Preferences tried in order: a waterfall", "patterns.html#autotoc_md105", null ],
      [ "Debouncing and throttling", "patterns.html#autotoc_md107", null ],
      [ "Text: one writer, three outputs", "patterns.html#autotoc_md109", null ],
      [ "Escaping and encoding", "patterns.html#autotoc_md111", null ],
      [ "Showcase: the whole library at work", "patterns.html#patterns_showcase", null ]
    ] ],
    [ "lodash to snicholls-core", "lodash.html", [
      [ "Array", "lodash.html#autotoc_md113", null ],
      [ "Collection", "lodash.html#autotoc_md114", null ],
      [ "Date", "lodash.html#autotoc_md115", null ],
      [ "Function", "lodash.html#autotoc_md116", null ],
      [ "Lang", "lodash.html#autotoc_md117", null ],
      [ "Math", "lodash.html#autotoc_md118", null ],
      [ "Number", "lodash.html#autotoc_md119", null ],
      [ "Object", "lodash.html#autotoc_md120", null ],
      [ "Seq", "lodash.html#autotoc_md121", null ],
      [ "String", "lodash.html#autotoc_md122", null ],
      [ "Util", "lodash.html#autotoc_md123", null ],
      [ "Planned: object paths", "lodash.html#autotoc_md124", null ]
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
"classsnicholls_1_1combinatorics_1_1assignment__solver.html#ac262339a46c58230bf3c20d0d4bb61d7",
"classsnicholls_1_1containers_1_1md__span.html#a9809e3e56df236abe6b757ce5ea590b2",
"classsnicholls_1_1fsm_1_1sm.html#ad2f520013fbb35dc67c9ceafaa28d4c5",
"classsnicholls_1_1kv__role__store.html#ae888b341fb3cceb1048906a4c67f3dd3",
"classsnicholls_1_1ml_1_1runtime__sampler__chain.html#a33fb5c7eb593751d49055625f13a96aa",
"classsnicholls_1_1result__terminates_1_1result.html#a0114262430c6839e4f3bfb2dcd3e4304",
"classsnicholls_1_1signal_1_1static__fft__plan.html#adb6ce3105779bcbd8dbbb055364d0d67",
"classsnicholls_1_1token__model.html#a6913cafe0931129c46f6fd1ea3fd7b5c",
"conceptsnicholls_1_1currency__like.html",
"dir_b1069d7bdfa6c87fffca7882ea01d152.html",
"group__core.html#ga100bd77bff6123aac95d9e132bb8cb79",
"group__core.html#ga3433e2c2a1d8413eade9678a9bf84464",
"group__core.html#ga5f9f2aae6c21f27ce985c6e1edfa291d",
"group__core.html#ga8837217b25a936fad1128e459e55d8a8",
"group__core.html#gaaee20ee6ff03606b03a56232d9dbdb84",
"group__core.html#gad5c0b43e907fab0132cabed18b172c35",
"group__core.html#gafe181bede31edd480de6deba924ed4d2",
"group__core.html#gga5110b25e21e03b544ccffbc194fadb3fa915037d4dbc6dc98e5cad5ae86023c49",
"group__core.html#ggaace42a6d9f100c7ad0763ae721f87e43aeaa843f2c3b43878349060f8b50c519d",
"interfaces_2kv__health_8hpp.html",
"namespacesnicholls.html#a7988e48981adedcc4e5dbde26ead7f2b",
"namespacesnicholls_1_1math_1_1op.html#a44959704c89085276bea3899bbbf0e51",
"pointwise_8hpp.html#ab252d9665036a40dd176a2f3ab0e99e8",
"structsnicholls_1_1collection__request.html#aa2c24fa57abbc53c1d9e755c4c763c18",
"structsnicholls_1_1country_1_1MC.html",
"structsnicholls_1_1currency_1_1CNY.html#a420edcee0013ceef1e5b2e863f3b007b",
"structsnicholls_1_1currency_1_1OMR.html#aee684f549c09dbd00882bf2fe2e10336",
"structsnicholls_1_1digest.html#a14391932379790ad7cbf96e16277967e",
"structsnicholls_1_1fn_1_1reader.html",
"structsnicholls_1_1http__request.html#a1c90c062febb240b973366ac0eff4730",
"structsnicholls_1_1local__info.html#a95e8e710389bc7edc4a0e3811f7338fd",
"structsnicholls_1_1ml_1_1attention__gradients.html#a11784efa704669aba0774ee1eada0969",
"structsnicholls_1_1ml_1_1byte__fallback.html#ad953ceccf225251ed89d16cc03eabae2",
"structsnicholls_1_1ml_1_1latent__attention__gradients.html#a29f79023a4b95c485d91c44fa0b3e2dd",
"structsnicholls_1_1ml_1_1mtp__weights.html#a1aa2748bd0c9313f0b17314a4d2de493",
"structsnicholls_1_1ml_1_1ssd__gradients.html#ac9c28765b5210d4599550a6d9b0597eb",
"structsnicholls_1_1native_1_1XRP.html",
"structsnicholls_1_1provider__capabilities.html#ac381387e34c5cd32bd58da52c462261f",
"structsnicholls_1_1signal_1_1resample__ratio.html#ad92e2b8fe85072af26a958e5eb9cfe7c",
"structsnicholls_1_1stats_1_1variance.html#a390a4a4559d623042c32a39a60b43b0a",
"structsnicholls_1_1tracking_1_1elevation__bearing__range.html#a4ebf5479c81bfb3f06cec8c47c9da74e",
"structsnicholls_1_1withdrawal.html#a4c4cead3ef4978c80b5518f7261ead37"
];

var SYNCONMSG = 'click to disable panel synchronization';
var SYNCOFFMSG = 'click to enable panel synchronization';
var LISTOFALLMEMBERS = 'List of all members';