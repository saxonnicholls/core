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
"classsnicholls_1_1containers_1_1byte__map__view.html",
"classsnicholls_1_1containers_1_1offset__ptr.html#a6ff9fb7b78e7b295aed8a10868c1aeda",
"classsnicholls_1_1game_1_1interventional__game.html#a26539e1d8e845a37601451340a2c3e6b",
"classsnicholls_1_1key__store__ref.html#a828ca7a87ac911099135d1484ff3d7b9",
"classsnicholls_1_1memory__remote__files.html#ab443a6aa44801c1e90b97ec9f027983f",
"classsnicholls_1_1optim_1_1lbfgs__history.html",
"classsnicholls_1_1result__terminates_1_1result.html#a79045b2bfe9f5f74d369b0294730dafe",
"classsnicholls_1_1sql__connection__adapter.html#ae24b9d0fb9c9b5951d17966704be6c77",
"classsnicholls_1_1transport__receiver.html#a318830c021dcfc00676e95305a0f1406",
"classsnicholls_1_1wf_1_1any__tier.html",
"conceptsnicholls_1_1token__verifier.html",
"functions_vars_i.html",
"group__core.html#ga1ca9a8cebdd9a46cf817f9d0b33da2c9",
"group__core.html#ga3a07e7cf30e9c853999c4cec91699bb5",
"group__core.html#ga5d2c7478f6e19faa89bb425cba6fe017",
"group__core.html#ga7fcab930fd083520d59dd4e05187ef4d",
"group__core.html#gaa132a6362ac4eb78e63a564469c6adb2",
"group__core.html#gabf47a55fdbab8b0199855bdedf49283e",
"group__core.html#gae0843bb2d99d8f666e7f0424452f28b7",
"group__core.html#gga08793641836b2c6f6c00d8e50cd21167a8d773a22a1041148343e29467535189d",
"group__core.html#gga5110b25e21e03b544ccffbc194fadb3fa258f7cb9a533fcf47db41be3f98d1f07",
"group__core.html#ggaa2c0c4883f89903f6820ae4a8e58def2a9b7f0e4566f0d9d3e6563474a5d6aad1",
"group__core.html#ggafa717394c4d06fb278e83ed439dd35f9a1c9a44eb2e8eaf3da1eb551da310cce7",
"namespacemembers_func_w.html",
"namespacesnicholls_1_1fn_1_1ocaml_1_1result.html#a42d3ca1f47b94af244c627c3e81c57d0",
"namespacesnicholls_1_1signal.html#ae4e704a3a45f498ad3dd91c5e1963023",
"structsnicholls_1_1attribute__json_3_01colour_01_4.html",
"structsnicholls_1_1constexpr__map.html#a32b28059db2ecfd8ff043ba566b03e1e",
"structsnicholls_1_1country_1_1MY.html",
"structsnicholls_1_1currency_1_1CYP.html#afb4fd53be335bc322f59f92e30f1aac5",
"structsnicholls_1_1currency_1_1PLZ.html#a012fda8795ce0109ef78fcf061f69117",
"structsnicholls_1_1dst__rule.html#abcf8cbe9f079d75e6407f12bf1bae893",
"structsnicholls_1_1finance_1_1instruments_1_1kinds_1_1rate.html",
"structsnicholls_1_1fsm_1_1logger.html#a4c9074d58d2a5ed2f7ea515b98ab6da5",
"structsnicholls_1_1iso__week__date.html#aa29176ba84169fc752333361e5b01ec9",
"structsnicholls_1_1math_1_1dual.html#a9653275bb51979d067e7e3552e5d66b2",
"structsnicholls_1_1ml_1_1attention__weights.html",
"structsnicholls_1_1ml_1_1composed__block__gradients.html#a07182fa8a1f62b9869ae18c5619c51dc",
"structsnicholls_1_1ml_1_1latent__attention__gradients.html#afb0422c20eeec6383f78eb0b067b45e0",
"structsnicholls_1_1ml_1_1nf4__weights.html#a41b96eb3f7d4cdbcc3ce203958565b66",
"structsnicholls_1_1ml_1_1temp__ext__sampler.html#a44bdc07bc0ff7026898570762979f458",
"structsnicholls_1_1ok__t.html#a460aebe8d5bf24a114c106dacf1bfaad",
"structsnicholls_1_1quote__request.html#acb767eea39a58ffc9c8b91e444c1bb06",
"structsnicholls_1_1signal_1_1resample__ratio.html#ad92e2b8fe85072af26a958e5eb9cfe7c",
"structsnicholls_1_1stats_1_1sum.html#a9d75f203dd90761bb95ed5a6bd270813",
"structsnicholls_1_1tracking_1_1bearing__range__rate.html#a9d997c25191cacca9a7b343f14565896",
"structsnicholls_1_1uuid.html#a2fee467216b51f953d583a877259b60f",
""
];

var SYNCONMSG = 'click to disable panel synchronization';
var SYNCOFFMSG = 'click to enable panel synchronization';
var LISTOFALLMEMBERS = 'List of all members';