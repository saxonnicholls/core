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
"classsnicholls_1_1containers_1_1layout__left_1_1mapping.html#a05b558e4a4418dddffc219ea7fce1f90",
"classsnicholls_1_1finance_1_1adjusted__calendar.html#aaaa72aee4c4da69316a6793266c1d1aa",
"classsnicholls_1_1kv__health__interface.html#ab926942cdf0b0e3403298d65a9933a9f",
"classsnicholls_1_1memory__transport__sender.html#aab01d951b9ba63b388ae4d1f4592b269",
"classsnicholls_1_1peer__address.html#a0bf3dc18640ac1c8960d81c622da5de3",
"classsnicholls_1_1role__store__ref.html",
"classsnicholls_1_1sql__row.html#af4b22b6626598b139931b154f9b2aab5",
"classsnicholls_1_1typed__handler.html#aae569e78358ce3d17cd86f7189aa3035",
"conceptsnicholls_1_1compile__time__string.html",
"dir_47538c1d3cc9c4eb57fb92424c1b3a64.html",
"group__core.html#ga0cc9345bcf0e80b08f22ead454da4f42",
"group__core.html#ga31b631793355dbc8eb3b68ef7e86d407",
"group__core.html#ga5c9da02e88471bc695756ced8ff34b1b",
"group__core.html#ga8344cdd92e00c44f490faf542f8e59e1",
"group__core.html#gaa95da3c5f535f93495427bad77597605",
"group__core.html#gace450d8b8afadd13bc3b52c420a72c01",
"group__core.html#gaf4c267cf24e307377d94e4d3541930fb",
"group__core.html#gga3f6847d57578d558d4b342e7ba3355b7a8bc8c1eda9c0b500e5135e568c83a86e",
"group__core.html#gga9e0478b5793b0458c05dd05fe1c501ffadb036d319bdabc9eafff7c11fa2bac6d",
"group__core.html#ggaf6d5e4acbd97a55c224ced751a3bb151a8daaec0d29fdaf7d91fca1780a779576",
"namespacemembers_p.html",
"namespacesnicholls_1_1fn_1_1placeholders.html#a7f2a6a728455697a653341054a21c7f8",
"namespacesnicholls_1_1token_1_1base.html",
"structsnicholls_1_1bank__details.html#aa81ad81549af4f0057f8cd0a566f0645",
"structsnicholls_1_1country_1_1BT.html",
"structsnicholls_1_1currency_1_1AON.html",
"structsnicholls_1_1currency_1_1KPW.html",
"structsnicholls_1_1currency_1_1VED.html",
"structsnicholls_1_1finance_1_1instruments_1_1derivative.html#a63f0339d48dec8f47e3d897168a1d122",
"structsnicholls_1_1fsm_1_1dealing__event_1_1issue.html",
"structsnicholls_1_1inplace__string.html#acb228b80c607a4ad12c670d4a0d048af",
"structsnicholls_1_1math_1_1dual.html#a989b2e86554a0956988bcb8c9751ba68",
"structsnicholls_1_1ml_1_1attention__weights.html#a93bed58c5c8e1333571c7bbd8a7aea57",
"structsnicholls_1_1ml_1_1composed__block__weights.html#a74da06b71a507e59770ee0e2e5b88376",
"structsnicholls_1_1ml_1_1latent__attention__weights.html#a586cbe122cb4ba72bcb4c07e1bb8e6f9",
"structsnicholls_1_1ml_1_1nf4__weights.html#ac868f6b5280923509cce26175777bf13",
"structsnicholls_1_1ml_1_1temperature__sampler.html#ac5989cee98ecd063b276d8c34a381897",
"structsnicholls_1_1onramp__asset.html#ac796f87760a2482b585d9b3409f32101",
"structsnicholls_1_1recorded__exchange.html#a00fd288f5075760765de7469dbfabaaa",
"structsnicholls_1_1signal_1_1stft__options.html#af4f3b41e841d27f76b9a5e5e763654b1",
"structsnicholls_1_1stochastic_1_1doob__parts.html",
"structsnicholls_1_1tracking_1_1gaussian.html#abbaabf00ba10e8b71d0c805dc258eda6",
"structsnicholls_1_1wf_1_1tier__t.html#ab0d3108bdc4b8758122743f59ba8e0b5"
];

var SYNCONMSG = 'click to disable panel synchronization';
var SYNCOFFMSG = 'click to enable panel synchronization';
var LISTOFALLMEMBERS = 'List of all members';