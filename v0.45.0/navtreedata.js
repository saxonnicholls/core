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
"classsnicholls_1_1kv__cas__adapter.html#a34e9b9df0909a3e72b262c9155d4a50e",
"classsnicholls_1_1memory__transport__receiver.html#a42771ed688540ba787dcd3cbb2cea51f",
"classsnicholls_1_1payment__provider__interface.html#a66ab842ddf3b42795b09c39048c287fd",
"classsnicholls_1_1result__terminates_1_1result.html#aeec006d5c370e94462288db1562123c9",
"classsnicholls_1_1sql__dialect__interface.html#a76fed58340b713ae571908f45bb33757",
"classsnicholls_1_1transport__sender__adapter.html#a557c8678d0c76be9aff90294e86e430d",
"concepts_2kv__history_8hpp.html",
"constexpr__math_8hpp.html#a573ad74f20bfc03373b36f4cfec7c69e",
"group__core.html#ga029ab6b7ee9a3069898f8867d97480f6",
"group__core.html#ga2231ed50fc87595f6a490fd75fe1291d",
"group__core.html#ga415e6ad88baf1bb6438b965dfff7b18a",
"group__core.html#ga64325d61e23aef878789cf4e04410aab",
"group__core.html#ga87a2529fb26a2bae3768b36a6a38aa2f",
"group__core.html#gaa85671fb3c4365a8f14c970fbb48ee35",
"group__core.html#gac69185c2e45a740961f4f7c29ae921bf",
"group__core.html#gae8620d8b844226a4d123ba0a06eb66d9",
"group__core.html#gga1c4910eedd32be601aa8e253473b94eba3047ff5f2adfcc90573a586d0407ec0d",
"group__core.html#gga69f62bcf07093f13455b529ce373fe60a67a14a21bd1cb0326455e74bae077912",
"group__core.html#ggabb1dc582b18a71ba92c40a240d0f9274adf894b0cee90e17651b34e53a0556de9",
"instruments_8hpp.html#a9dd928d196f13cef7b271e16b2519d15",
"namespacesnicholls.html#a17ad43483025c2f9d973d82c9476959b",
"namespacesnicholls_1_1fn_1_1rust_1_1slice.html#a83d695bd679de672eead977ead61eac0",
"patterns.html#autotoc_md44",
"structsnicholls_1_1bits_1_1deinterleaved.html#a36f2e2f79712b5c7a391bcba9219d55d",
"structsnicholls_1_1containers_1_1layout__left.html",
"structsnicholls_1_1country_1_1TW.html",
"structsnicholls_1_1currency_1_1GTQ.html#a7fb608cda41ff7cc81a744d89d72ddf3",
"structsnicholls_1_1currency_1_1THB.html#a6d798df2979fbf866eaed0c583d3972d",
"structsnicholls_1_1finance_1_1binomial__price.html#afb4331e447a4b803ff477ac202d98d6f",
"structsnicholls_1_1finance_1_1timed__flow.html#a2f9e53c77e797196b075225bdbc6f823",
"structsnicholls_1_1game_1_1attribution.html#af327f392456e0c6df173e0d712375288",
"structsnicholls_1_1kv__revision.html#af54434c5bb6450c0482880ca02f31cee",
"structsnicholls_1_1memory__message__sender_1_1sent.html#afe9e970e5740213f7cb8e6ec7a2ee563",
"structsnicholls_1_1ml_1_1block__gradients.html#a5408379892abeb8326d6173dc1247cf6",
"structsnicholls_1_1ml_1_1delta__rule__inputs.html#a9d564c1e807c0ffc7f5278b46c555ee5",
"structsnicholls_1_1ml_1_1mamba2__weights.html#a78acafe2b04deceb162dbd0f46f78612",
"structsnicholls_1_1ml_1_1policy__token.html#a675eac1a3f443f9f42be43e9fb0bc56f",
"structsnicholls_1_1ml_1_1tokenizer__vocab.html#ab62a919803ad5f0663ef69a527b0dba2",
"structsnicholls_1_1optim_1_1lbfgs__options.html#a2a0f4bb96d33464d01df71161ab4a676",
"structsnicholls_1_1scale.html#a582e4eed1fc1e5d0bfb8e8a320fa3719",
"structsnicholls_1_1sparse_1_1ldl__fixed.html#aa9f9d7e87e6e5d3992d81e9ceb08355a",
"structsnicholls_1_1strings_1_1escape__traits_3_01url__component_01_4.html#af5e6a6c3f09aaf9dfc767b4b9e30749d",
"structsnicholls_1_1tracking_1_1mixture__reduction.html#adc235c2073a1083d1ddaa565f6eefb1f",
"structsnicholls_1_1wf_1_1waterfall__outcome.html#a42b76d43e177212cb2aa70ca2bbab165"
];

var SYNCONMSG = 'click to disable panel synchronization';
var SYNCOFFMSG = 'click to enable panel synchronization';
var LISTOFALLMEMBERS = 'List of all members';