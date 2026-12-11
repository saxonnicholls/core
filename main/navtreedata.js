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
"dir_56b766c8c7fe03e0b5c0bdbbbcc487fb.html",
"group__core.html#ga0cca52ac4cb370945fac819211432f38",
"group__core.html#ga320ab45da3c3a905ec00c09ad2730219",
"group__core.html#ga5ca39f892ec81e1cf252f55cf25fb70f",
"group__core.html#ga83945489aeedc4f80cd015006068e7db",
"group__core.html#gaa9db2a8c7ae7cec7290d8a69bf4c6535",
"group__core.html#gacec13418b9c2329422df006bcb3b9c5e",
"group__core.html#gaf5f83e19d833505c326617980ef0578d",
"group__core.html#gga40534a2a6a1825197f0f5b010b49f3d3a62cd275989e78ee56a81f0265a87562e",
"group__core.html#gga9e0478b5793b0458c05dd05fe1c501ffaec17b48e24fcfbccde6a6716981d77f7",
"group__core.html#ggaf6e0ccaab90fcbf33d0a3e54e328f481ac361ee72f1559105051ffb9bac309c5a",
"namespacemembers_vars_r.html",
"namespacesnicholls_1_1fn_1_1rust_1_1option.html",
"patterns.html",
"structsnicholls_1_1basic__fixed__string.html#aebce1b531d87acdf3022536ed5fb0bce",
"structsnicholls_1_1country_1_1DK.html",
"structsnicholls_1_1currency_1_1BAM.html",
"structsnicholls_1_1currency_1_1LTT.html",
"structsnicholls_1_1currency_1_1XBC.html",
"structsnicholls_1_1finance_1_1timed__flow.html#a1ede5ebbc458521faed174ae5cafc636",
"structsnicholls_1_1game_1_1game__scalar_3_01T_01_4.html#a438645eb0457fc1d8677cf25dab0ccb2",
"structsnicholls_1_1linalg_1_1gaussian__sketch.html#a57329c309e71a93c3a68123bdfd7a98d",
"structsnicholls_1_1metric_1_1cosine__distance.html",
"structsnicholls_1_1ml_1_1block__q3__k.html#a9d88e96e1ff19dd847b3eb5ee9065a84",
"structsnicholls_1_1ml_1_1gla__inputs.html",
"structsnicholls_1_1ml_1_1mlp__gradients.html#a6cac9cc079746519f83622efbd5cc266",
"structsnicholls_1_1ml_1_1rope__mode__table.html#a19fb4204b179c1341437560e3d495854",
"structsnicholls_1_1ml_1_1transformer__config.html#af9859e68c624e4927459e47ab9b0331d",
"structsnicholls_1_1payment__fact.html#abb76d0eafc5f0a77f19ea309970ac574",
"structsnicholls_1_1sign__colours.html#ac43014a533d58d55e6ef71fb10e1e088",
"structsnicholls_1_1stats_1_1by__name.html#abbf7e42ac408b480f2c051f8994aff56",
"structsnicholls_1_1token_1_1ethereum_1_1WBTC.html",
"structsnicholls_1_1uuid.html#a50c13749f4a3e2f94025c021641f28d4"
];

var SYNCONMSG = 'click to disable panel synchronization';
var SYNCOFFMSG = 'click to enable panel synchronization';
var LISTOFALLMEMBERS = 'List of all members';