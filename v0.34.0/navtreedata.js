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
      [ "Bits: one word, typed", "patterns.html#autotoc_md103", null ],
      [ "Pipelines of stages", "patterns.html#autotoc_md105", null ],
      [ "Retrying", "patterns.html#autotoc_md107", null ],
      [ "Preferences tried in order: a waterfall", "patterns.html#autotoc_md109", null ],
      [ "Debouncing and throttling", "patterns.html#autotoc_md111", null ],
      [ "Text: one writer, three outputs", "patterns.html#autotoc_md113", null ],
      [ "Escaping and encoding", "patterns.html#autotoc_md115", null ],
      [ "Showcase: the whole library at work", "patterns.html#patterns_showcase", null ]
    ] ],
    [ "lodash to snicholls-core", "lodash.html", [
      [ "Array", "lodash.html#autotoc_md117", null ],
      [ "Collection", "lodash.html#autotoc_md118", null ],
      [ "Date", "lodash.html#autotoc_md119", null ],
      [ "Function", "lodash.html#autotoc_md120", null ],
      [ "Lang", "lodash.html#autotoc_md121", null ],
      [ "Math", "lodash.html#autotoc_md122", null ],
      [ "Number", "lodash.html#autotoc_md123", null ],
      [ "Object", "lodash.html#autotoc_md124", null ],
      [ "Seq", "lodash.html#autotoc_md125", null ],
      [ "String", "lodash.html#autotoc_md126", null ],
      [ "Util", "lodash.html#autotoc_md127", null ],
      [ "Planned: object paths", "lodash.html#autotoc_md128", null ]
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
"classsnicholls_1_1basic__memory__onramp__provider.html#a35d361e09328e2cbfdf6771aceec2b89",
"classsnicholls_1_1containers_1_1flat__id__map.html#ab0cea6aa20fbf75b0ad389edb7d6f621",
"classsnicholls_1_1country__interface.html#a08e2a96e5a8dfcbdfc0f44c193c6db2e",
"classsnicholls_1_1http__client__interface.html#aa15ccf704bd91661e88350d6c1856cfa",
"classsnicholls_1_1kv__role__store.html#af610f23f47f55623d47b65da8778b09e",
"classsnicholls_1_1ml_1_1kv__cache__view.html#a3d003e1a49971e201db02bea377fa897",
"classsnicholls_1_1reference__key__value__store.html#ac85c0856a5e62bbf8569c5aca70c65d3",
"classsnicholls_1_1signal_1_1fft__plan.html#a4d39efabbf0316bbd159776a6d613fc3",
"classsnicholls_1_1stats_1_1wyrand.html#a1c4858fc75c7303e65e81db8aedd5217",
"classsnicholls_1_1uint256.html#a64388d2ca01b5f676d84ffa0cf81fe0d",
"conceptsnicholls_1_1kv__encoded__key.html",
"functional_2sets_8hpp.html",
"group__core.html#ga1221b1c7fc47777e55eeb4d9cc19e161",
"group__core.html#ga32ab16a08cbe4ac2e096e4dff6c6c1d4",
"group__core.html#ga58dd7aac07e54214ae4c9f2d410ab227",
"group__core.html#ga7d0cac194de047a92f78f3c194765172",
"group__core.html#gaa187818f9af7efdfe35aa755e965ed24",
"group__core.html#gac133de10671420fb8e442612adfc4cd7",
"group__core.html#gae4b3b424db23cbfb4685f962c7b84665",
"group__core.html#gga1ad62f983a8aea632dc3d5eb6490519eae8225e82fbd904637b3940fceca39cfa",
"group__core.html#gga69e0b00a1cf8b092a4aa10715bb935e6aa3168d42f87e37f681a0319b5f2cff8a",
"group__core.html#ggac4c7d986d858470fc7fafa331cd88897a74100fa15c9e2b45526edf54ea092a20",
"interfaces_2task__pool_8hpp.html",
"namespacesnicholls.html#a7fbd16bc685fb8c18dda11ad9bbf9161a02e0c44963492ebdcc577931b0b3fa88",
"namespacesnicholls_1_1math_1_1op.html#a4d1367efe19728bae477051a2a41d87f",
"pointwise_8hpp.html#a79222c344f79ad1185c2bc544e5ac9a2",
"structsnicholls_1_1bits_1_1morton.html#adb57c109cd7001a35847f95a011db0d6",
"structsnicholls_1_1country_1_1CH.html",
"structsnicholls_1_1currency_1_1ARY.html",
"structsnicholls_1_1currency_1_1LAJ.html",
"structsnicholls_1_1currency_1_1VUV.html",
"structsnicholls_1_1finance_1_1instruments_1_1derivative.html#ab258037cc373827bbfd09779bad7cc7a",
"structsnicholls_1_1fn__ptr_3_01R_07_5_08_07Args_8_8_8_08_4.html#a98b0fed2d42abc23b25478163f66a9bc",
"structsnicholls_1_1https__response.html#a98c1a69a1f8ecd695ef2b3561d2ea3ef",
"structsnicholls_1_1math_1_1dual.html#a30407b23f90fd82df70eab24a5793620",
"structsnicholls_1_1ml_1_1attention__activations.html",
"structsnicholls_1_1ml_1_1block__weights.html#a68b2323323dbf9da7b92805a7c487a8c",
"structsnicholls_1_1ml_1_1latent__attention__activations.html#a17ab6317104932387c1898c56a40756f",
"structsnicholls_1_1ml_1_1mtp__activations.html#afc2a412ca0c92aa36353ab0976a78da3",
"structsnicholls_1_1ml_1_1sincos__table__3d.html#a0c0644d38d047333c52557b60e45df73",
"structsnicholls_1_1native_1_1AVAX.html",
"structsnicholls_1_1priced__rate.html",
"structsnicholls_1_1signal_1_1log__compression.html#afea7f13532d0164a69b5be733b879ada",
"structsnicholls_1_1stats_1_1normal__box__muller.html",
"structsnicholls_1_1tracking_1_1constant__turn.html#a7fb5d7015b2d974760995b0b87a8c3a7",
"structsnicholls_1_1wf_1_1step.html#a041bf1386a31cd554d2c39d379fcfdbd"
];

var SYNCONMSG = 'click to disable panel synchronization';
var SYNCOFFMSG = 'click to enable panel synchronization';
var LISTOFALLMEMBERS = 'List of all members';