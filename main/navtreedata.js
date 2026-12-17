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
"classsnicholls_1_1game_1_1interventional__game.html",
"classsnicholls_1_1key__store__ref.html#a1c7c95ddc29d67f684fbadf88be3fbe6",
"classsnicholls_1_1memory__remote__files.html#ab44029fba07dcd48f54072a17a40edb4",
"classsnicholls_1_1onramp__provider__ref.html#aff7c2f36861448b03d1c228a04c68707",
"classsnicholls_1_1result__terminates_1_1result.html#a7423f3090b562b0a1ed274ae79393ed0",
"classsnicholls_1_1sql__connection__adapter.html#adf956a3ab53ae5686b2318144c0a99eb",
"classsnicholls_1_1transport__receiver.html#a2cbe0845a33f460450627822d765d130",
"classsnicholls_1_1wallet__verifier__ref.html#a853a4b5769d242f1d78c268f72991567",
"conceptsnicholls_1_1token__like.html",
"functions_vars_h.html",
"group__core.html#ga1ca998b498affd3007c727a07a05aeef",
"group__core.html#ga39e565c404e5f79658b6fea70880f620",
"group__core.html#ga5d15a17c5ae4c0e6a7255e01bbc4832c",
"group__core.html#ga7f8d7e5d7d16ea6ce6d4d24b5c506d13",
"group__core.html#gaa10f976fb5ab62084f9cabf936be719b",
"group__core.html#gabf1dc0477fd7afd609381bdf41d7fa11",
"group__core.html#gadfd541b13a57dfaefcd2c531f1a7d7e6",
"group__core.html#gga08793641836b2c6f6c00d8e50cd21167a772913db520f514c7cf6a06384f28903",
"group__core.html#gga5110b25e21e03b544ccffbc194fadb3fa1f722b68953e7d3e5b6473693d91d5c3",
"group__core.html#ggaa2c0c4883f89903f6820ae4a8e58def2a246e930cdd613c1215b38cdbbfdfb510",
"group__core.html#ggaf6e0ccaab90fcbf33d0a3e54e328f481ac361ee72f1559105051ffb9bac309c5a",
"namespacemembers_func_v.html",
"namespacesnicholls_1_1fn_1_1ocaml_1_1result.html#a36e346dfc4ab6b9285ff091d3ad71b50",
"namespacesnicholls_1_1signal.html#adf5d76ce12e487d93ddc11dacb4107cb",
"structsnicholls_1_1attribute__json_3_01colour_01_4.html",
"structsnicholls_1_1constexpr__map.html#a210000167fc5c9caa6a7318279235c4c",
"structsnicholls_1_1country_1_1MX.html",
"structsnicholls_1_1currency_1_1CYP.html",
"structsnicholls_1_1currency_1_1PLZ.html",
"structsnicholls_1_1dst__rule.html#ab2a0686dce1313ba4fae5da0c0f3f224",
"structsnicholls_1_1finance_1_1instruments_1_1kinds_1_1perpetual.html",
"structsnicholls_1_1fsm_1_1logger.html",
"structsnicholls_1_1iso__week__date.html#a1e6303fa36994755d22c6ca056126e80",
"structsnicholls_1_1math_1_1dual.html#a950537eb8002a45520c6f976c6b9c809",
"structsnicholls_1_1ml_1_1attention__gradients.html#aea8b615a434d39b658be5ec14e12f2ff",
"structsnicholls_1_1ml_1_1composed__block__gradients.html#a0293bbca4963c50dd49ab24f19c805d8",
"structsnicholls_1_1ml_1_1latent__attention__gradients.html#acf5d6e4855f0a5444445fc6bad7761c6",
"structsnicholls_1_1ml_1_1nf4__weights.html#a018c00ff7406f000074b5c4860968ae1",
"structsnicholls_1_1ml_1_1temp__ext__sampler.html#a382236b470fcb1a21b7589dc59b55ef0",
"structsnicholls_1_1ok__t.html#a460aebe8d5bf24a114c106dacf1bfaad",
"structsnicholls_1_1quote__request.html#ac97961f5ec298e3e87530883d022558c",
"structsnicholls_1_1signal_1_1resample__ratio.html#a61a467d5e3c0ee22a1a32a8ca4bbed30",
"structsnicholls_1_1stats_1_1sum.html#a97d91513cbf8a8617b4fcc7f8e7de7d2",
"structsnicholls_1_1tracking_1_1bearing__range__rate.html#a98b8f89b73661927d84311a6a090adb9",
"structsnicholls_1_1uuid.html#a179480d67bbeb9dbcbbe58226990655f",
""
];

var SYNCONMSG = 'click to disable panel synchronization';
var SYNCOFFMSG = 'click to enable panel synchronization';
var LISTOFALLMEMBERS = 'List of all members';