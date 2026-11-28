# lodash to snicholls-core {#lodash}

Where each function of [lodash 4.18](https://lodash.com/docs/4.18.1) lives in snicholls-core, or why it does not.
Core has no `lodash/` directory: each idea lives in the area that owns it (`functional/` for lists, `stats/` for
randomness, `strings/` for text, `math/` for numbers), so there is never a second copy of a concept.

How to read the tables:

- **a core name** with its header: use it. `fn::` is `snicholls::fn`, `stats::` is `snicholls::stats`, `strings::`
  is `snicholls::strings`, `math::` is `snicholls::math`.
- **added in 0.29.0**: a gap lodash showed, filled in this release.
- **C++ does this natively**: the language or the standard library already says it (`cloneDeep` is a copy, `isEqual`
  is `==`); core adds nothing.
- **not in core**: with the reason, usually that it needs a timer, a thread, the DOM or I/O (the libraries above
  core), or that a C++ object has a fixed shape where a JavaScript object does not.

Lists whose length the compiler knows are `std::array`s (`functional/list.hpp`): a result of known length is an
array, one whose length depends on the values is a `containers::inplace_vector<T, N>`, and nothing allocates.
Strings are ASCII (`strings/`): byte-wise, no locale, no Unicode case mapping.

[TOC]

## Array

| lodash | snicholls-core | header |
|---|---|---|
| `chunk` | `fn::rust::slice::chunks(s, k)`, `chunks_exact_of<K>(s)` | `functional/rust_iter.hpp` |
| `compact` | `fn::compact(xs)`, added in 0.29.0 | `functional/list.hpp` |
| `concat` | `fn::concat(xss)`; `std::views::join` | `functional/list.hpp` |
| `difference`, `differenceBy`, `differenceWith` | `fn::difference(xs, ys)`, `fn::difference_on(key, xs, ys)`, `fn::difference_by(eq, xs, ys)`, added in 0.29.0 | `functional/sets.hpp` |
| `drop`, `dropRight` | `fn::drop<K>(xs)`, `fn::take<N - K>(xs)` | `functional/list.hpp` |
| `dropWhile`, `dropRightWhile` | `fn::span(p, xs).second`; over `fn::reverse(xs)` for the right | `functional/list.hpp` |
| `fill` | `snicholls::fill` (C++17, constexpr); `std::ranges::fill` | `algorithm.hpp` |
| `findIndex`, `findLastIndex` | `fn::find_index(p, xs)`; over `fn::reverse(xs)` for the last | `functional/list.hpp` |
| `first`, `head`, `last`, `nth` | C++ does this natively: `front()`, `back()`, `xs[i]`; `fn::stream::head` / `nth` on infinite lists | `functional/lazy.hpp` |
| `flatten`, `flattenDeep`, `flattenDepth` | `fn::concat(xss)`, once per level (the depth is in the type) | `functional/list.hpp` |
| `fromPairs` | `constexpr_map` for a table known when the program is written; `std::map(first, last)` at run time | `constexpr_map.hpp` |
| `indexOf`, `lastIndexOf` | C++ does this natively: `std::ranges::find`, C++23's `std::ranges::find_last` | |
| `initial`, `tail` | `fn::take<N - 1>(xs)`, `fn::drop<1>(xs)` | `functional/list.hpp` |
| `intersection`, `intersectionBy`, `intersectionWith` | `fn::intersection(xs, ys)`, `fn::intersection_on`, `fn::intersection_by`, added in 0.29.0 | `functional/sets.hpp` |
| `join` | `fn::intercalate(sep, xss)`; C++23's `std::views::join_with` | `functional/list.hpp` |
| `pull`, `pullAll`, `pullAllBy`, `pullAllWith`, `pullAt`, `remove` | C++ does this natively: `std::erase`, `std::erase_if` (in place); `fn::difference` for a copy | |
| `reverse` | `fn::reverse(xs)` | `functional/list.hpp` |
| `slice` | `std::span::subspan`; `fn::take` / `fn::drop` with lengths in the type | `functional/list.hpp` |
| `sortedIndex`, `sortedIndexBy`, `sortedIndexOf`, `sortedLastIndex`, `sortedLastIndexBy`, `sortedLastIndexOf` | C++ does this natively: `std::ranges::lower_bound` / `upper_bound`, with a projection for `By` | |
| `sortedUniq`, `sortedUniqBy` | `fn::rust::slice::dedup(a)`, `dedup_by_key(a, k)`; `std::ranges::unique` | `functional/rust_iter.hpp` |
| `take`, `takeRight` | `fn::take<K>(xs)`, `fn::drop<N - K>(xs)` | `functional/list.hpp` |
| `takeWhile`, `takeRightWhile` | `fn::span(p, xs).first`; over `fn::reverse(xs)` for the right | `functional/list.hpp` |
| `union`, `unionBy`, `unionWith` | `fn::union_of(xs, ys)`, `fn::union_on`, `fn::union_by`, added in 0.29.0 | `functional/sets.hpp` |
| `uniq` | `fn::nub(xs)` | `functional/list.hpp` |
| `uniqBy`, `uniqWith` | `fn::nub_on(key, xs)`, `fn::nub_by(eq, xs)`, added in 0.29.0 | `functional/list.hpp` |
| `unzip`, `unzipWith` | `fn::unzip(ps)`; `fn::zip_with(f, ...)` over its two arrays | `functional/list.hpp` |
| `without` | `fn::difference(xs, std::array{v...})` | `functional/sets.hpp` |
| `xor`, `xorBy`, `xorWith` | `fn::symmetric_difference(xs, ys)`, `_on`, `_by`, added in 0.29.0 | `functional/sets.hpp` |
| `zip`, `zipWith` | `fn::zip`, `fn::zip3`, `fn::zip_with` (arrays); `snicholls::zip` (run-time ranges) | `functional/list.hpp`, `zip.hpp` |
| `zipObject` | `fn::zip(keys, values)`, then `fn::lookup(k, pairs)` or a `constexpr_map` | `functional/list.hpp` |
| `zipObjectDeep` | not in core: object paths, planned (below) | |

## Collection

| lodash | snicholls-core | header |
|---|---|---|
| `countBy` | `stats::pivot` with a count measure, one pass | `stats/pivot.hpp` |
| `each`, `forEach`, `eachRight`, `forEachRight` | C++ does this natively: range-`for`, `std::views::reverse`; `constexpr_for` over a tuple | `constexpr_for.hpp` |
| `every`, `some` | `fn::all(p, xs)`, `fn::any(p, xs)` | `functional/list.hpp` |
| `filter`, `reject` | `fn::filter(p, xs)`; `fn::filter(std::not_fn(p), xs)` | `functional/list.hpp` |
| `find`, `findLast` | `fn::find(p, xs)`; over `fn::reverse(xs)` for the last | `functional/list.hpp` |
| `flatMap`, `flatMapDeep`, `flatMapDepth` | `fn::concat_map(f, xs)` (the array monad's bind) | `functional/list.hpp` |
| `groupBy` | `stats::pivot` (by key, any measure); `fn::group_by(eq, fn::sort_on(key, xs))` for adjacent runs | `stats/pivot.hpp`, `functional/list.hpp` |
| `includes` | `fn::elem(x, xs)` | `functional/list.hpp` |
| `invokeMap` | `fn::map(std::mem_fn(&T::f), xs)` | `functional/list.hpp` |
| `keyBy` | `fn::key_by(key, xs)`, added in 0.29.0 | `functional/list.hpp` |
| `map` | `fn::map(f, xs)` | `functional/list.hpp` |
| `orderBy` | `fn::sort_by(less, xs)` with `fn::rust::cmp::comparing` / `lexicographic` for several keys | `functional/list.hpp`, `functional/rust.hpp` |
| `partition` | `fn::partition(p, xs)` | `functional/list.hpp` |
| `reduce`, `reduceRight` | `fn::foldl(f, z, xs)`, `fn::foldr(f, z, xs)` | `functional/fold.hpp` |
| `sample` | `stats::sample(xs, g)`, added in 0.29.0 | `stats/random.hpp` |
| `sampleSize` | `stats::sample_size<K>(xs, g)`, added in 0.29.0 | `stats/random.hpp` |
| `shuffle` | `stats::shuffled(xs, g)` (a copy), added in 0.29.0; `stats::shuffle(span, g)` in place | `stats/random.hpp` |
| `size` | `fn::length(xs)` | `functional/list.hpp` |
| `sortBy` | `fn::sort_on(key, xs)` (stable) | `functional/list.hpp` |

The generator is always the caller's (`stats::wyrand`), so a seed gives the same draws on every platform; never a
`std::` distribution.

## Date

| lodash | snicholls-core | header |
|---|---|---|
| `now` | `utc<D>::now()`, read only where it is called | `time/utc.hpp` |

## Function

| lodash | snicholls-core | header |
|---|---|---|
| `after`, `before` | not in core: a call counter is the caller's state; a counter in the lambda | |
| `ary`, `unary`, `rest`, `nthArg` | C++ does this natively: a lambda with the parameters wanted, variadic templates | |
| `bind`, `partial`, `partialRight` | `fn::bind`, `fn::partial`, `fn::partial_right` | `functional/bind.hpp`, `functional/curry.hpp` |
| `bindKey` | C++ does this natively: a lambda capturing the object | |
| `curry`, `curryRight` | `fn::curry`; `fn::curry` of `fn::flip(f)` for the right | `functional/curry.hpp` |
| `debounce` | `debouncer<Duration>`: a state machine over the caller's time, added in 0.29.0 | `debounce.hpp` |
| `defer`, `delay` | not in core: timers and threads live in ts-moveables' event loop | |
| `flip`, `rearg` | `fn::flip`, `fn::swap_args`, `fn::rotate_args` | `functional/combinators.hpp` |
| `memoize` | `fn::tabulate<N>(f)` for an index known at compile time; `game::memoized` for coalition games; a general cache allocates and is not in core | `functional/tabulate.hpp` |
| `negate` | C++ does this natively: `std::not_fn` | |
| `once` | C++ does this natively: a function-local `static` initialiser (thread-safe by the language) | |
| `overArgs` | `fn::on(f, p)` | `functional/combinators.hpp` |
| `spread` | `fn::apply(f)`; `std::apply` | `functional/combinators.hpp` |
| `throttle` | `throttler<Duration>`, added in 0.29.0 | `debounce.hpp` |
| `wrap` | `fn::compose(wrapper, f)` | `functional/combinators.hpp` |

## Lang

| lodash | snicholls-core | header |
|---|---|---|
| `clone`, `cloneDeep`, `cloneWith`, `cloneDeepWith` | C++ does this natively: copy construction is a deep copy of a value type | |
| `castArray`, `toArray` | C++ does this natively: `std::array{x}`, `std::to_array`, C++23's `std::ranges::to` | |
| `conformsTo` | a concept, or `fn::all` over the checks | `meta/concepts.hpp` |
| `eq`, `isEqual`, `isEqualWith` | C++ does this natively: `==` (defaulted is member-wise, deep); `std::ranges::equal(a, b, eq)` | |
| `gt`, `gte`, `lt`, `lte` | C++ does this natively: `std::ranges::greater`, `less`, ... | |
| `isArray`, `isMap`, `isSet`, `isString`, `isInteger`, `isNumber`, `isBoolean`, `isFunction`, `isDate`, `isTypedArray` | the type is known at compile time: `specialisation_of`, `map_like`, `set_like`, `string_like`, `integer`, `number`, `std::invocable` | `meta/concepts.hpp`, `reflect/string_traits.hpp` |
| `isArguments`, `isArrayBuffer`, `isArrayLike`, `isArrayLikeObject`, `isBuffer`, `isElement`, `isNative`, `isObject`, `isObjectLike`, `isPlainObject`, `isSymbol`, `isWeakMap`, `isWeakSet`, `isLength` | not in core: JavaScript's run-time types and the DOM; a C++ type says what it is | |
| `isEmpty` | `fn::null(xs)` | `functional/list.hpp` |
| `isError` | `result<V, E>::has_error()` | `result.hpp` |
| `isFinite`, `isNaN`, `isSafeInteger` | C++ does this natively: `std::isfinite`, `std::isnan`, `std::in_range<T>` | |
| `isMatch`, `isMatchWith` | not in core: object paths, planned (below) | |
| `isNil`, `isNull`, `isUndefined` | C++ does this natively: `std::optional::has_value`, `== nullptr` | |
| `isRegExp` | not in core: core has no regular expressions | |
| `toFinite`, `toInteger`, `toLength`, `toNumber`, `toSafeInteger` | `std::from_chars`; `checked.hpp` for conversions that must not overflow | `checked.hpp` |
| `toPlainObject` | `to_tuple(aggregate)` | `reflect/struct_tuple.hpp` |
| `toString` | `std::to_chars`; `print_to(os, value)` / `acout` for any value | `acout.hpp` |

## Math

| lodash | snicholls-core | header |
|---|---|---|
| `add`, `subtract`, `multiply`, `divide` | C++ does this natively: the operators; `checked.hpp` where overflow must be caught | `checked.hpp` |
| `ceil`, `floor`, `round` (with a precision) | `std::ceil`, `std::floor`, `std::round`; `decimal` for exact decimal rounding | `decimal.hpp` |
| `max`, `min` | `fn::maximum(xs)`, `fn::minimum(xs)` | `functional/list.hpp` |
| `maxBy`, `minBy` | `fn::rust::iter::max_by_key`, `min_by_key` | `functional/rust_iter.hpp` |
| `mean`, `meanBy` | `stats::mean<T>` (streaming, mergeable); with `std::views::transform` for `By` | `stats/accumulators.hpp` |
| `sum`, `sumBy` | `fn::sum(xs)`; `fn::fold_map(f, xs)` or `fn::sum` over `std::views::transform` | `functional/list.hpp` |

## Number

| lodash | snicholls-core | header |
|---|---|---|
| `clamp` | C++ does this natively: `std::clamp` (constexpr) | |
| `inRange` | `math::in_range(x, start, end)`, the half-open range in either order, added in 0.29.0 | `math/constexpr_math.hpp` |
| `random` | `stats::uniform_index(g, n)`, `stats::uniform_real(g)` with `stats::wyrand` | `stats/random.hpp` |

## Object

A C++ object has a fixed shape known to the compiler, so most of lodash's object functions are either the type
system or reflection over a plain aggregate.

| lodash | snicholls-core | header |
|---|---|---|
| `get`, `set`, `setWith`, `has`, `hasIn`, `unset`, `update`, `updateWith`, `at`, `result`, `pick`, `pickBy`, `omit`, `omitBy` | not in core yet: object paths over plain aggregates, **planned** (below) | |
| `assign`, `assignIn`, `assignWith`, `assignInWith`, `extend`, `extendWith`, `defaults`, `defaultsDeep`, `merge`, `mergeWith` | not in core: a C++ object cannot gain members; designated initialisers and `from_tuple` build one | `reflect/struct_tuple.hpp` |
| `create`, `functions`, `functionsIn` | not in core: JavaScript prototypes and run-time methods | |
| `entries`, `entriesIn`, `toPairs`, `toPairsIn`, `values`, `valuesIn` | `to_tuple(aggregate)` / `tie(aggregate)` for the values; member names are proposed | `reflect/struct_tuple.hpp` |
| `keys`, `keysIn` | not in core yet: member names of aggregates are proposed; enumerator names are `meta/enums.hpp` | `meta/enums.hpp` |
| `findKey`, `findLastKey` | `fn::find(p, pairs)` | `functional/list.hpp` |
| `forIn`, `forInRight`, `forOwn`, `forOwnRight` | `constexpr_for` over `to_tuple(x)` | `constexpr_for.hpp` |
| `invert`, `invertBy` | `constexpr_map` (looked up both ways); `stats::pivot` for `invertBy` | `constexpr_map.hpp` |
| `invoke` | C++ does this natively: `std::invoke` | |
| `mapKeys`, `mapValues` | `fn::map(f, pairs)`; `fn::map_tuple(f, t)` over a tuple | `functional/list.hpp` |
| `transform` | `fn::foldl(f, z, xs)` | `functional/fold.hpp` |

## Seq

| lodash | snicholls-core | header |
|---|---|---|
| `_`, `chain`, `thru`, `prototype.value` | `x \| fn::then(f)`, `fn::pipe(f, g, ...)` | `functional/combinators.hpp` |
| `tap` | `fn::tap(f)` | `functional/combinators.hpp` |
| `prototype.at`, `commit`, `next`, `plant`, `reverse`, `toJSON`, `valueOf`, `[Symbol.iterator]` | not in core: lodash's wrapper protocol; C++ composes functions instead | |

## String

| lodash | snicholls-core | header |
|---|---|---|
| `camelCase`, `kebabCase`, `snakeCase`, `startCase`, `lowerCase`, `upperCase` | `strings::camel_case`, `kebab_case`, `snake_case`, `start_case`, `lower_case`, `upper_case`, with `pascal_case` and `constant_case`, added in 0.29.0 | `strings/case.hpp` |
| `words` | `strings::for_each_word(s, f)`, `strings::word_count(s)`, `strings::words(s)`, added in 0.29.0 | `strings/case.hpp` |
| `capitalize`, `upperFirst`, `lowerFirst` | `strings::capitalize`, `upper_first`, `lower_first`, added in 0.29.0 | `strings/case.hpp` |
| `toLower`, `toUpper` | `strings::to_lower`, `strings::to_upper` (ASCII), added in 0.29.0 | `strings/case.hpp` |
| `trim`, `trimStart`, `trimEnd` | `strings::trim`, `trim_start`, `trim_end`, with a character set, views (no copy), added in 0.29.0 | `strings/trim.hpp` |
| `pad`, `padStart`, `padEnd`, `truncate`, `repeat` | `strings::pad`, `pad_start`, `pad_end`, `truncate` (with an omission marker), `repeat`, added in 0.29.0 | `strings/pad.hpp` |
| `escape`, `unescape` | `strings::escape_html` / `unescape_html` (`& < > " '`), which are `escape<html_text>` / `unescape<html_text>`, added in 0.29.0 | `strings/escape.hpp` |
| (escaping for other formats) | `strings::escape<C>` / `unescape<C>` for `html_attribute`, `xml_text`, `xml_attribute`, `json_string`, `url_component`, `csv_field`; `quote_identifier` for SQL names (SQL values are bound parameters, never escaped), added in 0.29.0 | `strings/escape.hpp` |
| (UTF-8) | `strings::validate_utf8` (the first error's offset), `decode_utf8`, `for_each_code_point`, `encode_utf8_to`, added in 0.29.0 | `strings/utf8.hpp` |
| (case-insensitive equality) | `strings::iequals`, `strings::icompare` (ASCII), added in 0.29.0; `ascii_iequals` now calls it | `strings/ascii.hpp` |
| `startsWith`, `endsWith` | C++ does this natively: `std::string_view::starts_with`, `ends_with` | |
| `split` | C++ does this natively: `std::views::split`; `strings::for_each_word` for words | |
| `parseInt` | C++ does this natively: `std::from_chars` (with a base) | |
| `replace` | C++ does this natively for one match: `std::string::replace`; no regular expressions in core | |
| `escapeRegExp`, `template` | not in core: core has no regular expressions and no template engine (`std::format` formats) | |
| `deburr` | not in core: removing diacritics needs Unicode decomposition (`ml/unicode.hpp` has the tables); `strings/` is ASCII | |

Every `strings/` transformation reads any `char` string (`std::string`, `std::string_view`, a literal, `fixed_string`,
`inplace_string`, ...) through `reflect/string_access.hpp`, returns a `std::string` at run time, writes into an
`inplace_string<N>` without allocating (`strings::into<N>(f, s)`, `strings/inplace.hpp`), and runs in the compiler into a `fixed_string` of exactly
the result's length (`strings::fixed_v<strings::snake_case, "userId">`), so a JSON field name can be converted
before the program runs.

## Util

| lodash | snicholls-core | header |
|---|---|---|
| `attempt` | `result<V, E>`; exceptions stay for the unexpected | `result.hpp` |
| `cond` | `first_match{...}` with constrained lambdas; `fn::match` with guards over values | `overloaded.hpp`, `functional/match.hpp` |
| `conforms`, `overEvery`, `overSome` | a lambda over `fn::all` / `fn::any`; a concept for types | `functional/list.hpp` |
| `constant`, `identity` | `fn::constant(x)`, `fn::identity` | `functional/combinators.hpp` |
| `defaultTo` | C++ does this natively: `std::optional::value_or` | |
| `flow`, `flowRight` | `fn::pipe(f, g, ...)`, `fn::compose(f, g, ...)` | `functional/combinators.hpp` |
| `over` | `fn::juxt(f, g, ...)` | `functional/combinators.hpp` |
| `range`, `rangeRight` | `std::views::iota`, `snicholls::iota`; `std::views::reverse` | `algorithm.hpp` |
| `times` | `table<N>(f)`, `fn::tabulate<N>(f)` | `iterate.hpp`, `functional/tabulate.hpp` |
| `method`, `methodOf` | C++ does this natively: `std::mem_fn`, a lambda | |
| `noop`, `stubArray`, `stubFalse`, `stubObject`, `stubString`, `stubTrue` | C++ does this natively: a lambda; `fn::constant(false)` | `functional/combinators.hpp` |
| `iteratee`, `bindAll`, `mixin`, `noConflict`, `runInContext` | not in core: callables are values already; the rest is JavaScript module plumbing | |
| `matches`, `matchesProperty`, `property`, `propertyOf`, `toPath` | not in core yet: object paths, planned (below) | |
| `uniqueId` | not in core: a process-wide counter is run-time state; `uuid` (v4 / v7 from the caller's bits) for identifiers | `uuid.hpp` |

## Planned: object paths

`get` / `set` / `has` / `pick` / `omit` / `at` and the matchers built on them (`matches`, `matchesProperty`,
`property`, `toPath`, `zipObjectDeep`, `isMatch`) need a path into a plain aggregate: a member by name or by index,
then the next. The compile-time form (a path of member indices, checked by the compiler) can be built on
`reflect/struct_tuple.hpp`; the by-name form waits for member names of aggregates, which are proposed. Not in 0.29.0.
