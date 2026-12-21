# Changelog

All notable changes to snicholls-core. The format follows Keep a Changelog; versions follow Semantic Versioning.
A version is released when its tag is on a commit where every blocking CI leg is green.

## 0.50.0 - 2026-12-21

Three ideas from ds4 (antirez/ds4, dd23541): the prefix cache of an inference server, layers placed on devices by
memory, and steering by removing a direction.

### Added

- **`containers::radix_tree<Key, Value>`**: sequences of keys as a compressed trie with a value per key, the prefix
  cache of SGLang's RadixAttention. `match` returns the longest stored prefix and the values of its keys (the KV slots
  a new request reuses), splitting an edge where the match ends inside it; `insert` keeps the values of a prefix
  already stored and says how long it was; `lock` / `unlock` pin the paths requests are reading; `evict(n, on_free)`
  frees unlocked leaves least recently used first. `constexpr`. Checked against a brute-force model over random
  inserts, matches and evictions; `match` is about 7.8 times faster than a node per token with a `std::map` of
  children on the same conversations.
- **`ml::place_layers`**: a model's entries (embedding, blocks, head), in forward order, placed on devices by
  budget, consecutive entries together, as ds4's `ds4_compute_layer_placement`: an exact fit stays, an entry too
  large moves to the next device that can hold it, and once none can it and every later entry stay on the host.
  `constexpr`, `noexcept`, no allocation.
- **`ml/directional_steering.hpp`**: `y -= s · d (d · y)` for every residual row (ds4's `--dir-steering-ffn`; the
  refusal-direction ablation of Arditi et al., 2024), with the per-layer view of ds4's file, its backward pass
  (checked against central differences), ds4's fade over a reply's first tokens (`steering_fade`), and the
  mean-difference direction with the control mean projected out (`mean_difference_direction`, as ds4's
  `build_direction.py`). Beside `ml/control_vector.hpp`, which adds a direction.

### Checks not run

- **ASan on macOS:** on this macOS 26 host every AddressSanitizer binary, an empty `main` included, stops with
  SIGILL before `main`. ASan evidence is from Linux (`make ubuntu`, GCC 13, GCC 15 and Clang 18) and CI; UBSan ran on
  the Mac.
- **The local gates ran on the changed paths only** (`SNICHOLLS_CORE_ONLY`): the new headers' tests, demos, header
  checks and benchmark. CI runs everything.
- **MSVC:** CI's Windows leg only, which reports and does not block.
- **The radix tree's benchmark** ran once, three repetitions, on a loaded machine; the ratio is the result, not the
  absolute rates.

## 0.49.0 - 2026-12-21

A language model behind a route: the `text_generator` contract, so a model's engine (snicholls-ml) and a server's
routes (servers) meet at a concept and its virtual twin, and neither depends on the other.

### Added

- **`text_generator`, a language model behind a route** (`concepts/text_generator.hpp`, `interfaces/text_generator.hpp`,
  with `scripted_text_generator` and `run_text_generator_conformance`): `info()`, `count_tokens(request)` and
  `generate(request, sink)`, streaming non-empty UTF-8 pieces into a `function_ref` that cancels by returning `false`.
  The request is chat turns or a prompt, `max_tokens`, sampling (temperature, top-p, top-k, min-p, seed) and up to
  four stop strings, checked by `validate`. `text_stream_filter` holds back an unfinished UTF-8 sequence and any text
  that could start a stop string, so an engine writes that once. The kit's nine checks are properties, none knowing
  the reply, so a real model is checked by the same kit as the reference.

## 0.48.0 - 2026-12-18

The rest of phase 2 of the compile-time Jacobians plan: the geodetic Jacobians, the debiased polar conversion and the
modified-polar state.

### Added

- **`geometry::lla_to_ecef_jacobian` and `ecef_to_lla_jacobian`**, closed form through the meridian and
  prime-vertical radii of curvature; the second is the first's inverse at the same geodetic point, so a covariance
  moves between geodetic and Earth-centred frames by `linalg::sandwich`. ECEF to ENU is linear, so `enu_rotation` is
  its Jacobian, now documented as such. Checked against central differences from the surface to geostationary height.
- **`tracking::debiased_polar_to_cart(range, bearing, σ_range, σ_bearing)`**: a range-bearing measurement as an
  unbiased Cartesian Gaussian, the converted measurement of Mo, Song, Zhou, Sun and Bar-Shalom (1998), for a filter
  that runs in Cartesian on a polar sensor. The plain conversion falls short by `e^(-σ_b² / 2)` (11 m at 1 km
  with a 0.15 rad beam); the tests check over 400,000 draws that this one has no bias and that its covariance is the
  error given the measurement. Without bearing noise it is the first-order `polar_to_cart_covariance`.
- **The modified-polar state of bearings-only tracking** (Aidala and Hammel, 1983): `geometry::cart_to_modified_polar`
  takes `(x, vx, y, vy)` to `(β, β̇, ṙ / r, 1 / r)`, `modified_polar_to_cart` takes it back, and their Jacobians are
  generated from the formulae by `math::jacobian` in one dual pass, also at compile time.

## 0.47.1 - 2026-12-17

### Fixed

- **The MSVC build compiles again.** `outer_product`'s `end()` is evaluated at compile time in its tests, and MSVC
  refused the view's friendship with its iterator there; the iterator's constructor from a view (`begin` or `end`)
  is now public. Two tests tripped MSVC warnings treated as errors: a shift in the untaken arm of a conditional in
  `bits/lanes_test.cpp` (C4293), and a constant `1 / 0` in the Ornstein-Uhlenbeck test's infinite stationary
  variance at `κ = 0` (C4723), now computed at run time.
- **`math::normal_quantile` is the same bits on every platform, and twice as fast.** It called `<cmath>`'s `log`,
  `sqrt`, `exp` and `erfc` at run time, so `stats::normal_inverse_cdf`, documented as giving the same draws from a
  seed everywhere, did not: its last bits followed the standard library, and a run-time draw could differ from a
  constant-evaluated one. It is now Wichura's AS241 on core's own `log` and `sqrt` kernels at run time too (as
  `poisson` and `gamma` already did), in place of Acklam's approximation plus a Halley step: about 1e-16 relative
  (worst 6.6e-16 against mpmath at 340 digits from p = 1e-300 to 0.5), no `erfc` or `exp` at all in `double`, and a
  rational function alone in the centre. Normal draws by the inverse CDF go from 21.5 to 43.9 million a second;
  gamma draws at shape 2.5 from 10.4 to 17.0 million. A type wider than `double` keeps one Halley step, on core's
  kernels. Tested bit for bit between run time and constant evaluation for the quantile, a seeded stream of normal
  draws and the gamma draws on top of them. Values change in the last bits from 0.47.0.

## 0.47.0 - 2026-12-17

Stochastic-process and filtering primitives for a controller that acts on filtered state: a mean-reverting level
(a basis, the logarithm of an intensity), a bounded state (a fraction sold, a basis in a band), an arrival rate seen
only through counts (a Cox process), and the particle filter that carries any of them. Additive: nothing that existed
in 0.46.0 changes its interface.

### Added

- **`stats/gamma.hpp`: `stats::gamma(g, shape, scale)`, `stats::exponential(g, rate)` and `stats::beta(g, a, b)`.**
  Marsaglia and Tsang's method with the shape-below-one boost; the normals by `normal_inverse_cdf` and every
  operation after them core's own IEEE arithmetic, so a seed gives the same draws on every platform. `beta` works in
  logarithms below shape 1, so two Gamma draws that underflow still give a Beta draw. Pinned draws agree with an
  independent Python implementation (SciPy's `ndtri`) to 1e-13; frequencies below SciPy's quantiles. Benchmarked at
  parity with the same draws written by hand.
- **`stochastic/ornstein_uhlenbeck.hpp`: `stochastic::ornstein_uhlenbeck<T>{κ, θ, σ}`**, the scalar mean-reverting
  process: the exact conditional `mean(x, dt)` and `variance(dt)` (by `expm1`, so small steps and `κ → 0` keep their
  digits), the stationary law, `half_life()`, an exact sampling `step(x, dt, z)`, and `transition(dt)`, the step as
  a linear-Gaussian `{f, offset, q}`. Checked against the moment equations integrated with mpmath.
- **`tracking::mean_reverting<T>{κ, θ, σ}`** in `tracking/transition.hpp`: that process as a one-state
  `transition_model`. The step is affine, so `tracking::predict` takes the extended filter's overload, which is exact
  here; it composes with `combined`. Not Stone Soup's `OrnsteinUhlenbeck` (a decaying velocity), which keeps its name.
- **`stochastic/jacobi.hpp`: `stochastic::jacobi<T>{κ, θ, σ, a, b}`**, dX = κ(θ - X)dt + σ sqrt((X - a)(b - X)) dW:
  the exact conditional mean and variance in closed form (a polynomial diffusion's moment equations), the
  stationary Beta law (`stationary_beta()`), the Feller-type `boundaries()`, `beta_step` (a scaled Beta draw with the
  exact conditional mean and variance: inside `[a, b]`, exact at stationarity, biased only in the higher moments)
  and the clipped `euler_step`. Checked against the moment equations integrated with mpmath.
- **`tracking/poisson_gamma.hpp`: West and Harrison's dynamic Poisson-gamma filter.** `gamma_intensity<T>{α, β}`
  with `mean()` and `variance()`, `intensity_predict` (discount ω: the mean kept, the variance divided by ω),
  `intensity_update` (k events over an exposure, conjugate), and the negative-binomial predictive
  `intensity_predictive` / `intensity_log_predictive`, checked against SciPy's `nbinom`.
- **`tracking/particle.hpp`: the bootstrap particle filter's steps**, ported from Stone Soup's `ParticlePredictor`,
  `ParticleUpdater`, `ParticleState` and `ESSResampler` onto the caller's spans: `particle_predict` (each particle
  through the model plus `N(0, Q)` noise; `particle_predict_factored` with the factor in hand), `particle_update` (a
  sensor's Gaussian likelihood with wrapped residuals, or any log-likelihood: a Poisson count), returning the log
  marginal likelihood, `particle_estimate` (Stone Soup's weighted mean and `ddof = 0` covariance),
  `particle_effective_sample_size` and `particle_resample` (systematic, weights reset). The update, the evidence and
  the estimate agree with Stone Soup 1.9.1 to 1e-14, including a bearing residual that wraps.

## 0.46.0 - 2026-12-17

Exact on-chain arithmetic for an AMM: a quote that matches Uniswap's to the last base unit needs `a * b / d` with a
512-bit product, the integer square root, signed 256-bit amounts, and the rest of Uniswap's integer libraries
(`UnsafeMath`, `BitMath`, `SafeCast`). Additive: nothing that existed in 0.45.0
changes its interface.

### Added

- **`uint256::mul_div` and `uint256::mul_div_rounding_up`**, Uniswap's `FullMath.mulDiv` and `mulDivRoundingUp`:
  `a * b / d` with the product kept to 512 bits and divided exactly, rounded down or up; `std::nullopt` where
  `FullMath` reverts (a zero denominator, a quotient past 2^256 - 1, including one that overflows only when rounded
  up). `uint256::mul_divmod` returns the quotient and the remainder. Tested against Python's integers, `FullMath`'s
  own cases first, in constant evaluation and at run time.
- **The rest of Uniswap's integer libraries on `uint256`**: `div_rounding_up` (`UnsafeMath.divRoundingUp`),
  `countl_zero` / `countr_zero` / `popcount` (`BitMath`'s most and least significant bit, a tick bitmap's search
  within a word), `fits_bits` (`SafeCast.toUint160`, `toUint128`), `checked_pow`; and the EVM word as bytes,
  `to_be_bytes` / `from_be_bytes` (32 big-endian bytes; a shorter value left-padded).
- **`snicholls::isqrt(uint256)`**: the exact integer square root, Uniswap v2's `Math.sqrt` and the root of a Q192
  ratio that gives v3's `sqrtPriceX96`.
- **`uint256::to_double`** (round to nearest, ties to even, as Python's `float(n)`) and **`uint256::from_double`**
  (truncating toward zero; `std::nullopt` for NaN, a negative value or one at or past 2^256): the bridge to a model
  or a Monte Carlo, never to a quote.
- **`int256.hpp`: `snicholls::int256`**, Solidity's `int256`: two's complement over `uint256`, 32 bytes, constexpr.
  Wrapping `+ - *` and unary `-` as on the EVM; `/` and `%` truncating toward zero (`SDIV`, `SMOD`; `min() / -1`
  wraps); arithmetic `>>` (`SAR`); `checked_add`, `checked_sub`, `checked_mul`, `checked_div`, `checked_mod`;
  `from_bits` / `bits()`, `from_uint256`, `to_uint256`, `magnitude()` (exact for `min()`), `to_int64`,
  `fits_bits` (`SafeCast.toInt128` and the narrower signed types, so an int128 is an `int256` that fits 128 bits),
  `to_double` / `from_double`, decimal text, `print`, `std::hash`. Benchmarked against the same operations written
  by hand on `uint256`.

### Changed

- `uint256`'s Knuth division is one function template over the dividend's width
  (`detail::u256::knuth_divide`), shared by `divmod` and `mul_div`; its results are unchanged.
- `detail::mul_div` (behind `money/rate.hpp`) forwards to `uint256::mul_divmod`: one 512-bit product and one Knuth
  division in core instead of two. Same results; code that included it keeps compiling, and new code uses the public
  form.

## 0.45.0 - 2026-12-17

One release for the work prepared as 0.41.0 to 0.44.0, none of which was tagged: `sa_is_parallel`, every pass
of it in blocks, `tracking::elevation_bearing_range_rate`, and `outer_product`. The incremental gate comes with it.
Additive: nothing that existed in 0.40.0 changes its interface.

### Added

- **`sequence/parallel_suffix_array.hpp`: `sa_is_parallel`**, the same suffix array as `sa_is`, with level 0's
  bucket counts and all four induce scans run as rounds of blocks by a runner the caller supplies (`run(count, f)`;
  core starts no thread). A round gathers, counts per block, turns the counts into each block's offsets in each
  bucket, and places, every step a block or a slice of the alphabet each. A round that induces into itself commits
  up to the first such position and the next round starts there; when that is less than a block, a block is
  scanned in order and the rounds shrink. `parallel_layout`, `parallel_scratch_size`, `block_runner`,
  `sequential_runner`. Tested equal to `sa_is` for every layout, with blocks run in order, backwards and
  interleaved.
- `suffix_array_error::short_scratch`.

- **`tracking::elevation_bearing_range_rate<T, N, Map, VelMap>`**, Stone Soup's
  `CartesianToElevationBearingRangeRate`: `(θ, φ, ρ, ρ̇)` of a target in space from a translated, rotated, moving
  sensor. The angles and range are `elevation_bearing_range`'s; the rate is the relative velocity along the line of
  sight from the unrotated relative position, as Stone Soup computes it. Analytic Jacobian (equal to central
  differences and to the generated one), zero at the sensor's own position, and `inverse`, which puts the whole rate
  along the line of sight as Stone Soup's `inverse_function` does.

- **`outer_product.hpp`**, the run-time counterpart of `meta::outer_product_t`, for reports whose axes are data
  (EigenGold's balances, asset × holder × chain).
  - `outer_product(r...)`: every combination of any number of ranges as a lazy view, the first range varying slowest.
    An axis is any container or view walkable twice, in any mix: `std::vector<std::string>` ×
    `std::array<std::string_view, 4>` × `std::list` × `std::set` × `std::map`, a C array, `std::views::iota`. It has
    `size()`, `extents()`, `flat_index` / `multi_index`, iterators that carry their `index()` and `flat()`, and
    `p[flat]` / `p.at({...})` when every axis is random-access.
  - The cell is the caller's: a tuple of references (`outer_product`), `T{a, b, ...}` (`outer_product_as<T>`, a
    struct or `std::pair<...>`), `C<value types...>{a, b, ...}` (`outer_product_as<C>`: `std::tuple`, `std::pair`, a
    `container<Ts...>` of the caller's), or any type `f(a, b, ...)` returns (`outer_product_with`, the run-time
    `meta::outer_with_t`). Tests and value functions take the elements spread or the cell.
  - `p.where(pred)`: the sparse product, a lazy filter. The dense product is never stored.
  - `marginal<Keep...>(cells, value, init, op)`: totals along any axes into a `marginal_table`. The value type and the
    fold are the caller's (exact money, never `double` by default). A fold returning `result<V, E>` stops at the first
    error and the call returns `result<table, E>`. Without `init`, cells are seeded by their first value and hold
    `std::optional`, so a sum of amounts whose zero needs a scale needs no zero.
  - `grouped_axis<T>` (named groups of members, flattened for the product) and `group_totals` (an axis of members
    becomes an axis of group subtotals).

- **The incremental gate.** `scripts/changed_since_green.py` lists what changed since the last green CI on main
  (or a given base) and every header, test, demo, benchmark and compile-fail case it reaches through the includes;
  `ALL` when the change reaches beyond them (CMake, scripts, fixtures), except a release's version line and a file's
  registration. `-DSNICHOLLS_CORE_ONLY=<list>` builds only those; `make test-changed` and `make ubuntu-changed`
  (`scripts/test_ubuntu.sh --changed`, every configuration) run them. The full gates are unchanged.

### Changed

- **`sa_is_parallel` runs every pass in blocks**, at every level: placing the LMS suffixes in their buckets,
  compacting them after the induce, their lengths and names, packing the reduced text, and placing the sorted LMS
  suffixes back, as well as the counts and the four scans. A pass that needs a counter per symbol per block (the
  counts, the scans, the two placements) does so where the level's alphabet fits `sigma`; a level of more names
  than that gathers its scans in parallel and places them in order. Gathering counts as it goes, and a round that
  cannot induce into itself finds its positions and places in one pass.

### Performance

- On one thread, 49% of `sa_is_parallel`'s time on 256 MB of random DNA is in the passes that now run in parallel
  (Xeon W-3245, load average 16 to 50): the speed-up is capped at about 1.9x until the other level-0 passes (LMS
  placement, compaction, lengths, naming) and the levels below run in parallel too. Those are next.

- On one thread `sa_is_parallel` costs about 1.4 times `sa_is` (64 MB of random DNA), and 82 to 88% of its time at
  256 MB is in passes the runner runs in parallel, up from 49% (Xeon W-3245, a machine under load: load average 14
  to 120; ratios within one run). The rest is mostly the in-order placing at the levels below.

## 0.40.0 - 2026-12-17

Suffix arrays and the LCP, in a new area, `sequence/`, with the bit routines they use.

### Added

- **`sequence/suffix_array.hpp`: the suffix array by SA-IS** (Nong, Zhang and Chan, 2009), O(n), into the caller's
  storage. `sa_is(text, sigma, sa, work)` returns `result<void, suffix_array_error>`; with no `sigma` the symbol
  type's whole range is the alphabet. One right-to-left pass classifies the suffixes with no type array, flags live
  in the index's top bit (`bits/marks.hpp`), the scans prefetch in two stages (the symbol, then its counter;
  `PrefetchDistance` is a template parameter), and the recursion is a loop over levels held inside `sa`, so it
  uses no stack and runs at compile time. A level below the top finds its counters in the free space inside `sa`,
  the space past the text and `work`, in up to two pieces. `sa_is_work_size(n, sigma)` (a few percent of `sa`)
  covers real and random text; `sa_is_work_bound(n, sigma)` (`max(sigma, n / 2)`) covers every text, and below it
  a text built against it is reported as `short_work`, never overrun. Index types 8 to 64 bits; texts up to the
  index's top bit (`max_text_v`).
- **The final induced sort in per-block pieces, for ts-moveables' parallel driver.** `sort_lms` leaves `sa` ready
  for it; `induce_seed`, `induce_l` and `induce_s` are the sequential scans over a range; `gather_l` / `gather_s`
  (pure: what each entry of a range induces, into an `induced<Index>` cache, safe for several workers over disjoint
  parts of a round) and `place_l` / `place_s` (sequential, recomputing the cache for anything induced into the
  round) split each scan; `bucket_heads` / `bucket_tails`. Tested to give `sa_is`'s array for every block size from
  one entry up, with each round gathered in two halves.
- `naive_suffix_array`, the reference: the suffixes sorted by comparison.
- **`sequence/lcp.hpp`: the LCP array.** `kasai(text, sa, lcp, rank)` (Kasai et al., 2001) and `plcp_phi(text,
  sa, plcp)` (Karkkainen, Manzini and Puglisi, 2009), the permuted LCP in one array with no other storage, with
  `lcp_from_plcp`; `lcp_of(text, a, b)` for one pair. O(n); checked against the naive comparison.
- **`sequence/symbols.hpp`: what a text is.** `symbol_sequence` admits every string `string_like` does (a literal's
  NUL is not a symbol) and any sized random-access range of integers (token ids, bytes, a mapped or packed view);
  `symbols(text)` is a view of it, `symbol_at` reads a symbol as unsigned (`char` -1 is 255), and
  `default_alphabet_v` is `2^bits` up to 16 bits.
- **`bits/`: the bit routines the suffix-array work uses.** `marks.hpp`: a mark in an index's top bit, generic over
  the index's width (`mark_v`, `is_marked`, `with_mark`, `without_mark`, `toggle_mark`, `mark_if`). `prefetch.hpp`:
  `prefetch_read` / `prefetch_write` with a `locality` (`__builtin_prefetch` on GCC and Clang, nothing elsewhere and
  at compile time); `containers/byte_map.hpp` now uses it. `lanes.hpp`: SWAR lanes of any width (`broadcast_lanes`,
  `zero_lanes`, `has_zero_lane`, `lanes_equal`, `count_lanes_equal`, `rank_lanes_equal`, `lane_flags_to_mask`), 8
  times the loop over 2-bit DNA symbols. `runs.hpp`: `inherit_through_runs`, a flag carried through runs of equal
  neighbours by one addition (suffix types 64 at a time, 4.6 times the loop), and `write_positions`.

### Performance

`sa_is` on 4 MB texts (Xeon W-3245, Release, 32-bit index): 10 to 16 MB/s, about divsufsort's speed and a third
of libsais's single-threaded speed on the same machine. Still to come from the libsais analysis: names assigned
inside the induce, unique-name compaction, the type-pair buckets that remove the LMS compaction pass, the BWT
written during the final induce, and the per-block form of the first induced sort.

## 0.39.1 - 2026-12-16

`geometry::sensor_rotation` is Stone Soup's `build_rotation_matrix`, as documented.

### Fixed

- **`geometry::sensor_rotation(roll, pitch, yaw)` composed its rotations the wrong way round.** It computed
  `R_z(-yaw) R_y(pitch) R_x(-roll)`, which is Stone Soup's `build_rotation_matrix_xyz`, not the documented
  `build_rotation_matrix`, `R_x(-roll) R_y(pitch) R_z(-yaw)`, which every Stone Soup measurement model applies as
  `R (x - t)`. The two agree when roll and pitch are 0, so every yaw-only (2-D) use was right; a 3-D sensor with
  non-zero roll or pitch measured wrong. Found by the stone-soup port; its test's reference had been computed from
  the xyz builder. The tests now check both builders against Stone Soup 1.9.1 itself. A caller that passed non-zero
  roll or pitch gets a different matrix.

### Added

- `geometry::sensor_axes(roll, pitch, yaw)` = `R_z(-yaw) R_y(pitch) R_x(-roll)`, Stone Soup's
  `build_rotation_matrix_xyz`: the old body under its right name, which Stone Soup uses to turn a sensor's x axis
  into its pointing direction when composing a platform's orientation with a mounting offset.

## 0.39.0 - 2026-12-16

k-means, as SciPy does it.

### Added

- **`stats/kmeans.hpp`: k-means clustering with SciPy 1.18.1's semantics.** `kmeans(points, k, pick, restarts,
  ...)` is `scipy.cluster.vq.kmeans` with an integer `k`: the lowest distortion over `restarts` runs of Lloyd's
  algorithm, each from `k` distinct points chosen by `pick` (`random_points(g)` draws them with Floyd's algorithm;
  a recorded start replays). `lloyd` is `_kmeans`: at least two passes, until the mean distance changes by no more
  than `thresh`; a centroid with no points is dropped, the rest keep their order; the distortion is measured on the
  final centroids. `assign` is `vq` (ties to the lower index). Points are `linalg::fixed_vector<T, D>`; the caller
  owns every buffer; `constexpr`, no allocation, `noexcept` except through `pick`; errors are `kmeans_error`.
  Checked against SciPy's own restarts to 1e-12 (`scripts/generate_kmeans_reference.py`), and as fast as the loop
  written by hand (benchmark).

### Fixed

- `containers::perfect_map::contains` and `twin_bindings::contains` no longer compare a pointer with null, which
  GCC under `-fsanitize=undefined` refuses to constant-evaluate (the Ubuntu gate's GCC ASan+UBSan build).
- The Ubuntu gate's images install `zip` and `unzip`, which vcpkg's bootstrap needs: `check.vcpkg` failed there
  in every configuration since 0.36.1.

## 0.38.0 - 2026-12-16

The chain rule as function composition, for maps that carry their Jacobians; quaternions for attitude.

### Added

- **`math/chain_rule.hpp`: the chain rule as function composition.** A linearised map is any callable returning
  `value_and_jacobian<T, M, N>` (what `linearise` returns). `chain(g, f, ...)` composes them right to left, the
  Jacobian `J_g(f(x)) · J_f(x)`, so `J_g` is always evaluated at `f(x)` and a shape mismatch is a compile error;
  `fanout(f, g, ...)` stacks maps of one input (a composite measurement); `parallel<N1>(f, g)` runs two maps on the
  halves of a state, block-diagonal. Maps come from `by_duals(f)` (a template lambda), `linearised(model)` (core's
  measurement models: `measure` and the analytic `jacobian`), `linearised(model, dt)` (transition models over a
  step), `from_parts(f, df)`, `affine(a, b)` and `linear(a)`. `jvp(f, x, v)` gives `J v` of a template lambda in one
  tangent; `linearise_inverse(f, x)` gives `J_f(x)⁻¹`, the Jacobian of `f⁻¹` at `f(x)`, or `linalg::error::singular`.
  All `constexpr`, no allocation, `noexcept` exactly when the parts are. A chain of analytic model Jacobians runs at
  the speed of the hand-written product, about 3x faster than `linearise` of the fused formula (benchmark).
- **`geometry/quaternion.hpp`: `geometry::quaternion<T>`, rotations in space.** Hamilton, scalar first, active
  (`rotate(q, v) == to_rotation_matrix(q) * v`, `a * b` is b then a). From and to axis-angle, the rotation vector
  (exponential and logarithm maps, Taylor series near the identity), the rotation matrix (Shepperd) and aerospace
  Z-Y-X Euler angles (`R_z(yaw) R_y(pitch) R_x(roll)`, body to world); `rotate`, `slerp` (shorter arc), `power`,
  `angle_between`, `integrate` (body rates over a step); `as_vector` / `from_vector` for a filter state. Generic in
  the number through `math::op`, so dual numbers give Jacobians with respect to the point or the quaternion.

## 0.37.1 - 2026-12-15

### Changed

- **`kv_digest_v1`'s wire tag is `snicholls.kv.digest.v1`.** Digests taken by 0.37.0 and earlier differ from those
  taken now; the golden vector of `interfaces/key_value_store_conformance.hpp` changes with it. No released library
  stores one.
- The documentation names the libraries above core generically.
- `tests/finance/option_pricing_test.cpp` compares the run-time tree with `binomial<Steps>` at compile time over 64
  steps, within MSVC's default constexpr step limit (the run-time tests still cover 301 steps).

## 0.37.0 - 2026-12-15

The weighted Jaccard distance; the finance/ formulae for autodiff's lazy duals; a binomial tree sized at run time;
market calendars and the rest of QuantLib's day counts, checked row by row against QuantLib 1.44.

### Added

- **`metric/ruzicka.hpp`: `ruzicka_similarity(a, b)` and `weighted_jaccard`**, the Jaccard index and distance of
  non-negative weight vectors (`sum min / sum max`, 1 for two zero vectors). `weighted_jaccard` is a true metric on
  non-negative vectors and reduces to the set Jaccard distance on 0/1 vectors; any point kind, `constexpr`,
  `noexcept` when the coordinate read is.
- **`math::op::erfc`, `normal_cdf` and `normal_pdf` for a class type that has `erf` and `exp` but not these**
  (autodiff's `dual`): `1 - erf(x)`, `erfc(-x/sqrt 2) / 2` and `e^(-x^2/2) / sqrt(2 pi)`. The type's own function
  wins whenever it has one. The derived `erfc` loses the far tail (below about 1e-16 it is 0).
- **`math::op::eval(x)`**: materialises a lazy expression (autodiff's) into its number; `scalar_traits<T>::eval`,
  else `eval` by ADL on a class type that is not a `symbolic_value`, else `x` itself. Every named intermediate and
  every result of `black76` (price, displaced, digital, caplet, swaption), `bachelier`, `black_scholes`, the
  compounding functions and the variance swap formulae goes through it, as do the derived functions above, so
  `autodiff::dual` and `dual2nd` price and differentiate through them without dangling references. Nothing changes
  for `double`, `float`, `long double`, `math::dual` or symbolic values.
- `THIRD_PARTY_NOTICES.md`: QuantLib's licence, which `finance/holiday_calendars.hpp` keeps, and a pointer to the
  Unicode licence of the CLDR data.
- **`finance/option_pricing.hpp`: a binomial tree whose steps are chosen at run time.** `binomial(o, work, style)`
  rolls the CRR tree of `binomial<Steps>` back in place over the caller's `steps + 1` values (`constexpr`,
  `noexcept`, no allocation); `binomial(o, steps, style)` allocates that workspace and `binomial_averaged(o, steps,
  style)` is the mean of the N- and N+1-step trees, the usual reference value. Value, delta and gamma off the tree;
  node prices restart from `exp` below the smallest normal number, so a `float` tree of 20,000 steps keeps its deep
  nodes. Too small a workspace, or zero or `SIZE_MAX` steps, gives an empty result. `binomial<Steps>` and the
  run-time tree share their setup and their delta and gamma.
- **`finance/holiday_calendars.hpp`: 29 market calendars as empty types** modelling `holiday_calendar`, with
  QuantLib 1.44's rules: the United States (settlement, NYSE, government bond, SOFR, Federal Reserve), the United
  Kingdom (settlement, exchange, metals), TARGET, South Korea (settlement, KRX), Germany (settlement, Frankfurt,
  Xetra, Eurex, Euwax), Switzerland, Canada (settlement, TSX), Australia (settlement, ASX), Brazil (settlement,
  exchange), Japan, Hong Kong, Singapore, China (SSE, interbank with its working weekends) and a null calendar; and
  `easter_sunday`. `constexpr` and `noexcept`; the dates QuantLib records as data are sorted compile-time tables.
- **`finance/day_count.hpp`: every other QuantLib day counter**: ACT/360 inclusive, ACT/365 no-leap, ACT/366 (and
  inclusive), ACT/365.25 (and inclusive), ACT/364, ACT/ACT AFB, 30/360 US, Italian and NASD, 30/365, 30E/360 ISDA
  (with the termination date), Simple and 1/1; ACT/ACT ICMA (with a reference period, or over a schedule's coupon
  dates) and ACT/365 Canadian, which need the coupon period and return `result<year_fraction, day_count_errc>`.
  `day_count_basis` gains their enumerators (6 to 23, appended; nothing renumbered), and `is_day_count_basis(b)`
  checks a value read from outside; `accrual_fraction(basis, start, end, ref_start, ref_end)` serves every basis but
  BUS/252.
- **`finance/business_252.hpp`: `business_252<C>`**, BUS/252 over any `holiday_calendar` (QuantLib's
  `Business252`), in its own header so `day_count.hpp` stays free of calendars.
- `scripts/generate_finance_fixtures.py` writes the QuantLib 1.44 fixtures of all three (day counts with reference
  periods and termination dates, ICMA over schedules with stubs, BUS/252, ICMA accrued interest, every holiday 1990
  to 2060, business days, adjustment, end of month, advance by months, Easter), in groups each checked by a CTest:
  `generated.finance_fixtures_up_to_date`, `generated.day_count_fixtures_up_to_date`,
  `generated.holiday_calendar_fixtures_up_to_date`.

### Changed

- **`accrual_fraction(basis, start, end)` returns `result<year_fraction, day_count_errc>`** (it returned
  `year_fraction`): `needs_reference_period` for ACT/ACT ICMA and ACT/365 Canadian, `needs_calendar` for BUS/252,
  `not_a_basis` for a value that is not an enumerator, where it would have returned zero. Callers of a two-date
  basis add a `*`.
- **`finance/bond.hpp`: `flow_times` returns `result<std::size_t, day_count_errc>` and `accrued_interest`
  `result<T, day_count_errc>`**, for the same reason: under ACT/ACT ICMA `flow_times` gave every flow the time zero
  and `accrued_interest` zero. `accrued_interest` now takes each fraction with the coupon period as its reference
  period, so ACT/ACT ICMA and ACT/365 Canadian accrue as QuantLib's `accruedAmount` does on a regular coupon.
- `concepts/security_provider.hpp`: a repo's day count may be any `day_count_basis` enumerator, not only the first
  five.

### Fixed

- `finance/business_day.hpp`: `advance_months` with the end-of-month rule uses QuantLib's end-of-month test (the
  next business day is in another month), so Saturday 2026-01-31 plus one month, following, is 2026-02-27, not
  2026-03-02; with `unadjusted` it follows calendar month ends, and no months is the adjusted date, as in
  QuantLib's `Calendar::advance`. `is_end_of_month` is unchanged.

## 0.36.1 - 2026-12-15

core can be taken with vcpkg, and every build proves it.

### Added

- **The vcpkg port**, `vcpkg/ports/snicholls-core`. It is header-only and gives `find_package(snicholls_core)` and
  `snicholls::core`. In this repository it builds the working tree; copied into the family registry
  (`saxonnicholls/vcpkg-registry`), it builds the release tag.
- **`check.vcpkg`**, a CTest from tooling v0.4.1. It installs the port from the working tree with a pinned vcpkg
  (2026.10.16, fetched once per machine) and builds `vcpkg/consumer`, which includes `core.hpp` from the installed
  package. It runs when `SNICHOLLS_CORE_VCPKG_CHECK` is on, the default at the top level.

### Changed

- `third_party/tooling` v0.3.2 -> v0.4.1.

### Fixed

- **A consumer on MSVC can compile core.** `snicholls::core` now gives MSVC consumers `/utf-8` beside
  `/Zc:preprocessor`. Core's headers are UTF-8, and without the flag MSVC reads them in the system code page, so
  `core.hpp` failed with error C2015 (`strings/utf8.hpp`, `ml/pretokenize.hpp`, `ml/wordpiece.hpp`) in any project
  that did not set it. Core's own builds always set it, so only consumers saw this. `check.vcpkg` found it on its
  first Windows run. A project that uses the single include on MSVC compiles it with `/utf-8 /Zc:preprocessor`.

## 0.36.0 - 2026-12-14

Named twins: an implementation of any interface is made by name, `<interface, implementation>`, at compile time or
run time, with a default, and chosen by what it says it can do. JSON is the first user, and only core's errors now
cross its virtual interface, whatever the model.

### Added

- **`twin/twin_key.hpp`**: an interface names its twin with `static constexpr twin_name()` (`has_twin_name<I>`,
  `twin_name_v<I>`; lower snake case, checked at compile time). `basic_twin_key<S>`, a `std::pair<S, S>` of
  `<interface, implementation>` over any string-like `S`; `parse_twin_key("json_value:nlohmann")` and `to_text`, where
  an empty implementation (`json_value`) is the default; `twin_error` / `twin_errc`, errors as values.
- **`twin/twin_bindings.hpp`**: `twin_bindings<Interface, named<"core", A>, named<"fast", B>...>`, the implementations
  a program can make, fixed at compile time (no registration at start-up), the first the default; `twin_table<...>`
  over every interface. Making at three levels: `make<"json_value", "core">()` with no lookup and an unbound name a
  compile error; `make<"json_value">(name)` by one perfect-hash lookup; `make(key)` / `make_from_text(text)` when
  both names are known only at run time, giving a `twin_handle` that owns by type erasure and checks its interface
  (`as<I>()`, `release_as<I>()`). An unknown name is an error, never the default. `check_every_binding` runs an
  interface's kit on every bound implementation, made by name. No common base class anywhere.
- **`twin/twin_selection.hpp`**: each implementation says when it should be chosen (`twin_selection`: the interface's
  capabilities it provides, whether this build can use it, the run-time feature bits it needs, its rank, an optional
  cost model over `twin_facts`), as a `selection` member or a `twin_selection_traits` specialisation.
  `twin_select<Bindings>(request)` chooses at run time and gives the key; `twin_selected_t<Bindings, request>` chooses
  at compile time and is a type; `twin_explain` gives every candidate and why. Deterministic: preference, then rank,
  then name.
- **`interfaces/json_twin.hpp`**: `core_json_bindings` (`"json_value"`, core's model as `"core"`, the default);
  `json_model_selection<J>`, what a model says about itself; `check_json_twins<Bindings>()`, the kit over every bound
  model directly, strictly through the interface on a value made by name, and on every capability it claims.
- `json_capability` (`keeps_member_order`, `sorts_members`, `deep_nesting`, `compile_time_parse`) and
  `json_conversion_error`, beside `json_parse_error` and `json_access_error`, all three now in `concepts/json.hpp`.
- `json_value_interface::parse_same` and `any_json_value::parse_like`: a model chosen at run time reads text into
  values of its own kind. `json_value_adapter<J>::model_type`.
- The JSON kit: one body for both paths (`check_json_value_with<J>(maker, options)`, `json_model_maker`,
  `json_interface_maker`); `json_kit_options::core_errors`, which asks for core's exact errors and checked reads;
  `check_json_interface(prototype)`; `check_json_claims`.

### Changed

- **Only core's three errors cross the JSON virtual interface.** `json_value_adapter` checks the kind and the range
  before it reads (`uint64` max as an `int64`, `2.7` as an integer and `-1` as unsigned now throw
  `json_access_error` instead of what the model returns), checks that a member or an element is there, and turns
  anything else a model throws into the error of the operation it called: `json_parse_error`, `json_access_error` or
  `json_conversion_error` (a value too deep for the model it crosses into, bytes that are not UTF-8). No shim; no
  knowledge of any model. Through the concept a model's own exceptions still reach the caller, by design.
- `json_kind_of` throws `json_access_error` for a value that is none of JSON's kinds (nlohmann's `binary` and
  `discarded`), where it said `object`.
- `json_parse_error` and `json_access_error` moved from `json/json_value.hpp` to `concepts/json.hpp`, unchanged; code
  that includes either header sees them as before.

### Fixed

- Four documentation claims of tests that did not exist (`concepts/json.hpp`, `interfaces/json.hpp`,
  `json/json_value.hpp`, `interfaces/json_conformance.hpp`) now say where the tests are: core's own, and
  core-adapters' from its 0.2.0.

## 0.35.0 - 2026-12-14

Draws for simulation: Poisson counts and correlated Gaussian noise, reproducible per seed; `consteval` where it buys a guarantee.

### Added

- **`stats/poisson.hpp`: `stats::poisson(g, lambda)`**, a Poisson(λ) count for any `0 <= λ < 2^52`: inversion below
  10 (one uniform), Hörmann's PTRS from 10 (two uniforms an attempt, about 1.1 attempts). `constexpr`; every
  operation after the uniforms is core's own arithmetic, so a seed gives the same counts on every platform (pinned
  in the tests, checked under Apple Clang with libc++ and GCC with libstdc++). NumPy's `random.poisson` in method.
- **`stats/multivariate_normal.hpp`: `stats::multivariate_normal(sampler, g, mean, cov)`** returns
  `result<fixed_vector<T, N>, linalg::error>` (`not_positive_definite`, with no normals drawn), and
  `multivariate_normal_factored(sampler, g, mean, l)` draws from a factor computed once. The draw is `μ + L z` with
  `z[0]` to `z[N - 1]` taken from any `normal_sampler` in that order.
- `stats::uniform_vector<M>(g)`: `M` `uniform_real` draws in index order (NumPy's `rand(M)`).
- `linalg::nothrow_scalar<T>` / `nothrow_scalar_v<T>`: the public form of the condition behind every conditional
  `noexcept` in `linalg` and `tracking`, so a wrapper can promise what core promises.
- `tracking/measurement.hpp`: every model exposes `static constexpr auto mapping` (Stone Soup's
  `measurement_model.mapping`), and `bearing_range_rate` also `velocity_mapping`.

### Changed

- **`index_permutations<N, R>()` and `index_combinations<N, K>()` are `consteval`**: the table is built by the
  compiler wherever it is called, never by the running program (a call in run-time code used to build it there,
  40,320 rows for `index_permutations<8>()` in a Debug build). `for_each_permutation` and `for_each_combination` stay
  `constexpr`, the run-time walk with no table. The rest of core was reviewed for the same case: literals and
  fixed-table constructors were already `consteval`; the remaining `constexpr` functions that throw check
  run-time input.

## 0.34.0 - 2026-12-14

The instruments over a caller's rows: one shape and one set of rules, for rows with more columns.

### Added

- **`finance/instruments.hpp`: a rows policy.** `core_rows` names this header's rows (`portfolio`, `currency`,
  `holding<Kind>`, `derivative<Underlying, Kind>`); `instruments_of<Rows>` gives each kind's row over a policy
  (`instruments_of<Rows>::equity`, `::option<Underlying>`, ...); `currency_subtree_of<Rows>` is a currency and all
  that hangs from it, as a `meta::node` to put under levels of the caller's own; `portfolio_shape_of<Rows>` is the
  whole shape over a policy. A caller that needs more columns writes rows that inherit from `holding` and
  `derivative`, and a policy that names them: the shape is not copied.
- `holding<Kind>::kind_type` and `derivative<Underlying, Kind>::kind_type`; `kind_of_t<T>`.

### Changed

- `position`, `is_holding_v`, `is_derivative_v` and `valued_at_profit_v` hold for a row that publicly inherits from
  `holding<Kind>` or `derivative<Underlying, Kind>`, not only for those types themselves, so `instrument_rules`
  applies unchanged to rows with more columns. For this header's own rows nothing changes: `portfolio_shape` is
  `portfolio_shape_of<core_rows>`, the same type as before.

## 0.33.0 - 2026-12-13

The bits of one word, typed: the bit manipulation the family wrote by hand in many places, once.

### Added

- **`bits/`** (`snicholls::bits`), eight headers, all `constexpr`, each with tests, a demo and, where speed is
  claimed, a benchmark. Built on `<bit>`; sources: Sean Anderson's "Bit Twiddling Hacks", Knuth's "Bitwise Tricks
  and Techniques" (The Art of Computer Programming 4A, 7.1.3), Cover's enumerative coding, Lemire's fast range and
  divisibility.
  - `bits/bits.hpp`: the `word` concept, `bit_index` and `mask<T>`; `test` / `set` / `clear` / `flip` / `assign` by
    index or mask; `field` / `with_field`; `compress` / `expand` (PEXT and PDEP where the build has BMI2); `mux`,
    `majority`, `swap_bits`, `swap_fields`, `delta_swap`; `popcount`, `parity`, `rank`, `select`, lowest and highest
    set bit; `sign_of`, `unsigned_abs`, `negate_if`, `branchless_min` / `max`, `sign_extend`; `is_power_of_two`,
    `ceil_power_of_two`, `floor_log2`, `ceil_log2`, `floor_log10`; shifts and masks that take a count equal to the
    width.
  - `bits/reverse.hpp`: `reverse`, `reverse_low`, `reverse_bytes`; bit palindromes (`is_palindrome`, `mirror`,
    `mirror_odd`, `next_palindrome`).
  - `bits/interleave.hpp`: `interleave` / `deinterleave`, `zip` / `unzip`, `spread` / `squeeze`; `morton<2>` and
    `morton<3>` codes; `gray<T>` with `to_gray` / `from_gray`.
  - `bits/permute.hpp`: ranges `set_bits`, `subsets`, `gray_subsets`, `combinations<T>(n, k)`; `next_combination` /
    `previous_combination`; enumerative coding: `combination_rank`, `combination_unrank`, `type_class_size`,
    `sum_over_type_class`.
  - `bits/fast_arithmetic.hpp`: `power_of_two<T>` and `mersenne<T>` divisors (`div`, `mod`, `align_up`,
    `align_down`), `fixed_divisor` (a run-time 32-bit divisor without division), `fast_range`, `multiply_high`,
    `average_floor` / `average_ceil`.
  - `bits/swar.hpp`: `zero_bytes`, `bytes_equal`, `bytes_less`, `bytes_greater`, `bytes_between` over the bytes of a
    word, exact for every value, with `count`, `first`, `last`.
  - `bits/paths.hpp`: a path of up and down steps as a word: `excess`, `running_extremes`, `first_hit`, `touches`,
    `crosses`, `stays_within`, `is_ballot`, `is_dyck`, `reflect_after_first_hit`; ladders of barriers (`ladder<N>`,
    `touched`, `first_touches`, `order_of_touch`, `eligible`).
  - `bits/tree_index.hpp`: index arithmetic for trees in an array, each layout its own type: `heap_index`,
    `kary_index<K>`, `inorder_index`, `fenwick_index`, `segment_index`, `root_path`.

## 0.32.0 - 2026-12-13

One JSON contract for the family, and core's own model of it with no third-party header: what it writes is byte for
byte what `nlohmann::json` writes.

### Added

- **`json/json_writer.hpp`**: `json_writer`, JSON written straight into a `std::string` as it is named (`begin_object`,
  `key`, `member`, `value`, `begin_array`, `raw`), with no tree and one bit of state, to any depth; `json_double`, a
  double as JSON in the bytes nlohmann writes (Grisu2 digits; `1.0`, `0.001`, `1e+20`, `1.5e-07`, `-0.0`; `null` for a
  NaN or an infinity), `constexpr`; `json_escape`, the body of a JSON string. Checked against nlohmann over five
  million doubles and 200,000 strings: no difference.
- **`concepts/json.hpp`**: `json_value<J>`, the part of `nlohmann::json`'s interface that code uses (kinds, `size`,
  `contains`, `at`, `get<T>`, iteration of an array, construction from scalars, `object()`, `array()`, `j[key] = v`,
  `push_back`, `parse`, `dump`), so `nlohmann::json` and `nlohmann::ordered_json` model it unchanged; `json_kind`,
  `json_kind_of`, `json_error`, `json_errc`, and `try_parse<J>`, which returns a `result` and does not throw.
- **`json/json_value.hpp`**: `basic_json_value`, the reference model. Strict RFC 8259 (no comments, trailing commas or
  leading zeros; well-formed UTF-8 only; nesting to 256), members kept in the order written, signed, unsigned and
  floating-point numbers kept apart exactly as nlohmann keeps them, errors with the byte where they were noticed,
  and `parse` and `dump` usable during compilation. `dump()` gives the bytes of `nlohmann::ordered_json`.
- **`interfaces/json.hpp`**: `json_value_interface`, the contract behind virtual functions; `json_value_adapter<J>`
  over any model; `any_json_value`, which holds any of them, is copyable and is itself a model. A child is returned
  as a copy, so this is for boundaries and not for loops over large documents.
- **`interfaces/json_conformance.hpp`**: `check_json_value<J>()`, the kit: round trips byte for byte, 34 texts that
  must be refused, the kinds of number, escapes, duplicate names, depth, access, building, `try_parse`. It passes on
  `basic_json_value` and `any_json_value` here, and on both nlohmann types.
- **`json/json_value_codec.hpp`**: `json_value_codec`, a `value_codec` whose bytes are JSON, for numbers, text,
  enumerations, optionals, vectors, arrays and plain structs (an object when `json_member_names<T>` names the
  members, an array otherwise); `json_codec_options::big_integers_as_strings` for readers that hold numbers as
  doubles. It passes `check_value_codec`.

## 0.31.0 - 2026-12-13

A heterogeneous container for a closed set of kinds, one contiguous array per kind: ready for batching to a GPU.
The shape of a tree whose levels are different types, and what a portfolio holds as such a tree.

### Added

- **`containers::type_vectors<Ts...>`** and **`containers::inplace_type_vectors<N, Ts...>`**
  (`containers/type_vectors.hpp`), on `basic_type_vectors<Array, Ts...>`: one array per type, the type of every call
  settled by the compiler (no hashing, RTTI, `void*` or per-element tag). `of<T>()`, `push_back` (type deduced),
  `emplace_back<T>`, `size`, `empty`, `clear`, `reserve` (the `std::vector` form), `for_each` (one callable, or
  `overloaded{...}` per type), `for_each_span` (each kind as one `std::span` of plain data: one kernel launch per
  kind), `erase_if` (order kept), `==`, `holds<T>`, `types`. A type not in the list, or listed twice, is a compile
  error. The layout is the arrays and nothing else; the inplace form allocates nothing, is `constexpr` and is
  trivially copyable when every type is, so a batch goes to a device in one copy. From a `type_list`:
  `meta::rename_t<L, type_vectors>`. Replaces the `type_index`-keyed designs of the earlier libraries.
  - Benchmark (`benchmarks/containers/type_vectors_benchmark.cpp`, 3 kinds x 4,096 events, Release): one pass 12.3 us against 12.4 us for three vectors by hand, 27.3 us for a vector of `std::variant` and 12.7 us for a `type_index` map; filling 25.9 us against 27.0, 84.7 and 277 us (Xeon W-3245, Homebrew clang 23.1.3, median of 5, 2026-12-12).

- **`meta/type_tree.hpp`**: a tree whose shape is a list of types. `tree_schema<child_of<Child, Parent>...>`, relation
  by relation; `tree_of<Root, node<Kind, Children...>...>`, as the tree is drawn; `tree_chain<A, B, C>`, one line of
  descent: three spellings of one schema. A root is its own parent. `tree_shape<Schema>` is everything that follows,
  as types and constants: `kinds`, `kind_count`, `has_kind`, `parent_t`, `is_root`, `is_child_kind`, `index_of`,
  `depth`, `height`, `child_kind_count`, `is_leaf_kind`, `root_kind_count`, `leaf_kind_count`, `descends_from`,
  `children_t`, `leaf_kinds`, `root_kinds`, `path_t`, `trace_t`, `path_tuple_t`, `trace_tuple_t`, `for_each_kind`.
  `node_id<Kind>` names a node by a number with its kind in its type. No storage and no updating: a container of
  such a tree (ts-moveables' `concurrent_tree`) is built on it.
- **`finance/instruments.hpp`** (`snicholls::finance::instruments`): what a portfolio holds, as the kinds of a typed
  tree. The rows `portfolio`, `currency`, `holding<Kind>` (`cash`, `equity`, `fund`, `market_index`, `bond`,
  `reference_rate`, `credit`, `fx_pair`, `commodity`, `crypto`) and `derivative<Underlying, Kind>` (`option`,
  `future`, `forward_on`, `swap_on`, `warrant`, `cfd`, `perpetual`, each on what it is written on); `position`,
  `is_holding_v`, `is_derivative_v`, `valued_at_profit_v`; `instrument_rules` (`down`: what a row takes from the row
  it hangs from; `derive`: how it is valued; `up` and `sums`: what its parent adds up, in the security's currency as
  far as the currency and in the portfolio's to the root), all `constexpr`; and `portfolio_shape`, 36 kinds. It
  values positions from prices that are set and prices nothing.


## 0.30.0 - 2026-12-11

Whole messages out and in, whatever carries them: the `message_transport` contract, its in-memory reference with
fault injection, a typed layer over any value codec, and the address of a peer as a standard-library value.

### Added

- **A queue of a transport's own, in the contract** (`concepts/message_transport.hpp`): `transport_buffer_policy`
  (`refuse`, `drop_oldest`, `keep_latest`), `transport_buffer_limits` (messages and bytes, 1 GiB by default),
  `transport_buffer_statistics` (what `buffered()` returns) and the concept `buffered_transport_end`;
  `transport_statistics` gains `queued`, `queued_bytes` and `lanes`.

- **`message_transport`**, a sender and a receiver of whole messages (UDP, TCP, a WebSocket, in memory; not
  `message_sender`, which sends an email or an SMS): `concepts/message_transport.hpp` (`transport_sender_like<T, S>`,
  `transport_receiver_like<T, S>`, `transport_end`, `transport_message`, `transport_handler<H, S>`,
  `transport_event_handler<H>`, each with its `is_..._v`; `transport_statistics` and `transport_rates` with
  `events_per_second()`, `transport_peer`, `transport_event` and `transport_event_kind`, `transport_subscription`,
  `transport_slot<S>`, `transport_event_slot`, `transport_counters`, `no_transport_handler`,
  `notify_transport_handler`), the virtual twins `transport_sender<S>` and `transport_receiver<S>` with
  `transport_sender_adapter`, `transport_receiver_adapter`, `any_transport_sender<S>` and `any_transport_receiver<S>`
  (`interfaces/message_transport.hpp`), and the kit `check_message_transport` with `transport_spin_pause`
  (`interfaces/message_transport_conformance.hpp`).
  - Both ends: `open`, `close`, `statistics`, `peers`, `error`, `connect_events`. A sender: `broadcast`, `send` to
    one peer, `ping`. A receiver: `connect(slot)`. Messages are whole and binary safe; a sender never waits; slots
    run on the receiving thread in arrival order; a message is counted before it is delivered.
  - A message type is any `byte_viewable` sequence that can be made from received bytes: `std::string_view`,
    `std::string`, `std::span<const std::byte>`, `std::vector<std::uint8_t>`, `std::vector<std::byte>`.
  - Heartbeats: `ping()` is answered by every peer; `pings`, `pongs` and `last_heard` in the statistics,
    `last_seen` and `round_trip` for each peer, `ping` and `pong` events. They are never messages.
  - Events (`opened`, `peer_joined`, `peer_left`, `lost`, `error`, `ping`, `pong`, `closed`), named by `enum_name`.
  - A receiver may take a *handler*, a type held by value and called directly with each message (and with each event
    when it takes them, as an `overloaded` of two lambdas does): no `std::function` on the delivery path. Slots are
    the run-time form.
- **`memory_transport`**, the reference (`interfaces/message_transport_reference.hpp`): a hub with
  `memory_transport_sender<S>` and `memory_transport_receiver<S, Handler>` ends, delivered synchronously on the
  calling thread, thread-safe, each end a `peer_address::local(n)`. For tests of the code above it: a bounded record
  of everything sent, `drop_every`, `duplicate_every`, `reorder` with `flush`, `refuse_open`, a reported
  `round_trip`, `inject` and `answer_pings(false)`. The ends move, open or closed.
- **Typed messages** (`interfaces/message_transport_typed.hpp`): `typed_sender<T, Codec, Sender>`,
  `typed_receiver<T, Codec, Receiver>`, and `typed_handler<T, Codec, F>` with `make_typed_handler<T>(codec, f)`, which
  decodes once and calls `F` directly. A message that does not decode is counted and reported as an `error` event.
- **`value_codec`**, how a value becomes bytes and comes back (the shape the family's codecs already have):
  `concepts/value_codec.hpp` (`value_codec<C, T>`, `viewing_value_codec<C, T>`, their `is_..._v`),
  `value_codec_interface<T>`, `value_codec_adapter<T, Impl>` and `any_value_codec<T>` (`interfaces/value_codec.hpp`),
  the reference `raw_value_codec` (the bytes of a trivially copyable value; a test double and a same-architecture
  codec, not a wire format; `interfaces/value_codec_reference.hpp`) and the kit `check_value_codec`
  (`interfaces/value_codec_conformance.hpp`). Core holds no format: the real codecs stay in the libraries above.
- `peer_address.hpp`: `peer_address`, who a message came from or goes to, as a value: IPv4, IPv6 (with its zone
  index) or `local(id)` for an in-memory peer; 24 bytes, trivially copyable, `constexpr` throughout; `valid()`,
  `multicast()`, `port()`, `scope()`, `bytes()`, `local_id()`, `==` and `<=>`, `hash_value` and `std::hash`; text as
  an `inplace_string` (`10.0.0.5:31337`, `[ff02::1%3]:31337` in RFC 5952's form, `local:7`) and
  `parse_peer_address`, strict.
- `reflect/string_access.hpp`: `from_bytes_view<S>(bytes)`, the way back from `as_bytes_view` (a view type refers to
  the bytes, an owning type copies them), and the concept `constructible_from_bytes<S>`.
- A benchmark, `message_transport_reference_benchmark`: a direct handler against one `std::function` slot, the
  virtual interface, and typed values against raw bytes, on the in-memory transport.

All of it is experimental until two real implementations pass the kits.

## 0.29.2 - 2026-11-30

Core builds and passes on Windows with MSVC 19.52. The Windows leg still reports without gating.

### Fixed

- MSVC: an empty part costs nothing again, so the layout contracts hold there: `SNICHOLLS_EMPTY_BASES` on the
  declarations of `fsm`'s transition table, its rows and its dependency pool, and of `fn`'s closure slots
  (`sm<M>` is one byte per region, `fn::bind(f, _1, 2)` the size of the `int`).
- MSVC: `fn::tabulate`, `table`, `fmap` over `std::array` and `fn::transform_down` / `transform_up` / `rewrite_up`
  evaluate at compile time with a function as the callable (it is passed or captured by pointer, not captured by
  reference).
- MSVC: `!p` of a `fn::pointwise` is `noexcept` when `p` is (MSVC's `std::logical_not<>` is not).
- MSVC: `tracking::combined::f` with a generic number; `strings::escape_html` / `escape_xml` and the other entity
  escapes at compile time; `rate::make`; no divide-by-zero warning from `math::dual`'s `atan2`.
- Windows tests and demos: the Collatz and Fibonacci examples count in `std::int64_t` (a 32-bit `long` overflowed,
  and the Collatz demo never ended); the test fixtures are checked out with LF line endings; the `_e164`
  compile-fail test reads MSVC's wording; `scalar_demo` compares its run-time results to a few ulps, and the Kalman
  benchmark's hand-written side forms log 2π as the header does (MSVC folds a constant `log` a bit away from its
  run-time result).
- CI: every `ctest` run times out at 10 minutes, so a hung test fails the leg instead of holding it for six hours.

## 0.29.1 - 2026-11-29

### Added

- `strings::ct`: the case conversions of a literal as template arguments, `object<strings::ct::snake_case<"hello_Saxon">>`,
  the same thirteen names as in `strings`.

### Changed

- The `if constexpr` chains that dispatched on a type are now `first_match` over constrained lambdas, one case each,
  with unchanged behaviour: `error_field_text`, `error_text`, `throw_error`, `length_of` (and its data pointer) and
  `string_traits`' traits type.
- `first_match.hpp`: `first_match` and `fn_ptr` on their own, for a header that should not take `overloaded.hpp`'s
  concepts. `overloaded.hpp` includes it, so nothing changes for its users.

## 0.29.0 - 2026-11-29

Also `waterfall.hpp` (preferences tried in order, with guards, caps and partial fills), `kv_history`,
compile-time Jacobians with inner products as types and differentiable metrics, one owner for escaping and UTF-8, and
two key-value reference fixes found in use. The family stays pinned at 0.28.0.

Formulae templated on the number: one definition runs in `double`, `float`, `long double`, forward-mode duals and
symbolic expressions, with exact derivatives from the same code; and the first instruments' arithmetic on it.

lodash's ideas, each in the area that owns it: no `lodash/` directory, no second copy of a concept.

### Added

- **`kv_history`**, per-key versions and history of a key-value store: `concepts/kv_history.hpp`
  (`kv_history<S>`, `kv_revision`, `kv_version_of`, `kv_history_of`, `kv_get_as_of`, `kv_compare_and_swap_version`),
  its virtual twin `kv_history_interface` and `kv_history_adapter` (`interfaces/kv_history.hpp`), the reference
  `reference_kv_history_store` (`interfaces/kv_history_reference.hpp`, every revision kept; `prune_before` as a test
  hook for a retention policy) and the kit `run_kv_history_conformance(make[, prune])`
  (`interfaces/kv_history_conformance.hpp`, 15 checks, 16 with `prune`). Every change is one revision at
  version = previous + 1, none for a call that changes nothing; a revision carries the store's sequence after its
  call, one per `apply`; an erase is a tombstone keeping the version, and re-creation continues it (version 0: never
  written); `compare_and_swap_version` compares versions, so it detects ABA, and from absent to absent at a matching
  version is `true` and changes nothing; `read_as_of` a sequence not reached is `invalid_argument`. For audit trails,
  optimistic updates by version and point-in-time reads. Experimental until two real implementations pass the kit.
- `kv_errc::not_retained`, appended to the enumeration: the version or sequence asked for is older than the backend
  retains (`kv_history`'s `read_as_of` of a pruned moment). The earlier values keep their numbers.

- `math/scalar.hpp`: the `math::scalar` and `math::formula_value` concepts, `scalar_traits<T>`, and the customisation
  points in `math::op`: the functions (`abs sqrt cbrt exp expm1 log log1p pow sin cos tan asin acos atan atan2 sinh
  cosh tanh asinh acosh atanh hypot erf erfc normal_cdf normal_pdf`), each dispatching by ranked overloads to the
  traits, then the type's own function by ADL, then the `math::` kernel (bit-identical for `double`); the comparisons
  (`less` ... `equal`) and connectives (`both`, `either`, `negate`); `select`, `max`, `min`, `positive_part`;
  `lit<V>(like)` and the named constants. It includes only `math/constexpr_math.hpp` and three standard headers
  (about 8,900 preprocessed lines). A test-only stand-in of an expression library's shape
  (`tests/math/support/expr_standin.hpp`) checks every closed-form formula symbolically.
- `math/dual.hpp`: `math::dual<T, N>` (trivially copyable, `(N + 1) * sizeof(T)`, a `linalg::scalar`, so
  `fixed_matrix` takes it), every `op::` function with its chain rule, `variable`, `constant`, `value_of`,
  `dual_or_value`, `derivative`, and `solve_tangent` (a root's derivatives by the implicit-function theorem); about
  19,800 preprocessed lines.
- `math/autodiff.hpp`: the vector drivers over `fixed_vector`: `seed`, `gradient`, `jacobian`, `linearise`,
  `hessian` (nested duals), `jacobian_fd`, `gradient_fd`. A benchmark against the same forward-mode arithmetic by
  hand and against a hand-written Jacobian.
- `finance/option_kind.hpp`: `option_kind` and `exercise_style`, moved out of `option_pricing.hpp` (same names, same
  namespace) so the closed forms need not include the lattice.
- `finance/black76.hpp`: `black76`, `displaced_black76`, `black76_digital`, `caplet`, `swaption_black`,
  `black76_greeks`, `black76_implied_vol` (plain, and dual through `solve_tangent`), `implied_vol_errc`.
- `finance/bachelier.hpp`: `bachelier`, `bachelier_greeks`, `bachelier_implied_vol` (safeguarded Newton).
- `finance/compounding.hpp`: `compounding`, `discount_factor`, `zero_rate` (the convention as a template argument or
  a run-time value), `convert_rate`, `forward_rate`.
- `finance/bond.hpp`: `timed_flow`, `flow_times` (any dated flows, such as `cash_flow`, timed by a day count; the header
  does not include money), `price`, `yield` (plain and
  dual), `macaulay_duration`, `modified_duration`, `convexity`, `dv01`, `accrued_interest`, `clean_price`,
  `dirty_price`, `price_on_curve`, `z_spread`, `bond_errc`.
- `finance/swap.hpp`: `accrual_period`, `annuity`, `fixed_leg_pv`, `float_leg_pv`, `par_swap_rate` (one curve, and
  projection and discount separate), `swap_pv`, `fx_forward`, `xccy_leg_pv`, `xccy_resetting_leg_pv`,
  `xccy_par_basis`.
- `finance/variance_swap.hpp`: `realized_variance`, `fair_variance_strike` (the DDKZ strip), `variance_swap_value`,
  `vega_to_variance_notional`, `volatility_swap_strike` (Brockhaus-Long).
- `scripts/generate_pricing_fixtures.py` and `tests/fixtures/finance/{black76,bachelier,bond,swap,variance_swap}.txt`:
  QuantLib 1.44 as the oracle (CTest `generated.pricing_fixtures_up_to_date`, skipped without QuantLib). Every greek
  is checked three ways: closed form, dual and central differences (`tests/support/greeks_three_ways.hpp`).
- `linalg/inner_product.hpp`: inner products as types, each by its metric tensor: `euclidean`, `weighted<W>`,
  `spd<M>` (and `spd<M, spd_form::inverse_cholesky>`, Mahalanobis from a covariance's Cholesky factor),
  `tensor<M>`, `minkowski_eta<Space, signature>`, `metric_field<F, Definite>` (g(x)); `inner`, `squared_norm`,
  `norm`, `squared_distance`, `distance`, `angle`, `project`, `gram_schmidt`, and the field's forms at a point;
  `make_weighted`, `make_spd`, `spd_from_covariance`, `make_metric_field`; the concepts `inner_product_space` and
  `definite_inner_product`. Generic over the element type, so gradients by `math::dual` work through every one.
  `inner(euclidean{}, a, b)` is `linalg::dot` to the bit. A benchmark: `inner` under a 6 x 6 SPD tensor and a dual
  Mahalanobis gradient against the hand-written ones.
- `linalg::element_cast<U>(m)` (`linalg/fixed.hpp`): a matrix with its elements converted (a constant matrix into
  duals).
- `geometry/coordinates.hpp`: `cart_to_polar_jacobian`, `polar_to_cart_jacobian`, `cart_to_sphere_jacobian`,
  `sphere_to_cart_jacobian` (closed form) and the first-order covariance transforms `polar_to_cart_covariance`,
  `cart_to_polar_covariance`, `sphere_to_cart_covariance`, `cart_to_sphere_covariance` (through `linalg::sandwich`),
  checked against `math::jacobian` and central differences.
- `tracking/generated.hpp`: `generated<Model>` and `generate_jacobians(model)`, a model whose Jacobian is generated
  from its formula by dual numbers (a drop-in for `predict` and `update`); `measurement_jacobian`,
  `transition_jacobian`; the concepts `generic_measurement_model` and `generic_transition_model`. A model of the
  caller's needs only its formula. A benchmark against the hand-written Jacobians.
- Every tracking model has its formula once, generic in the number: `h<U>(x)` on the measurement models
  (`linear_gaussian`, `bearing`, `bearing_range`, `elevation_bearing`, `elevation_bearing_range`,
  `bearing_range_rate`), `f<U>(x, dt)` on the transition models (`constant_nth_derivative` and its aliases,
  `nth_derivative_decay` (Singer, Ornstein-Uhlenbeck), `singer_approximate`, `known_turn_rate`, `constant_turn`,
  `combined`); `measure` and `apply` call them, bit for bit as before.
- `optim/lbfgs.hpp`: `lbfgs_minimize<M>(f, std::span<T, N> x, options, work)` for an objective without a gradient,
  and `with_gradient<N>(f)` / `dual_objective` (the `fg` it builds, for the span form); `differentiable_objective`.
- `metric::mahalanobis::metric_tensor()`: the `linalg::spd` its distance is the norm of. A benchmark of the dual
  gradient of `metric::euclidean` against the hand-written one.

- `waterfall.hpp` (`snicholls::wf`, experimental): preferences tried in order, with guards, caps and partial fills.
  `waterfall(tier("treasury").take(f), tier("deposit").when(open && hours).cap(limit).take(g), ...)`: each tier has
  a guard (fsm's `&&`, `||`, `!`; a `bool` or `result<void, R>`, `named("reason", f)`), caps (the tightest, named in
  the outcome), a cost (`finance::ratio`), `.min_fill`, `.retry(backoff_policy, attempts, wait)` and `.undo`, and can
  itself be a waterfall. `order_by(cost, then_written_order)`; stop rules `until(filled)`, `until(first_success)`,
  `until(every_tier)`; exhausted policies `accept_partial`, `fail_with(e)`, `at_least(q)`, `all_or_nothing` (undo in
  reverse, a failed undo reported) and `fallback(f)`. `plan(need, quotes)` calls no action and is `constexpr` for
  the tuple form; `run` calls the actions and re-plans the remainder after each partial or failure. The outcome,
  `waterfall_outcome<Q, Detail, E, N>`, has a step per tier (taken, partial, failed, refused with the guard's
  reason, empty with the cap that was zero, violation, not reached), `blended(cost)` exact through
  `finance::ratio`, `from(name)`, `excluded()`, `shortfall_reason()`, and prints itself through acout. Quantities are
  exact (integers, `uint256`, `money`, `money_of<T>`; `double` is a compile error); a fill above what was asked is
  reported as a contract violation, never clamped. Two forms: the tiers as a tuple (inlined, `constexpr` plans) and
  a run-time list of `any_tier` (configured order). A benchmark against the same greedy fill written by hand.
  Lightweight: it includes `fsm/guards.hpp`, `finance/ratio.hpp`, `meta/enums.hpp` and `result.hpp` only; money,
  `uint256` and the retry policy are recognised by shape, and an outcome prints through its `print` member.
- `fsm/guards.hpp`: fsm's guard algebra (`&&`, `||`, `!`, `wrap`, `guard_or_action`) in a header of its own, so a
  caller that takes guards need not compile a state machine; `fsm/state_machine.hpp` includes it, names unchanged.
  New: `fsm::holds(g, args...)` evaluates a combination with every leaf called on the same arguments.

- `docs/LODASH.md` (`\ref lodash`): every lodash 4.18 function, by lodash's categories, mapped to core's name and
  header, to what C++ does natively, or to why it is not in core. Linked from the README.
- `functional/list.hpp`: `fn::nub_by(eq, xs)` and `fn::nub_on(key, xs)` (lodash's `uniqWith` and `uniqBy`),
  `fn::compact(xs)` (the elements true as `bool`) and `fn::key_by(key, xs)` (one `(key, element)` pair per key, the
  last element winning), each an `inplace_vector`, at compile time.
- `functional/sets.hpp`: `fn::difference`, `fn::intersection`, `fn::union_of` and `fn::symmetric_difference` (lodash's
  `difference`, `intersection`, `union`, `xor`), stable and order-preserving over `std::array`s, each with a `_by`
  (an equality) and an `_on` (a key) form; the second list of `difference` and `intersection` may be any range. A
  benchmark against the hand-written loops.
- `stats/random.hpp`: `stats::shuffled(xs, g)` (a shuffled copy), `stats::sample(xs, g)` and
  `stats::sample_size<K>(xs, g)` (lodash's `shuffle`, `sample`, `sampleSize`), through `uniform_index` and the
  existing `shuffle`, so a seed reproduces everywhere.
- `math/constexpr_math.hpp`: `math::in_range(x, start, end)` and `in_range(x, end)`, lodash's `inRange`: the half-open
  range with its bounds in either order.
- `strings/`, a new area (`snicholls::strings`, ASCII, no locale, `constexpr`):
  - `strings/ascii.hpp`: the ASCII classes, `lower_char` / `upper_char`, `iequals`, `icompare`, `istarts_with`,
    `iends_with`. `http_header.hpp`'s `ascii_iequals` now calls `strings::iequals` (one implementation).
  - `strings/text.hpp`: `text_fn`, the one shape of every transformation: any `char` string in (through
    `reflect/string_access.hpp`, and `inplace_string`), a `std::string`, the characters to a sink, or a
    `fixed_string` of exactly the result's length made by the compiler (`fixed_v<op, "literal">`,
    `fixed_from_v<constant>`).
  - `strings/inplace.hpp`: `strings::into<N>(f, s, args...)`, the result in an `inplace_string<N>` with no allocation
    (`too_long` rather than truncated); kept out of `text.hpp` so that a caller wanting only `std::string`s does not
    pull in `inplace_string` and `result`.
  - `strings/case.hpp`: `camel_case`, `pascal_case`, `kebab_case`, `snake_case`, `constant_case`, `start_case`,
    `lower_case`, `upper_case`, `to_lower`, `to_upper`, `capitalize`, `upper_first`, `lower_first`, and the word
    splitter under them (`for_each_word`, `word_count`, `words`), with lodash's word rules. A benchmark of
    `strings::into<64>(snake_case, s)` against the hand-written split and join.
  - `strings/trim.hpp`: `trim`, `trim_start`, `trim_end` with a character set, views into the input (a temporary
    owning string is refused).
  - `strings/pad.hpp`: `pad`, `pad_start`, `pad_end`, `truncate` (with an omission marker) and `repeat`.
  - `strings/escape.hpp`: escaping in one place, the context a type: `escape<html_text>`, `<html_attribute>`,
    `<xml_text>`, `<xml_attribute>`, `<json_string>` (RFC 8259), `<url_component>` (RFC 3986), `<csv_field>`
    (RFC 4180), and `unescape<C>` for HTML, JSON, URLs and CSV. The formats that require UTF-8 (XML, JSON, URLs)
    validate their input first and refuse invalid text with its offset, never passing it through or replacing it.
    `escape_html` / `unescape_html` (lodash's `escape` / `unescape`) are `escape<html_text>` / `unescape<html_text>`.
    `quote_identifier(id, open, close)` quotes an SQL name; there is no SQL value escape, by design.
  - `strings/checked.hpp`: `checked_text_fn` and `text_error` (`invalid_utf8`, `not_allowed`, `malformed`,
    `too_long`, with the byte offset): the shape of a transformation that can refuse its input, with the same outputs
    as `text_fn`, each a `result`; `into<N>` and `fixed_v` take it too (refused input does not compile).
  - `strings/utf8.hpp`: UTF-8 in one place: `validate_utf8` (`result<void, utf8_error>`, the kind and byte offset of
    the first error: truncated, bad continuation, unexpected continuation, overlong, surrogate, too large, invalid
    byte), `is_valid_utf8`, `decode_utf8`, `for_each_code_point`, `encode_utf8_to` (strict), `encode_utf8`,
    `utf8_length`, `replace_invalid_utf8`, and `utf8_checker` (a byte at a time).
- SQL text is UTF-8: `sql_check_text(params)` (`sql_value.hpp`) refuses a text parameter that is not, as
  `type_mismatch`, and `memory_sql_connection` calls it before anything is stored. The `sql_connection` contract says
  a connection's client character set is UTF-8 (MySQL `utf8mb4` with a `utf8mb4` collation, never `utf8`/utf8mb3;
  PostgreSQL `client_encoding` `UTF8` with `standard_conforming_strings` on), and its kit has a tenth check: a
  four-byte character (U+1F600) round-trips, and invalid UTF-8 is refused. `sql_dialect` documents why there is no
  string-literal escape (multibyte character-set attacks such as GBK against `mysql_real_escape_string`).
- `debounce.hpp`: `debouncer<Duration>` and `throttler<Duration>`, lodash's `debounce` (leading, trailing, `max_wait`)
  and `throttle` as pure state machines over the caller's time: `call(now)`, `should_fire(now)`, `deadline()`,
  `pending()`, `cancel()`, `flush()`. No timers, no threads, no clock read; trivially copyable.

### Changed

- **`key_value_store`, `kv_cas` and `kv_health` are stable**: two real implementations pass their kits (an SQL
  store on SQLite, in memory and on file, and on PostgreSQL 18.6, through the concept and the adapters, with
  `kv_check_failure_changes_nothing` on a real trigger), and core's reference is a third.
- `key_value_store`'s snapshot guarantee notes that a held snapshot can block schema changes on its table: keep
  snapshots short.
- `signature_algorithm::rs256` may sign where a third party requires it (Wise's strong customer authentication); our
  own tokens still use ES256 or EdDSA. Verification is unchanged.

- `finance/option_pricing.hpp`: `vanilla_option`, `black_scholes`, `black_scholes_greeks` and `binomial` take any
  `math::scalar` (a dual option gives its price's derivatives), through `math::op`; a flat closed form
  `black_scholes<kind>(s, k, t, r, q, vol)` beside the struct form, which calls it. Every `double` result is unchanged
  to the bit, at compile time and at run time (the benchmark's fairness check).
- `linalg::scalar` is `math::scalar` plus `std::numeric_limits`, `math_limits` and `std::regular`; `fixed.hpp` and
  `types.hpp` call `math::op`, so `fixed_matrix<dual<T, N>, R, C>` factorises.
- `finance::greeks<T>` takes any `math::scalar`.
- `stochastic::lattice_envelope` initialises its sum as `T(0)`, so a dual lattice compiles.
- `metric/`: differentiable. A point's coordinates may be a closed-scalar class (`math::dual`): `point_traits`
  accepts it, `distance_t` is it, `distance_for` accepts it as a result, and `minkowski`, `chebyshev`,
  `squared_euclidean`, `weighted_minkowski`, `dot`, `norm`, `cosine_similarity`, `cosine_distance`, `angular`,
  `angle`, `haversine` and `mahalanobis` compute through `math::op`, so `math::gradient` of a distance is one pass.
  Results for arithmetic coordinates are unchanged to the bit (`haversine` still returns `double`, `mahalanobis` its
  `T`). `mahalanobis` is now the norm of `linalg::spd` in inverse-Cholesky form. Each header says where its metric
  is not differentiable (Euclidean at `a == b`, Manhattan and Chebyshev at their kinks, `angle` at 0 and π, the set
  metrics' assignment switches, the discrete metrics everywhere) and recommends the squared forms for optimisation.
- `geometry/coordinates.hpp`: every conversion and rotation goes through `math::op`, so it takes `math::dual`
  (double results unchanged to the bit).

- `ml/unicode.hpp`'s UTF-8 decoder and encoder (`decode_utf8`, `encode_utf8`, `utf8_length`, `is_valid_utf8`,
  `replace_invalid_utf8`, `utf8_decoded`, `replacement_character`) moved to `strings/utf8.hpp`; `ml::` names them
  still, with the same behaviour. `ml/json_schema.hpp` writes JSON strings with `strings/escape.hpp`'s JSON writer
  and encodes code points with `strings/utf8.hpp`'s, byte for byte as before.
- `append_quoted_identifier` (`concepts/sql_dialect.hpp`), and so `sqlite_dialect` and `postgres_dialect`, quote
  through `strings::quote_identifier`; the output is unchanged.

### Fixed

- **`kv_role_store` keeps every event when two processes grant at once** (found on PostgreSQL). A grant read
  the sequence and then batch-put its event under that number, so two writers that read the same sequence could
  overwrite one event row. The event row is now inserted, never overwritten: the loser's batch fails with
  `kv_errc::conflict`, changes nothing, and retries at the next free number. A grant that cannot find a number in 64
  attempts reports `capability_errc::conflict`. Within one process nothing changes.
- **`reference_key_value_store::compare_and_swap` from absent to absent no longer moves the sequence** (found in use).
  It holds and changes nothing, so the store's guarantee ("the sequence never moves on a call that changed
  nothing") applies. `check_kv_cas` now checks it on any store that has a sequence.


## 0.28.0 - 2026-11-27

The version the family pins: 0.27.0 with the elementary algorithms usable at compile time from C++17, an MSVC build
fix, and a README that says what is here.

### Added

- `algorithm.hpp`: `snicholls::fill`, `fill_n`, `copy`, `copy_n`, `copy_backward`, `iota`, `equal`, `reverse` and
  `swap_ranges`, with range forms of `fill`, `iota` and `equal` (which compares lengths first). Plain loops,
  `constexpr` from C++17 (the standard's are `constexpr` only from C++20) and `noexcept` exactly when the element
  operations are: for tables built at compile time in ts-moveables and other C++17 code, for device kernels, and for
  clearing a buffer without `memset`. Compiled as C++17 by `snicholls_core_cpp17_check`; a benchmark against
  `std::fill`, `std::copy` and the hand-written loop.

### Fixed

- `fn::match` over a `std::variant` gives every alternative's case the first alternative's result type, as its
  documentation says: a later case returning `int` where the first returns `long` is converted, where `std::visit`
  refused the mixed types before. The test that claimed it had passed only because its `[](int)` case also took the
  `double` alternative.
- Windows: two tests assumed a 64-bit `long` (`1L << 62`, `9'876'543'210L`); they use `long long`. The key store's
  test key pattern starts from a `std::uint8_t`, not an `int`.
- MSVC: the tests and demos build at `/W4 /WX`: narrowing made explicit, and C4702 (the optimiser's unreachable code
  after a callback that always throws) and C4834 (a `[[nodiscard]]` fsm action as the left operand of the overloaded
  comma) off for test code only.
- MSVC: the single-include check (`snicholls_core_single_include`) is compiled with `/Zc:preprocessor`. It does not link
  `snicholls::core`, so it missed the one flag the target propagates, and MSVC's traditional preprocessor stopped at
  the struct binders' 256-deep member lists (C1009, "macros nested too deeply"). A consumer of the single include on
  MSVC needs `/Zc:preprocessor` too, as every consumer of core on MSVC already does.

### Known issues

- **Windows (MSVC) does not build the tests of 0.28.0.** The library's headers each compile alone at `/W4 /WX`, and
  the single include compiles, but 21 errors remain in the tests and demos of `functional/` and `fsm/` (new in
  0.25-0.27, never built on MSVC before):
  - 15 compile-time checks MSVC cannot evaluate (C2131, C2607);
  - fsm's size checks (C2338): MSVC ignores `[[no_unique_address]]` and needs `[[msvc::no_unique_address]]`, so a
    machine is larger there than documented;
  - an access error in `money/rate.hpp` (C2248).

  No consumer builds on Windows, the leg is not blocking (CLAUDE.md), and the release went out without it. The port
  is queued for 0.28.1.

### Changed

- README: what is here, area by area (state machines, functional programming, tracking, signal processing,
  optimisation, geometry, hashing, the capability contracts and the rest), and the version to pin.

## 0.27.0 - 2026-11-26

The release core is pinned at for the next few weeks: one version across the family. Trade and settlement dates on
every fact; the capability contracts from the libraries above core, ts-moveables and base-encode-decode (26 capabilities, each a
concept and its virtual twin); securities facts and the securities provider; exact ratios, returns and the cash ladder;
`random_source`, `uuid_generator`, `time_zone`, SQL, `task_pool` and `loop_clock`; `functional/`, Haskell's and OCaml's
toolkit at compile time; the uint256 fast path; the k-d tree's bounded, tie-ordered queries.

### Changed

- **The reference implementations take their clock one way** (breaking): `memory_payment_provider`,
  `memory_security_provider`, `memory_onramp_provider`, `memory_key_store` (`memory_signer`) and
  `memory_token_verifier` are now `basic_memory_<name><Clock>` with `Clock` a `utc_clock` (`time/utc_clock.hpp`: `now()`
  returns a `utc<D>` of any precision) owned by value, reached through `clock()` and defaulted to `manual_utc_clock`,
  and the old names are aliases of `basic_memory_<name><manual_utc_clock>`, as `basic_uuid_generator` already took its
  clock. An owner no longer has to be non-copyable because a `std::function` clock captured `this`. Breaks: the
  constructors take a `Clock` where they took a `std::function<utc_s()>` (`clock_source` is gone; `clock_type` names
  the clock) - migrate `[&] { return now; }` to `manual_utc_clock{now}` and `now += d` to `x.clock().advance(d)`, or
  pass a clock type of your own; `deterministic(now)` exists only with a `manual_utc_clock`. Every test, demo,
  benchmark and showcase in core is migrated. `manual_utc_clock` moved to `time/utc_clock.hpp`;
  `interfaces/uuid_generator_reference.hpp` still provides it.
- **`inplace_string` converts implicitly to `std::string_view`**, as `std::string` does, so it, and every id built on
  it (`provider_id`, `fact_id`, `event_id`, ...), goes wherever a view is taken and prints through `acout`, `print`
  and `print_to` without `.view()`: as text, quoted inside a container.
- **`stats::variance::standard_deviation`, `covariance::correlation`, `ewma::volatility` and
  `weighted_moments::standard_deviation` are `constexpr`** (`math::sqrt`); `stats/accumulators.hpp` no longer
  includes `<cmath>`.
- `money`'s default text and print are unchanged (`"2.1 AUD"`, the minimal form): an asset's scale does not tell a
  currency (2 places, shown in full by convention) from a token (6 or 18, shown minimally), so no one default is
  better for both; `to_string(m, money_digits::all)` gives every minor unit.
- `scripts/test_ubuntu.sh` takes the machine's share from snicholls-tooling v0.3.2 (`third_party/tooling`, from
  v0.3.1): one gate at a time across every repository and session, its parallelism a share of the machine, each
  container capped in memory (`SNICHOLLS_GATE_MEMORY`, 24 GB).
- **k-d tree ties are broken by index:** `nearest`, `k_nearest` and `k_nearest_within` return equal distances in
  ascending point index, and cut a tie at the k-th place by index, so a query is one well-defined list (it matches a
  reference sorting by distance then index, bit for bit, as ore-body's kriging requires on regular grids).
- **The hash benchmarks compare with OpenSSL only through `-DSNICHOLLS_CORE_OPENSSL_ROOT`**, the family's pinned
  `openssl-4.1.0` build (built by a library above core), never the system's; without it the comparison is skipped.
  `SNICHOLLS_CORE_BENCH_OPENSSL` is gone.
- **Trade and settlement dates are kept apart on every fact** (breaking): `payment_fact` and `onramp_fact` carry one
  `fact_dates dates` (`capability_ids.hpp`) in place of `occurred_at`: `trade_at` (when the economic event happened),
  `known_at` (when we recorded it: provenance, never content), `settles_on` (the value date, a `std::chrono::sys_days`
  in the settlement account's calendar, with `settles_on_estimated` when computed rather than given), `settled_at` and
  `available_at` (an instant a provider gives, Stripe's `available_on`). `validate(fact_dates)` refuses a fact known
  or settled before it happened and an estimate without a date; each fact's `validate` runs it. `same_content`
  compares dates without `known_at`. Migration: `f.occurred_at` becomes `f.dates.trade_at`, and set `f.dates.known_at`.
- **`uint256`'s 64-bit fast path**: `divmod`, `/`, `%`, `checked_div`, `checked_divmod` and `checked_mul`, and
  `detail::mul_div` behind `convert`, branch when both operands fit in 64 bits, with bit-identical results (tested
  against the general path). `divmod` on 64-bit operands 31 ns -> 10 ns, `checked_mul` 17 ns -> 3.4 ns; a 100,000-holder
  dividend through `convert` 17.3 ms -> 8.8 ms (`benchmarks/money/rate_benchmark.cpp`, against 1.0 ms in 64 bits by
  hand). `rounds_away` compares in 64 bits when it can.
- **The reference providers sign webhooks with one implementation** (`detail/memory_webhook.hpp`), shared by
  `memory_payment_provider` and `memory_security_provider`; the payment reference's behaviour is unchanged.
- **`finance::year_fraction` is `finance::ratio`** (an alias), source-compatible: the constructor, `numerator()`,
  `denominator()`, `to_double()`, `==` and `<=>` are unchanged, and `<=>` is now exact for every pair (it
  cross-multiplied in 64 bits). Its parts may no longer be `INT64_MIN` (asserted).
- **`fsm::load` refuses a record it cannot trust** (breaking for records of a renamed machine or state): a record
  saved by a machine of another name is `fsm_errc::wrong_machine` (it was restored by enumerator value into whatever
  machine read it), and a state whose recorded name is not the name of the state its value restores is
  `fsm_errc::state_name_mismatch` (an enumerator renamed, or the enumeration's values reordered, since the save), at
  every level of a composite. Appending enumerators still keeps records valid. `sm::check_snapshot(slots)` is the
  strict check, changing nothing; `restore_snapshot` still goes by value alone.
- **`money::from_units(asset, -40)` is minus 40 units**, as is `money_of<T>::from_units(-40)`: a signed integer keeps
  its own sign (`negative` reverses it), where it converted silently to the magnitude 2^64 - 40. Unsigned and `uint256`
  magnitudes are unchanged.

### Added

- **`stats::member<&trade::desk>`: a pivot reads a plain struct's members** (`stats/pivot.hpp`), as a key and as a
  measure's value, with no getter struct written: a data member, or a const member function called with no arguments.
  Keys print under their own types' attributes as before; a member measure's cells take `attributes(const
  member<&trade::pnl>&)`, declared beside the struct and found by argument-dependent lookup. Getters, `by_name` and
  tag structs are unchanged. `trading_day` keys its pivot by `member<&fill::book>` and `member<&fill::what>`.
- **`money::to_double()` and `money_of<T>::to_double()`**: the nearest `double` in whole units, for display and
  charts only (correctly rounded below 2^53 minor units at a scale up to 22), as `decimal::to_double()` is.
- **`count()` on `stats::mean`, `variance`, `covariance` and `histogram`**: the observations (pairs; every value
  counted, under and overflow included).
- **`fn::fmap` over `containers::inplace_vector<T, N>`** (`functional/instances.hpp`), into an `inplace_vector<R, N>`
  of the same size, at compile time: what `fn::filter`, `fn::partition`, `fn::span` and `fn::group` return now maps;
  the Functor laws are tested at compile time.
- **`time/utc_clock.hpp`**: the `utc_clock` concept and `manual_utc_clock` (moved from
  `interfaces/uuid_generator_reference.hpp`), the one clock shape of every reference implementation.
- **Showcases** (`showcase/`, `make showcase`, CTest label `showcase`): five whole programs, each across many areas
  and checking itself - `trading_day`, `payments_ledger`, `harbour_beacons`, `option_risk` and `functional_report`.
- **The patterns page** (`docs/PATTERNS.md`, \ref patterns in the documentation): how core's pieces fit together,
  each pattern with its problem, its types, compiled snippets from the demos and when not to use it.
- **`stochastic::lattice_envelope<Steps>(stencil, g, discount)`: the Snell envelope of a recombining lattice**
  (`stochastic/snell.hpp`). Binomial, trinomial or any `Branches`-way stencil: step `t` has `(Branches - 1) t + 1`
  nodes and one row of `std::array` storage carries the backward induction, O(Steps^2) time in O(Steps) state, in
  place of a dense `States x States` matrix. `constexpr`, in any floating type; returns `lattice_snell`: the value,
  the first two steps' values (delta and gamma off the tree) and, per step, the lowest and highest node where stopping
  strictly beats continuing. Agrees with the dense form bit for bit (tested at compile time, binomial and trinomial).
  A 64-step American put with its boundary: 3.7 us (3.5 us by hand, 205 us by the dense form).
- **`finance/option_pricing.hpp`: vanilla options priced by the compiler.** `vanilla_option<T>` (call or put, spot,
  strike, expiry, rate, dividend yield, volatility); `black_scholes(o)` (Black-Scholes-Merton) and
  `black_scholes_greeks(o)` (delta, gamma, vega, vanna, volga, theta, rho as a `finance::greeks`, in closed form);
  `binomial<Steps>(o, exercise_style)`, a CRR tree on `lattice_envelope`, European or American, with the tree's delta
  and gamma and the early-exercise boundary as a spot per step. All `constexpr` through `snicholls::math` in the
  option's type. Checked against Hull's worked examples, put-call parity, the greeks against central differences and
  the tree's convergence to the closed form. Black-Scholes 63 ns, all seven greeks 84 ns, `binomial<64>` 6.1 us. `showcase/option_risk.cpp` and
  `showcase/trading_day.cpp` use it in place of their hand-written Black-Scholes, lattice and finite-difference
  greeks; option_risk's exercise boundary now reports reachable nodes only, so it starts at month 3.
- **`finance/cash_flow.hpp`: one dated cash flow** (`finance::cash_flow`, exact `money`, positive in and negative out),
  shared by `make_cash_ladder` and the return measures in place of their separate types.
- **`containers::kd_tree::k_nearest_within(q, radius, out)`**: the k nearest points strictly within a radius, nearest
  first (SciPy's `cKDTree.query(k, distance_upper_bound=radius)`), the neighbourhood search kriging uses; tested against
  a linear scan in 1 to 5 dimensions and every metric. ore-body's own k-d tree is replaced by core's.
- **Contracts lifted from the libraries above core, ts-moveables and base-encode-decode** (each a concept, its pure virtual twin with
  adapters both ways, a standard-library reference and a conformance kit, tested in every form):
  - **SQL**: `sql_value.hpp` (six parameter kinds as views, `sql_row` with exact typed getters, `sql_type`, the
    database-neutral `sql_errc` / `sql_error` with SQLSTATE and `may_retry`, and the exact mappings of `utc`, `uuid`,
    `decimal` and `money`); `sql_dialect` (type names, quoting, placeholders; `sqlite_dialect` and `postgres_dialect`,
    and the statements written once over any dialect: `sql_create_table`, `sql_insert` with `sql_conflict`,
    `sql_select_rows`, `sql_count`, `sql_delete`, `sql_drop_table`); `sql_connection` (prepare, execute, query,
    batches, transactions and `sql_transaction`, all returning `sql_result`), with `memory_sql_connection`, an
    in-memory store for the statements core generates.
  - **`uuid_generator`**: v4 and monotonic v7 from the caller's random source and clock (`basic_uuid_generator`,
    `reference_uuid_generator`, `manual_utc_clock`); a `random_source_like` source (`fill`, failing closed) or a
    seeded test source.
  - **`time_zone`**: the rules at an instant and a wall-clock time classified; `offset_at`, `to_local`, `from_local`
    with gaps and folds a result resolved only by `local_options`; `to_text(t, offset)`; `fixed_offset_zone` and the
    toy `two_rule_zone` (`sydney_like_zone`, `new_york_like_zone`). The IANA data stays above core.
  - **`task_pool`** and **`loop_clock`**, C++17-clean (ts-moveables' `task_pool` twin and `loop_clock`, so it can
    switch to core's): `is_task_pool_like_v` / `task_pool_like`, `task_pool_interface`, `task_pool_adapter`,
    `any_task_pool`, `deferred_task_pool`, `check_task_pool`; `is_loop_clock_like_v` / `loop_clock_like`,
    `loop_clock_interface`, `loop_clock_adapter`, `any_loop_clock`, `manual_loop_clock`, `check_loop_clock`;
    `SNICHOLLS_HAS_CONCEPTS`. `snicholls_core_cpp17_check` compiles all eight headers as C++17.
  - **`encryptor`**: AEAD-shaped (key ids in a self-describing envelope, associated data, `sealed_key_id`); its
    reference `insecure_test_encryptor` is a test double and **not encryption**.
  - **`http_client`**: `send` returning the response or a `capability_error`; `loopback_http_client` over any
    handler; `validate_request`, `http_get`.
  - **`kv_cas`**: compare-and-swap as a key-value capability of its own (from servers' interim store), implemented
    by `reference_key_value_store`, with `check_kv_cas`; and `kv_encoded_key`, a key that encodes itself
    (`key_bytes()`, an `encoded_key` for composite keys), accepted by every `kv_*` convenience.
- **From a calendar above core** (best-version merge): `business_day_convention::half_month_modified_following` and
  `nearest`; `end_of_month`, `is_end_of_month`, `advance_business_days`, `advance_months` (with the end-of-month
  rule), `count_business_days`, `holidays_between`, `joint_calendar`, `adjusted_calendar`.
- **From an HTTP interface above core** (best-version merge): `http_request::path_params`, `path_param`, `request_target`,
  `is_success`, `match_route`, and `route_table::add_pattern` (`:name` segments).
- **`random_source`: the contract for cryptographically secure random bytes**, which fails closed.
  `concepts/random_source.hpp` (`is_random_source_like_v`, the concept `random_source_like`, `random_failed`),
  `interfaces/random_source.hpp` (`random_source_interface`, `random_source_adapter<Impl>` by value or borrowed,
  `any_random_source`), `interfaces/random_source_reference.hpp` (`test_random_source`, deterministic and **not
  cryptographic**, with a `constexpr` `fill`, so test keys and nonces are built at compile time; and
  `unavailable_random_source`) and `interfaces/random_source_conformance.hpp` (`check_random_source`,
  `check_random_source_fails_closed`, failures as text). The member is `std::errc fill(std::byte*, std::size_t)
  noexcept`: `std::errc{}` is success, and the literal type lets a source be `constexpr`. All four headers are
  C++17-clean (compiled in `snicholls_core_cpp17_check`): ts-moveables implements the operating system's source on it,
  and crypto and core's uuid generator take their randomness through it.
- **`functional/`, functional programming in `snicholls::fn`, all `constexpr`**: functions that take and return
  functions, with Haskell's and OCaml's vocabulary. `combinators` (`identity`, `constant`, `flip`, `compose`, `pipe`,
  `x | then(f)` for `|>` / `&`, `call` for `$` / `@@`, `on`, `apply`, `juxt`, `fix`, `tap`, `when`, `unless`, `until`,
  `apply_when`, `bool_`, `rotate_args`); `curry` (`curry(f)`, `curry<N>(f)` for generic lambdas, `uncurry`, `partial`,
  `partial_right`, `lsection` / `rsection`); `bind` (placeholders `arg<N>`, `_1` ... `_9`); `typeclasses` (Semigroup,
  Monoid, Functor, Applicative, Monad, Alternative, Bifunctor as concepts with instance traits; `fmap`, `pure`, `ap`,
  `lift_a2`, `mbind`, `kleisli`, `join`, `alt`, `bimap`, `dimap`; the `sum_of` ... `endo` monoid wrappers);
  `instances` (Maybe = `std::optional`, Either = `result`, tuples, pairs, `std::array` as the list monad, strings,
  vectors); `state` (Identity, Const, Reader, Writer, State); `monad` (`lift`, `sequence`, `traverse`, `fold_m`,
  `zip_with_m`, `replicate_m`, `when_m`, `maybe`, `either`, `map_maybe`, `cat_maybes`); `fold` (`foldl`, `foldr`,
  `scan` over packs, `foldl_of` / `foldr_of` over ranges and tuples, `unfold`, `iterate_n`); `list` (Data.List on
  `std::array`); `lazy` (`lazy` thunks and infinite `stream`s); `match` (pattern matching with guards and
  compile-time exhaustiveness over variants, results, tuples and aggregates); `recursion` (`cata`, `ana`, `hylo`,
  `para`, `trampoline`); `tabulate` (compile-time memoisation); `types` (type-level names for `meta::type_list`);
  `ocaml` (the Option, Result and List modules). The laws are tested at compile time. A composed, curried pipeline
  compiles to the same instructions as the hand-written lambda (benchmarks/functional/).
- **`functional/` takes the best of Rust and of symbolic-expression-templates**, adding only what core and C++20
  lacked. `rust` (`fn::rust::option`: Rust's `Option` methods over `std::optional`, the optional first, among them
  `map_or`, `ok_or`, `filter`, `xor_`, `zip`, `transpose`, `take`, `replace` and `get_or_insert_with`;
  `fn::rust::cmp`: `then`, `then_with`, `reverse` on orderings, and comparators built with `comparing(key)`,
  `lexicographic(...)`, `reversed` and `as_less`; `into<T>`, a non-narrowing conversion). `rust_iter`
  (`fn::rust::slice`: `windows`, `chunks`, `chunks_exact`, with static-extent spans from `windows_of<K>` and
  `chunks_exact_of<K>`, and `dedup`; `fn::rust::iter`: `enumerate`, `step_by`, `find_map`, `max_by_key` /
  `min_by_key` / `max_by` / `min_by` with Rust's ties and an empty optional for no elements, `nth`, `last`,
  `try_for_each`); the views are trivially copyable `std::ranges::view`s, and a moving sum over `windows_of<8>` is
  benchmarked against the index loop. `rewrite` (from SXT's `replace` and `rewrite`, at the value level: `rule`,
  `rules`, `except`, `replace_once`, `replace_repeated` to a normal form, and Uniplate's `transform_up`,
  `transform_down` and `rewrite_up` over any tree whose children the caller can map). `pointwise` (from SXT's
  operators as algebra elements: `fn::pointwise{f}` added, scaled, compared and combined with `&&` / `||`, point by
  point). Each header's documentation maps Rust's names to where core or `std` already has them (`Result`'s methods
  are `snicholls::result`'s members; `filter_map`, `flat_map`, `try_fold`, `position` are `fn::map_maybe`,
  `fn::concat_map`, `fn::fold_m`, `fn::find_index`; `take_while`, `skip_while`, `chain` are `std::views`).
- **`functional/` is tested by its laws and shown by showcases**: laws test files for every header (functor,
  applicative, monad, Kleisli, alternative and monoid laws, curry / uncurry round trips, fold fusion, Data.List and
  stream laws, as `static_assert`s), and showcase demos of the classic examples in `constexpr` C++: point-free
  pipelines, the Y combinator, `unfold` Fibonacci and Collatz, infinite primes, Maybe / Either railways by Kleisli
  composition, an RPN machine on State, map-reduce in one monoid pass, a variant expression evaluator by `fn::match`,
  OCaml pipes, the list monad's Pythagorean triples, a Rust-style fills pipeline and an algebraic simplifier by
  rewriting. functional/ goes from 16 test files (47 tests, 442 `static_assert`s) and 16 demos to 34 and 34
  (91 tests, 934 `static_assert`s). The laws found that `fn::lift` over three or more `result`s did not compile
  (`detail::first_error` named itself in its own `noexcept`); it does.
- **State machines, functionally** (`demos/fsm/`): a machine as a fold and a lazy scan over its events, event sourcing
  with the snapshot law proved at compile time and a persisted replay, a Mealy machine written as a table and as
  `fn::state` and proved identical over every input of length 8, a checkout railway whose guards are composed and
  `pointwise` functions, and the reachable set as a least fixed point.
- **`snicholls::nest` and `snicholls::table` declare their `noexcept`**, as documented: exactly when `f`'s call and the
  value's moves cannot throw.

- **`webhook_event::is_test`**: a test delivery (Wise's `X-Test-Notification`) is recorded but resolves to no facts
  and is never booked; the payment kit checks it.
- **`finance::make_cash_ladder`** (`finance/cash_ladder.hpp`): an opening balance and dated `money` flows as a
  liquidity ladder, per date inflow, outflow, net and cumulative, with the first date below a threshold, the lowest
  position and an overdue bucket. Overdue flows follow an `overdue_policy` set separately for inflows and outflows
  (`count`, `report_only`, `due_today`); the default is the prudent `{report_only, due_today}`. One asset per ladder
  (`asset_mismatch` otherwise); exact, constexpr, written into the caller's span.
- **`remote_files`, the capability for collecting files from a remote drop** (settlement files over SFTP or HTTPS):
  `concepts/remote_files.hpp` with `list(prefix)` (sorted `remote_file{name, size, modified}`), `fetch(name, sink)`
  (streamed to the caller's `remote_file_sink`, returning the `file_digest`, size and SHA-256 of what was delivered)
  and an optional `move(from, to)` gated by `supports(remote_files_op::move)`; name and prefix rules
  (`is_remote_name`, `validate_remote_name`), `file_digester`. Its twin `interfaces/remote_files.hpp` with the
  adapters both ways, the in-memory reference `memory_remote_files`, and the kit `run_remote_files_conformance`
  (seven checks, the redaction rule among them). Errors are `capability_errc`.
- **`rounds_away(quotient, fraction, mode)` and `sum_residuals(parts, denominator)`** (`money/rate.hpp`): the rounding
  test `convert` applies, public (it was `detail::rounds_away`), and the exact signed total of many residuals over one
  denominator (`malformed` for another denominator, `overflow` past 256 bits), for an entitlement engine that divides
  by itself.
- **`convert_rate(rate, places, mode)`** (`money/rate.hpp`): a rate priced to `places` decimals (a fund's NAV per
  unit) by any of `convert`'s seven rounding modes, returning the rounded rate and the exact residual; tested against
  the rounding table `convert` is.
- **Five more capability contracts lifted from the servers library: `token_verifier`, `signature_verifier`,
  `wallet_verifier`, `role_store`, `https_client`**, each a concept (`concepts/`), its virtual twin with adapters both
  ways (`interfaces/`), a standard-library reference and a conformance kit (`run_<cap>_conformance<Probe>()`, every kit
  checking the redaction rule):
  - `token_verifier`: a token in, `token_claims` out, the caller a party `uuid`; `memory_token_verifier` issues
    `mt1.<serial>.<tag>` tokens tagged with `hmac<sha256>` and checked with `constant_time_equal` (not a JWT: base64url,
    JSON and the JWKS stay in servers).
  - `signature_verifier`: a JWS signature under a public key, or HS256 under a held key; `memory_signature_verifier`
    checks HS256 under a `memory_key_store`, every asymmetric algorithm `unsupported` (EdDSA, ES256, RS256 are
    crypto's).
  - `wallet_verifier`: EIP-191 `personal_sign`, with `personal_sign_hash` (constexpr Keccak-256, checked against the
    published vectors) and `is_lowercase_evm_address`; `memory_wallet_verifier` signs with a keyed HMAC test scheme,
    never ECDSA (secp256k1 is crypto's).
  - `role_store`: roles per party `uuid` and tenant, append-only with history, reads returning `capability_result`;
    `kv_role_store<S>` over any `key_value_store`, one atomic batch per write, and `memory_role_store` over
    `reference_key_value_store`.
  - `https_client`: requests and responses as data (`http_method`, `http_header`, a `secret` credential, an idempotency
    key, a client-certificate id, connect and total timeouts), with `parse_https_url`, `is_sendable` and
    `is_idempotent`; `memory_https_client`, an in-memory router by host to handlers or to any `http_handler`, and
    `cassette`, `recording_https_client`, `replay_https_client` for recorded days. The transport stays in ts-moveables
    and servers.
- `capability_ids.hpp`: `role_id`, `permission_id`, `tenant_id` (64) and `wallet_address` (42).
- **`security_fact` and the `security_provider` capability** (`concepts/security_provider.hpp`, with its virtual twin
  `interfaces/security_provider.hpp`, the reference `memory_security_provider` and the kit
  `run_security_provider_conformance`): the broker, custodian and registry side of one ledger, a sibling of
  `payment_fact`. A fact carries its kind (trades and settlement; dividends, withholding, DRPs, capital returns;
  splits, consolidations, bonuses, symbol changes, mergers, demergers, rights, takeovers; repos and reverse repos,
  accruals, margin and collateral reuse; and the fund kinds application, redemption, `unit_switch` and
  distribution_reinvested), the instrument as an asset `<SYMBOL>:<VENUE>` with an optional ISIN, the second
  instrument and cost apportionment of a two-instrument action, a signed exact quantity, a `new_for_old` ratio,
  price, consideration, fees and taxes as money with franking as a tax attribute, `fact_dates` with ex, record and
  pay dates, a repo's counterparty, agreement, rate, `day_count_basis` and maturity, and refs; `validate` and
  `cash_movement`. The capability: `capabilities`, `verify_webhook`, `resolve(event)` and `statement(query)` as
  `payment_provider` has them, and `holdings(as_of)` by trade date and by settlement.
- **`event_kind::security_updated`** (appended to `concepts/payment_provider.hpp`): an event about a trade, an action
  or a position.
- **`finance::ratio`** (`finance/ratio.hpp`): one exact rational for `finance/`, `int64` numerator over a positive
  denominator in lowest terms; `make` and `parse` (`"3/2"`, `"-1.25"`, `"13.24%"`) with `ratio_errc`; checked `add`,
  `subtract` and `multiply` (cancelled across first); `inverse`; an exact `<=>` for every pair. For split and rights
  ratios, cost apportionments, repo rates and exact returns. `benchmarks/finance/ratio_benchmark.cpp` measures `<=>`
  and `multiply` against the hand-written 64-bit forms.
- **`finance/money_ratio.hpp`**: exact arithmetic between `money` and the asset-free `finance::ratio`, for fund
  dealing (`units = amount / NAV per unit`): `exact_value`, `multiply` and `divide` to an exact ratio, or to money of
  a stated asset rounded once under a named `rounding` mode (256-bit intermediate), `to_money`, `ratio_of` (net assets
  over units outstanding), and consteval `_ratio` literals (`"1.234567"_ratio`).
- **`finance::day_count_basis`** and `accrual_fraction(basis, start, end)` (`finance/day_count.hpp`): a convention as a
  stable value, for data that names one.
- **`finance/returns.hpp`**: exact `period_return`, `time_weighted_return` (chained sub-periods) and `modified_dietz`
  from `money`; in `double`, `time_weighted_return` over returns, `irr` and `irr_roots` (flows one period apart),
  `xirr` (dated `xirr_flow`s, ACT/365F) and `money_weighted_return` (annualised), by Brent's method behind
  Descartes' rule of signs, with `returns_errc::no_root` and `multiple_roots`. Tested against numpy-financial 1.0.0
  and exact references in Python's `decimal` and `fractions` (`scripts/generate_returns_fixtures.py`, CTest
  `generated.returns_fixtures_up_to_date`, skipped without numpy-financial).
- **`fsm/securities.hpp`**: the reference lifecycles of securities in sml's notation, each state an enumerator (so
  `fsm::save` and `load` keep it) with its colour, label and tooltip: `trade_lifecycle` (placed, filled, settling,
  settled or failed; cancelled before a fill), `dealing_lifecycle` for a fund application or redemption (requested,
  priced, issued or cancelled, settled), `corporate_action_lifecycle` (announced, ex, record, paid; withdrawn before
  the record date) and `repo_lifecycle` (open, accruing, closed).

## 0.24.1 - 2026-11-26

One version of core in a build, enforced at compile time too (snicholls-tooling v0.3.1).

### Added

- **The two-versions check** in `version.hpp`, before its guard: a translation unit that sees two copies of core at
  different versions stops with `#error "snicholls-core: two versions in one translation unit"`, where the shared
  guard name would otherwise skip the second copy silently. `scripts/check_version.py` checks its literals against the
  version; the compile-fail test `compile_fail.version_two_copies` proves it fires.
- **The pin check** (`check.pins`, `make check`, CI): every submodule at a release tag, one version of each library
  in the build, every library used pinned directly; at a release tag a stale nested pin is an error too.

### Changed

- `third_party/tooling` pinned at `v0.3.1` (was `v0.2.3`).

## 0.24.0 - 2026-11-24

State machines in boost-ext/sml's notation, whose states load and save, a provider-neutral lifecycle, and Goertzel
single-frequency detectors.

### Added

- **State machines, `fsm/`, in boost-ext/sml's notation and with its semantics** (API and semantics modelled on
  boost-ext/sml, BSL-1.0; an independent C++20 implementation). `fsm/state_machine.hpp`: `sm<Def, Policies...>` over
  `make_transition_table(*state<A> + event<E> [guard] / action = state<B>, ...)`, with string states and events
  (`"idle"_s`, `"e1"_e`), the reversed notation (`B <= A + event<E>`), guard algebra and action sequences, `wrap`,
  `eval`, anonymous, internal and self transitions, `on_entry` / `on_exit`, `X`, `defer` and `process` (fixed-capacity
  built-in queues), composite machines, orthogonal regions, history (`(H)`), `unexpected_event` and `exception` rows,
  dependency injection by type, the `logger`, `dispatch` (`fold_expr`, `jump_table`), `queue_capacity` and `testing`
  policies, `visit_current_states`, `make_dispatch_table`.
  - **States are values**: `enum_state<E::pending>`, or `using state_enum = E;` mapping type and string states by
    name, gives `current()` and `restore()` (refusing an enumerator that is not a state); `snapshot()` /
    `restore_snapshot()` give every region of every level as numbers and names.
  - **No exceptions across the boundary**: `process_event` is `noexcept` and returns `bool`; `try_process_event`
    returns `result<void, fsm_errc>` (`no_transition`, `guard_rejected`, `action_failed`, `queue_full`,
    `anonymous_loop`, `queued_event_unhandled`).
  - **Checked at compile time**: a row shadowed by an earlier unguarded one, an unreachable state, a row leaving `X`,
    a state without an enumerator, a table with no initial state; `table_diagnostics<Def>` reports the same as values.
  - **Zero overhead**: a machine with stateless guards and actions is one byte per region and trivially copyable;
    benchmarked against a hand-written `switch` (`benchmarks/fsm/state_machine_benchmark.cpp`).
- `fsm/persist.hpp`: `save(store, key, machine, version)` and `load(store, key, machine)` over any
  `key_value_store`, the `snicholls.fsm.v1` text record, compare-and-set from the contract's `insert` in an atomic
  batch (a stale writer gets `fsm_errc::stale`), every version kept (`load_version`), records valid across appended
  enumerators.
- `fsm/diagram.hpp`: `to_mermaid`, `to_dot` and `to_plantuml` from the table (sml's plant_uml example reproduced).
- `fsm/lifecycle.hpp`: `lifecycle_state` (requested, pending, confirmed, settled, failed, canceled, expired,
  reversed) with its colours, labels and tooltips, `is_final`, and the reference machine `lifecycle`.
- Demos replicating sml's examples (`demos/fsm/state_machine_<example>_demo.cpp`: hello_world, events, states,
  actions_guards, transitions, defer_and_process, orthogonal_regions, composite, history, logging, error_handling,
  nested, dependencies, data, testing, plant_uml, dispatch_table, eval, visitor, in_place, dispatch_policy), a
  persisted payment lifecycle with a crash and a stale writer, and a chain transaction confirmed after N blocks.
- `scripts/check_mirror.py` accepts companion demos (`<name>_<aspect>_demo.cpp`), as it does companion tests.
- **`signal/goertzel.hpp`, Goertzel single-frequency detectors** for when one or a few bins are wanted, not a whole
  FFT: `static_goertzel<T, Frequency, SampleRate, N, Window>` (frequency and sample rate as `double` template
  parameters, the coefficient `2 cos w`, `cos w`, `sin w` and the window's table computed by the compiler; the object
  is the state alone), `goertzel<T>` for a frequency chosen at run time, `goertzel_bank<T, K>` (K frequencies in one
  pass, e.g. DTMF's eight), `goertzel_coefficients<T>` (`at_bin`, exact at the quarter turns and equal to `fft.hpp`'s
  twiddles; `at_frequency`, `at_fractional_bin`, the generalised non-integer form) and `goertzel_state<T>` (two values
  and a count). `push`, `update` (optionally windowed), `power`, `magnitude`, `bin`, `phase`, `reset`; unscaled like
  `fft.hpp`'s bin. Tested against `fft.hpp` for every integer bin in float, double and long double, against numpy
  2.2.5 between bins and with windows (`tests/fixtures/signal/goertzel.txt`, `scripts/generate_goertzel_fixtures.py`,
  CTest `generated.goertzel_fixtures_up_to_date`), and on the 16 DTMF digits; benchmarked against the recurrence by
  hand and the real FFT.

## 0.23.1 - 2026-11-24

### Added

- **The Concat KDF** in `hash/kdf.hpp`: `concat_kdf<H>(z, other_info, out)`, NIST SP 800-56A's single-step KDF, and
  `jwa_concat_kdf<H>(z, algorithm, apu, apv, out)`, JOSE's ECDH-ES (RFC 7518 4.6), with OtherInfo fed to the hash
  without a buffer. Constexpr, allocation-free; tested against RFC 7518 Appendix C (at compile time too) and Python's
  `hashlib` over several blocks.

## 0.23.0 - 2026-11-24

ISO 3166 countries and currency metadata, the major tokens as types, day-count conventions, business-day rules, ISO 8601 week dates, identifier check digits (now GTIN too), `inplace_string<N>`, the capability contracts from servers (message_sender, signer, key_store, payment_provider, onramp_provider, http_handler) and the single include.

### Added

- **Six capability contracts lifted from the servers library: `message_sender`, `signer`, `key_store`,
  `payment_provider`, `onramp_provider` and `http_handler`.** Each is `concepts/<cap>.hpp` (the concept and its value
  types), `interfaces/<cap>.hpp` (the pure virtual twin, `<cap>_adapter<T>` owning or borrowing, the `<cap>_ref`
  handle), `interfaces/<cap>_reference.hpp` (standard-library reference: `memory_message_sender`,
  `memory_signer` = `memory_key_store` on `hmac<sha256>`, `memory_payment_provider`, `memory_onramp_provider`,
  `route_table`) and `interfaces/<cap>_conformance.hpp` (`run_<cap>_conformance<Probe>()`, plain functions, no test
  framework), with mirrored tests, demos, and benchmarks for HTTP dispatch, HS256 signing and webhook verification.
  - Namespace `snicholls`; amounts are core's `money`, `asset` and `rate`; time is `utc_s`; E.164 is
    `phone_number.hpp`'s (`is_canonical_e164`); webhook signatures are `hmac<sha256>` compared in constant time.
  - Identifiers are bounded `inplace_string`s (`capability_ids.hpp`): `provider_id` 96, `fact_id` 128, `event_id`
    64, `provider_account` 64, `client_id` 64, `provider_name` 32, `short_text` 255; `make_id<Id>` refuses rather
    than truncates.
  - `payment_provider`'s `fact_kind` includes `agent_collection`: a payment an agent collected (Australia Post's Post
    Billpay, cash or card at the counter), settled later in a daily lump that arrives as a `bank_credit`.
- **`capability_error.hpp`: one error for every capability.** `capability_errc` (13 codes; names through
  `meta/enums.hpp`), `is_retryable`, `capability_error{code, provider_code, message}` (trivially copyable, 99 bytes,
  no `std::string`), `capability_result<V>`, `fail(...)` and `provider_error(...)`. **The redaction rule:** `message`
  is made from a string literal only; `provider_code` is the provider's short code (1 to 32 of
  `A-Z a-z 0-9 _ - . :`), and anything else a provider returns is dropped. Every kit checks it with a provider
  response carrying a marker (`interfaces/capability_conformance.hpp`).
- **`http_header.hpp`**: `http_header`, `ascii_iequals` and `find_header`.
- **GTIN check digits** in `ids/check_digits.hpp`: `validate_gtin` and `gtin_check_digit` for EAN-13, EAN-8, UPC-A
  and GTIN-14 (GS1 mod-10), constexpr, tested against python-stdnum 2.2's `stdnum.ean`. The barcode of a retail
  product or a bill-payment slip; drawing it is not core's.
- **`snicholls_core.hpp`, the single include: the whole library in one file**, generated from `core.hpp` by
  snicholls-tooling's `single_include.py` (`third_party/tooling` at `v0.2.3`, build-time only). It is never committed:
  every build generates it and compiles it alone, the CTest `check.single_include` fails while a header is missing
  from `core.hpp`, and every release tag attaches it to the GitHub release. `core.hpp` now also includes
  `detail/forward_like.hpp` and `detail/pp_for_each.hpp`. The interface check (`check.interfaces`) runs too.
- **`asset` is ordered** (`operator<=>`: by code, then scale) for sorted reports and ordered maps, and
  **`checked_asset(code, scale)`** builds an asset with no type of its own in a constant expression, a bad code being
  a compile error.
- **`concepts/error_sink.hpp`: `error_sink_like`, the concept twin of `snicholls::error_sink`**, and the adapter
  `error_sink_model<S>`. `error_sink` and `text_error_sink` move to `interfaces/error_sink.hpp`, which `traced.hpp`
  still includes, so code that includes `traced.hpp` is unchanged.
- **`country.hpp`: every ISO 3166-1 country as a type** (`country::AU`, `country::GB`, ...), with `alpha2()`,
  `alpha3()`, `numeric()`, `name()` (CLDR's English name), `currencies()` and `calling_code()`.
  - `currencies()` is SIX's list one with the funds left out, sorted: exactly the inverse of the currencies'
    `countries()`. `calling_code()` reads core's E.164 table (`detail/e164_country_codes.hpp`) by index, so no
    calling code is written twice; 0 for the seven countries libphonenumber assigns none.
  - The table comes with `find_country` (alpha-2, alpha-3, numeric), `iso3166_entries()` and the checked
    `"AU"_country` literal.
  - It is generated by `scripts/generate_iso3166.py` (CTest `generated.iso3166_up_to_date`) from Unicode CLDR 47:
    the regular regions with an alpha-3 and a numeric code below 900, 249 countries.
- **`concepts/country.hpp` and `interfaces/country.hpp`: `country_like` and its virtual twin `country_interface`**,
  with the adapter `country_model<T>` and the conformance kit `check_country` (`interfaces/country_conformance.hpp`).
- **Currency metadata on `money/iso4217.hpp`'s types and rows.**
  - `countries()`: the alpha-2 codes of the countries using a current code, from SIX's list one, through the
    curated `scripts/data/iso4217/entities.tsv`.
  - `cash_scale()` and `cash_rounding()` where CLDR gives a cash rule (CHF and CAD cash in 0.05, DKK in 0.50, SEK
    and NOK in whole units).
  - The display symbol, CLDR's root-locale symbol ("A$", "€", "JP¥"; the code where CLDR gives none), as a `label`
    in each type's `attributes()`, beside `minor_units`; the rows carry `symbol`, `cash_scale`, `cash_rounding`
    and `countries`.
- **`scripts/data/cldr/`: the subset of Unicode CLDR 47 core compiles in**, written by `scripts/extract_cldr.py`
  (the fractions and root symbols of currencies, and the codes and English names of territories), with the Unicode
  licence.
- **Oracle fixtures from pycountry 26.2.16, babel 2.18.0 (CLDR 47) and phonenumbers 9.0.44**
  (`scripts/generate_country_fixtures.py`, `tests/fixtures/countries/countries.tsv`,
  `tests/fixtures/money/currencies.tsv`; CTest `generated.country_fixtures_up_to_date`, skipped without the
  packages). The six countries whose currencies differ between SIX and CLDR 47 (BG, GS, PS, SV, VE, ZW) are named
  in the test.
- **`finance/day_count.hpp`: the day-count conventions as types.** `act_360`, `act_365_fixed`, `thirty_360` (30/360
  Bond Basis, ISDA 2006 4.16(f)), `thirty_e_360` (30E/360) and `act_act_isda`, each with `day_count(start, end)` and
  an exact `year_fraction(start, end)`. Tested against QuantLib 1.44 (`scripts/generate_finance_fixtures.py`).
- **`finance/year_fraction.hpp`: `finance::year_fraction`**, an exact, normalised ratio of two 64-bit integers;
  `to_double()` for display.
- **`finance/business_day.hpp`: the business-day rules** (`following`, `modified_following`, `preceding`,
  `modified_preceding`, `unadjusted`) as `adjust(day, convention, calendar)` over any `holiday_calendar`, returning
  `result` with `business_day_errc::no_business_day` rather than searching forever. Holidays stay the caller's run-time
  data: `weekend_calendar` is the reference calendar and `weekends_and_holidays{predicate}` makes one from the
  caller's holiday test. Tested against QuantLib 1.44's `WeekendsOnly` and `TARGET`.
- Two capabilities in the `concepts/` + `interfaces/` layout, each with adapters both ways, a conformance kit and
  unit tests for both:
  - `concepts/day_count.hpp` (`day_count_convention`), `interfaces/day_count.hpp` (`day_count_interface`,
    `day_count_model<T>`), `interfaces/day_count_conformance.hpp` (`check_day_count`);
  - `concepts/holiday_calendar.hpp` (`holiday_calendar`), `interfaces/holiday_calendar.hpp`
    (`holiday_calendar_interface`, `holiday_calendar_model<T>`), `interfaces/holiday_calendar_conformance.hpp`
    (`check_holiday_calendar`).
- **`time/week_date.hpp`: ISO 8601 week dates.** `to_iso_week_date`, `to_sys_days`, `make_iso_week_date` (validated,
  `week_date_errc`) and `iso_weeks_in_year`, constexpr. Tested against Python's `datetime.isocalendar()` and
  `fromisocalendar()` (`scripts/generate_week_date_fixtures.py`) and round-tripped over every day from 1600 to 2400.
- **`time/names.hpp`: English month and weekday names as presentation attributes.** `month_of_year` and
  `day_of_week` (ISO numbering) carry a `label` and an `abbreviation` (a new display attribute, exported by
  `write_enum_json`); `month_name`, `month_abbreviation`, `weekday_name` and `weekday_abbreviation` read them for
  `std::chrono::month` and `weekday`.
- **`ids/check_digits.hpp`, a new `ids/` area: identifier check digits, constexpr.** `validate_<scheme>` returns
  `result<void, identifier_errc>` and `<scheme>_check_digit(s)` computes them, for Luhn, ISIN (ISO 6166), IBAN
  (ISO 13616 MOD 97-10), LEI (ISO 17442), CUSIP and SEDOL. Structure only: the IBAN registry's per-country lengths
  are run-time data and are not in core. Tested against python-stdnum 2.2
  (`scripts/generate_check_digit_fixtures.py`).
- **`containers/inplace_string.hpp`: `inplace_string<N>`**, a bounded string stored in place: constexpr, trivially
  copyable, structural, compared and hashed (FNV-1a 64, `std::hash`) by its text, across capacities. `make`
  refuses a text that does not fit with `inplace_string_errc::too_long`; it never truncates.
- Benchmarks with fairness checks: `finance/day_count_benchmark.cpp`, `ids/check_digits_benchmark.cpp`,
  `containers/inplace_string_benchmark.cpp`.
- CTests `generated.finance_fixtures_up_to_date`, `generated.check_digit_fixtures_up_to_date` (skipped without
  QuantLib 1.44 or python-stdnum 2.2) and `generated.week_date_fixtures_up_to_date`.
- **Tokens as compile-time types.** The major tokens are types now, as the chains became types in 0.22.0.
  - **`concepts/token.hpp`: `token_like`.** An `asset_like` that also answers `chain()` (a `chain_like` value),
    `contract()` and `symbol()`. Its code is `SYMBOL:chainid` (`USDC:1`, `USDT:728126428`); an issuer's
    single-supply token may keep its bare symbol.
  - **`token/basic_token.hpp`: `basic_token<Chain, Address, Decimals, Symbol>`.** A product declares its own token in
    one line. The compiler checks the address: EIP-55 for an EVM chain, using core's Keccak-256, and base58check
    `T...` for TRON, using SHA-256. It also checks the decimals and the code.
  - **`interfaces/token.hpp` and `interfaces/token_conformance.hpp`.** `token_interface` is the virtual twin, and
    `token_model<T>` adapts a type to it. `check_token` checks the asset, the chain, the code's shape, the address
    form and checksum, and that each answer is stable.
  - **`token/tokens.hpp`: the curated set, `token::<chain>::<SYMBOL>`.**
    - Ethereum: USDT, USDC, DAI, WETH, WBTC, EURC.
    - Optimism, BNB Smart Chain, Base and Avalanche: USDT and USDC. Both have 18 decimals on BNB Smart Chain,
      where they are Binance-Peg tokens, not Tether's or Circle's.
    - Polygon and Arbitrum One: USDT0 and USDC.
    - Each type says who stands behind it on its chain: `issuer()`, `kind()` (`token::issuance`: native,
      bridged, pegged or wrapped) and `source()`, the first-party page that lists its address.
    - TRON: USDT.
    - `token::all` lists every one of them as a type list.
  - **The data.** `scripts/generate_tokens.py` generates the types and a test fixture from
    `scripts/data/tokens/issuers.json`, which holds only first-party data: every address from its issuer's own page
    (Circle, Tether, Sky) or, for a bridged, pegged or wrapped token, the bridge operator's, the pegging party's or
    the canonical contract's (USDT0, Optimism's Superchain token list, Binance, ethereum.org, the WBTC DAO), each
    with its URL.

    The tests check every address case-exactly, and every decimals value, kind and chain, against that data. The
    CTest `generated.tokens_up_to_date` fails if the header or the fixture drifts from the data. Uniswap Labs'
    default token list is a cross-check only and nothing from it is committed: `scripts/generate_tokens.py
    --cross-check`, and the opt-in CTest `external.tokens_cross_check` (`-DSNICHOLLS_CORE_NETWORK_TESTS=ON`),
    download the pinned npm release into a temporary directory and compare.

## 0.22.0 - 2026-11-23

Money, currencies and chains as compile-time types; capability concepts beside their virtual interfaces.

### Added

- **The `concepts/` and `interfaces/` policy.** Every pure virtual interface in `interfaces/<capability>.hpp` has
  its concept in `concepts/<capability>.hpp`, with adapters both ways, a conformance kit and unit tests for both.
  The first capabilities are `named`, `asset_like` / `currency_like` and `chain_like` / `evm_chain_like`.
- **`money/asset.hpp`: `asset`.** A code and a scale: as a type (`asset_v<T>`, checked by the compiler) and as a
  26-byte structural value (`make_asset`), with codes up to 24 characters (`WSTETH:42161`). Also `with_scale<T, S>` for codes ISO gives no minor units.
- **`money/iso4217.hpp`: every ISO 4217 currency as a type** (`currency::AUD`, `currency::TRY`, ...), with
  `code()`, `name()`, `numeric()`, `scale()` and `withdrawn()`.
  - The table comes with `find_iso4217` (by code and by number), `iso4217_asset` and the `"AUD"_iso4217` literal.
  - It is generated by `scripts/generate_iso4217.py` from SIX's list one (2026-09-17) and list three, committed
    unmodified (CTest `generated.iso4217_up_to_date`).
- **`money/native.hpp`: the native assets of the major chains** (`native::ETH`, `BTC`, `SOL`, `TRX`, `BNB`, `POL`,
  `AVAX`, ...), with their decimals and SLIP-44 coin types.
- **`chain/chains.hpp`: the major chains as types** (`chain::ethereum`, `base`, `arbitrum`, `optimism`, `polygon`,
  `bsc`, `avalanche`, the Sepolia testnets, `tron`, `bitcoin`, `solana`): EIP-155 identifiers, kinds and native
  assets. Their concepts and virtual twin are `concepts/chain.hpp` and `interfaces/chain.hpp`.
- **`money/money.hpp`: `money` and `money_of<T>`.** An exact amount: a sign plus a `uint256` magnitude of minor
  units.
  - Arithmetic (`add`, `subtract`, `multiply`, `compare`) is checked, works within one asset, and returns
    `result`, never wrapping.
  - `parse_money` is exact and refuses digits beyond the scale unless a named `rounding` mode is given; `to_chars`
    is allocation-free and minimal.
  - Tested against Python `decimal` fixtures (`scripts/generate_money_fixtures.py`).
- **`money/rate.hpp`: `rate` and `convert`.** A rate is an exact ratio of two `uint256`s, beyond 18 digits, with
  `inverse()`.
  - `convert` forms the product in 512 bits and applies one of seven named rounding modes.
  - It returns the converted amount and the exact residual, which `at_scale` posts at a finer scale.
- `detail/mul_div.hpp`: the exact quotient of a 256 x 256-bit product, by Knuth's algorithm D.
- The key-value store contract, the first capability in the mirrored `concepts/` + `interfaces/` layout (the concept
  for static dispatch, its pure virtual twin, adapters both ways, a reference implementation, a conformance kit):
  - `concepts/key_value_store.hpp`: the concepts `kv_readable`, `kv_writable` and `key_value_store` (`read`,
    `contains`, `scan`, `sequence`; `put`, `insert`, `erase`, `erase_range`, `apply`; `snapshot`), errors as
    `result<V, kv_errc>`; keys and values as `std::span<const std::byte>` in unsigned byte-wise order; `kv_range`
    (`all`, `from`, `between`, `prefixed`, and `after` for chunked scans; no allocation); batches of `kv_write`
    (`put`, `insert`, `erase`), all or nothing, a batch `insert` of a present key failing the batch with
    `kv_errc::conflict`; the owning `kv_write_batch`; the conveniences `kv_get`, `kv_read`, `kv_contains`,
    `kv_put`, `kv_insert`, `kv_erase`, `kv_scan`, `kv_scan_prefix`, `kv_count`, over any one-byte sequence; and
    `kv_digest_v1`, the stable `kv.digest.v1` digest of a range (SHA-256 over length-prefixed pairs).
  - `interfaces/key_value_store.hpp`: `kv_reader_interface`, `key_value_store_interface`, `kv_reader_adapter` and
    `key_value_store_adapter` (owning or referring), which let no exception of the adapted store through.
  - `interfaces/key_value_store_reference.hpp`: `reference_key_value_store` and `reference_kv_snapshot`, a
    `std::map` with copy-on-write snapshots and in-memory checkpoints, and the controls of a test fake
    (`inject_failure`, `set_unavailable`).
  - `interfaces/key_value_store_conformance.hpp`: `run_kv_conformance` (25 checks, among them the append-once
    ledger entry, batch conflicts, chunked scans, sequence, snapshots, the digest's golden vector and that no
    exception crosses), `kv_check_failure_changes_nothing`, `kv_check_no_exception_escapes`,
    `run_kv_health_conformance`, `run_kv_backup_conformance`.
  - `concepts/kv_health.hpp`, `interfaces/kv_health.hpp`: `ping` and `diagnostics` (`kv_diagnostics`, plain data),
    `kv_health_interface`, `kv_health_adapter`.
  - `concepts/kv_backup.hpp`, `interfaces/kv_backup.hpp`: `checkpoint` and `verify` (`kv_checkpoint_info`,
    `kv_verify_report`), `kv_backup_interface`, `kv_backup_adapter`.
  - Benchmark `benchmarks/interfaces/key_value_store_benchmark.cpp`: a hand-written `std::map`, the concept path and
    the virtual path on the reference store.
- `phone_number.hpp`: `snicholls::phone_number`, a normalised E.164 number in one 64-bit word (trivially copyable,
  structural, ordered as its canonical text, constexpr hash).
  - `parse_phone_number(std::string_view)` returns `result<phone_number, phone_errc>` and never throws. It accepts
    "+" or the international prefix 00, spaces, hyphens, dots, slashes and one level of parentheses. It refuses a
    missing country code (no region is guessed), letters and extensions, unbalanced parentheses, unknown country
    codes, a trunk 0 after the code where 0 is that country's trunk prefix, fewer than 2 national digits and more
    than 15 digits.
  - `to_chars` and `to_text` write the canonical "+61412345678" without allocating. Also `country_code()`,
    `national_number()`, `is_e164_country_code`, and the `"+61412345678"_e164` literal, which is checked at compile
    time.
  - Region-specific validity (lengths per country, mobile against fixed line) is out of scope.
- `detail/e164_country_codes.hpp`: the 215 country calling codes, with each one's trunk-zero flag. It is generated by
  `scripts/generate_e164_country_codes.py` from the dated snapshot `scripts/data/e164/country_codes.txt`, taken from
  the Python `phonenumbers` 9.0.44 (libphonenumber metadata). CTest `generated.e164_country_codes_up_to_date`.
- `tests/fixtures/e164/parse.tsv`: 3,255 inputs parsed by `phonenumbers` 9.0.44, written by
  `scripts/generate_e164_fixtures.py` (CTest `generated.e164_fixtures_up_to_date`, skipped without that package).
  They cover every region's example numbers in six written forms, a sweep of codes 0 to 999 and the edge cases.
  `tests/phone_number_test.cpp` checks core against every row.

### Fixed

- `SNICHOLLS_TRY`, `SNICHOLLS_TRY_ASSIGN` and `SNICHOLLS_TRY_VOID` compile under Clang 23's `-Wpedantic`: Clang 23
  reports `__COUNTER__` as a C2y extension, so `__LINE__` names the temporary there.

## 0.21.0 - 2026-11-23

The numerical primitives of convex-optimisation solvers: sparse matrices and their factorisation, Krylov methods,
cones, proximal operators, equilibration, line searches, L-BFGS, root finding and the special functions of the
modelling atoms. The solvers that assemble them live in the optimisation library above core.

### Added

- `sparse/` (new area, `snicholls::sparse`):
  - `csc.hpp`: `csc_view` over the caller's storage and the fixed-capacity `csc_matrix`; `from_triplets` (any order,
    duplicates summed), `is_valid`; `spmv`, `spmv_transpose`, `spmv_symmetric_upper`; `transpose`,
    `symmetric_permute_upper` (with a value map for refactorising); `scale`, the column, row and symmetric norms;
    `to_dense`.
  - `ordering.hpp`: `amd` (approximate minimum degree on the quotient graph, with aggressive absorption and dense
    rows ordered last; within about 2% of exact minimum degree on the test matrices), `reverse_cuthill_mckee`,
    `is_permutation`, `inverse_permutation`, `permute`, `inverse_permute`.
  - `ldl.hpp`: the quasi-definite LDLᵀ without pivoting:
    - `etree` and `ldl_symbolic`, done once per pattern;
    - `ldl_numeric` and `ldl_refactor`, with expected pivot signs and static regularisation, as KKT systems need;
    - `ldl_solve` and `ldl_refine`;
    - `ldl_fixed`, which analyses and factorises in a constant expression.
- `linalg/krylov.hpp`: the `linear_operator` and `preconditioner` concepts, with adapters for CSC, symmetric CSC,
  dense and callable operators; `conjugate_gradient` (preconditioned, with Jacobi) and `minres`.
- `optim/` (new area, `snicholls::optim`):
  - `cones.hpp`: projections, dual projections and membership tests for:
    - the zero cone, the non-negative orthant and boxes;
    - the second-order and rotated second-order cones;
    - the PSD cone, in scaled `svec` form;
    - the exponential cone (Friberg) and the power cone (Hien);
    - the simplex and ℓ1 ball (Condat), the ℓ∞ ball and the capped simplex.

    Also the Nesterov-Todd scaling of the orthant and the second-order cone, and products of cones (`cone_kind`).
  - `prox.hpp`: proximal operators for the ℓ1, ℓ2, group-ℓ2, ℓ∞ and Huber norms, the squared norm, boxes and the
    orthant, the elastic net, negative entropy, the log barrier and separable quadratics; `moreau_envelope`,
    `prox_conjugate`.
  - `scaling.hpp`: `ruiz_equilibrate` (OSQP's modified Ruiz, with cost scaling) and `ruiz_equilibrate_rectangular`,
    with the unscaling helpers.
  - `line_search.hpp`: `backtracking_armijo` and `strong_wolfe`.
  - `lbfgs.hpp`: `lbfgs_history`, `two_loop` and `lbfgs_minimize`.
- `math/roots.hpp`: `bisect`, `brent`, `newton_safeguarded`, `bracket`, all `constexpr`.
- `math/special.hpp`: `lambert_w0` and `lambert_wm1`, `softplus`, `logistic`, `log_logistic`, `log_normcdf` (accurate
  to the far tail: finite down to about -1e154), `entr`, `rel_entr`, `kl_div`, `huber`, `xlogy`.
- `geometry/box.hpp`:
  - `box<T, D>`, an axis-aligned box over any arithmetic type and dimension;
  - conversions to and from corners (`from_xyxy`), corner and size (`from_xywh`), and YOLO's centre and size
    (`from_cxcywh`);
  - `volume`, `intersection`, `hull`, `contains`, `intersects`, `expand`, `translate`, `bounding`, and
    `squared_distance` to a point;
  - `iou`, `giou`, and greedy `non_max_suppression`;
  - `geo_box`: a latitude-longitude box that crosses the antimeridian, with `extend` the shorter way and
    equal-area `sample`.
- Benchmarks: `sparse/ldl` (symbolic, numeric and solve, AMD against natural order), `linalg/krylov` (CG against
  the same loop written by hand: equal within noise).

### Known issues

- MSVC (not a blocking leg): the `tracking/kalman` benchmark's bit-for-bit fairness check fails there (core and the
  hand-written loop differ in the last bits on MSVC), so its smoke run reports a failure. Every test passes on MSVC.

## 0.20.0 - 2026-11-23

Distances as plug-in values over any point type, a generic k-d tree and set metrics on them, and approximate nearest
neighbours.

### Added

- `metric/` (new area, `snicholls::metric`):
  - `concepts.hpp`: the contract. `point_traits` reads any point type: `std::array`, `std::vector`, `std::span`,
    C arrays, `fixed_vector`, or a type of the caller's by one specialisation. A metric is any value `m(a, b)`, and it
    declares what it offers (`reducible`, `decomposable`, `true_metric`), so search structures take any metric whose
    capabilities they need. `accumulate` and `accumulate_within` evaluate a decomposable metric with an early exit.
  - `minkowski.hpp`: `euclidean`, `manhattan`, `chebyshev`, `minkowski<P>`, `squared_euclidean`,
    `weighted_minkowski` / `weighted<P>(w)`.
  - `angular.hpp`: `dot`, `norm`, `cosine_similarity`, and `cosine_distance`, `angular`, `angle`, `inner_product`.
  - `binary.hpp`: `hamming` and `jaccard` over packed words, and `mismatches` over any sequence.
  - `geodesic.hpp`: `haversine`.
  - `statistical.hpp`: `mahalanobis` (`make_mahalanobis` factorises the covariance once), and `hellinger`,
    `squared_hellinger`, `kl_divergence` as metric values.
  - `string.hpp`: `levenshtein<MaxLength>`, allocation-free.
  - `sets.hpp`: `set_metric_solver` (OSPA and GOSPA) and `hausdorff`, over any ranges of any points under any metric.
- `containers/ann_forest.hpp`: `ann_forest<Point, D, Metric>`, approximate nearest neighbours by a forest of
  random-projection trees (the algorithm of Spotify's Annoy), generic over the metric:
  - hyperplane splits for the Minkowski metrics, splits through the origin for the angular ones, and bit splits for
    Hamming;
  - flat, index-linked storage that the caller owns, so an index can be written to a file and mapped back;
  - deterministic for a seed.
- `benchmarks/containers/ann_forest`: query time and recall against brute force.

### Changed

- `tracking/metrics.hpp` moved to `metric/sets.hpp`. `tracking::set_metric_solver<T, D, MaxT, MaxE>` is now
  `metric::set_metric_solver<T, MaxT, MaxE>`, taking any point ranges and a base metric (Euclidean by default), and
  `tracking::metric_error` is now `metric::set_metric_error`.
- `containers::kd_tree<Point, K, Metric>` takes the metric as a template parameter: any `decomposable` metric, Euclidean
  by default. Points are read through `metric::point_traits`; the `Traits` parameter and `kd_point_traits` are gone.
  `kd_neighbour::distance` is the metric's distance (it was `distance2`, the squared Euclidean distance), and
  `for_each_within` takes a radius (it took its square).
- `tracking::euclidean` and `euclidean_weighted` are `metric::euclidean` and `metric::weighted<2>`.

### Fixed

- MSVC: `tracking::predict` and `predict_measurement` are no longer ambiguous between their linear and extended
  overloads (the extended ones now exclude linear models outright, rather than relying on subsumption).

## 0.19.0 - 2026-11-23

The primitives of a C++ port of Stone Soup (target tracking and state estimation): fixed-size linear algebra,
geometry, assignment, resampling, and the tracking filters themselves, all `constexpr`, allocation-free and on
fixed-size values. The framework that composes them (tracks, detections, trackers) lives in its own library above core.

### Added

- `linalg/fixed.hpp`: `fixed_matrix<T, R, C>` and `fixed_vector<T, N>`, aggregates of one `std::array`, with arithmetic,
  blocks, `sandwich` (`A P Aᵀ`), Cholesky (`cholesky`, the triangular solves, `cholesky_log_det`, `spd_inverse`), LU
  (`solve`, `inverse`, `determinant`), `symmetric_eigen` (cyclic Jacobi) and `tria` (the square-root filters' factor).
- `geometry/` (new area, `snicholls::geometry`): `angle.hpp` (bearing and elevation wrapping, `angle_kinds`,
  angle-aware residuals and means, `radians` / `degrees`); `coordinates.hpp` (polar, spherical and the radar-face
  convention, rotations, `sensor_rotation`); `geodetic.hpp` (WGS 84, LLA, ECEF, `local_frame` for ENU and NED);
  `camera.hpp` (pinhole projection, pixel rays, ray-plane intersection, and `plane_fix`, a pixel's point on a plane
  with its covariance by the exact Jacobian); `alignment.hpp` (`align_2d`, Umeyama, and `align_3d`, Horn's quaternion,
  rigid or with scale, weighted).
- `combinatorics/assignment.hpp`: `linear_assignment` and `assignment_solver`, the optimal rectangular assignment by
  shortest augmenting paths (Crouse 2016), with forbidden pairs and maximisation.
- `containers/kd_tree.hpp`: `kd_tree<Point, K, Traits>`, built in place over the caller's points, with nearest,
  k-nearest, radius and box queries; iterative, no allocation.
- `stats/resample.hpp`: systematic, stratified, multinomial (sorted by exponential spacings, no sort) and residual
  resampling, `effective_sample_size`, `needs_resampling`, `log_sum_exp`, `normalise_log_weights`.
- `stats/ransac.hpp`: `ransac<S>` over the caller's model, with the adaptive iteration count `ransac_iterations`.
- `math/constexpr_math.hpp`: `chi_square_quantile`, the gate threshold.
- `tracking/` (new area, `snicholls::tracking`):
  - `gaussian.hpp`: `gaussian<T, N>`, Mahalanobis, log-likelihood, Hellinger, KL divergence, the χ² gate,
    `confidence_ellipse`;
  - `transition.hpp`: constant n-th derivative (random walk, constant velocity, constant acceleration), n-th
    derivative decay (Ornstein-Uhlenbeck, Singer), `singer_approximate`, `known_turn_rate`, `constant_turn`, and
    `combined<Ms...>`;
  - `measurement.hpp`: `linear_gaussian`, `bearing`, `bearing_range`, `elevation_bearing`, `elevation_bearing_range`,
    `bearing_range_rate`, with analytic Jacobians and compile-time component maps and angle kinds;
  - `kalman.hpp`: predict (linear, extended, with a control input, or from `F` and `Q` in hand), measurement
    prediction, update (standard or Joseph) with the innovation, gain, distance and log-likelihood, the information
    form, Fisher information and GDOP, the Rauch-Tung-Striebel step, `numerical_jacobian`, `alpha_beta_update`;
  - `unscented.hpp`: sigma and cubature points, `point_transform`, the unscented and cubature predict and measurement
    prediction;
  - `association.hpp`: PDA weights and update, `gate_volume`, JPDA marginals by exact enumeration;
  - `mixture.hpp`: `reduce_to_single`, `merge_pair`, `runnalls_cost`, `reduce_mixture` (Stone Soup's
    `GaussianMixtureReducer`);
  - `fusion.hpp`: covariance intersection, `optimal_omega` (bounded, trace or determinant), `fast_ci_weights`;
  - `discrete.hpp`: the HMM predict, measurement prediction, update and likelihood;
  - `metrics.hpp`: `set_metric_solver` with OSPA and GOSPA (its localisation, missed and false parts).
- Benchmarks: `linalg/fixed`, `stats/resample`, `combinatorics/assignment`, `tracking/kalman`.

### Known issues

- `tracking::update` runs at about 0.72 of a hand-written loop's speed on a 2-D constant-velocity target: its update
  record is copied through `result`. A form that writes into the caller's storage is planned with the batched device
  forms.

## 0.18.1 - 2026-11-23

The MSVC leg builds and passes again. Nothing changes on the other compilers.

### Fixed

- The hashers (`crc32`, `crc32c`, `crc64_xz`, `sha1`, every SHA-2 and SHA-3, Keccak, RIPEMD-160, BLAKE2 and BLAKE3) have
  the documented size on MSVC. Their two empty bases, the `update` and one-shot `hash` mixins, now form one chain:
  MSVC gives no size only to the first of several empty bases side by side. The interface is unchanged.
- `ml/delta_rule.hpp`, `ml/gla.hpp`, `ml/ssd.hpp`: no warning C4189 under `/W4 /WX` for the shape constants that only
  an `assert` reads (MSVC ignores `[[maybe_unused]]` there).
- The tests, demo and benchmarks that MSVC failed on the same grounds: `attention_layer_test` and
  `transformer_block_test`, `tensor_ops_test` and `stft_test` (doubles to floats said explicitly), `quant_k_demo` (float
  literals) and the `bpe_merges`, `token_trie` and `unigram` benchmarks (a local that shadowed another).
- `mlp_test` no longer stops MSVC's code generator (C1001), and the attention and block tests'
  `batch_is_each_sequence` no longer corrupt the heap at run time: their buffers are classes at namespace scope, not
  local classes reading the function's constants, which MSVC miscompiled.
- `fft_test`: the bound against the direct transform counts the reference's own rounding where `long double` is no
  wider than `double` (MSVC, Apple's ARM64).

### Known issues

- MSVC: `compile_json_schema` is wrong for a schema with an object inside an object. The compiler's constant evaluator
  loses the inner object, and with that worked around fails the conversion ("allocated storage not being
  deallocated"); not cheap to work around, so it is documented in `ml/json_schema.hpp` and its compile-time test does not
  run on MSVC. The run-time `json_schema_grammar` is right there.

## 0.18.0 - 2026-11-21

### Added

- `stats/uniform_int.hpp`: `uniform_int<T, D>`, a drop-in for `std::uniform_int_distribution<T>` whose algorithm is
  a template parameter instead of whatever the standard library ships. `draw::core` (the default) is
  `uniform_index`; `draw::libstdcxx` reproduces libstdc++'s distribution (GCC 11 and later, 64-bit targets) and
  `draw::libcxx` libc++'s, to the bit, on every platform. A program can now agree with another program's seeded
  choices (llama.cpp's HellaSwag selection, a benchmark subset picked on Linux) wherever it is built. Checked draw
  for draw against the real libraries: libc++ under Apple Clang, libstdc++ under GCC 13, GCC 15 and Clang 18; 27
  committed sequences of 10,000 draws over `mt19937`, `mt19937_64`, `minstd_rand`, `ranlux24_base` and `wyrand`
  are checked on every platform. `constexpr` over a `constexpr` generator. MSVC's algorithm is not reproduced.

## 0.17.0 - 2026-11-20

Inference, quantisation, tokenizers, signal processing, linear-time sequence mixers and hashes, each a `constexpr`
building block over spans:

- serving and encoder operations with llama.cpp's semantics, checked against llama.cpp and ggml at commit 39039aa
  (INFERENCE.md I12);
- every ggml weight format byte for byte, with the importance-matrix quantisation and ggml's dot products, codebooks
  and tables built at compile time; BitNet b1.58's quantisation, kernels and quantisation-aware training; the Hadamard
  rotation as a quantisation pre-step (INFERENCE.md I13 to I15, TRAINING.md T14);
- tokenizers from text to token ids and back, token for token with llama.cpp on its own vocabulary test vectors
  (INFERENCE.md I16);
- signal processing at compile time and at run time: transforms of any length, windows, the short-time Fourier
  transform, mel front ends (OpenAI Whisper's among them), cosine transforms, convolution, FIR and IIR filters,
  resampling and the analytic signal, each with its backward pass (SIGNAL.md);
- linear-time sequence mixers (Mamba-2, gated linear attention, RWKV-6 and 7, the gated delta rule) and hybrid stacks
  (TRAINING.md T15);
- every hash that can be `constexpr` (SHA-1, SHA-2, SHA-3 and SHAKE, Keccak-256, RIPEMD-160, BLAKE2, BLAKE3, CRCs),
  HMAC, HKDF, PBKDF2 and scrypt, checked against their standards' vectors and an independent implementation.

Every new header is experimental.

### Added

- **Activations and gated units:** ELU, leaky ReLU, hard sigmoid, hard swish, quick GELU, xIELU, step and sign with
  their derivatives (`ml/activations.hpp`); `ml/glu.hpp`: ReGLU, GEGLU (tanh, erf, quick), SwiGLU, gpt-oss's clamped
  SwiGLU and SwiGLU with a clamp, per element, over rows and in ggml's split form, with backward. `mlp_kind` gains
  `gelu_quick` and the gated kinds (`gated(k)`, `mlp_glu`, `mlp_glu_backward`), run by the MLP, the mixture of experts
  and the blocks; SwiGLU keeps its bits. `transformer_config::glu_alpha` and `glu_limit`, one group whose defaults change
  no preset.
- **Norms:** `group_norm` (ggml's channel split, `group_channels`) and `l2_norm`, forward and backward (`ml/norm.hpp`).
- **Attention:** `ml/alibi.hpp` (slopes as ggml computes them, a compile-time table, `attend_alibi` and its backward);
  `ml/rope_modes.hpp` (ggml's NORM / NEOX names for core's layouts, M-RoPE and interleaved M-RoPE sections, vision RoPE,
  LongRoPE factors and attention factor, `rope_shift`); `ml/kv_cells.hpp` (positions and sequences per slot,
  `seq_rm`, `seq_cp`, `seq_keep`, `seq_add`, `seq_div`, the K-shift `kv_shift_keys`, `attend_cells` with a window and
  ALiBi); `ml/kv_cache_quant.hpp` (Q8_0, Q4_0 and MXFP4 key and value rows, `attend_quantized`, the quantised K-shift).
- **Vision and audio encoders:** `ml/conv.hpp` (im2col / col2im and convolution in one to three dimensions with stride,
  padding, dilation and groups, transposed convolution, forward and backward); `ml/spatial.hpp` (pooling with
  backward, nearest, bilinear and bicubic upscaling, pad, reflect pad, roll, SAM's windows and relative-position bias);
  `ml/tensor_ops.hpp` (timestep embedding, arange, cumsum, argsort, top-k mask, triangular fill and solve).
- **Sampling:** `ml/samplers.hpp`: llama.cpp's candidate arrays and its samplers (greedy, dist, temperature, top-k,
  top-p, min-p, penalties, locally typical, dynamic temperature, XTC, top-n-sigma, mirostat v1 and v2, DRY, logit
  bias), every draw from `stats::wyrand`; `sampler_chain<S...>` at compile time and a run-time chain over a variant.
- **Constrained decoding:** `ml/grammar.hpp` (GBNF parsed at run time or compiled by `compile_grammar<"...">()` into
  fixed tables, the pushdown matcher, the token mask and bit mask with partial UTF-8 across tokens);
  `ml/json_schema.hpp` (a practical subset of JSON schema to GBNF, rule for rule as llama.cpp's converter).
- **Embeddings, rerankers, steering:** `ml/pooling.hpp` (mean, CLS, last, the RANK head); `ml/control_vector.hpp`.
- **Speculative decoding:** `ml/speculative.hpp` (n-gram prompt lookup, greedy verification, the rejection rule that
  preserves the target distribution, token trees with their mask, drafts from MTP heads).
- **ggml's type ids and block traits** (`ml/quantize.hpp`): `ggml_type` (the ids a GGUF file stores),
  `ggml_type_traits(id)` and `ggml_row_bytes` (name, block size and bytes of every type, at compile time), the
  `quantized_block` concept and `block_traits<B>` (elements, bytes, name, bits per weight, the activation block).
  Every block has `type`, `elements` and `dot_block`; `quantize_row(x, importance, blocks)` is ggml's
  `quantize_<type>` for one row (an empty importance row is the reference, a non-empty one the importance-matrix
  search), `dequantize_row` and `dot` its counterparts; `quantize(x, importance, blocks)` takes any rows.
- **The 32-element formats and the small ones** (`ml/quantize.hpp`): Q4_1, Q5_0, Q5_1 and Q8_1, the
  importance-weighted Q4_0 to Q5_1, NVFP4 (ggml's 64-element block of four UE4M3-scaled groups of 16), Q1_0, Q2_0,
  F8_E4M3 rows, and Q8_K (the super-block formats' activations), with their dot products; ggml's
  `make_qx_quants`, `make_qkx2_quants` / `make_qkx3_quants` and `make_qp_quants` scale searches, shared by the
  headers below.
- **K-quants** (`ml/quant_k.hpp`): Q2_K, Q3_K, Q4_K, Q5_K and Q6_K, reference and importance-weighted
  quantisation, dequantisation, and the dot products with Q8_K in ggml's eight-lane order.
- **The IQ family** (`ml/quant_iq.hpp`, `ml/quant_iq_grids.hpp`): IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
  IQ3_S, IQ4_NL and IQ4_XS: ggml's importance-weighted quantisers, dequantisation and the dot products with Q8_K
  (IQ4_NL with Q8_0); the lattice grids, sign table and non-linear values built at compile time from ggml's compact
  index lists and hash-checked against ggml-common.h; the neighbour search computed on demand in ggml's order.
- **Ternary formats** (`ml/quant_ternary.hpp`): TQ1_0 and TQ2_0 with their dot products with Q8_K.
- **BitNet b1.58** (`ml/bitnet.hpp`): absmean ternary weights, per-token absmax activations (and a b-bit form),
  fake-quantised forwards, the straight-through estimator (identity and clipped) with its explicit backward,
  `ternary_dot`, `bitlinear` and `bitlinear_normed` (BitNet's SubLN placement). `ml/bitnet_kernels.hpp`:
  bitnet.cpp's I2_S (x86 and ARM blocks) and the TL1 / TL2 lookup-table layouts byte for byte (BitNet 0b341e5),
  with their tables built at compile time and reference GEMVs equal to the ternary product.
- **Hadamard rotation** (`ml/hadamard.hpp`): the fast Walsh-Hadamard transform, its orthonormal and block-diagonal
  forms bit for bit as ggml's CPU `GGML_HINT_SRC0_IS_HADAMARD` product, the randomised rotation of QuaRot and
  SpinQuant (`hadamard_signs`, `random_hadamard`, `random_hadamard_inverse`), folding into weights (`rotate_rows`),
  and the Sylvester matrix (`hadamard_entry`, `hadamard_matrix`, llama.cpp's KV-cache rotation bit for bit).
- **Fixtures and generators**: `scripts/generate_quant_formats_fixture.cpp`, `generate_quant_iq_fixture.cpp`,
  `generate_quant_ternary_fixture.cpp`, `generate_bitnet_i2s_fixture.cpp`, `generate_bitnet_lut_fixture.py`,
  `generate_hadamard_fixture.cpp` and `scripts/ggml_ref_stubs.c` (what ggml's quantisation files need from the rest
  of ggml), with the shared input rows `tests/ml/quant_rows.hpp`; outputs are hashed, so the fixtures stay small.
- **Unicode for tokenizers** (`ml/unicode.hpp`): strict UTF-8 `decode_utf8` / `encode_utf8`, `is_valid_utf8`,
  `replace_invalid_utf8`; `category` (every general category of Unicode 16.0) with `is_letter`, `is_mark`,
  `is_number`, `is_punctuation`, `is_symbol`, `is_separator`, `is_other` and GPT-4o's `is_uppercase_class` /
  `is_lowercase_class`; `is_whitespace` (White_Space); `to_lower`; `decompose` (full canonical decomposition, Hangul
  included) and `combining_class`. The tables (`detail/unicode_tables.hpp`) are generated by
  `scripts/generate_unicode_tables.py` from the committed extract `scripts/data/ucd-16.0.0.txt` of UnicodeData.txt,
  cross-checked against llama.cpp's tables; the CTest `generated.unicode_tables_up_to_date` fails if they drift.
- **Pre-tokenisers** (`ml/pretokenize.hpp`): GPT-2's, Llama 3's, Qwen 2's and 3.5's, GPT-4o's (o200k) and DeepSeek
  V3's split patterns, and the sequences of DeepSeek LLM, DeepSeek Coder, Falcon, StarCoder and Gemma 4, as
  hand-written `constexpr` matchers over categories with no regex engine; `split_isolated`, `split_sequence`,
  `pretokenize(kind, text, emit)`, `pretokenizer_for(gguf name)`, and `split_added_tokens` (leftmost-longest).
  Checked against Python's `regex` module running the original expressions (`scripts/generate_pretokenize_fixture.py`).
- **The vocabulary as a trie** (`ml/token_trie.hpp`): the ids sorted by piece, built by one sort
  (`build_token_index`, with a filter; `static_token_trie<N>` at compile time) and walked a byte at a time
  (`cursor`, `advance`, `at`, `find`, `longest_prefix`); `token_kind`, numbered as GGUF stores it.
- **Merge-list BPE** (`ml/bpe_merges.hpp`): `merge_encode`, merging by any priority over pairs (a merge list's rank,
  or SentencePiece's score) with byte fallback, in O(n log n); `merge_table`, `build_merge_index`, `split_merge`;
  GPT-2's `byte_to_unicode` / `unicode_to_byte` computed by the compiler, `byte_level_encode` / `byte_level_decode`.
- **SentencePiece BPE** (`ml/sentencepiece.hpp`): `sentencepiece_escape` (the dummy prefix),
  `sentencepiece_bpe_encode` (merges by score), `byte_fallback` / `make_byte_fallback` (`<0xNN>`), and
  `sentencepiece_decode`, shared with Unigram.
- **Unigram** (`ml/unigram.hpp`): `precompiled_charsmap`, SentencePiece's normalisation rules read in place from the
  blob GGUF and `tokenizer.json` carry; `unigram_normalize` (charsmap, user-defined pieces, the whitespace rules);
  `unigram_encode`, Viterbi over the vocabulary's log-probabilities with one unknown per run.
- **WordPiece** (`ml/wordpiece.hpp`): BERT's basic tokenisation (Hugging Face's rules: nonspacing marks stripped,
  `\p{C}` dropped, punctuation and CJK split off, U+0130's full lowercase) and greedy longest match, in Hugging
  Face's ("##") or GGUF's ("▁") spelling; `wordpiece_decode`.
- **RWKV** (`ml/rwkv_tokenizer.hpp`): `rwkv_encode` (greedy longest match) and `rwkv_unescape`.
- **The pipeline** (`ml/tokenizer.hpp`): `tokenize` and `detokenize` over `tokenizer_vocab`, the non-owning view a
  GGUF or `tokenizer.json` loader fills (pieces, scores, kinds, tries, merges, pre-tokenizer, flags, charsmap,
  byte fallback), for SentencePiece BPE, BPE (byte-level and Gemma 4's), Unigram, WordPiece and RWKV, with
  `tokenizer_scratch_need` sizing the caller's scratch.
- **Fixtures from llama.cpp**: `scripts/generate_tokenizer_fixtures.cpp` links llama.cpp and writes, for sixteen of
  its test vocabularies (Llama, Phi-3, GPT-2, Llama 3, Qwen 2, Qwen 3.5, DeepSeek LLM and Coder, Falcon,
  StarCoder, Refact, Command R, MPT, Gemma 4, BGE, nomic-embed), llama.cpp's tokens for its test strings and edge
  cases and the part of each vocabulary they reach (`tests/fixtures/ml/tokenizers/`). Core agrees on every one of
  llama.cpp's test strings; the differences recorded are invalid UTF-8 (SentencePiece's lead-byte cut, an encoded
  surrogate), Phi-3's "</s>" (which llama.cpp re-marks as a control token) and BERT's Hangul (Hugging Face's jamo).
- Benchmarks against the hand-written equivalents: `unicode`, `token_trie`, `pretokenize`, `bpe_merges`, `unigram`.
- **`signal/`, a new area (`snicholls::signal`, SIGNAL.md):**
  - `signal/complex.hpp`: `complex<T>`, trivially copyable and structural, every operation `constexpr`; `twiddle<T>(k, n)`
    reduced to the first octant in integers, so quarter turns are exact.
  - `signal/fft.hpp`: complex transforms of every length (Stockham radix 4 / 2 and odd primes to 31, Bluestein for the
    rest), forward and inverse with numpy's `norm` (`backward`, `forward`, `ortho`) and `none`; `fft_plan` over caller
    memory and `static_fft_plan<T, N>` built by a `consteval` constructor (with the bit-reversal table and an in-place
    radix-2 transform for a power of two); `fft(std::array)` / `ifft` on a plan the compiler builds; `rfft` / `irfft`
    with `rfft_plan` and `static_rfft_plan`; `fft_rows`, `fft2`, `fftn`; the direct `dft` as the reference; the
    backward passes `fft_backward`, `ifft_backward`, `rfft_backward`, `irfft_backward`, `fftn_backward`.
  - `signal/window.hpp`: rectangular, Hann, Hamming, Blackman, Blackman-Harris, Kaiser, Gaussian and Tukey windows,
    periodic or symmetric, as values, filled spans and `make_window` tables; `is_cola`, `is_nola`.
  - `signal/stft.hpp`: `stft` / `istft` with `torch.stft`'s options (centre padding by reflection or zeros, hop,
    normalised; one- and two-sided), `stft_frames`, `istft_length`, `spectrogram` (magnitude or power), `power`,
    `magnitude`, and the backward passes `stft_backward`, `istft_backward`, `power_backward`, `magnitude_backward`.
  - `signal/mel.hpp`: `hz_to_mel` / `mel_to_hz` (HTK, Slaney), `mel_filterbank` / `make_mel_filterbank`
    (`librosa.filters.mel`, Slaney area normalisation), `mel_spectrogram` and `mel_backward`, `log_compress` with
    `decibels` (librosa's `power_to_db`) and `whisper_compression`, and `log_compress_backward`; Whisper's front end,
    `whisper_log_mel` (80 or 128 mels, 3,000 frames per 30-second chunk) and `whisper_log_mel_backward`, with
    `whisper_window` and `whisper_mel_filters` as compile-time tables; `mfcc`.
  - `signal/dct.hpp`: `dct2`, `dct3`, `dct4`, `dst2`, `dst3`, `dst4` through the FFT, scipy's definitions,
    `dct_norm::ortho`; `dct2_backward`.
  - `signal/convolve.hpp`: `convolve` / `correlate` (direct) and `fft_convolve` / `fft_correlate` in scipy's `full`,
    `same` and `valid` modes; `overlap_add`, `overlap_save`.
  - `signal/fir.hpp`: `fir_design` / `make_fir` (scipy's `firwin`: low-, high-, band-pass, band-stop, any window),
    `fir_response`, `fir_filter`, `sinc`.
  - `signal/iir.hpp`: `biquad`, `biquad_state`, `rbj_biquad` (the Audio EQ Cookbook's eight filters), `butterworth` /
    `make_butterworth` as second-order sections (low-, high-, band-pass, band-stop), `sos_response`, `sosfilt`.
  - `signal/resample.hpp`: `resample_poly` (scipy's, Kaiser 5 windowed sinc), `resample_kernel`,
    `polyphase_resampler<T, Up, Down>` with its kernel built by the compiler.
  - `signal/hilbert.hpp`: `analytic_signal` (scipy's `hilbert`), `hilbert_transform`, `envelope`,
    `analytic_signal_backward`.
- `math::log10` and `math::bessel_i0` (`math/constexpr_math.hpp`).
- Reference fixtures from numpy 2.0.2, scipy 1.13.1 and librosa 0.11.0 (`tests/fixtures/signal/`,
  `scripts/generate_signal_fixture.py`); benchmarks `signal/fft_benchmark` and `signal/convolve_benchmark`.
- **Linear-time sequence mixers** (TRAINING.md T15), each with a forward pass over a batch of sequences, its backward
  pass for training, and a single step for decoding with a fixed-size state, every op on core's backend (T9) and
  checked against llama.cpp's CPU reference at commit 39039aa:
  - `ml/recurrence.hpp`: `recurrence`, a step and its backward pass, and the driver that gives every mixer its sequence
    forward with checkpoints at chunk starts (`recurrence_forward`), backpropagation through time recomputing each
    chunk from its checkpoint (`recurrence_backward`, memory `n / chunk + chunk` states), and decoding;
    `recurrence_checkpoints`, `recurrence_backward_work`.
  - `ml/short_conv.hpp`: Mamba's short causal depthwise convolution (`GGML_OP_SSM_CONV`, to the bit), its state carried
    between pieces of a sequence and into decoding, its backward pass (taps, bias, inputs, initial state).
  - `ml/ssd.hpp`: Mamba-2's selective state space, the scan (`GGML_OP_SSM_SCAN`'s scalar-A path) and the chunked SSD
    form (quadratic within a chunk, the state passed between chunks), equal within rounding; the backward pass from
    either form's checkpoints; `ssd_step` for decoding.
  - `ml/gla.hpp`: gated linear attention with per-channel log-gates (`GGML_OP_GATED_LINEAR_ATTN`, to the bit), recurrent
    and chunked, its backward pass and step.
  - `ml/rwkv.hpp`: token shift (forward, backward, step); RWKV-6's WKV with its bonus and RWKV-7's generalised delta rule
    (`GGML_OP_RWKV_WKV6` and `_WKV7`, to the bit), their backward passes and steps.
  - `ml/delta_rule.hpp`: the gated delta rule (`GGML_OP_GATED_DELTA_NET`, a gate per head as Qwen3-Next or per key
    channel as Kimi), recurrent and chunked through the WY / UT representation with the backend's unit lower-triangular
    `triangular_solve`, its backward pass and step; `l2_normalise_rows` and its backward pass.
  - `ml/mixer_layer.hpp`: Mamba-2's layer (projection, convolution, `softplus` steps, SSD, the `D` skip, the SiLU gate,
    the grouped RMS norm) and the gated delta rule's (Qwen3-Next's: convolution, L2-normalised queries and keys, `β`
    and the gate, the gated per-head norm), batched with their backward passes and one token at a time; their buffers'
    sizes and layouts (`mixer_parameter_count`, `mixer_activation_values`, `mixer_gradient_work`, `mixer_state_values`,
    `mixer_weights_in`, `mixer_activations_in`, `mixer_gradients_in`); `recurrent_cache`, `hybrid_cache`,
    `hybrid_attention_index`, `hybrid_mixer_index`.
  - `ml/composed_block.hpp`: a mixer as the composed block's attention part, so hybrid stacks (Qwen3-Next's three
    gated-delta-rule layers then attention, Jamba's one attention layer in eight) train through `block_forward_sequence`
    and `block_backward` and decode through `block_forward` with a hybrid cache.
  - `ml/transformer_config.hpp`: the mixer fields as one group with neutral defaults (`mixer`, `mixer_heads`,
    `mixer_head_dim`, `mixer_state`, `mixer_groups`, `conv_width`, `mixer_chunk`, `hybrid_period`,
    `hybrid_attention_offset`), `mixer_kind`, `valid_mixer`, `mixer_state_size`, `layer_is_attention`, `mixer_scale_v`,
    and the presets `tiny_mamba2` and `tiny_gated_deltanet`.
  - Benchmarks of every recurrence against loops by hand (`benchmarks/ml/ssd_benchmark.cpp`, `gla_benchmark.cpp`,
    `rwkv_benchmark.cpp`, `delta_rule_benchmark.cpp`, `short_conv_benchmark.cpp`), each pair checked to the bit.
- `hash/digest.hpp`: `digest<N>`, the value every hash returns (N bytes, structural, trivially copyable, `==` and
  `<=>`, `hex()` without allocating, `from_hex`, `first<M>()`, printable); `hash_input`, any one-byte sequence under
  core's string rules or a digest; `hash_function`, the interface `hmac` and the KDFs are written against; and
  `md_hash<Policy>`, the Merkle-Damgard engine behind the next three.
- `hash/sha1.hpp`: `sha1`, public (it was `detail/sha1.hpp`, behind `uuid`), documented as broken for collisions.
- `hash/sha2.hpp`: `sha224`, `sha256`, `sha384`, `sha512`, `sha512_224`, `sha512_256` (FIPS 180-4).
- `hash/sha3.hpp`: `sha3_224` ... `sha3_512`, `shake128` / `shake256` (squeezed in any pieces), Ethereum's
  `keccak256` (padding `0x01`), all on one `keccak_f1600`, which is public.
- `hash/ripemd160.hpp`: `ripemd160`, for Bitcoin's `hash160`.
- `hash/blake2.hpp`: `blake2b<N>` and `blake2s<N>` (RFC 7693), keyed or not, any output length.
- `hash/blake3.hpp`: `blake3`: hash, keyed hash, key derivation (`derive_key`, `key_derivation`) and extendable
  output from any offset, the tree mode on one thread.
- `hash/crc.hpp`: `crc32` (zlib's), `crc32c` (Castagnoli), `crc64_xz`, slicing-by-8 tables built by the compiler,
  `resume(crc)` for zlib's running CRC.
- `hash/hmac.hpp`: `hmac<H>` over any hash function (RFC 2104), with `verify` in constant time.
- `hash/kdf.hpp`: `hkdf_extract`, `hkdf_expand`, `hkdf` (RFC 5869) and `pbkdf2_hmac` (RFC 8018), into the caller's
  span or as a `digest<L>`, failing with `result<void, kdf_error>`.
- `hash/scrypt.hpp`: `scrypt` (RFC 7914) in working memory the caller provides (`scrypt_work_words`), wiped before
  it returns.
- `hash/secure.hpp`: `secure_wipe`, which the optimiser may not remove, and `constant_time_equal`.
- Tests against every published vector at hand: NIST's byte-oriented SHA-1, SHA-2, SHA-3 short-message and Monte
  Carlo vectors and SHAKE Monte Carlo vectors (`tests/fixtures/hash/nist/`, unmodified), RFC 4231, 2202, 5869,
  6070, 7693 and 7914, BLAKE3's official `test_vectors.json`; Python's hashlib, hmac and zlib, PyCryptodome, the
  `blake3` package and crcmod at every block boundary and on random lengths to 10,000
  (`scripts/generate_hash_fixtures.py`, checked by the CTest `generated.hash_fixtures_up_to_date`); every split of
  an input; digests computed at compile time.
- Benchmarks of every algorithm against a hand-written loop, with OpenSSL's EVP beside them when it is installed
  (informational; `SNICHOLLS_CORE_BENCH_OPENSSL`).

### Changed

- `quant_block` (what `quantized_weights` in `ml/linear.hpp` takes) is now any 32-element `quantized_block` paired
  with Q8_0 activations, so Q5_0 and IQ4_NL weights work there too. The per-block `detail` functions became the
  public `quantize_row` / `dequantize_row`.
- `ml/quantize.hpp` gives ggml's x86 result where ggml converts a float out of an integer's range (the inverse scale
  of a block of subnormals; an MXFP4 amax below 2^-125), so those blocks are byte-identical too.
- `secret<std::string>` wipes its string with `secure_wipe`; `make_uuid_v5` hashes with the public `sha1`.

### Removed

- `detail/sha1.hpp` (internal): its one user, `uuid`, uses `hash/sha1.hpp`.

### Notes

- llama.cpp's `seq_div` stores its K-shift with the opposite sign of `seq_add`'s; core's moves keys to their new
  positions (`ml/kv_cells.hpp`, Known issues; recorded in `erratum/llama.cpp.md`).

## 0.16.0 - 2026-11-19

Training primitives for mixture-of-experts models, DeepSeek-V3's attention and block, joint embedding predictive
architectures and post-training, each a reference implementation on core's backend (TRAINING.md T9) that a device
library can overload and is checked against; bfloat16 pseudo-gradients for DiLoCo; and GCC 15 in the local gate.
Every new header is experimental.

### Added

- **Mixture of experts for training** (TRAINING.md T10), every step a backend call over rows (T9) whose reductions run
  in a stated order, so a device library's overloads can match core's reference and the combine is deterministic:
  - `ml/moe.hpp`: `moe_route_rows` and its backward (top-K over the router logits with a selection-only bias; scoring
    by `moe_scoring::softmax_top_k` as Mixtral, `softmax` as Switch and OLMoE, or `sigmoid` normalised and scaled as
    DeepSeek-V3; ties to the lower expert; `moe_gate` row by row to the bit); `moe_count_rows`, `moe_offsets` and
    `moe_permutation` (the unique stable order by expert, row and slot, and its inverse); `moe_gather_rows`,
    `moe_combine_rows` and their backward passes; `grouped_weights`, `grouped_linear` and `grouped_linear_backward`
    (each expert's segment times its own matrix); `moe_experts_forward` / `moe_experts_backward` (the experts' GELU,
    ReLU² or SwiGLU MLPs over the permuted rows, the dense MLP's activation steps); shared experts as one dense MLP
    (`moe_shared_config`); DeepSeek-V3's bias rule `moe_update_bias` (the sign decided in integers), the auxiliary
    balance loss `moe_balance_loss` (batch-wise or sequence-wise) and ST-MoE's router z-loss `moe_z_loss`, with
    their gradients and a denominator for a worker holding part of a batch; `moe_load<E>`, load statistics that merge
    across workers; and the layer, `moe_forward` / `moe_backward`, with `moe_weights`, `moe_activations`,
    `moe_gradients` sized by `moe_parameter_count`, `moe_activation_values`, `moe_activation_indices`,
    `moe_gradient_work` and laid out by `moe_weights_in`, `moe_activations_in`, `moe_gradients_in`.
  - `ml/moe_block.hpp`: the batched `block_forward_sequence` and `block_backward` for a block whose MLP is a mixture of
    experts (`moe_block_weights`, `moe_block_activations`, `moe_block_gradients`), returning the auxiliary losses;
    with one expert it is the dense block to the bit.
  - `ml/expert_parallel.hpp`, expert parallelism's arithmetic: contiguous placement (`experts_per_rank`,
    `first_expert`, `expert_rank`), `moe_send_offsets`, `moe_receive_offsets`, `moe_receive_layout`,
    `moe_permute_rows` / `moe_unpermute_rows`, and `moe_all_to_all`, a reference all-to-all over in-process ranks
    that fixes the order of every received row. One, two and four ranks give the single-process layer's outputs,
    input gradients and expert gradients to the bit.
  - `transformer_config`'s expert fields (`experts`, `top_k`, `shared_experts`, `expert_d_ff`, `scoring`,
    `route_scale`, `bias_update_rate`, `balance_loss_weight`, `z_loss_weight`, read through `route_scale_v` and the
    other readers), `moe()`, `valid()` extended; every existing preset is unchanged. New presets: `tiny_moe` and
    `olmoe_1b_7b`.
  - `ml::to_bfloat16_rows` and `ml::to_float_rows` (`ml/minifloat.hpp`): rows converted on the backend, for a
    payload sent in half the bytes.

- **Joint embedding predictive architectures** (TRAINING.md T11): every primitive to train I-JEPA, V-JEPA / V-JEPA 2 and
  LLM-JEPA on core's reference backend, each a backend call a device library can overload.
  - Attention masks: `ml::attention_mask` (`causal`, `bidirectional`, `block_causal`) and `ml::attention_keys`
    (`ml/attention.hpp`); `transformer_config::mask` and `mask_block`, after the existing fields with defaults that
    change no preset, and the preset `ml::vit_base`; `attention_activations::lengths`, a key-padding mask per
    sequence; a rope source with `sequence(s)` gives each sequence of a batch its own positions; `self_attention_head`
    and its backward take a mask and a block.
  - `ml/patch.hpp`: `patch_grid`, `patchify_rows` / `unpatchify_rows` for images, video tubelets and spectrograms;
    2-D and 3-D sine-cosine position embeddings (functions and `constexpr` tables); `axial_rope_table`;
    `gathered_rope`.
  - `ml/masking.hpp`: I-JEPA's multi-block masks, V-JEPA's tubes (`vjepa_short_range`, `vjepa_long_range`), random
    masks, deterministic from (seed, step, sample) through `stats::wyrand` streams; `common_count` and
    `collate_indices` (truncation, or padding with lengths).
  - `ml/gather.hpp`: `gather_rows`, `scatter_add_rows` (fixed order), `scatter_rows`, `concat_rows`, `slice_rows`
    and its backward, over a batch of sequences.
  - `ml/jepa.hpp`: `jepa_predictor_config` with `block_parameter_count` and `jepa_predictor_parameters`, the preset
    `ijepa_vit_h14_predictor`; `jepa_predictor_input_rows` and its backward; `jepa_target_norm_rows`;
    `jepa_loss_rows` (L2, L1, smooth L1, cosine) with gradients in both arguments and padding; `ema_rows`,
    `ema_segments` and `ema_momentum` (linear, cosine).
  - `ml/collapse.hpp`: `embedding_moments` (mergeable mean, co-moment, standard deviation, covariance, effective
    rank); VICReg's variance and covariance terms with gradients; LeJEPA's SIGReg (`sigreg_quadrature`,
    `sigreg_directions`, `sigreg_moments_rows`, `sigreg_value`, `sigreg_backward_rows`, `sigreg_rows`), its sums
    merging across workers.
  - `ml/probe.hpp`: `mean_pool_rows` and V-JEPA's attentive probe, forward and backward.

- **Latent attention, multi-token prediction and long context**, DeepSeek-V3's attention side as references (TRAINING.md
  T12):
  - `ml/latent_attention.hpp`: multi-head latent attention (DeepSeek-V2 and V3), queries and keys/values from RMS-normed
    low-rank latents with decoupled RoPE, in DeepSeek-V3's weight layout. `ml::latent_attention_forward_sequence` and
    `ml::latent_attention_backward` over a batch of sequences through a `linalg` backend, their non-product steps
    backend calls; `ml::latent_kv_cache_view` / `ml::latent_kv_cache` holding only `[c^KV; k^R]`;
    `ml::latent_attention_forward`, the absorbed decode, equal to the training form within rounding;
    `ml::kv_cache_elements_per_token` and `ml::kv_cache_elements` as constant expressions; `ml::latent_attention_scale`.
  - `ml/latent_block.hpp`: `ml::latent_block_weights` and overloads of `block_forward`, `block_forward_sequence` and
    `block_backward` for a block whose attention is MLA.
  - `ml/multi_token_prediction.hpp`: DeepSeek-V3's MTP modules: `ml::mtp_combine_rows` and its backward pass,
    `ml::mtp_forward_sequence`, `ml::mtp_backward`, `ml::mtp_loss_sequence` through the shared head, `ml::mtp_input_ids`.
  - `ml/attention_sink.hpp`: `ml::attend_with_sink` and its backward pass (gpt-oss's learnable sink logit, keys and
    values of different widths), `ml::attention_sink_weight`.
  - `ml/sparse_attention.hpp`: `ml::attend_selected` and its backward pass; DeepSeek Sparse Attention's lightning
    indexer, `ml::indexer_scores` and its backward pass, `ml::select_top_k`, `ml::indexer_kl_loss`.
  - `ml/rope.hpp`: long-context rescaling, `ml::rope_scaling` (position interpolation, NTK-aware, YaRN as its paper and
    as its code and DeepSeek-V3 compute it), `ml::rope_scaled_frequency`, `ml::yarn_ramp`, `ml::yarn_correction_dim`,
    `ml::yarn_attention_factor`, and `rope_angles` / `rope_table` overloads taking a rescaling.
  - `ml::transformer_config`: one group of fields for MLA, RoPE rescaling, sinks, sparse selection and MTP, every default
    leaving a model unchanged (`ml::valid_long_context`); presets `ml::deepseek_v3` and `ml::tiny_mla`; readers
    `rope_factor_v`, `mtp_loss_weight_v`, `rope_scaling_v`, `yarn_attention_factor_v`.
  - `ml::lm_head_loss_sequence` takes a `weight` and a `denominator` (defaults: the mean, to the bit), for a loss that
    is a part of a larger one.
  - `ml/composed_block.hpp`: `ml::composed_block_weights`, `composed_block_activations` and `composed_block_gradients`,
    one pre-norm block whose attention (standard or latent) and MLP (dense or a mixture of experts) are chosen by their
    types, with batched `block_forward_sequence` (returning `moe_losses`, the sequences the balance loss's groups),
    `block_backward` and decoding `block_forward`. DeepSeek-V3's block as `ml::latent_moe_block_weights`,
    `_activations` and `_gradients`, sized by `latent_moe_block_parameter_count`, `_activation_values`,
    `_activation_indices` and `_gradient_work`, laid out by `latent_moe_block_weights_in`, `_activations_in` and
    `_gradients_in`. With one expert of weight 1 it is the latent block to the bit; `deepseek_v3` with V3's 61 blocks
    and vocabulary gives the paper's 671B parameters and 37B active (`static_assert`s).
  - `ml/latent_attention.hpp`: `ml::latent_attention_parameter_count`, `latent_attention_activation_values`,
    `latent_attention_gradient_work` and the layouts `latent_attention_weights_in`, `_activations_in`,
    `_gradients_in`.
  - DeepSeek-V3's node-limited routing: `transformer_config::expert_groups` and `group_top_k` (0 and 0 by default, so
    no other preset changes; `deepseek_v3` now 8 groups, 4 kept), honoured by `ml::moe_route_rows` and everything
    above it; one group, or every group kept, is the plain choice to the bit.
  - `ml::mlp_forward` overload for `moe_weights`: the mixture of experts for one token, for decoding.
  - `ml::mtp_forward_sequence` returns its block's auxiliary losses when the block is a mixture of experts
    (`moe_block_weights`, `latent_moe_block_weights`); `ml::mtp_backward` includes their gradients.

- **Post-training** (TRAINING.md T13): every objective a function of per-token log-probabilities, each batch a
  backend call over rows (T9), masks and rollouts plain data, losses a parameter struct and an overload set.
  - `ml/logprobs.hpp`: `token_logprob` (`-cross_entropy` to the bit), `token_logprob_with_gradient`,
    `token_entropy`, `token_logprobs_rows` and its fused backward (log-probability and entropy gradients, the logits
    their own buffer), `sequence_logprobs` / `sequence_logprobs_backward` (masked sum or mean over the response).
  - `ml/preference.hpp`: `preference_loss` for `dpo`, `ipo`, `simpo` and `orpo`, each with its gradient and implicit
    rewards; `preference_loss_rows`; `preference_metrics` (loss, rewards, margin, accuracy), mergeable.
  - `ml/reward_model.hpp`: the Bradley-Terry loss (`bradley_terry{margin}`), a scalar value head and its backward,
    `last_response_positions` (the index list `gather_rows` reads).
  - `ml/rl.hpp`: GRPO's `group_advantages` (or Dr. GRPO's centring), `expand_rows`, the k3 KL estimator, the clipped
    objective with DAPO's asymmetric clip and an entropy bonus, `policy_loss_rows` with the aggregation stated
    (`sequence_mean` GRPO, `token_mean` DAPO, `constant` Dr. GRPO), `policy_loss_metrics`; PPO's `gae_rows`,
    `value_loss_rows`, `masked_whiten`; `rollout_view`.
  - `ml/distill.hpp`: forward and reverse KL at a temperature with the student's gradient (`distill_loss`,
    `distill_rows`), and the top-k teacher form (`teacher_topk`, `distill_loss_topk`, `distill_topk_rows`).
  - `ml/nf4.hpp`: QLoRA's NormalFloat4 with double-quantised scales (E4M3 in groups of 256 after the mean),
    `nf4_quantize` / `nf4_dequantize`, and products dequantising on the fly equal to the dense product of the
    dequantised matrix to the bit.
  - `ml/lora.hpp`: `lora_weights` over a dense, bfloat16 or NF4 base; `lora_linear`, `lora_sequence` and `lora_heads`
    with their backward passes (gradients to A and B only); `lora_initialise` (B zero, A Kaiming-uniform or Gaussian
    from `stats::wyrand`); `lora_merge` / `lora_unmerge`; `lora_parameters`, the optimiser's view of the adapter.

- **bfloat16 pseudo-gradients** in `ml/diloco.hpp` (TRAINING.md T5), half the bytes on the wire, specified to the bit so that a transport
  and a training library agree:
  - `ml::compress_bf16(delta, residual, out)`: `delta + residual` rounded to bfloat16 (to nearest, ties to even), with
    error feedback: the residual keeps exactly what the rounding dropped and is added to the next round's delta.
  - `ml::ordered_sum_bf16(parts, out)`: the workers' bfloat16 parts decoded and summed in rank order in float, the
    reducing rank's arithmetic.
  - `ml::ordered_mean_bf16(parts, out)`: what a bfloat16 all-reduce and the mean leave on every worker, the float sum
    rounded once to bfloat16 and divided by the worker count.
- The documentation of `ml/diloco.hpp` states what a worker that leaves and rejoins needs (nothing new in the outer
  step: the mean divides by that round's parts).

- **GCC 15 in the Ubuntu gate**: `scripts/test_ubuntu.sh` builds a second image, `docker/ubuntu-26.04` (GCC 15 from
  the Ubuntu archive), and runs GCC 15 Release with benchmark smoke runs and GCC 15 ASan+UBSan beside the GCC 13 and
  Clang 18 configurations: eight in all. GCC 15 is what CI's x86-64 GCC leg uses, and it warns where GCC 13 does not.
  `--quick` runs GCC 13 Release and GCC 15 Release; a failed configuration shows its first diagnostics above the
  log's tail.

### Changed

- Documentation: `ml::moe_update_bias` may also be called after every micro-batch with that micro-batch's counts, on
  one worker or within a DiLoCo round (whose end averages the biases), which undoes the early collapse of routing as
  many times faster as there are micro-batches a step. Measured: with 16 micro-batches a step, a 64-expert model had
  every expert within 0.5 to 2 times the mean load by step 148, where updating once a step had not settled in 300
  steps, at no cost in loss.
- `attention_forward_sequence` (the per-token path) projects every token before any attends, so a bidirectional or
  block-causal layer reads later keys; a causal layer's bits are unchanged.

### Fixed

- The Windows leg builds again: a newer MSVC on the runner reported constants that only a local struct's member
  initialisers read in the attention layer and transformer block tests as unused (C4189); they are marked
  `[[maybe_unused]]`. What the tests check is unchanged.

## 0.15.0 - 2026-11-19

### Added

- `ml/diloco.hpp`, the arithmetic of data-parallel training across machines (TRAINING.md T5):
  - `ml::ordered_sum(parts, out)`: the workers' parts summed left to right in rank order, in the value's own
    arithmetic, so a run does not depend on which part arrives first or on the cluster's topology; the reference any
    all-reduce reproduces to the bit. `ml::ordered_mean` divides it by the worker count.
  - `ml::pseudo_gradient(global, local, out)` and `ml::diloco_outer_step(global, mean_delta, momentum, config)`:
    DiLoCo's outer optimiser (Douillard et al., 2023), SGD with Nesterov momentum on the mean of the workers'
    weight changes after their local steps; `ml::diloco_config` defaults to the paper's outer learning rate 0.7 and
    momentum 0.9. The transport belongs to ts-moveables, the device kernels to snicholls-gpu.

## 0.14.0 - 2026-11-18

### Added

- `ml::gpt2_medium` and `ml::gpt2_large` (`ml/transformer_config.hpp`): the shapes of GPT-2 medium (1024 wide, 16
  heads) and large (1280 wide, 20 heads), beside `gpt2_small`.

- `ml::adam_bias_correction(beta, step)` (`ml/optim.hpp`): Adam's `1 - β^t` as `-expm1(t · log1p(-(1 - β)))`, the
  factor `adamw_step` and `adamw_rows` divide by, public so that a device library's AdamW kernel computes the same
  two factors on its host side.

### Fixed

- **Accuracy of the ML formulas** (found by certifying them against symbolic derivatives; no formula was
  wrong, each lost digits to rounding):
  - `silu_derivative`, `gelu_tanh_derivative` and `sigmoid_derivative` (`ml/activations.hpp`) take `1 - sigmoid(z)`
    as `sigmoid(-z)`, from the same `e^-|z|`, instead of subtracting a sigmoid near 1 from 1. The worst error of
    SiLU' and GELU-tanh' over `|x| <= 16` falls from 7.2 and 16.5 units in the last place to under 2 in float (11.5 and
    43.7 in double before); `sigmoid_derivative(20.0f)` is no longer 0.
  - `log_softmax`, `cross_entropy` and `cross_entropy_with_gradient` (`ml/softmax.hpp`) take each difference from
    `logsumexp` as `(x_i - max) - log(sum)`, so a result of order 1 does not carry the rounding of a logit of order
    1e4: with logits near 1e4, the loss, the log-probabilities and the gradient are within 4 units in the last place,
    where they lost about 90 in float and 600 in double. The fused gradient's softmax is now `softmax`'s to the bit.
    `logsumexp` itself is unchanged.
  - `adamw_step` and `adamw_rows` (`ml/optim.hpp`) compute the bias correction `1 - β^t` as
    `-expm1(t · log1p(-(1 - β)))`: `1 - pow(β, t)` cancelled for `β` near 1 in the first steps (at `β2 = 0.9999`,
    t = 3, 830 units in the last place in float, and the update off by 415; t = 1 was exact and still is to rounding).
  - The documented range of Muon's five Newton-Schulz steps (`ml/optim.hpp`, `ml/muon.hpp`) is about
    `[0.682, 1.2024]` from a singular value of at least `1.55e-3`, not `[0.7, 1.2]`; below that a value `x` reaches
    only about `a⁵ x`. Documentation only.

  Results change in the last bits; the hand-written equivalents in the benchmarks compute the same new forms.
- The `lm_head` demo converts its targets to `std::uint32_t` explicitly, which MSVC's C4267 required: the Windows leg
  builds again (it had failed since 0.10.0).

## 0.13.0 - 2026-11-17

### Added

- **A batch of sequences in one call** (`ml/transformer_block.hpp`, `ml/attention_layer.hpp`, `ml/linear.hpp`): the
  batched `block_forward_sequence` and `block_backward`, `attention_forward_sequence` and `attention_backward`, the four
  attention steps (`attention_position_rows`, `attention_attend_rows` and their backward passes) and `linear_heads` /
  `linear_heads_backward` take a trailing `sequences` (default 1). The rows are that many sequences of `n` tokens end
  to end: every row-wise step and every product runs once over all of them, and attention stays within each sequence,
  positions restarting at 0. The activations are the sequences' own side by side, sequence-major (the keys and values
  `sequences` blocks of `n_kv_heads · n · head_dim`), so one sequence's are a slice. On the reference backend a batch
  gives the per-sequence calls' results to the bit (outputs, activations, the input's gradient, the biases', norms'
  and `Wk`'s and `Wv`'s gradients); the gradients of `Wq`, `Wo` and the MLP's matrices, each one product over every
  row, agree within rounding. One sequence is the existing call, unchanged to the bit.

### Changed

- **Muon on the backend** (`ml/muon.hpp`, TRAINING.md T9): every step of `muon_step` and `muon_orthogonalise` that
  is not a product is now a call on the backend (`copy_rows`, `scale_rows`, `add_rows`, `sum_squares`), and a tall
  matrix is iterated with `A = Xᵀ X` instead of being transposed, so a device library's overloads run a whole Muon
  step over device memory (snicholls-gpu's `cuda_training_backend`), as `adamw_rows` does. The API and the working
  space are unchanged, and through the reference backend the results are 0.12.0's to the bit (tested against its loops,
  float and double, wide, tall and square, with and without Nesterov).

## 0.12.0 - 2026-11-17

### Added

- **A padded head** (`ml/lm_head.hpp`, `ml/softmax.hpp`): `lm_head_loss_sequence(..., classes)` and
  `cross_entropy_rows(..., classes)` take logits rows wider than the classes, the padding not a class and its gradient
  0, as llm.c lays out GPT-2's 50,257 tokens in 50,304 rows so that the head's product suits the tensor cores. With
  every row a class, the results are the unpadded ones to the bit; a padded head gives the unpadded head's loss and
  gradients to the bit, and nothing to the padding's rows.

## 0.11.0 - 2026-11-17

### Added

- **`linear_heads` and `linear_heads_backward`** (`ml/linear.hpp`): `linear_sequence` with the outputs laid out head
  by head, as attention keeps its keys and values. On the host each head is its own `linear_sequence`, so results are
  unchanged to the bit; a device library overloads them for its backend to make one product for every head (with
  snicholls-gpu's CUDA backend, one product and a permutation instead of a product per head).

### Changed

- The batched attention (`attention_forward_sequence`, `attention_backward` with a backend) projects its keys and
  values through `linear_heads` instead of a loop of per-head products; the same results on every existing backend.

## 0.10.0 - 2026-11-16

### Added

- **The model's other steps on the backend** (TRAINING.md T9): `embed_rows` and `embed_rows_backward` (32-bit ids,
  the backward in token order), `cross_entropy_rows` (the fused classifier over a sequence), `lm_head_loss_sequence`
  (the whole sequence's logits as one product, the same loss as `lm_head_loss` to the bit through the reference),
  `adamw_rows`, and the reductions `sum_values`, `sum_squares` and `scale_rows` (gradient clipping). With them a whole
  model's training step can be written against a backend.
- **The batched passes run on an operations backend** (TRAINING.md T9): every step of `block_forward_sequence`,
  `block_backward`, the batched attention and MLP passes and `linear_sequence` that is not a matrix product is a call
  made with the backend: `copy_rows`, `fill_rows`, `add_rows`, `add_bias_rows`, `sum_rows`, `mlp_activate_rows` and
  its backward, `attention_position_rows`, `attention_attend_rows` and their backward passes, `block_norm_rows`,
  `block_norm_rows_backward_add`. Each has an overload for any backend that runs on the host, as before (the same
  bits); a device library overloads them for its own backend type, found by argument-dependent lookup, so a training
  step can stay on the device. A test and the block demo override two of them from another namespace. Proven by snicholls-gpu's
  CUDA backend, whose overloads run a whole training step of GPT-2-, Llama-, nanochat- and multi-query blocks on the
  GPU against this reference.

## 0.9.0 - 2026-11-16

### Added

- **`linalg/randomized_svd.hpp`: the truncated SVD.** `truncated_svd(backend, a, s, u, v, work, options, sketch)`
  gives the leading `k` singular triplets by randomised range finding (Halko, Martinsson and Tropp): a random sketch,
  power iterations re-orthonormalised by QR, and the exact SVD of the small projection, on any backend with the BLAS,
  factorisations and decompositions; `truncated_svd_work_size` sizes the caller's space. The random test matrix is a
  seam: `sketch` is any callable that fills it, `gaussian_sketch<Normal>` (over any Gaussian sampler) by default and
  `rademacher_sketch` beside it. Checked against matrices built from known singular values (an exact low rank to
  rounding, a decaying spectrum to the best rank-k error), the exact SVD when the sketch is full, every sketch and
  sampler and one of the test's own, layouts, float, errors, and at compile time; 19 to 64 times faster than the exact
  SVD for the leading 10 of 500 x 100 and 2000 x 200.
- **`stats/normal.hpp`: Gaussian samplers behind one concept.** `normal_sampler<S, G>`, with `normal_inverse_cdf`
  (the normal quantile of an exact open uniform: the same draws on every platform, never infinite) and
  `normal_box_muller` (four times faster); a ziggurat or a device's generator drops in as a third.
- **Batched training through a `linalg` backend** (`ml/linear.hpp`, `ml/mlp.hpp`, `ml/attention_layer.hpp`,
  `ml/transformer_block.hpp`): `linear_sequence` and `linear_sequence_backward` are a sequence's projection and its
  backward as matrix products through any `linalg::blas_backend`; `mlp_forward_sequence` / `mlp_backward_sequence`
  and backend-first overloads of `attention_forward_sequence`, `attention_backward`, `block_forward_sequence` and
  `block_backward` run every projection of a layer that way, so a BLAS or a GPU backend in another library trains the
  layer with the same call. QK norm, RoPE and the heads are the per-token path's own code, now in shared helpers (the
  per-token path's bits unchanged, checked by the bit-for-bit tests and the benchmark's fairness check). New working
  buffers: `mlp_activations::hidden`, `mlp_gradients::scratch`, `attention_gradients::y`,
  `block_activations::mlp_hidden`. Checked against the per-token path in double for every configuration (GQA, QK
  norm before and after RoPE, the soft cap, windows, SwiGLU, ReLU², GELU); `linear_sequence` is level with the same
  products by hand through `linalg::reference`, bit for bit (`benchmarks/ml/linear_benchmark.cpp`).

- **The error-sink conformance suite is exported** (`snicholls::core_conformance`): `#include
  <snicholls/core/conformance/error_sink.hpp>` and `SNICHOLLS_ERROR_SINK_CONFORMANCE(Prefix, probes...)` register a
  sink from another library (super-log's) in the same typed suite as core's `text_error_sink`; it was
  `tests/support/error_sink_contract.hpp`, reachable only from core's own tests. The suite moved word for word, into
  `namespace snicholls::conformance` beside linalg's.
- **`ml/self_attention.hpp`: one causal self-attention head on its own.** `self_attention_head<DModel, DHead>` takes
  `Wq`, `Wk`, `Wv` (any `weight_matrix`: dense float, double, bfloat16 or quantised) and a sequence of tokens and
  writes each position's `softmax(q · K / sqrt(DHead)) · V`, causal or within a sliding window, with optional RoPE.
  It has no configuration and no cache. The queries, keys, values and log-sum-exps go to `self_attention_activations`,
  buffers the caller owns, for a backward pass to read. Checked against the naive masked softmax in double; a
  prefix gives the whole sequence's bits; level with the same head written by hand, bit for bit.
- **`self_attention_head_backward`**: the head's backward pass from what the forward saved (`attend_backward` from
  the log-sum-exps, `rope_inverse`, then the projections), into `self_attention_gradients`. Checked against central
  differences in double, causal, windowed and with RoPE; level with the same pass by hand, bit for bit.
- **`ml/muon.hpp`: the Muon optimiser.** `muon_orthogonalise` runs the Newton-Schulz quintic on a matrix (on its
  transpose when tall) through any `linalg::blas_backend`, and `muon_step` adds momentum (Nesterov by default) and
  nanochat's `sqrt(max(1, rows / cols))` scaling; `muon_work_size` sizes the caller's working space. Checked
  against the iteration as plain loops, the singular values in Muon's band by `linalg::svd`, and at compile time.
- **`ml/lm_head.hpp`: the loss of a sequence through the head.** `lm_head_loss(head, hs, targets, logits)` is the
  mean next-token cross-entropy; with `dhs` and `dhead` it also adds the gradients, one row of logits at a time
  (never `n x V`), turned into its gradient in place. A tied head is the embedding table viewed as
  `dense_weights`. Checked against central differences in double, tied and untied.
- **The transformer block trains** (`ml/transformer_block.hpp`): `block_forward_sequence` runs a block over a
  sequence in place and saves `block_activations` (each token's result `block_prefill`'s, to the bit);
  `block_backward` turns the gradient in its output into the gradient in its input and adds every weight's into
  `block_gradients`. Checked against central differences in double for GPT-2-, Llama- and nanochat-shaped blocks
  (layer and RMS norm, GELU, SwiGLU and ReLU², GQA, QK norm, RoPE, a window), and against llm.c's `gpt2_backward`
  from the committed fixture (every gradient within two float epsilons); the demo trains one block by gradient
  descent. Benchmarked on a GPT-2-shaped layer over 64 tokens against the same passes by hand, after a bit-for-bit
  check on every activation and gradient: within 5% forward and 3% backward.
- **A tiny GPT-2 trained end to end** (`demos/ml/muon_demo.cpp`): embeddings, two blocks, the final norm and a tied
  head, Muon on the blocks' matrices and AdamW on the rest; the loss falls from a uniform guess to 0.01 in 30 steps,
  with the same bits on a second run.
- **The attention layer trains** (`ml/attention_layer.hpp`): `attention_forward_sequence` saves
  `attention_activations` over a sequence (each token's output `attention_forward`'s, to the bit), and
  `attention_backward` gives every gradient (`attention_gradients`: the projections, biases, QK-norm weights and the
  inputs) through grouped-query heads, QK norm before or after RoPE, a sliding window and the soft cap;
  `attention_head_backward` is one configured head's. Checked against central differences in double in five
  configurations.
- **`mlp_backward`** (`ml/mlp.hpp`) for GELU, tanh GELU, ReLU² and SwiGLU, from the pre-activations a new
  `mlp_forward(w, x, y, save)` writes into `mlp_activations` (the output is the same to the bit);
  `mlp_activation_derivative<K>`; **`moe_gate_backward`**, the router's gradient through the top-K softmax. Checked
  against central differences in double.
- **`log_softmax_backward`** (`ml/softmax.hpp`), checked against central differences and against `softmax_backward`.
- **`linear_backward`** (`ml/linear.hpp`): `dx += Wᵀ dy`, `dW += dy xᵀ`, `db += dy` for dense float, double and
  bfloat16 weights, as llm.c's `matmul_backward`. Quantised weights have no backward: training them is a compile
  error.

### Changed

- `attention_backward` now leaves `attention_gradients::k` holding the gradients in the projected keys (QK norm and
  RoPE undone), as its documentation always said; it held them before the undoing.
- `rope_source` and `no_rope` moved from `ml/attention_layer.hpp` to `ml/rope.hpp`, so a head can take RoPE without
  the layer's header. Same names, same namespace; `attention_layer.hpp` still provides them.

## 0.8.0 - 2026-11-12

The transformer layer, linear algebra, mapped storage, and the family's rules.

### Added

- **The transformer layer for inference** (`ml/`, plan in `INFERENCE.md`; training is planned in `TRAINING.md`):
  `transformer_config` (the architecture as one compile-time value: MHA, GQA and MQA, layer or RMS norm, QK norm
  before or after RoPE, both RoPE layouts, GELU, ReLU² or SwiGLU, a sliding window, an attention soft cap, biases;
  presets `gpt2_small`, `llama3_8b`, `nanochat_d20`), `linear` (dense float, double or bfloat16, or ggml's quantised
  blocks, the input prepared once), `mlp` (and `moe_gate<K>`, a mixture-of-experts router), `kv_cache` (a flat or
  ring cache, and a paged cache with content-addressed pages, `kv_page_hash`, so requests sharing a prefix share its
  pages), `attention_layer` and `transformer_block` (prefill is decode token by token). Checked against llm.c's
  GPT-2 block and a double-precision textbook block for the rest, within about one float epsilon; a GPT-2-small
  decode step runs level with the same layer by hand, float and Q8_0.
- `ml/sampling.hpp`: `sample_min_p`, `min_p_threshold`, and `apply_penalties` (repetition, presence, frequency).
- **Linear algebra** (`linalg/`, `snicholls::linalg`): backend concepts and free functions over `md_span` views
  (`dot`, `axpy`, `gemv`, `gemm`, `syrk`, `triangular_solve`, LU, Cholesky, LDLT, QR, least squares, the symmetric
  eigenproblem, SVD, log-determinants), errors as `result<V, linalg::error>`; batched LU, Cholesky and LDLT solves
  with a status per system on the caller's executor, bit-for-bit the same for every thread count with the reference
  backend; a `constexpr` reference backend; a conformance suite for any backend, exported as the test-only target
  `snicholls::core_conformance`.
- `md_span<T, Rank, Layout>` takes a layout as `std::mdspan` does: `layout_right` (the default), `layout_left`,
  `layout_stride`, with `submdspan` and the `std::mdspan` spellings.
- **Mapped storage, the platform-free half** (the mapping is ts-moveables'): `object_pool` takes a
  `std::pmr::memory_resource`; `index_pool` (slots by index over a region that may move); `mapped_header` (a
  checked 64-byte file header); `offset_ptr`.

### Changed

- `CLAUDE.md`: "The family", twelve rules every snicholls library follows (each function once, the best version
  wins, placement by need, interfaces in core, shared vocabulary extended from each type's namespace, one owner per
  concept, the bare minimum of headers, proposals for approval, and the rest).
- 17 unused includes removed from 16 headers.

### Fixed

- A run-time read of a `double` member of a class-type template argument is miscompiled by Clang (Apple clang 17,
  Clang 18): `transformer_config`'s floating-point members are read through `norm_eps_v`, `rope_base_v` and
  `attention_softcap_v`, which evaluate them at compile time.

## 0.7.0 - 2026-11-12

More machine-learning primitives, experimental, from llm.c and nanochat.

### Added

- `ml/rope.hpp`: rotary position embedding: `rope_frequency`, `rope_angles`, `rope_table` (built at compile time),
  `rope` and `rope_inverse` (its backward pass), in the half and interleaved layouts.
- `ml/attention.hpp`: `attend` for one query in one pass (flash attention's recurrence) and `attend_backward`;
  `attention_accumulator<T, D>`, a partial that merges across workers; `attention_window` for causal and sliding
  windows.
- `ml/embedding.hpp`: `embedding_row`, `embed`, `embed_with_position` (GPT-2) and `embedding_backward`.
- `ml/sampling.hpp`: `argmax`, `sample`, `sample_logits` at a temperature, `top_k<K>`, `sample_top_k<K>` and
  `sample_top_p`, each from one uniform draw the caller supplies.
- `ml/optim.hpp`: `adamw_step` (llm.c's update), `warmup_cosine` and nanochat's `warmup_warmdown`, `squared_norm`
  and `clip_coefficient`, Muon's `newton_schulz_polynomial`, `transformer_flops_per_token` and
  `model_flops_utilisation`.
- `ml/quantize.hpp`: ggml's Q8_0 and Q4_0 blocks and the MXFP4 block, byte for byte, with quantisation,
  dequantisation and dot products against Q8_0 activations equal to ggml's scalar reference on a committed
  fixture; symmetric int8 rows.
- `containers/byte_map.hpp`: `byte_map_view` (over the caller's spans) and `byte_map<Slots, ArenaBytes, Values>`
  (owning, with a `consteval` constructor): byte strings to 32-bit values in one table of 16-byte slots, with
  `probe` then `find` so a batch of lookups overlaps its cache misses, and an optional reverse table (`key_of`).
  An `ml::bpe_vocabulary` as it stands. Contributed from ts-moveables' tokenizer.

### Changed

- A benchmark's smoke CTest times out after 300 seconds, so a benchmark that hangs fails rather than holding a CI
  job until the runner kills it.

### Fixed

- `math::round` judged the half on `x + 0.5`, which rounds the largest float below one half (0.49999997f) up to 1;
  it now gives 0, as `std::round` does.
- `time/rfc3339.hpp` includes `<charconv>` for `std::from_chars_result`, which it had reached through other
  headers; LLVM 23's libc++ no longer provides it that way.

## 0.6.1 - 2026-11-11

### Added

- `ml/bpe.hpp`: `bpe_encode_long_piece`, the same tokens as `bpe_encode_piece` in O(n log n) from a heap of
  candidate pairs, for the long pieces a split pattern can keep whole (a run of spaces, a minified line, a base64
  blob); `bpe_long_scratch_size(n)` (5n + 1) and `bpe_long_piece_threshold` (1024 bytes, where it is at least as
  fast on every shape measured). Contributed from ts-moveables' parallel tokenizer.

## 0.6.0 - 2026-11-11

Machine-learning primitives, experimental.

### Added

- `ml/` (`snicholls::ml`), experimental: the primitives of language models, `constexpr` and alloc-free.
  - `activations.hpp`: sigmoid, softplus, log-sigmoid, logit, ReLU, ReLU², SiLU, GELU (erf) and GPT-2's tanh GELU,
    the logit soft cap, each with its derivative, in forms that neither overflow nor cancel.
  - `softmax.hpp`: softmax, log-softmax, logsumexp, the softmax backward pass, cross-entropy and its fused gradient
    (in place), bits per byte, and `online_softmax`, a running softmax whose partials merge across workers.
  - `norm.hpp`: LayerNorm and RMSNorm, forward and backward, with or without learned parameters.
  - `minifloat.hpp`: `minifloat<E, M, Kind>` with `bfloat16`, `float16`, FP8 E4M3 and E5M2, MX FP6 and FP4: exact
    decoding, round to nearest even, stochastic rounding, overflow policies, compile-time decode tables.
  - `bpe.hpp`: byte-level BPE merging that gives tiktoken's tokens, with the caller's vocabulary lookup. On 12.3 MB
    of Python source, one thread, it ran at 9.2 million tokens/s with cl100k against tiktoken's 2.3 million
    (README).
  - `row.hpp`: the `row` and `mutable_row` concepts the functions take: any contiguous range of numbers.
- `math`: `expm1` and `log1p`.

## 0.5.1 - 2026-11-10

The fixes CI found once it could run on every platform.

### Fixed

- `math`: compile-time `sin` and `cos` of a 113-bit `long double` (Linux ARM64) reduce the argument with pi/2 in four
  parts; the three parts `double` and the 80-bit `long double` use carry only about 100 bits. `double` is unchanged.
- `parse_number<T>` for a floating-point `T` builds where the standard library has no floating-point `std::from_chars`
  (Xcode 16's libc++): the same syntax, checked first, then the C library's conversion.
- `type_list` permutations compile on MSVC.
- The README and CLAUDE.md show `snicholls_core_require(0.5.0)`; status lines say when a header became public.

### Changed

- The `type_list` and `string_traits` demos name types with an `overloaded` set over `std::type_identity`, not an
  `if constexpr` chain.
- CI records every benchmark's throughput in each job's summary and keeps the raw results
  (`scripts/benchmarks_md.py --output - --json DIR`); the README shows CI's status.

## 0.5.0 - 2026-11-10

The first public release. Versions before it were developed privately; this entry describes what core holds.

### Vocabulary types

- `overloaded` (an overload set for `std::visit`) and `first_match` (an ordered set: the first callable that accepts
  the arguments runs), with function pointers as elements; `function_ref`; `forward_like`.
- `fixed_string` (a string as a template parameter), `string_traits` and `string_access` (every string and byte
  sequence classified, zero-copy access).
- `result<V, E>` (Rust's `Result`, zero overhead, `SNICHOLLS_TRY`) and `traced<E>` (an error with its location,
  context, fields and stack, for logs). Design: `RESULT_PLAN.md`.
- `strong<T, Tag>`, `secret`, checked arithmetic (`checked.hpp`, `parse_number`), `uint256` with token units,
  `decimal`, `uuid` (v4, v5, v7 composed from given bits), `backoff_policy`.
- Time: `utc<D>` with RFC 3339 text, Unix conversions, `std::format`, the civil calendar, business days and solar
  times. Portable to the tick and the character on every supported platform, checked against fixtures generated
  independently from Python's `datetime` (`tests/fixtures/time/`).

### Compile-time machinery

- `constexpr_for`, `constexpr_nest`, `unrolled_for`; `type_list` with filter, fold, products, `Thread` and
  permutations; `thread_apply`; `zip`; `invoke_with`; `constexpr_map`.
- Enum reflection (`meta/enums.hpp`): names, values, index and cast, from the compiler alone.
- Reflection over plain aggregates (`member_count`, `tie`, `to_tuple`, `from_tuple`) up to 256 members.
- Compile-time attributes (`meta/attributes.hpp`): any number of attributes on any type or enumerator, declared
  once beside the type and read by every printer.

### Containers

- `inplace_vector`, `static_map` and `static_set` (sorted at compile time), `perfect_map` (a perfect hash built by
  the compiler), `md_array` and `md_span`, `bloom_filter`, `dense_id_map`, `flat_id_map`, `hierarchical_bitset`,
  `intrusive_avl_tree`, `object_pool`.

### Numerics

- `math/constexpr_math.hpp`: exp, log, the trigonometric and hyperbolic functions, erf, erfc, lgamma, the
  incomplete gamma, and the normal and chi-square distributions, `constexpr`, for `float`, `double`, `long double`
  or a type of your own through a `math_limits` specialisation.
- Randomness and resampling: `wyrand` and unbiased bounded draws, their output pinned by sequences computed
  independently from the published algorithms; the bootstrap by indices, counts, Poisson weights,
  balanced, stationary and moving blocks; BCa intervals; Sobol and Halton sequences.
- Online statistics that merge across workers (`stats/accumulators.hpp`), Ledoit-Wolf covariance, one-pass pivot
  tables with typed keys, histograms and per-cell resampling.
- Martingale tools (the Doob decomposition, variance ratio and Ljung-Box tests) and the Snell envelope.
- Cooperative games: exact and sampled Shapley values, Owen values, Harsanyi dividends, game properties, and P&L
  attribution by greek and factor.
- Combinatorics: permutations, set partitions, subsets.

### Printing

- `acout`: thread-safe printing, one message one write, of any value, container, tuple, optional, variant, result
  or type list, with colour that never leaks between threads.
- Display attributes (`display.hpp`): colour, colour by sign with a dead zone, colour by thresholds, label, number
  format checked by the compiler, units, scale, minor units and tooltip, used by `acout` and pivot tables and
  exported as JSON for other front ends.

### Build

- CMake target `snicholls::core`; one version of core per build, enforced at configure time
  (`snicholls_core_require`, `snicholls_core_assert_single_version`).
- Every public header has tests, a demo that exits non-zero on a wrong result, Doxygen documentation built with
  warnings as errors, and, where it has a run-time cost, a benchmark against the hand-written equivalent
  (`BENCHMARKS.md`).
