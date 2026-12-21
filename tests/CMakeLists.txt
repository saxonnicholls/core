# Unit tests. The layout mirrors include/snicholls/core/: <sub>/<name>.hpp has
# <sub>/<name>_test.cpp here, and scripts/check_mirror.py fails CI if one is
# missing or not listed below.
add_executable(snicholls_core_tests
    acout_test.cpp
    algorithm_test.cpp
    backoff_test.cpp
    basic_type_registry_test.cpp
    capability_error_test.cpp
    capability_ids_test.cpp
    checked_test.cpp
    colour_test.cpp
    constexpr_for_test.cpp
    constexpr_map_test.cpp
    country_test.cpp
    debounce_test.cpp
    decimal_test.cpp
    display_test.cpp
    endian_test.cpp
    first_match_test.cpp
    fixed_string_test.cpp
    function_ref_test.cpp
    http_header_test.cpp
    int256_test.cpp
    invoke_with_test.cpp
    iterate_test.cpp
    outer_product_test.cpp
    overloaded_test.cpp
    peer_address_test.cpp
    phone_number_test.cpp
    result_test.cpp
    secret_test.cpp
    sql_value_test.cpp
    strong_test.cpp
    thread_apply_test.cpp
    traced_test.cpp
    uint256_test.cpp
    uuid_test.cpp
    version_test.cpp
    waterfall_test.cpp
    zip_test.cpp
    bits/bits_test.cpp
    bits/fast_arithmetic_test.cpp
    bits/interleave_test.cpp
    bits/lanes_test.cpp
    bits/marks_test.cpp
    bits/paths_test.cpp
    bits/permute_test.cpp
    bits/prefetch_test.cpp
    bits/reverse_test.cpp
    bits/runs_test.cpp
    bits/swar_test.cpp
    bits/tree_index_test.cpp
    chain/chains_test.cpp
    combinatorics/assignment_test.cpp
    combinatorics/partition_test.cpp
    combinatorics/permutations_test.cpp
    combinatorics/subsets_test.cpp
    concepts/asset_test.cpp
    concepts/chain_test.cpp
    concepts/country_test.cpp
    concepts/day_count_test.cpp
    concepts/encryptor_test.cpp
    concepts/error_sink_test.cpp
    concepts/holiday_calendar_test.cpp
    concepts/http_client_test.cpp
    concepts/http_handler_test.cpp
    concepts/https_client_test.cpp
    concepts/key_store_test.cpp
    concepts/json_test.cpp
    concepts/key_value_store_test.cpp
    concepts/kv_backup_test.cpp
    concepts/kv_cas_test.cpp
    concepts/kv_health_test.cpp
    concepts/kv_history_test.cpp
    concepts/loop_clock_test.cpp
    concepts/message_sender_test.cpp
    concepts/message_transport_test.cpp
    concepts/named_test.cpp
    concepts/onramp_provider_test.cpp
    concepts/payment_provider_test.cpp
    concepts/random_source_test.cpp
    concepts/remote_files_test.cpp
    concepts/role_store_test.cpp
    concepts/security_provider_test.cpp
    concepts/signature_verifier_test.cpp
    concepts/signer_test.cpp
    concepts/sql_connection_test.cpp
    concepts/sql_dialect_test.cpp
    concepts/task_pool_test.cpp
    concepts/text_generator_test.cpp
    concepts/time_zone_test.cpp
    concepts/token_test.cpp
    concepts/token_verifier_test.cpp
    concepts/uuid_generator_test.cpp
    concepts/value_codec_test.cpp
    concepts/wallet_verifier_test.cpp
    containers/ann_forest_test.cpp
    containers/bloom_filter_test.cpp
    containers/byte_map_test.cpp
    containers/dense_id_map_test.cpp
    containers/flat_id_map_test.cpp
    containers/hierarchical_bitset_test.cpp
    containers/index_pool_test.cpp
    containers/inplace_string_test.cpp
    containers/inplace_vector_test.cpp
    containers/intrusive_avl_tree_test.cpp
    containers/kd_tree_test.cpp
    containers/mapped_header_test.cpp
    containers/md_array_test.cpp
    containers/object_pool_test.cpp
    containers/offset_ptr_test.cpp
    containers/perfect_map_test.cpp
    containers/radix_tree_test.cpp
    containers/static_map_test.cpp
    containers/type_vectors_test.cpp
    detail/e164_country_codes_test.cpp
    detail/forward_like_test.cpp
    detail/hash_engine_test.cpp
    detail/iso3166_table_test.cpp
    detail/iso4217_table_test.cpp
    detail/memory_webhook_test.cpp
    detail/mul_div_test.cpp
    detail/pp_for_each_test.cpp
    detail/sobol_directions_test.cpp
    detail/struct_binders_test.cpp
    detail/token_checks_test.cpp
    detail/token_table_test.cpp
    detail/unicode_tables_test.cpp
    detail/wide_mul_test.cpp
    finance/attribution_test.cpp
    finance/bachelier_test.cpp
    finance/black76_test.cpp
    finance/bond_test.cpp
    finance/business_252_test.cpp
    finance/business_day_test.cpp
    finance/cash_flow_test.cpp
    finance/cash_ladder_test.cpp
    finance/compounding_test.cpp
    finance/day_count_test.cpp
    finance/holiday_calendars_test.cpp
    finance/instruments_test.cpp
    finance/money_ratio_test.cpp
    finance/option_kind_test.cpp
    finance/option_pricing_test.cpp
    finance/ratio_test.cpp
    finance/returns_test.cpp
    finance/swap_test.cpp
    finance/variance_swap_test.cpp
    finance/year_fraction_test.cpp
    fsm/diagram_test.cpp
    fsm/guards_test.cpp
    fsm/lifecycle_test.cpp
    fsm/persist_test.cpp
    fsm/securities_test.cpp
    fsm/state_machine_test.cpp
    fsm/state_machine_hierarchy_test.cpp
    functional/bind_test.cpp
    functional/bind_laws_test.cpp
    functional/combinators_test.cpp
    functional/combinators_laws_test.cpp
    functional/curry_test.cpp
    functional/curry_laws_test.cpp
    functional/fold_test.cpp
    functional/fold_laws_test.cpp
    functional/instances_test.cpp
    functional/instances_edge_test.cpp
    functional/lazy_test.cpp
    functional/lazy_laws_test.cpp
    functional/list_test.cpp
    functional/list_laws_test.cpp
    functional/match_test.cpp
    functional/match_patterns_test.cpp
    functional/monad_test.cpp
    functional/monad_traversable_test.cpp
    functional/ocaml_test.cpp
    functional/ocaml_modules_test.cpp
    functional/pointwise_test.cpp
    functional/recursion_test.cpp
    functional/recursion_laws_test.cpp
    functional/rewrite_test.cpp
    functional/rust_test.cpp
    functional/rust_iter_test.cpp
    functional/sets_test.cpp
    functional/state_test.cpp
    functional/state_laws_test.cpp
    functional/tabulate_test.cpp
    functional/tabulate_laws_test.cpp
    functional/typeclasses_test.cpp
    functional/typeclasses_laws_test.cpp
    functional/types_test.cpp
    functional/types_laws_test.cpp
    game/change_test.cpp
    game/coalition_test.cpp
    game/harsanyi_test.cpp
    game/owen_test.cpp
    game/properties_test.cpp
    game/shapley_test.cpp
    game/tabular_test.cpp
    geometry/alignment_test.cpp
    geometry/angle_test.cpp
    geometry/box_test.cpp
    geometry/camera_test.cpp
    geometry/coordinates_test.cpp
    geometry/geodetic_test.cpp
    geometry/quaternion_test.cpp
    hash/blake2_test.cpp
    hash/blake3_test.cpp
    hash/crc_test.cpp
    hash/digest_test.cpp
    hash/fnv_test.cpp
    hash/hash_combine_test.cpp
    hash/hmac_test.cpp
    hash/kdf_test.cpp
    hash/ripemd160_test.cpp
    hash/scrypt_test.cpp
    hash/secure_test.cpp
    hash/sha1_test.cpp
    hash/sha2_test.cpp
    hash/sha3_test.cpp
    hash/wyhash_test.cpp
    ids/check_digits_test.cpp
    interfaces/asset_conformance_test.cpp
    interfaces/asset_test.cpp
    interfaces/capability_conformance_test.cpp
    interfaces/chain_conformance_test.cpp
    interfaces/chain_test.cpp
    interfaces/country_conformance_test.cpp
    interfaces/country_test.cpp
    interfaces/day_count_conformance_test.cpp
    interfaces/day_count_test.cpp
    interfaces/encryptor_conformance_test.cpp
    interfaces/encryptor_reference_test.cpp
    interfaces/encryptor_test.cpp
    interfaces/error_sink_test.cpp
    interfaces/holiday_calendar_conformance_test.cpp
    interfaces/holiday_calendar_test.cpp
    interfaces/http_client_conformance_test.cpp
    interfaces/http_client_reference_test.cpp
    interfaces/http_client_test.cpp
    interfaces/http_handler_conformance_test.cpp
    interfaces/http_handler_reference_test.cpp
    interfaces/http_handler_test.cpp
    interfaces/https_client_conformance_test.cpp
    interfaces/https_client_reference_test.cpp
    interfaces/https_client_test.cpp
    interfaces/key_store_conformance_test.cpp
    interfaces/key_store_reference_test.cpp
    interfaces/key_store_test.cpp
    interfaces/json_conformance_test.cpp
    interfaces/json_test.cpp
    interfaces/json_twin_test.cpp
    interfaces/key_value_store_conformance_test.cpp
    interfaces/key_value_store_reference_test.cpp
    interfaces/key_value_store_test.cpp
    interfaces/kv_backup_test.cpp
    interfaces/kv_cas_test.cpp
    interfaces/kv_health_test.cpp
    interfaces/kv_history_conformance_test.cpp
    interfaces/kv_history_reference_test.cpp
    interfaces/kv_history_test.cpp
    interfaces/loop_clock_conformance_test.cpp
    interfaces/loop_clock_reference_test.cpp
    interfaces/loop_clock_test.cpp
    interfaces/message_sender_conformance_test.cpp
    interfaces/message_sender_reference_test.cpp
    interfaces/message_sender_test.cpp
    interfaces/message_transport_conformance_test.cpp
    interfaces/message_transport_reference_test.cpp
    interfaces/message_transport_test.cpp
    interfaces/message_transport_typed_test.cpp
    interfaces/named_conformance_test.cpp
    interfaces/named_test.cpp
    interfaces/onramp_provider_conformance_test.cpp
    interfaces/onramp_provider_reference_test.cpp
    interfaces/onramp_provider_test.cpp
    interfaces/payment_provider_conformance_test.cpp
    interfaces/payment_provider_reference_test.cpp
    interfaces/payment_provider_test.cpp
    interfaces/random_source_conformance_test.cpp
    interfaces/random_source_reference_test.cpp
    interfaces/random_source_test.cpp
    interfaces/remote_files_conformance_test.cpp
    interfaces/remote_files_reference_test.cpp
    interfaces/remote_files_test.cpp
    interfaces/role_store_conformance_test.cpp
    interfaces/role_store_reference_test.cpp
    interfaces/role_store_test.cpp
    interfaces/security_provider_conformance_test.cpp
    interfaces/security_provider_reference_test.cpp
    interfaces/security_provider_test.cpp
    interfaces/signature_verifier_conformance_test.cpp
    interfaces/signature_verifier_reference_test.cpp
    interfaces/signature_verifier_test.cpp
    interfaces/signer_conformance_test.cpp
    interfaces/signer_reference_test.cpp
    interfaces/signer_test.cpp
    interfaces/sql_connection_conformance_test.cpp
    interfaces/sql_connection_reference_test.cpp
    interfaces/sql_connection_test.cpp
    interfaces/sql_dialect_conformance_test.cpp
    interfaces/sql_dialect_reference_test.cpp
    interfaces/sql_dialect_test.cpp
    interfaces/task_pool_conformance_test.cpp
    interfaces/task_pool_reference_test.cpp
    interfaces/task_pool_test.cpp
    interfaces/text_generator_conformance_test.cpp
    interfaces/text_generator_reference_test.cpp
    interfaces/text_generator_test.cpp
    interfaces/time_zone_conformance_test.cpp
    interfaces/time_zone_reference_test.cpp
    interfaces/time_zone_test.cpp
    interfaces/token_conformance_test.cpp
    interfaces/token_test.cpp
    interfaces/token_verifier_conformance_test.cpp
    interfaces/token_verifier_reference_test.cpp
    interfaces/token_verifier_test.cpp
    interfaces/uuid_generator_conformance_test.cpp
    interfaces/uuid_generator_reference_test.cpp
    interfaces/uuid_generator_test.cpp
    interfaces/value_codec_conformance_test.cpp
    interfaces/value_codec_reference_test.cpp
    interfaces/value_codec_test.cpp
    interfaces/wallet_verifier_conformance_test.cpp
    interfaces/wallet_verifier_reference_test.cpp
    interfaces/wallet_verifier_test.cpp
    json/json_value_codec_test.cpp
    json/json_value_test.cpp
    json/json_writer_test.cpp
    linalg/backend_test.cpp
    linalg/batched_test.cpp
    linalg/fixed_test.cpp
    linalg/inner_product_test.cpp
    linalg/krylov_test.cpp
    linalg/randomized_svd_test.cpp
    linalg/reference_test.cpp
    linalg/types_test.cpp
    math/autodiff_test.cpp
    math/chain_rule_test.cpp
    math/constexpr_math_test.cpp
    math/dual_test.cpp
    math/roots_test.cpp
    math/scalar_test.cpp
    math/special_test.cpp
    meta/assignable_test.cpp
    meta/attributes_test.cpp
    meta/callable_traits_test.cpp
    meta/compare_test.cpp
    meta/concepts_test.cpp
    meta/enums_test.cpp
    meta/type_list_test.cpp
    meta/type_name_test.cpp
    meta/type_tree_test.cpp
    meta/values_test.cpp
    metric/angular_test.cpp
    metric/binary_test.cpp
    metric/concepts_test.cpp
    metric/geodesic_test.cpp
    metric/minkowski_test.cpp
    metric/ruzicka_test.cpp
    metric/sets_test.cpp
    metric/statistical_test.cpp
    metric/string_test.cpp
    ml/activations_test.cpp
    ml/alibi_test.cpp
    ml/attention_layer_test.cpp
    ml/attention_sink_test.cpp
    ml/attention_test.cpp
    ml/bitnet_kernels_test.cpp
    ml/bitnet_test.cpp
    ml/bpe_merges_test.cpp
    ml/bpe_test.cpp
    ml/collapse_test.cpp
    ml/composed_block_hybrid_test.cpp
    ml/composed_block_test.cpp
    ml/control_vector_test.cpp
    ml/conv_test.cpp
    ml/delta_rule_test.cpp
    ml/diloco_test.cpp
    ml/directional_steering_test.cpp
    ml/distill_test.cpp
    ml/embedding_test.cpp
    ml/expert_parallel_test.cpp
    ml/gather_test.cpp
    ml/gla_test.cpp
    ml/glu_test.cpp
    ml/grammar_test.cpp
    ml/hadamard_test.cpp
    ml/jepa_test.cpp
    ml/json_schema_test.cpp
    ml/kv_cache_quant_test.cpp
    ml/kv_cache_test.cpp
    ml/kv_cells_test.cpp
    ml/latent_attention_test.cpp
    ml/latent_block_test.cpp
    ml/layer_placement_test.cpp
    ml/linear_test.cpp
    ml/lm_head_test.cpp
    ml/logprobs_test.cpp
    ml/lora_test.cpp
    ml/masking_test.cpp
    ml/minifloat_test.cpp
    ml/mixer_layer_test.cpp
    ml/mlp_test.cpp
    ml/moe_block_test.cpp
    ml/moe_test.cpp
    ml/multi_token_prediction_test.cpp
    ml/muon_test.cpp
    ml/nf4_test.cpp
    ml/norm_test.cpp
    ml/optim_test.cpp
    ml/patch_test.cpp
    ml/pooling_test.cpp
    ml/preference_test.cpp
    ml/pretokenize_test.cpp
    ml/probe_test.cpp
    ml/quant_iq_grids_test.cpp
    ml/quant_iq_test.cpp
    ml/quant_k_test.cpp
    ml/quant_ternary_test.cpp
    ml/quantize_test.cpp
    ml/recurrence_test.cpp
    ml/reward_model_test.cpp
    ml/rl_test.cpp
    ml/rope_modes_test.cpp
    ml/rope_test.cpp
    ml/row_test.cpp
    ml/rwkv_test.cpp
    ml/rwkv_tokenizer_test.cpp
    ml/samplers_test.cpp
    ml/sampling_test.cpp
    ml/self_attention_test.cpp
    ml/sentencepiece_test.cpp
    ml/short_conv_test.cpp
    ml/softmax_test.cpp
    ml/sparse_attention_test.cpp
    ml/spatial_test.cpp
    ml/speculative_test.cpp
    ml/ssd_test.cpp
    ml/tensor_ops_test.cpp
    ml/token_trie_test.cpp
    ml/tokenizer_test.cpp
    ml/transformer_block_test.cpp
    ml/transformer_config_test.cpp
    ml/unicode_test.cpp
    ml/unigram_test.cpp
    ml/wordpiece_test.cpp
    money/asset_test.cpp
    money/iso4217_test.cpp
    money/money_test.cpp
    money/native_test.cpp
    money/rate_test.cpp
    optim/cones_test.cpp
    optim/lbfgs_test.cpp
    optim/line_search_test.cpp
    optim/prox_test.cpp
    optim/scaling_test.cpp
    pipeline/stages_test.cpp
    reflect/member_count_test.cpp
    reflect/string_access_test.cpp
    reflect/string_traits_test.cpp
    reflect/struct_tuple_test.cpp
    sequence/lcp_test.cpp
    sequence/parallel_suffix_array_test.cpp
    sequence/suffix_array_test.cpp
    sequence/symbols_test.cpp
    signal/complex_test.cpp
    signal/convolve_test.cpp
    signal/dct_test.cpp
    signal/fft_test.cpp
    signal/fir_test.cpp
    signal/goertzel_test.cpp
    signal/hilbert_test.cpp
    signal/iir_test.cpp
    signal/mel_test.cpp
    signal/resample_test.cpp
    signal/stft_test.cpp
    signal/window_test.cpp
    sparse/csc_test.cpp
    sparse/ldl_test.cpp
    sparse/ordering_test.cpp
    stats/accumulators_test.cpp
    stats/bootstrap_test.cpp
    stats/covariance_test.cpp
    stats/gamma_test.cpp
    stats/kmeans_test.cpp
    stats/low_discrepancy_test.cpp
    stats/multivariate_normal_test.cpp
    stats/normal_test.cpp
    stats/pivot_test.cpp
    stats/poisson_test.cpp
    stats/random_test.cpp
    stats/ransac_test.cpp
    stats/resample_test.cpp
    stats/uniform_int_test.cpp
    stochastic/jacobi_test.cpp
    stochastic/martingale_test.cpp
    stochastic/ornstein_uhlenbeck_test.cpp
    stochastic/snell_test.cpp
    strings/ascii_test.cpp
    strings/case_test.cpp
    strings/checked_test.cpp
    strings/escape_test.cpp
    strings/inplace_test.cpp
    strings/pad_test.cpp
    strings/text_test.cpp
    strings/trim_test.cpp
    strings/utf8_test.cpp
    time/business_days_test.cpp
    time/civil_test.cpp
    time/names_test.cpp
    time/rfc3339_test.cpp
    time/solar_test.cpp
    time/utc_clock_test.cpp
    time/utc_format_test.cpp
    time/utc_test.cpp
    time/week_date_test.cpp
    token/basic_token_test.cpp
    token/tokens_test.cpp
    tracking/association_test.cpp
    tracking/discrete_test.cpp
    tracking/fusion_test.cpp
    tracking/gaussian_test.cpp
    tracking/generated_test.cpp
    tracking/kalman_test.cpp
    tracking/measurement_test.cpp
    tracking/mixture_test.cpp
    tracking/particle_test.cpp
    tracking/poisson_gamma_test.cpp
    tracking/transition_test.cpp
    tracking/unscented_test.cpp
    twin/twin_bindings_test.cpp
    twin/twin_key_test.cpp
    twin/twin_selection_test.cpp
)
target_link_libraries(snicholls_core_tests PRIVATE snicholls::core snicholls::core_conformance GTest::gtest_main GTest::gmock)
# The portability fixtures (tests/fixtures/), read at run time by the same tests on every platform
# The incremental gate: keep only the selected test files (an empty selection keeps one empty file, so that the
# target still links)
if(NOT SNICHOLLS_CORE_ONLY STREQUAL "")
    get_target_property(_all_tests snicholls_core_tests SOURCES)
    set(_kept)
    foreach(_t IN LISTS _all_tests)
        snicholls_core_selected("tests/${_t}" _selected)
        if(_selected)
            list(APPEND _kept ${_t})
        endif()
    endforeach()
    if(NOT _kept)
        file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/none_test.cpp "// no test selected\n")
        set(_kept ${CMAKE_CURRENT_BINARY_DIR}/none_test.cpp)
    endif()
    set_target_properties(snicholls_core_tests PROPERTIES SOURCES "${_kept}")
endif()
target_compile_definitions(snicholls_core_tests PRIVATE SNICHOLLS_CORE_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
snicholls_core_test_options(snicholls_core_tests)
# ml/grammar_test.cpp compiles json.gbnf at compile time: under Clang that exceeds the default 1,048,576 evaluation
# steps with Xcode 26's libc++ and libstdc++ 15 (ml/grammar.hpp, Known issues)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(snicholls_core_tests PRIVATE -fconstexpr-steps=16777216)
endif()

include(GoogleTest)

# Allocation-failure injection needs a replaced global operator new
# (support/failing_new.cpp), which must not reach the main test binary: its
# own executable. Companion tests of the container headers they prove.
add_executable(snicholls_core_allocation_tests
    containers/dense_id_map_allocation_test.cpp
    containers/object_pool_allocation_test.cpp
    containers/radix_tree_allocation_test.cpp
    support/failing_new.cpp)
target_link_libraries(snicholls_core_allocation_tests PRIVATE snicholls::core GTest::gtest_main)
snicholls_core_test_options(snicholls_core_allocation_tests)
gtest_discover_tests(snicholls_core_allocation_tests PROPERTIES LABELS unit DISCOVERY_MODE PRE_TEST)

# result.hpp under the other unwrap policy (SNICHOLLS_RESULT_THROW=0) is a program of its own: the two policies must
# never meet in one program, and MSVC enforces that at link time (#pragma detect_mismatch, RESULT_PLAN.md D5).
add_executable(snicholls_core_result_terminate_tests
    result_terminate_test.cpp
)
target_link_libraries(snicholls_core_result_terminate_tests PRIVATE snicholls::core GTest::gtest_main)
snicholls_core_test_options(snicholls_core_result_terminate_tests)
gtest_discover_tests(snicholls_core_result_terminate_tests PROPERTIES LABELS unit DISCOVERY_MODE PRE_TEST)
# DISCOVERY_TIMEOUT: listing 1,800 tests took over the default 5 s on a loaded macOS x86-64 runner
gtest_discover_tests(snicholls_core_tests PROPERTIES LABELS unit DISCOVERY_MODE PRE_TEST DISCOVERY_TIMEOUT 120)

# The diamond rules are CMake, so they are tested with CMake: a fixture project
# reaches core twice and the script checks that the right copy wins, that an
# unmet minimum fails configure, and that two versions are refused.
add_test(NAME cmake.diamond
    COMMAND ${CMAKE_COMMAND}
        -DCORE_SOURCE_DIR=${PROJECT_SOURCE_DIR}
        -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/diamond
        -DCXX=${CMAKE_CXX_COMPILER}
        -DGENERATOR=${CMAKE_GENERATOR}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/diamond_test.cmake)
set_tests_properties(cmake.diamond PROPERTIES LABELS boundary TIMEOUT 900)

# Generated code must match its generator: detail/struct_binders.hpp is written
# by scripts/generate_struct_binders.py and never edited by hand.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME generated.struct_binders_up_to_date
    COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/scripts/generate_struct_binders.py --check)
set_tests_properties(generated.struct_binders_up_to_date PROPERTIES LABELS boundary)

# The Unicode tables of ml/unicode.hpp (detail/unicode_tables.hpp) must be exactly what
# scripts/generate_unicode_tables.py writes from the committed extract of UnicodeData.txt.
add_test(NAME generated.unicode_tables_up_to_date
    COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/scripts/generate_unicode_tables.py --check)
set_tests_properties(generated.unicode_tables_up_to_date PROPERTIES LABELS boundary)
# The ISO 4217 table (detail/iso4217_table.hpp) must be exactly what scripts/generate_iso4217.py writes from SIX's
# lists committed under scripts/data/iso4217/.
add_test(NAME generated.iso4217_up_to_date
    COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/scripts/generate_iso4217.py --check)
set_tests_properties(generated.iso4217_up_to_date PROPERTIES LABELS boundary)
# The ISO 3166-1 table (detail/iso3166_table.hpp) must be exactly what scripts/generate_iso3166.py writes from the CLDR
# extract under scripts/data/cldr/, SIX's list one and the E.164 snapshot.
add_test(NAME generated.iso3166_up_to_date
    COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/scripts/generate_iso3166.py --check)
set_tests_properties(generated.iso3166_up_to_date PROPERTIES LABELS boundary)
# The country and currency oracle fixtures (tests/fixtures/countries/, tests/fixtures/money/currencies.tsv) must be
# what scripts/generate_country_fixtures.py computes with pycountry, babel and phonenumbers; skipped unless the pinned
# releases are installed.
add_test(NAME generated.country_fixtures_up_to_date
    COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/scripts/generate_country_fixtures.py --check)
set_tests_properties(generated.country_fixtures_up_to_date PROPERTIES LABELS boundary)
# The token types (detail/token_table.hpp) and tests/fixtures/tokens/tokens.txt must be exactly what
# scripts/generate_tokens.py writes from the data committed under scripts/data/tokens/.
add_test(NAME generated.tokens_up_to_date
    COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/scripts/generate_tokens.py --check)
set_tests_properties(generated.tokens_up_to_date PROPERTIES LABELS boundary)
# The curated tokens against Uniswap Labs' default token list (GPL-3.0, never committed): the pinned npm release is
# downloaded into a temporary directory and compared. Needs the network: skipped (77) unless
# -DSNICHOLLS_CORE_NETWORK_TESTS=ON or SNICHOLLS_CORE_NETWORK_TESTS=1 in the environment, or when the download fails.
add_test(NAME external.tokens_cross_check
    COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/scripts/generate_tokens.py --cross-check --ctest
            $<$<BOOL:${SNICHOLLS_CORE_NETWORK_TESTS}>:--enabled>)
set_tests_properties(external.tokens_cross_check PROPERTIES LABELS boundary SKIP_RETURN_CODE 77)
# The money fixtures (tests/fixtures/money/) must be what scripts/generate_money_fixtures.py computes with Python's
# decimal.
add_test(NAME generated.money_fixtures_up_to_date
    COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/scripts/generate_money_fixtures.py --check)
set_tests_properties(generated.money_fixtures_up_to_date PROPERTIES LABELS boundary)
# The E.164 country calling codes (detail/e164_country_codes.hpp) must be exactly what
# scripts/generate_e164_country_codes.py writes from the committed snapshot scripts/data/e164/country_codes.txt.
add_test(NAME generated.e164_country_codes_up_to_date
    COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/scripts/generate_e164_country_codes.py --check)
set_tests_properties(generated.e164_country_codes_up_to_date PROPERTIES LABELS boundary)
# The E.164 oracle fixture (tests/fixtures/e164/parse.tsv) must be what scripts/generate_e164_fixtures.py computes
# with the Python phonenumbers package; skipped when phonenumbers 9.0.44 is not installed.
add_test(NAME generated.e164_fixtures_up_to_date
    COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/scripts/generate_e164_fixtures.py --check)
set_tests_properties(generated.e164_fixtures_up_to_date PROPERTIES LABELS boundary)
# The hash oracle fixtures (tests/fixtures/hash/oracle_*.txt) must be what scripts/generate_hash_fixtures.py
# computes from Python's hashlib, hmac and zlib; cases whose oracle package is not installed are skipped.
add_test(NAME generated.hash_fixtures_up_to_date
    COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/scripts/generate_hash_fixtures.py --check)
set_tests_properties(generated.hash_fixtures_up_to_date PROPERTIES LABELS boundary)

# The time portability fixtures (tests/fixtures/time/) must be exactly what
# scripts/generate_time_fixtures.py writes from Python's datetime and exact integer arithmetic.
add_test(NAME generated.time_fixtures_up_to_date
    COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/scripts/generate_time_fixtures.py --check)
set_tests_properties(generated.time_fixtures_up_to_date PROPERTIES LABELS boundary)
# The day-count and business-day oracle fixtures (tests/fixtures/finance/day_count.txt, business_day.txt) must be what
# scripts/generate_finance_fixtures.py computes with QuantLib; skipped when QuantLib 1.44 is not installed.
add_test(NAME generated.finance_fixtures_up_to_date
    COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/scripts/generate_finance_fixtures.py --check basic)
set_tests_properties(generated.finance_fixtures_up_to_date PROPERTIES LABELS boundary)
# The other day counts, BUS/252 and ACT/ACT ICMA accrued interest (day_count_quantlib.txt, day_count_icma_schedule.txt,
# business_252.txt, bond_accrued_icma.txt): the same script, from QuantLib 1.44; skipped without it.
add_test(NAME generated.day_count_fixtures_up_to_date
    COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/scripts/generate_finance_fixtures.py --check day_counts)
set_tests_properties(generated.day_count_fixtures_up_to_date PROPERTIES LABELS boundary)
# The market calendars (holiday_calendars_*.txt): the same script, from QuantLib 1.44; skipped without it.
add_test(NAME generated.holiday_calendar_fixtures_up_to_date
    COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/scripts/generate_finance_fixtures.py --check calendars)
set_tests_properties(generated.holiday_calendar_fixtures_up_to_date PROPERTIES LABELS boundary)
# The pricing oracle fixtures (tests/fixtures/finance/black76.txt, bachelier.txt, bond.txt, swap.txt,
# variance_swap.txt) must be what scripts/generate_pricing_fixtures.py computes with QuantLib; skipped without QuantLib 1.44.
add_test(NAME generated.pricing_fixtures_up_to_date
    COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/scripts/generate_pricing_fixtures.py --check)
set_tests_properties(generated.pricing_fixtures_up_to_date PROPERTIES LABELS boundary)
# The check-digit oracle fixture (tests/fixtures/ids/check_digits.txt) must be what
# scripts/generate_check_digit_fixtures.py computes with python-stdnum; skipped when python-stdnum 2.2 is not installed.
add_test(NAME generated.check_digit_fixtures_up_to_date
    COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/scripts/generate_check_digit_fixtures.py --check)
set_tests_properties(generated.check_digit_fixtures_up_to_date PROPERTIES LABELS boundary)
# The ISO week-date fixture (tests/fixtures/time/week_date.txt) must be what scripts/generate_week_date_fixtures.py
# computes with Python's datetime.
add_test(NAME generated.week_date_fixtures_up_to_date
    COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/scripts/generate_week_date_fixtures.py --check)
set_tests_properties(generated.week_date_fixtures_up_to_date PROPERTIES LABELS boundary)
# The Goertzel oracle fixture (tests/fixtures/signal/goertzel.txt) must be what scripts/generate_goertzel_fixtures.py
# computes with numpy; skipped when numpy 2.2.5 is not installed.
add_test(NAME generated.goertzel_fixtures_up_to_date
    COMMAND Python3::Interpreter -I ${PROJECT_SOURCE_DIR}/scripts/generate_goertzel_fixtures.py --check)
set_tests_properties(generated.goertzel_fixtures_up_to_date PROPERTIES LABELS boundary)
# The returns oracle fixture (tests/fixtures/finance/returns.txt) must be what scripts/generate_returns_fixtures.py
# computes with numpy-financial, decimal and fractions; skipped when numpy-financial 1.0.0 is not installed.
add_test(NAME generated.returns_fixtures_up_to_date
    COMMAND Python3::Interpreter -I ${PROJECT_SOURCE_DIR}/scripts/generate_returns_fixtures.py --check)
set_tests_properties(generated.returns_fixtures_up_to_date PROPERTIES LABELS boundary)

# Compile-fail tests. Each case in compile_fail/ is one source built twice, as
# an object library outside ALL: with SNICHOLLS_COMPILE_FAIL defined it must
# fail, and the test passes only if the build output matches the expected
# message (PASS_REGULAR_EXPRESSION, so a build that fails for another reason
# does not pass). Without it the same source is the positive control and must
# build, so a broken harness, or a case that fails for a reason unrelated to
# the rule, cannot pass silently. The build runs through the generator
# (cmake --build), never by calling the compiler directly, so it gets the
# compiler's environment on every platform, MSVC included, and the same flags
# as every other target.
set(_compile_fail_cases
    "struct_tuple_size_mismatch|snicholls::from_tuple: tuple size must equal the struct's number of members"
    "struct_tuple_narrowing_int_to_double|snicholls::from_tuple: every element must convert to its member without narrowing"
    "struct_tuple_narrowing_int_to_bool|snicholls::from_tuple: every element must convert to its member without narrowing"
    "member_count_reference_member|snicholls::member_count: cannot count members - reference members are not supported"
    "member_count_over_limit|snicholls::member_count: struct has more than SNICHOLLS_MAX_STRUCT_MEMBERS members"
    "struct_binders_over_generated|SNICHOLLS_MAX_STRUCT_MEMBERS exceeds the generated binders"
    "string_access_unterminated_array|snicholls_character_array_is_not_nul_terminated"
    "invoke_with_generic_lambda|snicholls::invoke_with: every callable needs exactly one non-template operator"
    "invoke_with_mutable_reference|snicholls::invoke_with: a parameter cannot be a non-const lvalue reference"
    "acout_unprintable|snicholls: no way to print this type"
    "enums_unfixed|snicholls::enum reflection: give the enumeration a fixed underlying type"
    "phone_number_literal_invalid|_e164: not an E.164 number"
    "permutation_count_overflow|snicholls::permutation_count: the count does not fit"
    "thread_t_lengths|snicholls::meta::thread_t: the threaded arguments must all be the same length"
    "thread_t_position|snicholls::meta::thread_t: the position specification does not fit"
    "thread_apply_lengths|snicholls::thread_apply: the threaded tuples must all be the same length"
    "thread_apply_mixed_void|snicholls::thread_apply: the calls must all return void or all return a value"
    "linalg_backend_missing_member|snicholls::linalg::lu_factor: the backend has no member"
    "fsm_shadowed_row|snicholls::fsm: a row can never run: an earlier row leaves the same state"
    "fsm_unreachable_state|snicholls::fsm: no row reaches this state"
    "fsm_exit_from_terminal|leaves X, the terminal state"
    "fsm_missing_enumerator|has no enumerator of the machine's state enumeration"
    "fsm_no_initial_state|snicholls::fsm: the table has no initial state"
    "version_two_copies|snicholls-core: two versions in one translation unit"
    "fsm_constructor_argument|snicholls::fsm: a constructor argument is neither the definition nor a dependency"
    "fn_curry_generic_lambda|snicholls::fn::curry: a generic or overloaded callable has no arity of its own"
    "fn_match_not_exhaustive|snicholls::fn::match: not exhaustive")
foreach(_case_and_regex IN LISTS _compile_fail_cases)
    string(REPLACE "|" ";" _parts "${_case_and_regex}")
    list(GET _parts 0 _case)
    list(GET _parts 1 _regex)
    snicholls_core_selected("tests/compile_fail/${_case}.cpp" _selected)
    if(NOT _selected)
        continue()
    endif()
    foreach(_variant IN ITEMS fail control)
        set(_target snicholls_core_compile_fail_${_case}_${_variant})
        add_library(${_target} OBJECT EXCLUDE_FROM_ALL compile_fail/${_case}.cpp)
        target_link_libraries(${_target} PRIVATE snicholls::core)
        snicholls_core_test_options(${_target})
        if(_variant STREQUAL "fail")
            target_compile_definitions(${_target} PRIVATE SNICHOLLS_COMPILE_FAIL)
            set(_test compile_fail.${_case})
        else()
            set(_test compile_fail.${_case}.control)
        endif()
        add_test(NAME ${_test}
            COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target ${_target} --config $<CONFIG>)
        # One build at a time in this tree, whatever ctest -j says
        set_tests_properties(${_test} PROPERTIES LABELS boundary RESOURCE_LOCK snicholls_core_build_tree)
        if(_variant STREQUAL "fail")
            set_tests_properties(${_test} PROPERTIES PASS_REGULAR_EXPRESSION "${_regex}")
        endif()
    endforeach()
endforeach()
# MSVC does not print the text a consteval function throws, only that it threw and where
if(MSVC)
    set_tests_properties(compile_fail.phone_number_literal_invalid PROPERTIES
        PASS_REGULAR_EXPRESSION "while evaluating function '[^']*operator \"\"_e164")
endif()
