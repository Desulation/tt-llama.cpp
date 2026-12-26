# SPDX-License-Identifier: MIT
if("$ENV{TT_METAL_HOME}" STREQUAL "")
    message(FATAL_ERROR "TT_METAL_HOME is not set")
endif()

message(STATUS "Metalium found.")

set(
    TT_METAL_INSTALL_PREFIX
    ""
    CACHE PATH
    "Installed tt-metal prefix; defaults to CMAKE_INSTALL_PREFIX from TT_METAL_HOME/build"
)
set(_tt_metal_cache "$ENV{TT_METAL_HOME}/build/CMakeCache.txt")
if(NOT EXISTS "${_tt_metal_cache}")
    message(FATAL_ERROR "tt-metal build cache is missing: ${_tt_metal_cache}")
endif()
file(
    STRINGS "${_tt_metal_cache}" _tt_metal_install_prefix_entry
    REGEX "^CMAKE_INSTALL_PREFIX:PATH="
    LIMIT_COUNT 1
)
if(NOT _tt_metal_install_prefix_entry)
    message(FATAL_ERROR "tt-metal build cache has no CMAKE_INSTALL_PREFIX: ${_tt_metal_cache}")
endif()
string(
    REGEX REPLACE "^CMAKE_INSTALL_PREFIX:PATH=" ""
    _tt_metal_cache_install_prefix "${_tt_metal_install_prefix_entry}"
)
file(
    STRINGS "${_tt_metal_cache}" _tt_metal_source_entry
    REGEX "^CMAKE_HOME_DIRECTORY:INTERNAL="
    LIMIT_COUNT 1
)
if(NOT _tt_metal_source_entry)
    message(FATAL_ERROR "tt-metal build cache has no CMAKE_HOME_DIRECTORY: ${_tt_metal_cache}")
endif()
string(
    REGEX REPLACE "^CMAKE_HOME_DIRECTORY:INTERNAL=" ""
    _tt_metal_cache_source "${_tt_metal_source_entry}"
)
file(REAL_PATH "$ENV{TT_METAL_HOME}" _tt_metal_home_real)
file(REAL_PATH "${_tt_metal_cache_source}" _tt_metal_cache_source_real)
if(NOT _tt_metal_home_real STREQUAL _tt_metal_cache_source_real)
    message(
        FATAL_ERROR
        "TT_METAL_HOME does not match the source that produced its build cache: "
        "${_tt_metal_home_real} != ${_tt_metal_cache_source_real}"
    )
endif()
if(TT_METAL_INSTALL_PREFIX)
    file(REAL_PATH "${TT_METAL_INSTALL_PREFIX}" _tt_metal_requested_install_real)
    file(REAL_PATH "${_tt_metal_cache_install_prefix}" _tt_metal_cache_install_real)
    if(NOT _tt_metal_requested_install_real STREQUAL _tt_metal_cache_install_real)
        message(
            FATAL_ERROR
            "TT_METAL_INSTALL_PREFIX must match the install prefix recorded by the "
            "TT_METAL_HOME build cache so headers and linked libraries share provenance: "
            "${_tt_metal_requested_install_real} != ${_tt_metal_cache_install_real}"
        )
    endif()
endif()
set(_tt_metal_install_prefix "${_tt_metal_cache_install_prefix}")
if(NOT EXISTS "${_tt_metal_install_prefix}/include/fmt/base.h")
    message(
        FATAL_ERROR
        "tt-metal install is missing include/fmt/base.h under "
        "${_tt_metal_install_prefix}; build and install the exact tt-metal checkout or "
        "set TT_METAL_INSTALL_PREFIX"
    )
endif()
if(NOT EXISTS "${_tt_metal_install_prefix}/include/metalium-thirdparty/reflect")
    message(
        FATAL_ERROR
        "tt-metal install is missing include/metalium-thirdparty/reflect under "
        "${_tt_metal_install_prefix}; build and install the exact tt-metal checkout or "
        "set TT_METAL_INSTALL_PREFIX"
    )
endif()
message(STATUS "Using tt-metal install prefix: ${_tt_metal_install_prefix}")

set(TT_METAL_SOURCE_ROOT "$ENV{TT_METAL_HOME}")
set(TT_METAL_BUILD_ROOT "$ENV{TT_METAL_HOME}/build")
set(TT_METAL_INSTALL_ROOT "${_tt_metal_install_prefix}")
unset(_tt_metal_library CACHE)
find_library(
    _tt_metal_library
    NAMES tt_metal
    PATHS
        "$ENV{TT_METAL_HOME}/build/tt_metal"
        "$ENV{TT_METAL_HOME}/build/lib"
        "$ENV{TT_METAL_HOME}/build"
    NO_DEFAULT_PATH
    REQUIRED
)
set(_ttnn_library "$ENV{TT_METAL_HOME}/build/ttnn/_ttnncpp.so")
if(NOT EXISTS "${_ttnn_library}")
    message(FATAL_ERROR "tt-metal build is missing ${_ttnn_library}")
endif()

# With GGML_METALIUM_TT_METAL_BUILD_PROVENANCE_PATH set, check tt-metal against the pinned commit (tt-metal.lock) and its
# build provenance.
if(GGML_METALIUM_TT_METAL_BUILD_PROVENANCE_PATH)
    set(_tt_metal_lock "${CMAKE_CURRENT_LIST_DIR}/tt-metal.lock")
    if(NOT EXISTS "${_tt_metal_lock}")
        message(FATAL_ERROR "reviewed tt-metal lock is missing: ${_tt_metal_lock}")
    endif()
    file(
        STRINGS "${_tt_metal_lock}" _tt_metal_lock_commit_entry
        REGEX "^commit: [0-9a-f]+$"
        LIMIT_COUNT 1
    )
    if(NOT _tt_metal_lock_commit_entry)
        message(FATAL_ERROR "reviewed tt-metal lock has no exact commit")
    endif()
    string(REGEX REPLACE "^commit: " "" TT_METAL_EXPECTED_COMMIT "${_tt_metal_lock_commit_entry}")

    set(_tt_metal_install_manifest "$ENV{TT_METAL_HOME}/build/install_manifest.txt")
    if(NOT EXISTS "${_tt_metal_install_manifest}")
        message(
            FATAL_ERROR
            "tt-metal install manifest is missing: ${_tt_metal_install_manifest}; "
            "install the exact build before configuring ggml"
        )
    endif()
    set(TT_METAL_INSTALL_MANIFEST "${_tt_metal_install_manifest}")
    set(TT_METAL_LINKED_LIBRARIES "${_tt_metal_library};${_ttnn_library}")
    include(cmake/verify_tt_metal_install.cmake)
    list(GET TT_METAL_VERIFIED_INSTALLED_LIBRARIES 0 _tt_metal_installed_library)
    list(GET TT_METAL_VERIFIED_INSTALLED_LIBRARIES 1 _ttnn_installed_library)
    set(_tt_metal_library "${_tt_metal_installed_library}")
    set(_ttnn_library "${_ttnn_installed_library}")
    file(SHA256 "${_tt_metal_library}" _tt_metal_library_sha256)
    file(SHA256 "${_ttnn_library}" _ttnn_library_sha256)
    set(
        GGML_METALIUM_TT_METAL_HEADER_FINGERPRINT
        "${TT_METAL_HEADER_FINGERPRINT}"
        CACHE STRING
        "Content identity of source-matched installed tt-metal headers"
        FORCE
    )
    set(
        GGML_METALIUM_TT_METAL_HEADER_COUNT
        "${TT_METAL_COMPARED_HEADER_COUNT}"
        CACHE STRING
        "Number of source-matched installed tt-metal headers"
        FORCE
    )
    set(
        GGML_METALIUM_TT_METAL_LIBRARY_SHA256
        "${_tt_metal_library_sha256}"
        CACHE STRING
        "Content identity of the linked tt-metal library"
        FORCE
    )
    set(
        GGML_METALIUM_TTNN_LIBRARY_SHA256
        "${_ttnn_library_sha256}"
        CACHE STRING
        "Content identity of the linked TTNN library"
        FORCE
    )
    set(
        GGML_METALIUM_TT_METAL_LIBRARY_FINGERPRINT
        "${TT_METAL_LIBRARY_FINGERPRINT}"
        CACHE STRING
        "Content identity of all linked manifest-listed tt-metal libraries"
        FORCE
    )
    set(
        GGML_METALIUM_TT_METAL_SOURCE_FINGERPRINT
        "${TT_METAL_SOURCE_FINGERPRINT}"
        CACHE STRING
        "Exact clean tt-metal source commit/tree/submodule identity"
        FORCE
    )
    set(
        GGML_METALIUM_TT_METAL_BUILD_PROVENANCE_SHA256
        "${TT_METAL_BUILD_PROVENANCE_SHA256}"
        CACHE STRING
        "Exact source/header/library build provenance for the installed tt-metal stack"
        FORCE
    )
    set(
        GGML_METALIUM_TT_METAL_BUILD_PROVENANCE_PATH
        "${TT_METAL_BUILD_PROVENANCE}"
        CACHE FILEPATH
        "Exact-source provenance record for the installed tt-metal stack"
        FORCE
    )
endif()

# The path admission table: admission/admission.json (the maintainers' calibration verdicts, never edited by hand) becomes
# a generated row array the backend compiles in (cmake/admission_table.cmake, admission.hpp). string(JSON) needs CMake
# 3.19; the project floor is 3.14, so the backend checks here.
if(CMAKE_VERSION VERSION_LESS 3.19)
    message(FATAL_ERROR "ggml-metalium needs CMake 3.19 or newer to read admission/admission.json (found ${CMAKE_VERSION})")
endif()
set(ADMISSION_JSON "${CMAKE_CURRENT_SOURCE_DIR}/admission/admission.json")
set(GGML_METALIUM_ADMISSION_TABLE_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated" CACHE INTERNAL "directory of the generated admission table")
set(ADMISSION_TABLE_OUTPUT "${GGML_METALIUM_ADMISSION_TABLE_DIR}/ggml-metalium-admission-table.inc")
file(MAKE_DIRECTORY "${GGML_METALIUM_ADMISSION_TABLE_DIR}")
include(cmake/admission_table.cmake)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ADMISSION_JSON}")

ggml_add_backend_library(ggml-metalium
    ggml-metalium.cpp
    flash-attn.cpp
    buffer.cpp
    view-realize.cpp
    trace.cpp
    mul-mat-id.cpp
    graph-reorder.cpp
    process-exit-guard.cpp
    row-block-view.cpp
    kv-cache-plan.cpp
    kv-cache.cpp
    compiler.cpp
    utils.cpp
    rope.cpp
    wkv7.cpp
    ssm_scan_fused.cpp
    gdn_step_fused.cpp
    slice_write_folded.cpp
    tile_pages_copy.cpp
    ssm_conv_tiles.cpp
    ssm_conv_step.cpp
    eltwise_chain.cpp
    tile_rows_gather.cpp
    slot_gather.cpp
    moe_slot_combine.cpp
    glu_row.cpp
    norm_row0.cpp
    tile_row_readback.cpp
    head_rows.cpp
    rms_norm_scale.cpp
    rms_norm_wide.cpp
    tile_rows_scatter.cpp
    kv_pair_write.cpp
    kv_quant.cpp
    kvq_attend.cpp
    topk_moe.cpp
    moe_compute.cpp
    moe_rows_wsum.cpp
    expert_groups.cpp
    bank_stream_matmul.cpp
    embedding.cpp
    decode_mask.cpp
    sdpa_decode.cpp
    attention_softcap.cpp
    ccl.cpp
    tp_select.cpp
    trace-reserve.cpp
    runtime-probe.cpp
    gguf-pack.cpp
    experts-file.cpp
    gguf_linear.cpp
    sibling_matmul.cpp
    stream_block_matmul.cpp
    hc_pre_flat_gate.cpp
    gdn_prefill_io.cpp
    gdn_prefill_fused.cpp
    gdn_gated_norm.cpp
    moe_situ.cpp
    moe_situ_run.cpp
    sparse_matmul_indexed.cpp
    rel_bias_mask.cpp
    rel_bias_mask_run.cpp
    head_clip.cpp
    head_clip_run.cpp
    norm_concat.cpp
    ctrl_gate.cpp
    norm_concat_run.cpp
    ctrl_tail.cpp
    ctrl_tail_run.cpp
    depth_mix.cpp
    depth_mix_rows.cpp
    rel_bias_rows.cpp
    short_conv_rows.cpp
    qkvr_rows.cpp
    kv_window.cpp
    heads_gate.cpp
    heads_gate_run.cpp
    attn_step.cpp
    attn_step_run.cpp
    attn_inputs.cpp
    attn_inputs_run.cpp
    mm_probe.cpp
    hc_streams.cpp
    input_device_tilize.cpp
    prefill_sibling_matmul.cpp
    hc_stream_weight.cpp
    hc_stream_mix.cpp
    hc_up_mix.cpp
    hc_stream_norm.cpp
    hc_stream_norm_split.cpp
    hc_stream_post.cpp
    hc_post_norm.cpp
    hc_pre_rows.cpp
    gdn_prefill_glue.cpp
    trace_anchor_release.cpp
)

# tt-metal's own headers come from its source tree, ahead of the install: a header there that the install does not ship
# includes its siblings by relative path, so a header both trees hold must resolve to the source copy everywhere (clang
# does not merge two copies under #pragma once). The install and build tree supply the fetched third-party headers (fmt,
# reflect) and the generated ones.
target_include_directories(ggml-metalium PRIVATE
    "${GGML_METALIUM_ADMISSION_TABLE_DIR}"
    # Metalium
    $ENV{TT_METAL_HOME}
    $ENV{TT_METAL_HOME}/tt_metal
    $ENV{TT_METAL_HOME}/tt_metal/api
    $ENV{TT_METAL_HOME}/tt_stl
    $ENV{TT_METAL_HOME}/tt_metal/third_party/umd
    $ENV{TT_METAL_HOME}/tt_metal/hw/inc/
    $ENV{TT_METAL_HOME}/tt_metal/third_party/tracy/public/tracy
    $ENV{TT_METAL_HOME}/tt_metal/third_party/tracy/public/
    $ENV{TT_METAL_HOME}/tt_metal/hostdevcommon/api/
    $ENV{TT_METAL_HOME}/tt_metal/include

    # TTNN
    $ENV{TT_METAL_HOME}/ttnn
    $ENV{TT_METAL_HOME}/ttnn/api
    $ENV{TT_METAL_HOME}/ttnn/cpp

    "${_tt_metal_install_prefix}/include"
    "${_tt_metal_install_prefix}/include/metalium-thirdparty"
    $ENV{TT_METAL_HOME}/build/include
    $ENV{TT_METAL_HOME}/build/include/metalium-thirdparty

    # Parent GGML stuff
    ..

    # Last, so it resolves only what nothing above does: tt-metal's internal headers (impl/program/program_impl.hpp)
    # include the API without the tt-metalium/ scope, as tt_metal's own sources may
    $ENV{TT_METAL_HOME}/tt_metal/api/tt-metalium
)

# The ttnn headers are not clean against narrowing in braced initializers, which clang rejects by default; tt-metal's
# own consumers of them (tests/, tt-train/) turn the diagnostic off the same way.
target_compile_options(ggml-metalium PRIVATE "$<$<CXX_COMPILER_ID:Clang>:-Wno-c++11-narrowing>")
# GCC 12 reports false -Wstringop-overflow / -Wrestrict warnings in ttnn's device_operation.hpp once per device operation
# type.
set_source_files_properties(kvq_attend.cpp tile_row_readback.cpp PROPERTIES COMPILE_OPTIONS
                            "$<$<CXX_COMPILER_ID:GNU>:-Wno-stringop-overflow;-Wno-restrict>")

target_link_directories(ggml-metalium PRIVATE
    $ENV{TT_METAL_HOME}/build/ttnn
    $ENV{TT_METAL_HOME}/build/tt_metal
)

# Metalium uses ggml_get_type_traits_cpu() for host-side BF16 and quantized readback conversion. Declare that dependency
# directly so executables that do not otherwise call the CPU backend retain libggml-cpu under --as-needed. A
# GGML_BACKEND_DL module cannot link ggml-cpu (another module): it uses ggml-base's converters and the host's CPU backend.
set(_ggml_metalium_cpu_library ggml-cpu)
if(GGML_BACKEND_DL)
    set(_ggml_metalium_cpu_library "")
endif()

target_link_libraries(ggml-metalium PRIVATE
    # Metalium
    "${_tt_metal_library}"

    # TTNN
    "${_ttnn_library}"

    ${_ggml_metalium_cpu_library}
    ggml-base
)

# tt-metal installs its runtime root (tt_metal/ and the other kernel sources it compiles at run time) at
# <prefix>/libexec/tt-metalium. The backend looks there last when TT_METAL_RUNTIME_ROOT is unset (runtime-probe.hpp).
set(_tt_metal_install_runtime_root "${_tt_metal_install_prefix}/libexec/tt-metalium")
if(NOT IS_DIRECTORY "${_tt_metal_install_runtime_root}/tt_metal")
    message(STATUS "tt-metal install has no runtime root at ${_tt_metal_install_runtime_root}")
    set(_tt_metal_install_runtime_root "")
endif()
target_compile_definitions(ggml-metalium PRIVATE
    GGML_METALIUM_TT_METAL_INSTALL_RUNTIME_ROOT="${_tt_metal_install_runtime_root}"
)

if(GGML_METALIUM_EMBED_KERNELS)
    add_library(ggml-metalium-kernels STATIC)
    set(GGML_METALIUM_EMBED_KERNELS
            rope_reader
            rope_compute
            rope_writer
            wkv7_reader
            wkv7_chunked_compute
            wkv7_decodeL_reader
            wkv7_decodeL_compute
            wkv7_writer
            ssm_scan_fused_reader
            ssm_scan_fused_compute
            ssm_scan_fused_writer
            gdn_step_fused_reader
            gdn_step_fused_compute
            gdn_step_fused_writer
            gdn_layer_loop_reader
            gdn_layer_loop_writer
            slice_write_folded_dm
            tile_pages_copy_dm
            ssm_conv_tiles_reader
            ssm_conv_tiles_compute
            ssm_conv_tiles_writer
            ssm_conv_step_reader
            ssm_conv_step_compute
            ssm_conv_step_writer
            eltwise_chain_reader
            eltwise_chain_compute
            eltwise_chain_writer
            row_reduce_chain_reader
            row_reduce_chain_compute
            row_reduce_chain_writer
            rms_norm_wide_stats_reader
            rms_norm_wide_stats_compute
            rms_norm_wide_stats_writer
            rms_norm_wide_apply_reader
            rms_norm_wide_apply_compute
            rms_norm_wide_apply_writer
            tile_rows_gather_dm
            slot_gather_dm
            moe_slot_combine_reader
            moe_slot_combine_compute
            moe_slot_combine_writer
            glu_row_reader
            glu_row_compute
            glu_row_writer
            norm_row0_reader
            norm_row0_compute
            norm_row0_writer
            tile_row_readback_dm
            head_rows_dm
            tile_rows_scatter_dm
            kv_pair_write_dm
            kv_quant_write_dm
            kv_quant_write_io
            kv_quant_write_worker
            kv_quant_write_compute
            kv_quant_read_reader
            kv_quant_read_compute
            kv_quant_read_writer
            kvq_attend_reader
            kvq_attend_compute
            kvq_attend_writer
            kvq_softmax_reader
            kvq_softmax_compute
            kvq_softmax_writer
            kvq_rotate_write_reader
            kvq_rotate_write_compute
            kvq_rotate_write_writer
            topk_moe_dm
            expert_groups_plan_dm
            expert_groups_rows_dm
            expert_rows_tilize_reader
            expert_rows_tilize_compute
            expert_rows_tilize_writer
            bank_stream_matmul_reader
            bank_stream_matmul_compute
            bank_stream_matmul_writer
            rms_norm_wide_fused_reader
            rms_norm_wide_fused_writer
            rms_norm_wide_fused_compute
            embedding_gather_reader
            embedding_gather_compute
            embedding_gather_writer
            gguf_linear_reader
            gguf_linear_writer
            gguf_linear_compute
            gguf_linear_rows_act_reader
            gguf_linear_rows_writer
            gguf_linear_rows_compute
            gdn_prep_mix_reader
            gdn_gated_norm_reader
            gdn_gated_norm_compute
            gdn_gated_norm_writer
            moe_situ_reader
            moe_situ_compute
            moe_situ_writer
            moe_situ_slab_reader
            moe_situ_slab_writer
            rel_bias_mask_reader
            rel_bias_mask_compute
            rel_bias_mask_writer
            head_clip_reader
            head_clip_compute
            head_clip_writer
            norm_concat_reader
            norm_concat_compute
            norm_concat_writer
            ctrl_gate_reader
            ctrl_gate_compute
            ctrl_gate_writer
            ctrl_tail_reader
            ctrl_tail_compute
            ctrl_tail_writer
            depth_mix_reader
            depth_mix_compute
            depth_mix_writer
            depth_mix_rows_reader
            depth_mix_rows_compute
            depth_mix_rows_writer
            rel_bias_rows_reader
            rel_bias_rows_compute
            rel_bias_rows_writer
            short_conv_rows_reader
            short_conv_rows_compute
            short_conv_rows_writer
            qkvr_rows_reader
            qkvr_rows_compute
            qkvr_rows_writer
            kv_window_copy
            heads_gate_reader
            heads_gate_compute
            heads_gate_writer
            attn_step_reader
            attn_step_compute
            attn_step_writer
            attn_inputs_reader
            attn_inputs_compute
            attn_inputs_writer
            mm_probe_reader
            mm_probe_compute
            mm_probe_writer
            gdn_state_tiles_reader
            gdn_state_tiles_compute
            gdn_state_tiles_writer
            hc_stream_mix_reader
            hc_stream_mix_compute
            hc_stream_mix_writer
            hc_up_mix_lo
            hc_up_mix_rw
            hc_up_mix_compute
            hc_stream_norm_reader
            hc_stream_norm_compute
            hc_stream_norm_writer
            hc_stream_post_reader
            hc_stream_post_compute
            hc_stream_post_writer
            hc_post_norm_reader
            hc_post_norm_compute
            hc_post_norm_writer
            hc_pre_rows_reader
            hc_pre_rows_compute
            hc_pre_rows_writer
            conv_state_rows_dm
            hc_stream_norm_split_reader
            hc_stream_norm_split_compute
            hc_stream_norm_split_writer
            moe_rows_wsum_reader
            moe_rows_wsum_compute
            moe_rows_wsum_writer
    )
    include(cmake/add_kernel.cmake)
    foreach(kernel IN ITEMS ${GGML_METALIUM_EMBED_KERNELS})
        add_kernel(ggml-metalium-kernels ${kernel})
    endforeach()
    register_kernels(ggml-metalium "${GGML_METALIUM_EMBED_KERNELS}")
    target_link_libraries(ggml-metalium PRIVATE ggml-metalium-kernels)
    target_compile_definitions(ggml-metalium PRIVATE GGML_METALIUM_EMBED_KERNELS)
    set_target_properties(ggml-metalium-kernels PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_options(ggml-metalium-kernels PRIVATE -Wno-missing-declarations)
endif()


# ttPseudoRowMajor (ttprm): optional fused view/eltwise ops that consume ggml views without
# materializing the reshape relayout. Enabled when $TTPRM_HOME points at the ttPseudoRowMajor
# checkout, or when TTPRM_DIR points directly at its ttprm subdir.
set(TTPRM_DIR "" CACHE PATH "ttPseudoRowMajor ttprm library dir")
set(TTPRM_SOURCE_DIR "")
set(_ggml_metalium_feature_ttprm false)
if(DEFINED ENV{TTPRM_HOME} AND NOT "$ENV{TTPRM_HOME}" STREQUAL "")
    set(TTPRM_SOURCE_DIR "$ENV{TTPRM_HOME}/ttprm")
elseif(TTPRM_DIR)
    set(TTPRM_SOURCE_DIR "${TTPRM_DIR}")
endif()

if(TTPRM_SOURCE_DIR)
    # ttprm's lib subdir links two interface targets (ttmetal/ttnnlib). The real tt-metal/ttnn
    # libraries are already linked into ggml-metalium, so here they only carry include paths +
    # defines for compiling ttprm_ttnn; provide them if the surrounding build hasn't.
    if(NOT TARGET ttmetal)
        add_library(ttmetal INTERFACE)
        target_include_directories(ttmetal INTERFACE
            $ENV{TT_METAL_HOME}/build/include
    $ENV{TT_METAL_HOME}/build/include/metalium-thirdparty
            $ENV{TT_METAL_HOME}
            $ENV{TT_METAL_HOME}/tt_metal
            $ENV{TT_METAL_HOME}/tt_metal/api
            $ENV{TT_METAL_HOME}/tt_stl
            $ENV{TT_METAL_HOME}/tt_metal/third_party/umd
            $ENV{TT_METAL_HOME}/tt_metal/hw/inc/
            $ENV{TT_METAL_HOME}/tt_metal/third_party/tracy/public/tracy
            $ENV{TT_METAL_HOME}/tt_metal/third_party/tracy/public/
            $ENV{TT_METAL_HOME}/tt_metal/hostdevcommon/api/
            $ENV{TT_METAL_HOME}/tt_metal/include
        )
        target_compile_definitions(ttmetal INTERFACE FMT_HEADER_ONLY SPDLOG_FMT_EXTERNAL)
    endif()
    if(NOT TARGET ttnnlib)
        add_library(ttnnlib INTERFACE)
        target_include_directories(ttnnlib INTERFACE
            $ENV{TT_METAL_HOME}/ttnn
            $ENV{TT_METAL_HOME}/ttnn/api
            $ENV{TT_METAL_HOME}/ttnn/cpp
        )
    endif()
    add_subdirectory(${TTPRM_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}/ttprm)
    target_compile_features(ttprm_ttnn PRIVATE cxx_std_20)
    # ggml-metalium is a shared library, so the static ttprm_ttnn it absorbs must be PIC.
    set_target_properties(ttprm_ttnn PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(ggml-metalium PRIVATE ttprm_ttnn)
    target_compile_definitions(ggml-metalium PRIVATE GGML_METALIUM_HAVE_TTPRM)
    set(_ggml_metalium_feature_ttprm true)
    message(STATUS "ttPseudoRowMajor (ttprm) enabled from ${TTPRM_SOURCE_DIR}")
endif()


target_compile_definitions(
    ggml-metalium PRIVATE
    FMT_HEADER_ONLY
    SPDLOG_FMT_EXTERNAL
)

# ttnn::sparse_matmul takes an `indices` operand (indexed mode, the MUL_MAT_ID lowering's target) only in newer tt-metal
# than the pin. The lowering compiles out without it and MUL_MAT_ID then refuses with that reason. The installed headers
# are verified against this source.
set(_tt_metal_sparse_matmul_header "${TT_METAL_SOURCE_ROOT}/ttnn/cpp/ttnn/operations/matmul/matmul.hpp")
if(NOT EXISTS "${_tt_metal_sparse_matmul_header}")
    message(FATAL_ERROR "tt-metal source is missing ${_tt_metal_sparse_matmul_header}")
endif()
file(
    STRINGS "${_tt_metal_sparse_matmul_header}" _tt_metal_sparse_matmul_indices
    REGEX "const std::optional<Tensor>& indices"
)
set(_ggml_metalium_feature_sparse_matmul_indices false)
if(_tt_metal_sparse_matmul_indices)
    target_compile_definitions(ggml-metalium PRIVATE GGML_METALIUM_HAVE_SPARSE_MATMUL_INDICES=1)
    set(_ggml_metalium_feature_sparse_matmul_indices true)
    message(STATUS "ttnn::sparse_matmul indices operand: present; the MUL_MAT_ID device path is compiled in")
else()
    message(STATUS "ttnn::sparse_matmul indices operand: absent; the MUL_MAT_ID device path is compiled out")
endif()

# ttnn::experimental::moe_compute with its one-chip local output (the SingleCluster path) and FP32 destination option:
# the precondition of the moe_compute path (moe-ffn.hpp). Absent at the pinned tt-metal; the path is uncalibrated without it.
set(_tt_metal_moe_compute_types
    "${TT_METAL_SOURCE_ROOT}/ttnn/cpp/ttnn/operations/experimental/ccl/moe_compute/device/moe_compute_device_operation_types.hpp")
set(_ggml_metalium_feature_moe_compute_local_output false)
if(EXISTS "${_tt_metal_moe_compute_types}")
    file(STRINGS "${_tt_metal_moe_compute_types}" _tt_metal_moe_compute_single_cluster REGEX "SingleCluster")
    file(STRINGS "${_tt_metal_moe_compute_types}" _tt_metal_moe_compute_fp32_dest REGEX "fp32_dest_acc_en")
    if(_tt_metal_moe_compute_single_cluster AND _tt_metal_moe_compute_fp32_dest)
        target_compile_definitions(ggml-metalium PRIVATE GGML_METALIUM_HAVE_MOE_COMPUTE_LOCAL_OUTPUT=1)
        set(_ggml_metalium_feature_moe_compute_local_output true)
    endif()
endif()
message(STATUS "moe_compute one-chip local output and FP32 destination: ${_ggml_metalium_feature_moe_compute_local_output}")

# moe_compute's SITU activation (MoEActivationFunction::SITU with situ_beta / situ_linear_beta): Inkling 2's experts on the
# op (moe-ffn.hpp). Absent at the pinned tt-metal; a SITU site keeps the per-op path (moe_situ) without it.
set(_tt_metal_moe_compute_config
    "${TT_METAL_SOURCE_ROOT}/ttnn/cpp/ttnn/operations/experimental/ccl/moe_compute/device/hostdevcommon/config.hpp")
set(_ggml_metalium_feature_moe_compute_situ false)
if(_ggml_metalium_feature_moe_compute_local_output AND EXISTS "${_tt_metal_moe_compute_config}")
    file(STRINGS "${_tt_metal_moe_compute_config}" _tt_metal_moe_compute_situ_enum REGEX "SITU")
    file(STRINGS "${_tt_metal_moe_compute_types}" _tt_metal_moe_compute_situ_betas REGEX "situ_linear_beta")
    if(_tt_metal_moe_compute_situ_enum AND _tt_metal_moe_compute_situ_betas)
        target_compile_definitions(ggml-metalium PRIVATE GGML_METALIUM_HAVE_MOE_COMPUTE_SITU=1)
        set(_ggml_metalium_feature_moe_compute_situ true)
    endif()
endif()
message(STATUS "moe_compute SITU activation: ${_ggml_metalium_feature_moe_compute_situ}")

# moe_compute's GGUF expert weight formats (w2_gguf_dtype / w0_w1_gguf_dtype): two arguments ahead of the SITU betas.
# Expert stacks held as Q4_K or Q5_0 records run on the op with them (moe-ffn.hpp ggml_metalium_moe_compute_store_refusal).
set(_ggml_metalium_feature_moe_compute_gguf_dtypes false)
if(_ggml_metalium_feature_moe_compute_local_output)
    file(STRINGS "${_tt_metal_moe_compute_types}" _tt_metal_moe_compute_gguf_dtypes REGEX "w0_w1_gguf_dtype")
    if(_tt_metal_moe_compute_gguf_dtypes)
        target_compile_definitions(ggml-metalium PRIVATE GGML_METALIUM_HAVE_MOE_COMPUTE_GGUF_DTYPES=1)
        set(_ggml_metalium_feature_moe_compute_gguf_dtypes true)
    endif()
endif()
message(STATUS "moe_compute GGUF expert weight formats: ${_ggml_metalium_feature_moe_compute_gguf_dtypes}")

# moe_compute with two scale factors per expert (expert_scales, its last argument): the tuned expert stacks of an experts
# file (experts-file.hpp). Without it a file that has factors is refused.
set(_ggml_metalium_feature_moe_compute_expert_scales false)
if(_ggml_metalium_feature_moe_compute_situ AND _ggml_metalium_feature_moe_compute_gguf_dtypes)
    file(STRINGS "${_tt_metal_moe_compute_types}" _tt_metal_moe_compute_expert_scales REGEX "expert_scales")
    if(_tt_metal_moe_compute_expert_scales)
        target_compile_definitions(ggml-metalium PRIVATE GGML_METALIUM_HAVE_MOE_COMPUTE_EXPERT_SCALES=1)
        set(_ggml_metalium_feature_moe_compute_expert_scales true)
    endif()
endif()
message(STATUS "moe_compute expert scale factors: ${_ggml_metalium_feature_moe_compute_expert_scales}")

# moe_compute over BFLOAT8_B expert weights (MoEExpertRowsShape::weight_format): the 8-bit stacks of an experts file. Without
# it a file that has them is refused.
set(_tt_metal_moe_expert_rows
    "${TT_METAL_SOURCE_ROOT}/ttnn/cpp/ttnn/operations/experimental/ccl/moe_compute/device/moe_expert_rows.hpp")
set(_ggml_metalium_feature_moe_compute_bfp8 false)
if(_ggml_metalium_feature_moe_compute_situ AND _ggml_metalium_feature_moe_compute_gguf_dtypes AND EXISTS "${_tt_metal_moe_expert_rows}")
    file(STRINGS "${_tt_metal_moe_expert_rows}" _tt_metal_moe_compute_bfp8 REGEX "weight_format")
    if(_tt_metal_moe_compute_bfp8)
        target_compile_definitions(ggml-metalium PRIVATE GGML_METALIUM_HAVE_MOE_COMPUTE_BFP8=1)
        set(_ggml_metalium_feature_moe_compute_bfp8 true)
    endif()
endif()
message(STATUS "moe_compute BFLOAT8_B expert weights: ${_ggml_metalium_feature_moe_compute_bfp8}")

# ttnn's multi-core DRAM-sharded pipeline reading B in transposed tiles (the DRAM-sharded store's form): its compute kernel
# takes IN1_TRANSPOSE_TILE. Without it the decode_matmul_pipeline path keeps the single-reader program.
set(_tt_metal_dram_sharded_pipeline_compute
    "${TT_METAL_SOURCE_ROOT}/ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_dram_sharded_multicore.cpp")
set(_ggml_metalium_feature_dram_sharded_pipeline_transposed_b false)
if(EXISTS "${_tt_metal_dram_sharded_pipeline_compute}")
    file(STRINGS "${_tt_metal_dram_sharded_pipeline_compute}" _tt_metal_pipeline_in1_transpose REGEX "IN1_TRANSPOSE_TILE")
    if(_tt_metal_pipeline_in1_transpose)
        target_compile_definitions(ggml-metalium PRIVATE GGML_METALIUM_HAVE_DRAM_SHARDED_PIPELINE_TRANSPOSED_B=1)
        set(_ggml_metalium_feature_dram_sharded_pipeline_transposed_b true)
    endif()
endif()
message(STATUS "multi-core DRAM-sharded pipeline over transposed B tiles: ${_ggml_metalium_feature_dram_sharded_pipeline_transposed_b}")

# The optional features of this build, read from the build directory by the calibration runs: a path whose plan needs a
# feature the build lacks is left uncalibrated with that reason, never refused.
file(WRITE "${GGML_METALIUM_ADMISSION_TABLE_DIR}/ggml-metalium-build-features.json"
"{
  \"schema\": \"ggml-metalium.build-features\",
  \"schema_version\": 1,
  \"features\": {\"ttprm\": ${_ggml_metalium_feature_ttprm}, \"sparse_matmul_indices\": ${_ggml_metalium_feature_sparse_matmul_indices}, \"moe_compute_local_output\": ${_ggml_metalium_feature_moe_compute_local_output}, \"dram_sharded_pipeline_transposed_b\": ${_ggml_metalium_feature_dram_sharded_pipeline_transposed_b}}
}
")

if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsized-deallocation")
endif()

target_precompile_headers(ggml-metalium PRIVATE metalium-pch.hpp)
target_compile_features(ggml-metalium PRIVATE cxx_std_20)
