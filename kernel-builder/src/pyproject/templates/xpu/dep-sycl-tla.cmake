if(GPU_LANG STREQUAL "SYCL")

find_package(SyclTla)

if(DPCPP_VERSION STREQUAL "2025.3")
  set(SYCL_TLA_REVISION "v0.8" CACHE STRING "sycl-tla revision to use")
elseif(DPCPP_VERSION VERSION_GREATER_EQUAL "2026.0")
  # v0.9.1 has no cri kernel support. v0.9.2 has a flash-attention forward
  # regression (up to 8x slower than v0.8 on BMG) that is fixed in v0.9.3.
  # The v0.9.3 tag was deleted upstream; pin to the commit it pointed at.
  set(SYCL_TLA_REVISION "7b56b936b87f799f80dde60c2fd8d11c1128cebb" CACHE STRING "sycl-tla revision to use")
else()
  message(FATAL_ERROR "Unknown DPCPP_VERSION: ${DPCPP_VERSION}")
endif()

if (NOT SyclTla_FOUND)
  set(CUTLASS_ENABLE_HEADERS_ONLY ON CACHE BOOL "Enable only the header library")
  set(CUTLASS_ENABLE_BENCHMARKS OFF CACHE BOOL "Disable sycl-tla Benchmarks")
# Use the specified sycl-tla source directory for compilation if SYCL_TLA_SRC_DIR is provided
  if (DEFINED ENV{SYCL_TLA_SRC_DIR})
    set(SYCL_TLA_SRC_DIR $ENV{SYCL_TLA_SRC_DIR})
  endif()

  if(SYCL_TLA_SRC_DIR)
    if(NOT IS_ABSOLUTE SYCL_TLA_SRC_DIR)
      get_filename_component(SYCL_TLA_SRC_DIR "${SYCL_TLA_SRC_DIR}" ABSOLUTE)
    endif()
    message(STATUS "The SYCL_TLA_SRC_DIR is set, using ${SYCL_TLA_SRC_DIR} for compilation")
    FetchContent_Declare(cutlass SOURCE_DIR ${SYCL_TLA_SRC_DIR})
  else()
    # Speed up sycl-tla download by retrieving only the specified GIT_TAG instead of the history.
    # Important: If GIT_SHALLOW is enabled then GIT_TAG works only with branch names and tags.
    # So if the GIT_TAG above is updated to a commit hash, GIT_SHALLOW must be set to FALSE
    if(SYCL_TLA_REVISION MATCHES "^v")
      set(SYCL_TLA_GIT_SHALLOW TRUE)
    else()
      set(SYCL_TLA_GIT_SHALLOW FALSE)
    endif()
    FetchContent_Declare(
        cutlass
        GIT_REPOSITORY https://github.com/intel/sycl-tla.git
        GIT_TAG ${SYCL_TLA_REVISION}
        GIT_PROGRESS TRUE
        GIT_SHALLOW ${SYCL_TLA_GIT_SHALLOW}
    )
  endif()

  # Set Intel backend env
  message(STATUS "Setting Intel GPU optimization env vars for sycl-tla")
  set(CUTLASS_ENABLE_SYCL ON CACHE BOOL "Enable SYCL for sycl-tla")
  add_compile_definitions(CUTLASS_ENABLE_SYCL=1)
  set(DPCPP_SYCL_TARGET "intel_gpu_bmg_g21,intel_gpu_pvc" CACHE STRING "SYCL target for Intel GPU")
  add_compile_definitions(DPCPP_SYCL_TARGET=intel_gpu_bmg_g21,intel_gpu_pvc)
  set(SYCL_INTEL_TARGET ON CACHE BOOL "Enable SYCL for INTEL")
  add_compile_definitions(SYCL_INTEL_TARGET=1)

  set(ENV{SYCL_PROGRAM_COMPILE_OPTIONS} "-ze-opt-large-register-file")
  set(ENV{IGC_VISAOptions} "-perfmodel")
  set(ENV{IGC_VectorAliasBBThreshold} "10000")
  set(ENV{IGC_ExtraOCLOptions} "-cl-intel-256-GRF-per-thread")

  FetchContent_MakeAvailable(cutlass)

  include_directories(${CUTLASS_INCLUDE_DIR})
  include_directories(${CUTLASS_TOOLS_UTIL_INCLUDE_DIR})
else()
  include_directories(${CUTLASS_INCLUDE_DIR})
  include_directories(${CUTLASS_TOOLS_UTIL_INCLUDE_DIR})
endif(NOT SyclTla_FOUND)
if(SYCL_TLA_REVISION MATCHES "^v3\\.9")
  add_compile_definitions(OLD_API=1)
endif()

# Only cri is AOT, as it needs AOT for performance. The cri image keeps its
# SPIR-V and every other Intel GPU JITs from it: the runtime picks a spir64_gen
# image on any Intel GPU, and fails instead of falling back to a spir64 image
# if the binary does not match and there is no SPIR-V to rebuild from.
# cri needs sycl-tla v0.9.2 and ocloc >= 26.22, first shipped in DPC++ 2026.0.
# Gate on a minimum: an unlisted version silently falls back to JIT-only, which
# is slow on cri.
set(DPCPP_AOT_MIN_VERSION "2026.0")
if(DPCPP_VERSION VERSION_GREATER_EQUAL DPCPP_AOT_MIN_VERSION)
  set(SYCL_AOT_DEVICES "cri")
  set(SYCL_OFFLOAD_TARGETS "spir64_gen")
  set(SYCL_AOT_KEEP_IR ON)
{% if sycl_aot_internal_options %}
  # general.xpu.cri-grf-size: GRF size of the cri kernels that do not set one.
  set(SYCL_AOT_INTERNAL_OPTIONS "{{ sycl_aot_internal_options }}")
{% endif %}
else()
  set(SYCL_OFFLOAD_TARGETS "spir64")
endif()

# sycl-tla needs extra extensions (split-barrier always; block-IO and
# matrix-multiply on newer DPCPP). Since the translator replaces the whole
# -spirv-ext list, we query the driver's defaults and append the extras.
# Gate on a minimum: an unlisted version silently loses block-IO and DPAS.
set(DPCPP_BLOCK_IO_MIN_VERSION "2025.2")
set(_sycl_tla_extra_ext "+SPV_INTEL_split_barrier")
if(DPCPP_VERSION VERSION_GREATER_EQUAL DPCPP_BLOCK_IO_MIN_VERSION OR SYCL_TLA_REVISION STREQUAL "v0.5")
  string(APPEND _sycl_tla_extra_ext ",+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate")
endif()

set(_sycl_ext_probe "${CMAKE_CURRENT_BINARY_DIR}/_sycl_spirv_ext_probe.cpp")
file(WRITE "${_sycl_ext_probe}" "int main() { return 0; }\n")
# "-###" MUST be quoted: an unquoted # starts a CMake comment and would drop the
# rest of the COMMAND, making icpx read from stdin instead of dumping its flags.
execute_process(
  COMMAND ${ICPX_COMPILER} -fsycl -fsycl-targets=spir64_gen "-###" "${_sycl_ext_probe}"
  RESULT_VARIABLE _sycl_ext_probe_rc
  OUTPUT_VARIABLE _sycl_ext_probe_out
  ERROR_VARIABLE _sycl_ext_probe_err)
string(REGEX MATCH "-spirv-ext=[^\" ]+" _sycl_default_ext "${_sycl_ext_probe_out}${_sycl_ext_probe_err}")
if(_sycl_ext_probe_rc EQUAL 0 AND _sycl_default_ext)
  # Strip the "-spirv-ext=-all," prefix, leaving the "+ext,+ext,..." default set.
  string(REGEX REPLACE "^-spirv-ext=(-all,)?" "" _sycl_default_ext "${_sycl_default_ext}")
  set(SYCL_SPIRV_EXT "${_sycl_default_ext},${_sycl_tla_extra_ext}")
else()
  # Silently dropping the compiler defaults would ship a miscompiled kernel.
  message(FATAL_ERROR "Could not determine default SPIR-V extensions from ${ICPX_COMPILER} "
                      "(exit ${_sycl_ext_probe_rc}): ${_sycl_ext_probe_err}")
endif()

xpu_compose_sycl_flags()

endif(GPU_LANG STREQUAL "SYCL")
