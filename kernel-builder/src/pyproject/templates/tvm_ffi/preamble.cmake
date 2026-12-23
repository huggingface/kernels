cmake_minimum_required(VERSION 3.26)

# Set Intel SYCL compiler before project() call
find_program(ICX_COMPILER icx)
find_program(ICPX_COMPILER icpx)

if(ICX_COMPILER OR ICPX_COMPILER)
  set(CMAKE_C_COMPILER ${ICX_COMPILER})

 if(WIN32)
    set(CMAKE_CXX_COMPILER ${ICX_COMPILER})
  else()
    set(CMAKE_CXX_COMPILER ${ICPX_COMPILER})
  endif()
endif()

project({{name}} LANGUAGES CXX)

install(CODE "set(CMAKE_INSTALL_LOCAL_ONLY TRUE)" ALL_COMPONENTS)

include(FetchContent)
file(MAKE_DIRECTORY ${FETCHCONTENT_BASE_DIR}) # Ensure the directory exists
message(STATUS "FetchContent base directory: ${FETCHCONTENT_BASE_DIR}")

include(CheckCXXCompilerFlag)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/utils.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/kernel.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/rust.cmake)

# Not REQUIRED: only kernels with Rust components need cargo, and
# rust_kernel_component errors out if it is missing.
find_program(CARGO_EXECUTABLE cargo)

if(NOT DEFINED GPU_LANG)
    if(ICX_COMPILER OR ICPX_COMPILER)
        set(DETECTED_GPU_LANG "SYCL")
    else()
        include(CheckLanguage)
        check_language(CUDA)
        if(CMAKE_CUDA_COMPILER)
            set(DETECTED_GPU_LANG "CUDA")
        else()
            check_language(HIP)
            if(CMAKE_HIP_COMPILER)
                set(DETECTED_GPU_LANG "HIP")
            else()
                set(DETECTED_GPU_LANG "CPU")
            endif()
        endif()
    endif()

    set(GPU_LANG "${DETECTED_GPU_LANG}" CACHE STRING "GPU language")
endif()
gpu_lang_to_backend(BACKEND "${GPU_LANG}")
message(STATUS "Using backend: ${BACKEND}, GPU language: ${GPU_LANG}")

if(DEFINED Python_EXECUTABLE)
  # Allow passing through the interpreter (e.g. from setup.py).
  find_package(Python COMPONENTS Development Development.SABIModule Interpreter)
  if (NOT Python_FOUND)
    message(FATAL_ERROR "Unable to find python matching: ${EXECUTABLE}.")
  endif()
else()
  find_package(Python REQUIRED COMPONENTS Development Development.SABIModule Interpreter)
endif()

set(OPS_NAME "_{{kernel_name}}_${BACKEND}_{{ kernel_unique_id }}")

# CMake target name that does not depend on the unique kernel id. This is
# to avoid that the unique ID ends up in object file paths and compile commands,
# making cached incremental builds hard.
set(OPS_TARGET "_{{kernel_name}}_${BACKEND}")

option(BUILD_ALL_SUPPORTED_ARCHS "Build all supported architectures" off)

if(GPU_LANG STREQUAL "CUDA")
  enable_language(CUDA)

  {% if cuda_minver %}
  if (CMAKE_CUDA_COMPILER_VERSION VERSION_LESS {{ cuda_minver }})
    message(FATAL_ERROR "CUDA version ${CMAKE_CUDA_COMPILER_VERSION} is too old. "
      "Minimum required version is {{ cuda_minver }}.")
  endif()
  {% endif %}

  {% if cuda_maxver %}
  if (CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER {{ cuda_maxver }})
    message(FATAL_ERROR "CUDA version ${CMAKE_CUDA_COMPILER_VERSION} is too new. "
      "Maximum version is {{ cuda_maxver }}.")
  endif()
  {% endif %}

  if(DEFINED CMAKE_CUDA_COMPILER_VERSION AND
      CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
    set(CUDA_DEFAULT_KERNEL_ARCHS "7.5;8.0;8.6;8.7;8.9;9.0;10.0;10.3;11.0;12.0;12.1+PTX")
  elseif(DEFINED CMAKE_CUDA_COMPILER_VERSION AND
      CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
    set(CUDA_DEFAULT_KERNEL_ARCHS "7.0;7.2;7.5;8.0;8.6;8.7;8.9;9.0;10.0;10.1;10.3;12.0;12.1+PTX")
  elseif(DEFINED CMAKE_CUDA_COMPILER_VERSION AND
      CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
    set(CUDA_DEFAULT_KERNEL_ARCHS "7.0;7.2;7.5;8.0;8.6;8.7;8.9;9.0;10.0;10.1;12.0+PTX")
  else()
    set(CUDA_DEFAULT_KERNEL_ARCHS "7.0;7.2;7.5;8.0;8.6;8.7;8.9;9.0+PTX")
  endif()

  # We have per-source file archs, so disable global arch setting.
  set(CMAKE_CUDA_ARCHITECTURES OFF)

  # Get the capabilities without +PTX suffixes, so that we can use them as
  # the target archs in the intersection with a kernel's capabilities.
  cuda_remove_ptx_suffixes(CUDA_ARCHS "${CUDA_DEFAULT_KERNEL_ARCHS}")
  message(STATUS "CUDA base archs used for intersection with kernel archs: ${CUDA_ARCHS}")

  if(BUILD_ALL_SUPPORTED_ARCHS)
      set(CUDA_KERNEL_ARCHS "${CUDA_DEFAULT_KERNEL_ARCHS}")
  else()
      # Detect the compute capability of the first available GPU device.
      run_python_script(DETECTED_CUDA_CAPABILITY
          "${CMAKE_CURRENT_LIST_DIR}/cmake/cuda/detect-cuda-capability.py"
          "Cannot detect CUDA device capability. Set BUILD_ALL_SUPPORTED_ARCHS=ON to disable detection.")
      message(STATUS "Detected CUDA device capability: ${DETECTED_CUDA_CAPABILITY}")
      set(CUDA_KERNEL_ARCHS "${DETECTED_CUDA_CAPABILITY}")
  endif()

  message(STATUS "Default CUDA kernel architectures: ${CUDA_KERNEL_ARCHS}")

  if(NVCC_THREADS AND GPU_LANG STREQUAL "CUDA")
    message(STATUS "Using nvcc with: -threads=${NVCC_THREADS}")
    list(APPEND GPU_FLAGS "--threads=${NVCC_THREADS}")
  endif()

  add_compile_definitions(CUDA_KERNEL)
elseif(GPU_LANG STREQUAL "HIP")
  enable_language(HIP)

  find_package(hip REQUIRED)
  find_package(rocm-core CONFIG QUIET)
  if(rocm-core_FOUND)
    set(ROCM_VERSION "${rocm-core_VERSION_MAJOR}.${rocm-core_VERSION_MINOR}")
  else()
    set(ROCM_VERSION "${hip_VERSION_MAJOR}.${hip_VERSION_MINOR}")
  endif()
  message(STATUS "Found ROCm version: ${ROCM_VERSION}")

  set(ROCM_ARCHS "gfx906;gfx908;gfx90a;gfx942;gfx950;gfx1030;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1200;gfx1201")
  message(STATUS "ROCm supported target architectures: ${ROCM_ARCHS}")

  add_compile_definitions(USE_ROCM=1)
  add_compile_definitions(ROCM_KERNEL)
elseif(GPU_LANG STREQUAL "CPU")
  add_compile_definitions(CPU_KERNEL)
  set(CMAKE_OSX_DEPLOYMENT_TARGET "15.0" CACHE STRING "Minimum macOS deployment version")
elseif(GPU_LANG STREQUAL "SYCL")
  if(NOT ICX_COMPILER AND NOT ICPX_COMPILER)
    message(FATAL_ERROR "Intel SYCL C++ compiler (icpx) and/or C compiler (icx) not found. Please install Intel oneAPI toolkit.")
  endif()

  execute_process(
    COMMAND ${ICPX_COMPILER} --version
    OUTPUT_VARIABLE ICPX_VERSION_OUTPUT
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  string(REGEX MATCH "[0-9]+\\.[0-9]+" DPCPP_VERSION "${ICPX_VERSION_OUTPUT}")
  set(DPCPP_VERSION "${DPCPP_VERSION}" CACHE STRING "DPCPP major.minor version")

  # On Windows, use icx (MSVC-compatible) for C++ to work with Ninja generator
  # On Linux, use icpx (GNU-compatible) for C++
  if(WIN32)
    message(STATUS "Using Intel SYCL C++ compiler: ${ICX_COMPILER} and C compiler: ${ICX_COMPILER} Version: ${DPCPP_VERSION} (Windows MSVC-compatible mode)")
  else()
    message(STATUS "Using Intel SYCL C++ compiler: ${ICPX_COMPILER} and C compiler: ${ICX_COMPILER} Version: ${DPCPP_VERSION}")
  endif()

  # --- SYCL fat-binary flags ------------------------------------------------
  # One .so carries an AOT image per GPU in SYCL_AOT_DEVICES plus a spir64 JIT
  # fallback; the runtime picks the matching image at load time.
  # These variables are the single source of truth: a dependency may change them
  # and call xpu_compose_sycl_flags() again to rebuild the flags.
  set(SYCL_OFFLOAD_TARGETS "spir64_gen,spir64")
  set(SYCL_AOT_DEVICES "pvc,xe-lpg,ats-m150,bmg-g21")
  set(SYCL_AOT_BACKEND_OPTIONS " -cl-intel-enable-auto-large-GRF-mode -cl-poison-unsupported-fp64-kernels -cl-intel-greater-than-4GB-buffer-required")
  # ocloc -internal_options, spir64_gen only (e.g. a GRF size for one device).
  set(SYCL_AOT_INTERNAL_OPTIONS "")
  # Keep the SPIR-V in the spir64_gen image, for GPUs that JIT from it.
  set(SYCL_AOT_KEEP_IR OFF)
  set(SYCL_SPIRV_EXT "")

  # The final link generates the device code for every AOT device (ocloc),
  # which runs serially by default and can take hours for large kernels. Run
  # these jobs in parallel, using as many as the build has cores.
  if("$ENV{NIX_BUILD_CORES}" MATCHES "^[1-9][0-9]*$")
    set(_sycl_link_jobs "$ENV{NIX_BUILD_CORES}")
  else()
    cmake_host_system_information(RESULT _sycl_link_jobs QUERY NUMBER_OF_LOGICAL_CORES)
  endif()
  set(SYCL_MAX_PARALLEL_LINK_JOBS "${_sycl_link_jobs}" CACHE STRING "Maximum number of parallel SYCL device link jobs")

  # Rebuild sycl_flags (compile) and sycl_link_flags (link) from the variables
  # above. A macro so it runs in the including scope and can be re-invoked.
  #
  # -foffload-fp32-prec-* keeps fp32 division and sqrt IEEE correctly rounded,
  # matching PyTorch; both the compile and the link step need them.
  macro(xpu_compose_sycl_flags)
    set(sycl_flags
      "-fPIC;-fsycl;-fhonor-nans;-fhonor-infinities;-fno-associative-math;-fno-approx-func;-foffload-fp32-prec-div;-foffload-fp32-prec-sqrt;-fno-sycl-instrument-device-code;--offload-compress;-fsycl-targets=${SYCL_OFFLOAD_TARGETS}")

    # spir64_gen bakes the per-device AOT images; -device selects the GPUs.
    set(sycl_link_flags
      "-Wl,-z,noexecstack;-fsycl;-fsycl-max-parallel-link-jobs=${SYCL_MAX_PARALLEL_LINK_JOBS};--offload-compress;-foffload-fp32-prec-div;-foffload-fp32-prec-sqrt;-fsycl-targets=${SYCL_OFFLOAD_TARGETS}")

    # Backend options reach one target each: spir64_gen takes -device, the
    # intel_gpu_* aliases imply theirs. SHELL: stops CMake from deduplicating
    # the identical -options and silently dropping all but the first target.
    # -exclude_ir: AOT images do not carry a SPIR-V copy (spir64 is the JIT
    # image when there is one), unless SYCL_AOT_KEEP_IR.
    string(REPLACE "," ";" _sycl_aot_targets "${SYCL_OFFLOAD_TARGETS}")
    set(_sycl_aot_internal_options "")
    if(SYCL_AOT_INTERNAL_OPTIONS)
      set(_sycl_aot_internal_options " -internal_options ${SYCL_AOT_INTERNAL_OPTIONS}")
    endif()
    set(_sycl_exclude_ir " -exclude_ir")
    if(SYCL_AOT_KEEP_IR)
      set(_sycl_exclude_ir "")
    endif()
    foreach(_tgt IN LISTS _sycl_aot_targets)
      if(_tgt STREQUAL "spir64_gen")
        string(APPEND sycl_link_flags
          ";SHELL:-Xsycl-target-backend=spir64_gen \"-device ${SYCL_AOT_DEVICES}${_sycl_exclude_ir}${_sycl_aot_internal_options} -options '${SYCL_AOT_BACKEND_OPTIONS}'\"")
      elseif(_tgt MATCHES "^intel_gpu_")
        string(APPEND sycl_link_flags
          ";SHELL:-Xsycl-target-backend=${_tgt} \"-exclude_ir -options '${SYCL_AOT_BACKEND_OPTIONS}'\"")
      endif()
    endforeach()

    # SYCL_SPIRV_EXT must be a COMPLETE list (translator replaces, not merges).
    # A custom -spirv-ext only reaches an image whose triple matches the exact
    # fsycl-targets alias, so emit one -Xspirv-translator=<alias> per target.
    if(SYCL_SPIRV_EXT)
      string(REPLACE "," ";" _sycl_ext_targets "${SYCL_OFFLOAD_TARGETS}")
      foreach(_tgt IN LISTS _sycl_ext_targets)
        string(APPEND sycl_link_flags
          ";SHELL:-Xspirv-translator=${_tgt} -spirv-ext=${SYCL_SPIRV_EXT}")
      endforeach()
    endif()
  endmacro()

  xpu_compose_sycl_flags()
  set(GPU_FLAGS "${sycl_flags}")

  add_compile_definitions(XPU_KERNEL)
endif()

# Run `tvm-ffi-config --cmakedir` to set `tvm_ffi_ROOT`
execute_process(COMMAND "${Python_EXECUTABLE}" -m tvm_ffi.config --cmakedir OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE tvm_ffi_ROOT)
find_package(tvm_ffi CONFIG REQUIRED)

run_python(TVM_FFI_VERSION "import tvm_ffi; print(tvm_ffi.__version__.split('-')[0])" "Failed to get tvm-ffi version")
message(STATUS "Found tvm-ffi version: ${TVM_FFI_VERSION}")

include(${CMAKE_CURRENT_LIST_DIR}/cmake/build-variants.cmake)

# Generate build variant name.
if(GPU_LANG STREQUAL "CUDA")
  generate_build_name(BUILD_VARIANT_NAME "${TVM_FFI_VERSION}" "cuda" "${CMAKE_CUDA_COMPILER_VERSION}")
elseif(GPU_LANG STREQUAL "HIP")
  generate_build_name(BUILD_VARIANT_NAME "${TVM_FFI_VERSION}" "rocm" "${ROCM_VERSION}")
elseif(GPU_LANG STREQUAL "SYCL")
  generate_build_name(BUILD_VARIANT_NAME "${TVM_FFI_VERSION}" "xpu" "${DPCPP_VERSION}")
elseif(GPU_LANG STREQUAL "METAL")
  generate_build_name(BUILD_VARIANT_NAME "${TVM_FFI_VERSION}" "metal" "")
elseif(GPU_LANG STREQUAL "CPU")
  generate_build_name(BUILD_VARIANT_NAME "${TVM_FFI_VERSION}" "cpu" "")
else()
  message(FATAL_ERROR "Cannot generate build name for unknown GPU_LANG: ${GPU_LANG}")
endif()

configure_file(
  ${CMAKE_CURRENT_LIST_DIR}/cmake/_ops.py.in
  ${CMAKE_CURRENT_SOURCE_DIR}/tvm-ffi-ext/{{python_name}}/_ops.py
  @ONLY
)
