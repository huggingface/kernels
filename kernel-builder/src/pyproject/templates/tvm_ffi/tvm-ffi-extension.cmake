# Avoid 'lib' prefix for the extension.
set(CMAKE_SHARED_LIBRARY_PREFIX "")

rust_extension_sources(SRC)

# Add hipify preprocessing step when building with HIP/ROCm.
if(GPU_LANG STREQUAL "HIP")
  hipify_sources_target(SRC ${OPS_TARGET} "${SRC}")
endif()

add_library(${OPS_TARGET} SHARED ${SRC})
set_target_properties(${OPS_TARGET} PROPERTIES OUTPUT_NAME ${OPS_NAME})

if(GPU_LANG STREQUAL "HIP")
  # Make this target dependent on the hipify preprocessor step.
  add_dependencies(${OPS_TARGET} hipify${OPS_TARGET})

  # Clear target architectures, we are passing arch flags per source file.
  set_property(TARGET ${OPS_TARGET} PROPERTY HIP_ARCHITECTURES off)
endif()
tvm_ffi_configure_target(${OPS_TARGET})

# Avoid that definitions of template static data members and static local
# variables in inline functions collide. Leads to subtle bugs between kernels
# that happen to have clashes.
check_cxx_compiler_flag("-fno-gnu-unique" CXX_HAS_NO_GNU_UNIQUE)
if(CXX_HAS_NO_GNU_UNIQUE)
  target_compile_options(${OPS_TARGET} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fno-gnu-unique>)
  target_compile_options(${OPS_TARGET} PRIVATE $<$<COMPILE_LANGUAGE:GPU_LANGUAGE>:-fno-gnu-unique>)
endif()

target_link_rust_kernels(${OPS_TARGET})

if(GPU_LANG STREQUAL "SYCL")
    target_link_options(${OPS_TARGET} PRIVATE ${sycl_link_flags})
    target_link_libraries(${OPS_TARGET} PRIVATE dnnl)
    # The static symbol table and the device symbol table (.tgtsym) that
    # the offload bundler adds are not loaded at runtime, but take tens of
    # MB in large kernels. ELF only: Windows has no strip, and the .pyd
    # keeps its symbols in the .pdb.
    if(NOT WIN32)
        add_custom_command(TARGET ${OPS_TARGET} POST_BUILD
            COMMAND ${CMAKE_STRIP} --strip-all --remove-section=.tgtsym $<TARGET_FILE:${OPS_TARGET}>
            VERBATIM)
    endif()
endif()

# Compile Metal shaders if any were found
if(GPU_LANG STREQUAL "METAL")
    if(ALL_METAL_SOURCES)
        compile_metal_shaders(${OPS_TARGET} "${ALL_METAL_SOURCES}" "${METAL_INCLUDE_DIRS}")
    endif()
endif()

install(TARGETS ${OPS_TARGET} LIBRARY DESTINATION ${OPS_NAME} COMPONENT ${OPS_TARGET})
# Add kernels_install target for huggingface/kernels library layout
add_kernels_install_target(${OPS_TARGET} "{{ python_name }}" "${BUILD_VARIANT_NAME}"
    DATA_EXTENSIONS "{{ data_extensions | join(';') }}"
    GPU_ARCHS "${ALL_GPU_ARCHS}")

# Add local_install target for local development with get_local_kernel()
add_local_install_target(${OPS_TARGET} "{{ python_name }}" "${BUILD_VARIANT_NAME}"
    DATA_EXTENSIONS "{{ data_extensions | join(';') }}"
    GPU_ARCHS "${ALL_GPU_ARCHS}")
