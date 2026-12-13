cmake_minimum_required(VERSION 3.24)
project(mathurgy LANGUAGES CXX)

add_library(mathurgy-core STATIC src/core/binary.cpp)
target_include_directories(mathurgy-core PUBLIC include)
target_compile_features(mathurgy-core PUBLIC cxx_std_23)
set_target_properties(mathurgy-core PROPERTIES CXX_EXTENSIONS OFF)

add_library(mathurgy-aie INTERFACE)
target_include_directories(mathurgy-aie INTERFACE include)
target_compile_features(mathurgy-aie INTERFACE cxx_std_23)

include(CTest)
if(BUILD_TESTING)
    add_executable(mathurgy-numerical-tests tests/numerical.cpp)
    target_link_libraries(mathurgy-numerical-tests PRIVATE mathurgy-core mathurgy-aie)
    if(MSVC)
        target_compile_options(mathurgy-numerical-tests PRIVATE /fp:strict)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(mathurgy-numerical-tests PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME numerical COMMAND mathurgy-numerical-tests)
endif()

option(MATHURGY_GPU_QUALIFICATION "Build native D3D12 and Vulkan qualification instruments" OFF)
if(MATHURGY_GPU_QUALIFICATION)
    if(NOT WIN32 OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
        message(FATAL_ERROR "GPU qualification requires Windows x64")
    endif()
    find_package(Vulkan 1.4 REQUIRED)
    find_program(SLANGC_EXECUTABLE NAMES slangc REQUIRED)
    set(shader_dir "${CMAKE_CURRENT_BINARY_DIR}/shaders")
    set(shader_outputs)
    foreach(shader gemm gemm_activation gemm_residual gemm_three gemv_activation layer_norm affine_norm bias_activation bias_residual csr_mean
                   masked_rms masked_rms_final history_features column_mean column_mean_final step_scale scale_direction
                   pack_fp16 unpack_fp16 pack_bf16 unpack_bf16 scan_uint scan_add_uint compact_uint reduce_uint segmented_sum_uint dynamic_segmented_sum_uint reduce_fp32 dot_fp32 segmented_sum_fp32 dynamic_segmented_sum_fp32 histogram_uint
                   sort_network_uint radix_rank_uint radix_scatter_uint iota_uint gather_uint csr_offsets csr_spmv
                   segmented_scan_uint run_heads_uint run_encode_uint dispatch_groups indirect_probe_uint
                   spring_energy edge_gradient_sum)
        set(source "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader}.slang")
        set(defines)
        if(shader STREQUAL "gemm_activation" OR shader STREQUAL "gemm_residual")
            set(source "${CMAKE_CURRENT_SOURCE_DIR}/shaders/gemm.slang")
            if(shader STREQUAL "gemm_activation")
                set(defines -DMATHURGY_GEMM_ACTIVATION=1)
            else()
                set(defines -DMATHURGY_GEMM_RESIDUAL=1)
            endif()
        elseif(shader MATCHES "^(pack|unpack)_(fp16|bf16)$")
            set(source "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${CMAKE_MATCH_1}_narrow.slang")
            if(shader MATCHES "_bf16$")
                set(defines -DMATHURGY_BF16=1)
            endif()
        elseif(shader STREQUAL "segmented_scan_uint")
            set(source "${CMAKE_CURRENT_SOURCE_DIR}/shaders/scan_uint.slang")
            set(defines -DMATHURGY_SEGMENTED=1)
        elseif(shader MATCHES "^(reduce|dot|segmented_sum|dynamic_segmented_sum)_(uint|fp32)$")
            set(source "${CMAKE_CURRENT_SOURCE_DIR}/shaders/reduce.slang")
            if(shader MATCHES "_fp32$")
                list(APPEND defines -DMATHURGY_FP32=1)
            endif()
            if(shader MATCHES "^dynamic_segmented_sum_")
                list(APPEND defines -DMATHURGY_DYNAMIC_SEGMENTS=1)
            elseif(shader MATCHES "^segmented_sum_")
                list(APPEND defines -DMATHURGY_SEGMENTED=1)
            elseif(shader STREQUAL "dot_fp32")
                list(APPEND defines -DMATHURGY_DOT=1)
            endif()
        elseif(shader STREQUAL "affine_norm")
            set(source "${CMAKE_CURRENT_SOURCE_DIR}/shaders/layer_norm.slang")
            set(defines -DMATHURGY_AFFINE_NORM=1)
        elseif(shader STREQUAL "masked_rms_final")
            set(source "${CMAKE_CURRENT_SOURCE_DIR}/shaders/masked_rms.slang")
            set(defines -DMATHURGY_RMS_FINAL=1)
        elseif(shader STREQUAL "column_mean_final")
            set(source "${CMAKE_CURRENT_SOURCE_DIR}/shaders/column_mean.slang")
            set(defines -DMATHURGY_MEAN_FINAL=1)
        endif()
        set(shader_dependencies "${source}")
        if(shader STREQUAL "gemm_activation" OR shader STREQUAL "bias_activation" OR
           shader STREQUAL "gemm_three" OR shader STREQUAL "gemv_activation")
            list(APPEND shader_dependencies "${CMAKE_CURRENT_SOURCE_DIR}/shaders/activation.slangh")
        endif()
        if(shader MATCHES "^(pack|unpack)_(fp16|bf16)$")
            list(APPEND shader_dependencies "${CMAKE_CURRENT_SOURCE_DIR}/shaders/narrow_conversion.slangh")
        endif()
        set(dxil_defines ${defines})
        if(shader STREQUAL "gemm" OR shader STREQUAL "gemm_activation" OR shader STREQUAL "gemm_residual")
            list(APPEND dxil_defines -DMATHURGY_REGISTER_BLOCKED=1)
        endif()
        set(dxil "${shader_dir}/${shader}.dxil")
        set(spirv "${shader_dir}/${shader}.spv")
        add_custom_command(
            OUTPUT "${dxil}" "${spirv}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${shader_dir}"
            COMMAND "${SLANGC_EXECUTABLE}" "${source}" ${dxil_defines} -entry main -stage compute
                    -target dxil -profile sm_6_6 -o "${dxil}"
            COMMAND "${SLANGC_EXECUTABLE}" "${source}" ${defines} -entry main -stage compute
                    -target spirv -profile spirv_1_5 -o "${spirv}"
            DEPENDS ${shader_dependencies}
            VERBATIM)
        list(APPEND shader_outputs "${dxil}" "${spirv}")
    endforeach()
    option(MATHURGY_COOPERATIVE_MATRIX_QUALIFICATION "Build Vulkan cooperative matrix experiments" OFF)
    if(MATHURGY_COOPERATIVE_MATRIX_QUALIFICATION)
        foreach(matrix_shader cooperative_fp16 cooperative_int8 cooperative_fp16_blocked cooperative_int8_blocked gemm_int8 crop_fp32)
            set(matrix_source "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${matrix_shader}.slang")
            set(matrix_spirv "${shader_dir}/${matrix_shader}.spv")
            set(matrix_options)
            if(matrix_shader MATCHES "^cooperative_")
                set(matrix_source "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cooperative_matrix.slang")
                list(APPEND matrix_options -capability spvCooperativeMatrixKHR -capability vk_mem_model)
                if(matrix_shader MATCHES "^cooperative_int8")
                    list(APPEND matrix_options -DMATHURGY_MATRIX_INT8=1)
                endif()
                if(matrix_shader MATCHES "_blocked$")
                    list(APPEND matrix_options -DMATHURGY_MATRIX_BLOCKED=1 -capability spvGroupNonUniform)
                endif()
            endif()
            add_custom_command(
                OUTPUT "${matrix_spirv}"
                COMMAND "${CMAKE_COMMAND}" -E make_directory "${shader_dir}"
                COMMAND "${SLANGC_EXECUTABLE}" "${matrix_source}" -entry main -stage compute
                        -target spirv -profile spirv_1_6 ${matrix_options}
                        -o "${matrix_spirv}"
                DEPENDS "${matrix_source}"
                VERBATIM)
            list(APPEND shader_outputs "${matrix_spirv}")
        endforeach()
        find_program(GLSLANG_EXECUTABLE NAMES glslangValidator glslang REQUIRED)
        set(matrix_reference "${shader_dir}/cooperative_fp16_reference.spv")
        add_custom_command(
            OUTPUT "${matrix_reference}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${shader_dir}"
            COMMAND "${GLSLANG_EXECUTABLE}" -V --target-env vulkan1.4
                    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cooperative_fp16_reference.comp"
                    -o "${matrix_reference}"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cooperative_fp16_reference.comp"
            VERBATIM)
        list(APPEND shader_outputs "${matrix_reference}")
    endif()
    add_custom_target(mathurgy-gpu-shaders DEPENDS ${shader_outputs})
    add_executable(mathurgy-qualify-d3d12 tools/gpu/d3d12.cpp)
    add_executable(mathurgy-qualify-vulkan tools/gpu/vulkan.cpp)
    add_library(mathurgy-d3d12 STATIC src/d3d12/runtime.cpp)
    add_library(mathurgy-vulkan STATIC src/vulkan/runtime.cpp)
    target_link_libraries(mathurgy-d3d12 PRIVATE d3d12 dxgi)
    target_link_libraries(mathurgy-vulkan PRIVATE Vulkan::Vulkan)
    foreach(target mathurgy-d3d12 mathurgy-vulkan)
        target_include_directories(${target} PUBLIC include)
        target_compile_features(${target} PUBLIC cxx_std_23)
        set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    endforeach()
    target_link_libraries(mathurgy-qualify-d3d12 PRIVATE mathurgy-d3d12 mathurgy-core)
    target_link_libraries(mathurgy-qualify-vulkan PRIVATE mathurgy-vulkan mathurgy-core)
    foreach(target mathurgy-qualify-d3d12 mathurgy-qualify-vulkan)
        target_compile_features(${target} PRIVATE cxx_std_23)
        set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
        add_dependencies(${target} mathurgy-gpu-shaders)
    endforeach()
endif()
