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
    set(gemm_source "${CMAKE_CURRENT_SOURCE_DIR}/shaders/gemm.slang")
    add_custom_command(
        OUTPUT "${shader_dir}/gemm.dxil" "${shader_dir}/gemm.spv"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${shader_dir}"
        COMMAND "${SLANGC_EXECUTABLE}" "${gemm_source}" -entry main -stage compute
                -target dxil -profile sm_6_6 -o "${shader_dir}/gemm.dxil"
        COMMAND "${SLANGC_EXECUTABLE}" "${gemm_source}" -entry main -stage compute
                -target spirv -profile spirv_1_5 -o "${shader_dir}/gemm.spv"
        DEPENDS "${gemm_source}"
        VERBATIM)
    add_custom_target(mathurgy-gpu-shaders DEPENDS "${shader_dir}/gemm.dxil" "${shader_dir}/gemm.spv")
    add_executable(mathurgy-qualify-d3d12 tools/gpu/d3d12.cpp)
    add_executable(mathurgy-qualify-vulkan tools/gpu/vulkan.cpp)
    add_library(mathurgy-d3d12 STATIC src/d3d12/gemm.cpp)
    add_library(mathurgy-vulkan STATIC src/vulkan/gemm.cpp)
    target_link_libraries(mathurgy-d3d12 PRIVATE d3d12 dxgi)
    target_link_libraries(mathurgy-vulkan PRIVATE Vulkan::Vulkan)
    foreach(target mathurgy-d3d12 mathurgy-vulkan)
        target_include_directories(${target} PUBLIC include)
        target_compile_features(${target} PUBLIC cxx_std_23)
        set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    endforeach()
    target_link_libraries(mathurgy-qualify-d3d12 PRIVATE mathurgy-d3d12)
    target_link_libraries(mathurgy-qualify-vulkan PRIVATE mathurgy-vulkan)
    foreach(target mathurgy-qualify-d3d12 mathurgy-qualify-vulkan)
        target_compile_features(${target} PRIVATE cxx_std_23)
        set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
        add_dependencies(${target} mathurgy-gpu-shaders)
    endforeach()
endif()
