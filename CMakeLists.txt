cmake_minimum_required(VERSION 3.24)

project(DLKernelLab VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(DLKERNELLAB_ENABLE_CUDA "Build CUDA benchmarks when a CUDA compiler is available." ON)

include(CheckLanguage)

set(DLKERNELLAB_HAS_CUDA OFF)

if(DLKERNELLAB_ENABLE_CUDA)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(DLKERNELLAB_HAS_CUDA ON)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)

        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES 75 80 86)
        endif()
    else()
        message(WARNING "CUDA compiler not found. The CUDA benchmark target will be skipped.")
    endif()
endif()

add_library(dlkernellab_support STATIC
    src/common/cli.cpp
)

target_include_directories(dlkernellab_support
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_definitions(dlkernellab_support
    PUBLIC
        $<$<BOOL:${DLKERNELLAB_HAS_CUDA}>:DLKERNELLAB_HAS_CUDA=1>
)

add_executable(dlkernellab_info
    src/main.cpp
)

target_link_libraries(dlkernellab_info PRIVATE dlkernellab_support)

if(DLKERNELLAB_HAS_CUDA)
    add_executable(dlkernellab_bench
        src/bench_main.cu
        src/kernels/gemm.cu
        src/kernels/layer_norm.cu
        src/kernels/softmax.cu
    )

    target_link_libraries(dlkernellab_bench PRIVATE dlkernellab_support)

    target_compile_definitions(dlkernellab_bench PRIVATE DLKERNELLAB_HAS_CUDA=1)
    set_target_properties(dlkernellab_bench PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()
