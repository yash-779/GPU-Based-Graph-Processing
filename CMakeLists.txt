cmake_minimum_required(VERSION 3.24)
project(GPU_Based_Graph_Processing LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_executable(graph_bench
    src/main.cpp
    src/graph.cpp
    src/algorithms.cpp
    src/cuda_algorithms.cu
)
target_include_directories(graph_bench PRIVATE include)
set_target_properties(graph_bench PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES "native"
)
if (MSVC)
    target_compile_options(graph_bench PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
else()
    target_compile_options(graph_bench PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>)
endif()
