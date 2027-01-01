cmake_minimum_required(VERSION 3.16)

project(NeuralForge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# NeuralForge core library
add_library(NeuralForgeCore STATIC
    src/core/Matrix.cpp
    src/core/tensor.cpp
    src/layers/Linear.cpp
    src/ops/ReLU.cpp
    src/ops/Sigmoid.cpp
    src/ops/Tanh.cpp
    src/ops/Softmax.cpp
    src/ops/ReLUDerivative.cpp
    src/ops/SigmoidDerivative.cpp
    src/ops/TanDerivative.cpp
    src/graph/Graph.cpp
    src/graph/GraphExecutor.cpp
)

target_include_directories(NeuralForgeCore PUBLIC include)

# Main executable
add_executable(NeuralForge src/Main.cpp)

target_link_libraries(NeuralForge PRIVATE NeuralForgeCore)

# GoogleTest
include(FetchContent)

FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.18.0.zip
)

set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(googletest)

include(CTest)

add_executable(NeuralForgeTests
    tests/MatrixTest.cpp
    tests/LinearTest.cpp
    tests/TensorTest.cpp
)
target_link_libraries(NeuralForgeTests
    PRIVATE NeuralForgeCore GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(NeuralForgeTests)


#google bench mark 


set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    benchmark
    URL https://github.com/google/benchmark/archive/refs/tags/v1.9.4.zip
)

FetchContent_MakeAvailable(benchmark)

add_executable(NeuralForgeBenchmarks
    benchmarks/Benchmark.cpp
)

target_link_libraries(NeuralForgeBenchmarks
    PRIVATE NeuralForgeCore benchmark::benchmark_main
)