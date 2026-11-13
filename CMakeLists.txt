cmake_minimum_required(VERSION 3.25)

set(CMAKE_CXX_STANDARD 20)

set(CUBOOL_GRAPH_LIB_NAME cuboolgraph)
project(${CUBOOL_GRAPH_LIB_NAME} LANGUAGES CXX)

add_library(${CUBOOL_GRAPH_LIB_NAME} SHARED "")

find_library(NVTOOLSEXT_LIBRARY nvToolsExt REQUIRED)
find_package(CUDAToolkit REQUIRED)

set(CUBOOL_COPY_TO_PY_PACKAGE OFF)
set(CUBOOL_BUILD_TESTS OFF)
add_subdirectory(deps/cuBool)

# cubool is a name of CMakeTarget cmake target
target_link_libraries(${CUBOOL_GRAPH_LIB_NAME} PUBLIC cubool)
target_link_libraries(${CUBOOL_GRAPH_LIB_NAME} PRIVATE ${NVTOOLSEXT_LIBRARY} CUDA::cudart)

target_include_directories(${CUBOOL_GRAPH_LIB_NAME} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_subdirectory(src)

option(CUBOOL_GRAPH_ENABLE_TESTING "Compile tests for algorithms" OFF)
option(CUBOOL_GRAPH_ENABLE_BENCHMARK "Compile the RPQBench runner" OFF)

if(CUBOOL_GRAPH_ENABLE_TESTING OR CUBOOL_GRAPH_ENABLE_BENCHMARK)
  add_subdirectory(deps/fast_matrix_market)
endif()

if(CUBOOL_GRAPH_ENABLE_TESTING)
  add_subdirectory(deps/googletest)
  add_subdirectory(tests)
endif()

if(CUBOOL_GRAPH_ENABLE_BENCHMARK)
  add_subdirectory(benchmark)
endif()
