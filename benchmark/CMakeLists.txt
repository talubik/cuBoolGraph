find_package(CUDAToolkit REQUIRED)

add_executable(rpq_bench rpq_bench.cpp)
target_link_libraries(rpq_bench PRIVATE
                      ${CUBOOL_GRAPH_LIB_NAME}
                      fast_matrix_market
                      CUDA::cudart)
