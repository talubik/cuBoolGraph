#include <gtest/gtest.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "regular_path_query.hpp"

TEST(RPQSourceBatch, PreservesSourceRowsThroughClosure) {
    ASSERT_EQ(cuBool_Initialize(CUBOOL_HINT_CPU_BACKEND), CUBOOL_STATUS_SUCCESS);

    cuBool_Matrix graph = nullptr;
    cuBool_Matrix graph_transposed = nullptr;
    ASSERT_EQ(cuBool_Matrix_New(&graph, 5, 5), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_New(&graph_transposed, 5, 5), CUBOOL_STATUS_SUCCESS);
    const std::vector<cuBool_Index> rows{0, 1, 2, 3};
    const std::vector<cuBool_Index> cols{2, 3, 4, 4};
    ASSERT_EQ(cuBool_Matrix_Build(
                      graph, rows.data(), cols.data(), rows.size(), CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_Transpose(graph_transposed, graph, CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);

    // One or more a-edges, with two independent sources in the same batch.
    const std::vector<std::vector<RpqStateTransition>> transitions{
            {{0, 1}, {1, 1}}};
    const RpqExecutionPlan plan = build_rpq_execution_plan(transitions, 2);
    auto answer = regular_path_query_source_batch_with_plan(
            {graph}, {0, 1, 4}, plan, {0}, {graph_transposed});

    cuBool_Index count = 4;
    std::vector<cuBool_Index> result_rows(count);
    std::vector<cuBool_Index> result_cols(count);
    ASSERT_EQ(cuBool_Matrix_ExtractPairs(
                      answer[1], result_rows.data(), result_cols.data(), &count),
              CUBOOL_STATUS_SUCCESS);
    std::vector<std::pair<cuBool_Index, cuBool_Index>> actual;
    for (cuBool_Index i = 0; i < count; ++i) {
        actual.emplace_back(result_rows[i], result_cols[i]);
    }
    std::sort(actual.begin(), actual.end());
    EXPECT_EQ(actual, (std::vector<std::pair<cuBool_Index, cuBool_Index>>{
                              {0, 2}, {0, 4}, {1, 3}, {1, 4}}));

    for (cuBool_Matrix matrix : answer) {
        cuBool_Matrix_Free(matrix);
    }
    cuBool_Matrix_Free(graph_transposed);
    cuBool_Matrix_Free(graph);
    EXPECT_EQ(cuBool_Finalize(), CUBOOL_STATUS_SUCCESS);
}

TEST(RPQSourceBatch, GpuPreservesSourceRows) {
    ASSERT_EQ(cuBool_Initialize(CUBOOL_HINT_NO), CUBOOL_STATUS_SUCCESS);
    cuBool_DeviceCaps caps{};
    ASSERT_EQ(cuBool_GetDeviceCaps(&caps), CUBOOL_STATUS_SUCCESS);
    if (!caps.cudaSupported) {
        EXPECT_EQ(cuBool_Finalize(), CUBOOL_STATUS_SUCCESS);
        GTEST_SKIP() << "cuBool selected CPU fallback; CUDA batch RPQ was not tested";
    }
    cuBool_Matrix graph = nullptr;
    cuBool_Matrix transposed = nullptr;
    ASSERT_EQ(cuBool_Matrix_New(&graph, 5, 5), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_New(&transposed, 5, 5), CUBOOL_STATUS_SUCCESS);
    const std::vector<cuBool_Index> rows{0, 1, 2, 3};
    const std::vector<cuBool_Index> cols{2, 3, 4, 4};
    ASSERT_EQ(cuBool_Matrix_Build(
                      graph, rows.data(), cols.data(), rows.size(), CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_Transpose(transposed, graph, CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);
    const std::vector<std::vector<RpqStateTransition>> transitions{
            {{0, 1}, {1, 1}}};
    const RpqExecutionPlan plan = build_rpq_execution_plan(transitions, 2);
    cuBool_Matrix start = nullptr;
    cuBool_Matrix product = nullptr;
    ASSERT_EQ(cuBool_Matrix_New(&start, 3, 5), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_New(&product, 3, 5), CUBOOL_STATUS_SUCCESS);
    const std::vector<cuBool_Index> start_rows{0, 1, 2};
    const std::vector<cuBool_Index> start_cols{0, 1, 4};
    ASSERT_EQ(cuBool_Matrix_Build(
                      start, start_rows.data(), start_cols.data(), 3, CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);
    cuBool_Index initial_count = 0;
    ASSERT_EQ(cuBool_Matrix_Nvals(start, &initial_count), CUBOOL_STATUS_SUCCESS);
    EXPECT_EQ(initial_count, 3);
    ASSERT_EQ(cuBool_MxM(product, start, graph, CUBOOL_HINT_NO), CUBOOL_STATUS_SUCCESS);
    cuBool_Index product_count = 0;
    ASSERT_EQ(cuBool_Matrix_Nvals(product, &product_count), CUBOOL_STATUS_SUCCESS);
    EXPECT_EQ(product_count, 2);
    cuBool_Matrix scratch = nullptr;
    ASSERT_EQ(cuBool_Matrix_New(&scratch, 3, 5), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_EWiseAdd(scratch, product, product, CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);
    cuBool_Index union_count = 0;
    ASSERT_EQ(cuBool_Matrix_Nvals(scratch, &union_count), CUBOOL_STATUS_SUCCESS);
    EXPECT_EQ(union_count, 2);
    ASSERT_EQ(cuBool_Matrix_EWiseMulInverted(scratch, product, start, CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);
    cuBool_Index masked_count = 0;
    ASSERT_EQ(cuBool_Matrix_Nvals(scratch, &masked_count), CUBOOL_STATUS_SUCCESS);
    EXPECT_EQ(masked_count, 2);
    cuBool_Matrix empty_mask = nullptr;
    ASSERT_EQ(cuBool_Matrix_New(&empty_mask, 3, 5), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_EWiseMulInverted(
                      scratch, product, empty_mask, CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);
    cuBool_Index empty_mask_count = 0;
    ASSERT_EQ(cuBool_Matrix_Nvals(scratch, &empty_mask_count), CUBOOL_STATUS_SUCCESS);
    EXPECT_EQ(empty_mask_count, 2);
    cuBool_Matrix_Free(empty_mask);
    cuBool_Matrix_Free(scratch);
    cuBool_Matrix_Free(product);
    cuBool_Matrix_Free(start);

    auto answer = regular_path_query_source_batch_with_plan(
            {graph}, {0, 1, 4}, plan, {0}, {transposed});

    cuBool_Index count = 0;
    ASSERT_EQ(cuBool_Matrix_Nvals(answer[1], &count), CUBOOL_STATUS_SUCCESS);
    EXPECT_EQ(count, 4);
    std::vector<cuBool_Index> result_rows(count);
    std::vector<cuBool_Index> result_cols(count);
    ASSERT_EQ(cuBool_Matrix_ExtractPairs(
                      answer[1], result_rows.data(), result_cols.data(), &count),
              CUBOOL_STATUS_SUCCESS);
    std::vector<std::pair<cuBool_Index, cuBool_Index>> actual;
    for (cuBool_Index i = 0; i < count; ++i) {
        actual.emplace_back(result_rows[i], result_cols[i]);
    }
    std::sort(actual.begin(), actual.end());
    EXPECT_EQ(actual, (std::vector<std::pair<cuBool_Index, cuBool_Index>>{
                              {0, 2}, {0, 4}, {1, 3}, {1, 4}}));
    for (cuBool_Matrix matrix : answer) {
        cuBool_Matrix_Free(matrix);
    }
    cuBool_Matrix_Free(transposed);
    cuBool_Matrix_Free(graph);
    EXPECT_EQ(cuBool_Finalize(), CUBOOL_STATUS_SUCCESS);
}

TEST(RPQSourceBatch, GpuMergesProductsFromTwoAutomatonStates) {
    ASSERT_EQ(cuBool_Initialize(CUBOOL_HINT_NO), CUBOOL_STATUS_SUCCESS);
    cuBool_DeviceCaps caps{};
    ASSERT_EQ(cuBool_GetDeviceCaps(&caps), CUBOOL_STATUS_SUCCESS);
    if (!caps.cudaSupported) {
        EXPECT_EQ(cuBool_Finalize(), CUBOOL_STATUS_SUCCESS);
        GTEST_SKIP() << "cuBool selected CPU fallback; CUDA batch RPQ was not tested";
    }

    std::vector<cuBool_Matrix> graph(3, nullptr);
    std::vector<cuBool_Matrix> transposed(3, nullptr);
    for (size_t label = 0; label < graph.size(); ++label) {
        ASSERT_EQ(cuBool_Matrix_New(&graph[label], 5, 5), CUBOOL_STATUS_SUCCESS);
        ASSERT_EQ(cuBool_Matrix_New(&transposed[label], 5, 5), CUBOOL_STATUS_SUCCESS);
    }
    // At depth one, states 1 and 2 have distinct frontiers {1} and {2}.
    // Both must contribute to state 3 through the shared third label.
    ASSERT_EQ(cuBool_Matrix_SetElement(graph[0], 0, 1), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_SetElement(graph[1], 0, 2), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_SetElement(graph[2], 1, 3), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_SetElement(graph[2], 2, 4), CUBOOL_STATUS_SUCCESS);
    for (size_t label = 0; label < graph.size(); ++label) {
        ASSERT_EQ(cuBool_Matrix_Transpose(transposed[label], graph[label], CUBOOL_HINT_NO),
                  CUBOOL_STATUS_SUCCESS);
    }

    const RpqExecutionPlan plan = build_rpq_execution_plan(
            {{{0, 1}}, {{0, 2}}, {{1, 3}, {2, 3}}}, 4);
    auto answer = regular_path_query_source_batch_with_plan(
            graph, {0}, plan, {0}, transposed);

    cuBool_Index count = 0;
    ASSERT_EQ(cuBool_Matrix_Nvals(answer[3], &count), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(count, 2);
    std::vector<cuBool_Index> result_rows(count);
    std::vector<cuBool_Index> result_cols(count);
    ASSERT_EQ(cuBool_Matrix_ExtractPairs(
                      answer[3], result_rows.data(), result_cols.data(), &count),
              CUBOOL_STATUS_SUCCESS);
    std::vector<std::pair<cuBool_Index, cuBool_Index>> actual;
    for (cuBool_Index i = 0; i < count; ++i) {
        actual.emplace_back(result_rows[i], result_cols[i]);
    }
    std::sort(actual.begin(), actual.end());
    EXPECT_EQ(actual, (std::vector<std::pair<cuBool_Index, cuBool_Index>>{
                              {0, 3}, {0, 4}}));

    for (cuBool_Matrix matrix : answer) {
        cuBool_Matrix_Free(matrix);
    }
    for (cuBool_Matrix matrix : transposed) cuBool_Matrix_Free(matrix);
    for (cuBool_Matrix matrix : graph) cuBool_Matrix_Free(matrix);
    EXPECT_EQ(cuBool_Finalize(), CUBOOL_STATUS_SUCCESS);
}

TEST(RPQSourceBatch, ReportsMxMFailureInsteadOfReturningPartialAnswer) {
    ASSERT_EQ(cuBool_Initialize(CUBOOL_HINT_CPU_BACKEND), CUBOOL_STATUS_SUCCESS);

    cuBool_Matrix graph = nullptr;
    cuBool_Matrix transposed = nullptr;
    ASSERT_EQ(cuBool_Matrix_New(&graph, 2, 3), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_New(&transposed, 3, 2), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_SetElement(graph, 0, 2), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_Transpose(transposed, graph, CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);

    // The batch product has two columns, but graph multiplication needs three.
    // cuBool_MxM must fail rather than silently produce an empty/partial answer.
    const RpqExecutionPlan plan = build_rpq_execution_plan({{{0, 1}}}, 2);
    try {
        auto answer = regular_path_query_source_batch_with_plan(
                {graph}, {0}, plan, {0}, {transposed});
        for (cuBool_Matrix matrix : answer) cuBool_Matrix_Free(matrix);
        FAIL() << "batch RPQ returned an answer after cuBool_MxM failed";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("batch graph MxM"), std::string::npos);
    }

    cuBool_Matrix_Free(transposed);
    cuBool_Matrix_Free(graph);
    EXPECT_EQ(cuBool_Finalize(), CUBOOL_STATUS_SUCCESS);
}

TEST(RPQSourceBatch, ReverseTraversalPreservesPairs) {
    ASSERT_EQ(cuBool_Initialize(CUBOOL_HINT_CPU_BACKEND), CUBOOL_STATUS_SUCCESS);

    cuBool_Matrix graph = nullptr;
    cuBool_Matrix transposed = nullptr;
    ASSERT_EQ(cuBool_Matrix_New(&graph, 5, 5), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_New(&transposed, 5, 5), CUBOOL_STATUS_SUCCESS);
    const std::vector<cuBool_Index> rows{0, 1, 2, 3};
    const std::vector<cuBool_Index> cols{2, 3, 4, 4};
    ASSERT_EQ(cuBool_Matrix_Build(
                      graph, rows.data(), cols.data(), rows.size(), CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_Transpose(transposed, graph, CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);

    const std::vector<std::vector<RpqStateTransition>> transitions{
            {{0, 1}, {1, 1}}};
    const RpqExecutionPlan plan = build_rpq_execution_plan(transitions, 2, true);
    auto answer = regular_path_query_source_batch_with_plan(
            {graph}, {2, 3, 4}, plan, {1}, {transposed});

    cuBool_Index count = 0;
    ASSERT_EQ(cuBool_Matrix_Nvals(answer[0], &count), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(count, 6);
    std::vector<cuBool_Index> result_rows(count);
    std::vector<cuBool_Index> result_cols(count);
    ASSERT_EQ(cuBool_Matrix_ExtractPairs(
                      answer[0], result_rows.data(), result_cols.data(), &count),
              CUBOOL_STATUS_SUCCESS);
    std::vector<std::pair<cuBool_Index, cuBool_Index>> actual;
    for (cuBool_Index i = 0; i < count; ++i) {
        actual.emplace_back(result_rows[i], result_cols[i]);
    }
    std::sort(actual.begin(), actual.end());
    EXPECT_EQ(actual, (std::vector<std::pair<cuBool_Index, cuBool_Index>>{
                              {0, 0}, {1, 1}, {2, 0}, {2, 1}, {2, 2}, {2, 3}}));

    for (cuBool_Matrix matrix : answer) {
        cuBool_Matrix_Free(matrix);
    }
    cuBool_Matrix_Free(transposed);
    cuBool_Matrix_Free(graph);
    EXPECT_EQ(cuBool_Finalize(), CUBOOL_STATUS_SUCCESS);
}

TEST(RPQSourceBatch, FollowsInverseTransitions) {
    ASSERT_EQ(cuBool_Initialize(CUBOOL_HINT_CPU_BACKEND), CUBOOL_STATUS_SUCCESS);

    cuBool_Matrix graph = nullptr;
    cuBool_Matrix transposed = nullptr;
    ASSERT_EQ(cuBool_Matrix_New(&graph, 3, 3), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_New(&transposed, 3, 3), CUBOOL_STATUS_SUCCESS);
    const std::vector<cuBool_Index> rows{0, 2};
    const std::vector<cuBool_Index> cols{1, 1};
    ASSERT_EQ(cuBool_Matrix_Build(
                      graph, rows.data(), cols.data(), rows.size(), CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_Transpose(transposed, graph, CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);

    const RpqExecutionPlan plan = build_rpq_execution_plan(
            {{{0, 1, true}}}, 2);
    auto answer = regular_path_query_source_batch_with_plan(
            {graph}, {0, 1, 2}, plan, {0}, {transposed});

    cuBool_Index count = 2;
    std::vector<cuBool_Index> result_rows(count);
    std::vector<cuBool_Index> result_cols(count);
    ASSERT_EQ(cuBool_Matrix_ExtractPairs(
                      answer[1], result_rows.data(), result_cols.data(), &count),
              CUBOOL_STATUS_SUCCESS);
    std::vector<std::pair<cuBool_Index, cuBool_Index>> actual;
    for (cuBool_Index i = 0; i < count; ++i) {
        actual.emplace_back(result_rows[i], result_cols[i]);
    }
    std::sort(actual.begin(), actual.end());
    EXPECT_EQ(actual, (std::vector<std::pair<cuBool_Index, cuBool_Index>>{
                              {1, 0}, {1, 2}}));

    for (cuBool_Matrix matrix : answer) cuBool_Matrix_Free(matrix);
    cuBool_Matrix_Free(transposed);
    cuBool_Matrix_Free(graph);
    EXPECT_EQ(cuBool_Finalize(), CUBOOL_STATUS_SUCCESS);
}
