#include <gtest/gtest.h>

#include <cubool/cubool.h>

#include <vector>

#include "regular_path_query.hpp"

TEST(CuBoolVector, ElementWiseInvertedMask) {
    ASSERT_EQ(cuBool_Initialize(CUBOOL_HINT_CPU_BACKEND), CUBOOL_STATUS_SUCCESS);

    cuBool_Vector input = nullptr;
    cuBool_Vector mask = nullptr;
    cuBool_Vector result = nullptr;
    ASSERT_EQ(cuBool_Vector_New(&input, 10), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Vector_New(&mask, 10), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Vector_New(&result, 10), CUBOOL_STATUS_SUCCESS);

    const std::vector<cuBool_Index> input_values{1, 3, 4, 8};
    const std::vector<cuBool_Index> mask_values{0, 3, 8, 9};
    ASSERT_EQ(cuBool_Vector_Build(
                      input, input_values.data(), input_values.size(), CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Vector_Build(
                      mask, mask_values.data(), mask_values.size(), CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Vector_EWiseMulInverted(result, input, mask, CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);

    cuBool_Index count = 2;
    std::vector<cuBool_Index> actual(count);
    ASSERT_EQ(cuBool_Vector_ExtractValues(result, actual.data(), &count), CUBOOL_STATUS_SUCCESS);
    EXPECT_EQ(actual, (std::vector<cuBool_Index>{1, 4}));

    cuBool_Vector_Free(result);
    cuBool_Vector_Free(mask);
    cuBool_Vector_Free(input);
    EXPECT_EQ(cuBool_Finalize(), CUBOOL_STATUS_SUCCESS);
}

TEST(RPQStateVectors, ComputesTransitiveClosure) {
    ASSERT_EQ(cuBool_Initialize(CUBOOL_HINT_CPU_BACKEND), CUBOOL_STATUS_SUCCESS);

    cuBool_Matrix graph = nullptr;
    cuBool_Matrix graph_transposed = nullptr;
    ASSERT_EQ(cuBool_Matrix_New(&graph, 4, 4), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_New(&graph_transposed, 4, 4), CUBOOL_STATUS_SUCCESS);
    const std::vector<cuBool_Index> rows{0, 1, 2};
    const std::vector<cuBool_Index> cols{1, 2, 3};
    ASSERT_EQ(cuBool_Matrix_Build(
                      graph, rows.data(), cols.data(), rows.size(), CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_Transpose(graph_transposed, graph, CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);

    const std::vector<std::vector<RpqStateTransition>> transitions{{{0, 1}, {1, 1}}};
    auto answer = regular_path_query_state_vectors_with_transposed(
            {graph}, {0}, transitions, 2, {0}, {graph_transposed});

    cuBool_Index count = 3;
    std::vector<cuBool_Index> actual(count);
    ASSERT_EQ(cuBool_Vector_ExtractValues(answer[1], actual.data(), &count),
              CUBOOL_STATUS_SUCCESS);
    EXPECT_EQ(actual, (std::vector<cuBool_Index>{1, 2, 3}));

    for (cuBool_Vector vector : answer) {
        cuBool_Vector_Free(vector);
    }
    cuBool_Matrix_Free(graph_transposed);
    cuBool_Matrix_Free(graph);
    EXPECT_EQ(cuBool_Finalize(), CUBOOL_STATUS_SUCCESS);
}

TEST(RPQStateVectors, FollowsInverseAndMixedDirectionTransitions) {
    ASSERT_EQ(cuBool_Initialize(CUBOOL_HINT_CPU_BACKEND), CUBOOL_STATUS_SUCCESS);

    cuBool_Matrix graph = nullptr;
    cuBool_Matrix graph_transposed = nullptr;
    ASSERT_EQ(cuBool_Matrix_New(&graph, 3, 3), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_New(&graph_transposed, 3, 3), CUBOOL_STATUS_SUCCESS);
    const std::vector<cuBool_Index> rows{0, 2};
    const std::vector<cuBool_Index> cols{1, 1};
    ASSERT_EQ(cuBool_Matrix_Build(
                      graph, rows.data(), cols.data(), rows.size(), CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_Transpose(graph_transposed, graph, CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);

    const std::vector<std::vector<RpqStateTransition>> inverse{{{0, 1, true}}};
    const RpqExecutionPlan forward_plan = build_rpq_execution_plan(inverse, 2);
    auto forward_answer = regular_path_query_state_vectors_with_plan(
            {graph}, {1}, forward_plan, {0}, {graph_transposed});
    cuBool_Index count = 2;
    std::vector<cuBool_Index> actual(count);
    ASSERT_EQ(cuBool_Vector_ExtractValues(
                      forward_answer[1], actual.data(), &count),
              CUBOOL_STATUS_SUCCESS);
    EXPECT_EQ(actual, (std::vector<cuBool_Index>{0, 2}));

    const RpqExecutionPlan reverse_plan = build_rpq_execution_plan(inverse, 2, true);
    auto reverse_answer = regular_path_query_state_vectors_with_plan(
            {graph}, {0}, reverse_plan, {1}, {graph_transposed});
    count = 1;
    actual.resize(count);
    ASSERT_EQ(cuBool_Vector_ExtractValues(
                      reverse_answer[0], actual.data(), &count),
              CUBOOL_STATUS_SUCCESS);
    EXPECT_EQ(actual, (std::vector<cuBool_Index>{1}));

    const std::vector<std::vector<RpqStateTransition>> mixed{
            {{0, 1, true}, {1, 2, false}}};
    const RpqExecutionPlan mixed_plan = build_rpq_execution_plan(mixed, 3);
    auto mixed_answer = regular_path_query_state_vectors_with_plan(
            {graph}, {1}, mixed_plan, {0}, {graph_transposed});
    count = 1;
    actual.resize(count);
    ASSERT_EQ(cuBool_Vector_ExtractValues(
                      mixed_answer[2], actual.data(), &count),
              CUBOOL_STATUS_SUCCESS);
    EXPECT_EQ(actual, (std::vector<cuBool_Index>{1}));

    for (auto* answer : {&forward_answer, &reverse_answer, &mixed_answer}) {
        for (cuBool_Vector vector : *answer) cuBool_Vector_Free(vector);
    }
    cuBool_Matrix_Free(graph_transposed);
    cuBool_Matrix_Free(graph);
    EXPECT_EQ(cuBool_Finalize(), CUBOOL_STATUS_SUCCESS);
}
