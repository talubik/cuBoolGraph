#include <gtest/gtest.h>

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

#include "regular_path_query.hpp"

namespace {

struct Session {
    std::vector<cuBool_Matrix> matrices{nullptr, nullptr};
    ~Session() {
        for (auto matrix : matrices) if (matrix != nullptr) cuBool_Matrix_Free(matrix);
        cuBool_Finalize();
    }
};

std::vector<std::pair<cuBool_Index, cuBool_Index>> pairs(cuBool_Matrix matrix) {
    cuBool_Index count = 0;
    EXPECT_EQ(cuBool_Matrix_Nvals(matrix, &count), CUBOOL_STATUS_SUCCESS);
    std::vector<cuBool_Index> rows(count), cols(count);
    if (count != 0) {
        EXPECT_EQ(cuBool_Matrix_ExtractPairs(matrix, rows.data(), cols.data(), &count),
                  CUBOOL_STATUS_SUCCESS);
    }
    std::vector<std::pair<cuBool_Index, cuBool_Index>> result;
    for (cuBool_Index i = 0; i < count; ++i) result.emplace_back(rows[i], cols[i]);
    std::sort(result.begin(), result.end());
    return result;
}

void check_projection(bool gpu) {
    ASSERT_EQ(cuBool_Initialize(gpu ? CUBOOL_HINT_NO : CUBOOL_HINT_CPU_BACKEND),
              CUBOOL_STATUS_SUCCESS);
    Session session;
    if (gpu) {
        cuBool_DeviceCaps caps{};
        ASSERT_EQ(cuBool_GetDeviceCaps(&caps), CUBOOL_STATUS_SUCCESS);
        if (!caps.cudaSupported) GTEST_SKIP() << "CUDA unavailable; same-vertex projection not GPU-validated";
    }
    for (auto& matrix : session.matrices) {
        ASSERT_EQ(cuBool_Matrix_New(&matrix, 3, 8), CUBOOL_STATUS_SUCCESS);
    }
    const std::vector<cuBool_Index> row0{0, 0, 1, 1, 2}, col0{5, 1, 1, 5, 0};
    const std::vector<cuBool_Index> row1{0, 1, 2}, col1{5, 4, 7};
    ASSERT_EQ(cuBool_Matrix_Build(session.matrices[0], row0.data(), col0.data(), row0.size(),
                                 CUBOOL_HINT_NO), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_Build(session.matrices[1], row1.data(), col1.data(), row1.size(),
                                 CUBOOL_HINT_NO), CUBOOL_STATUS_SUCCESS);
    // Row indices are NOT original vertex IDs. Both final states contribute,
    // and (0,5) appears twice but must be counted only once.
    const std::vector<cuBool_Index> roots{5, 1, 7};
    auto answer = project_rpq_source_batch_answers(session.matrices, roots, 8, {0, 1}, true);
    session.matrices.push_back(answer);
    EXPECT_EQ(pairs(answer), (std::vector<std::pair<cuBool_Index, cuBool_Index>>{
            {0, 5}, {1, 1}, {2, 7}}));
    auto all = project_rpq_source_batch_answers(session.matrices, roots, 8, {0, 1}, false);
    session.matrices.push_back(all);
    EXPECT_EQ(pairs(all), (std::vector<std::pair<cuBool_Index, cuBool_Index>>{
            {0, 1}, {0, 5}, {1, 1}, {1, 4}, {1, 5}, {2, 0}, {2, 7}}));
    auto empty = project_rpq_source_batch_answers(session.matrices, roots, 8, {}, true);
    session.matrices.push_back(empty);
    EXPECT_TRUE(pairs(empty).empty());
    EXPECT_THROW(project_rpq_source_batch_answers(session.matrices, {8}, 8, {0}, true),
                 std::out_of_range);
    EXPECT_THROW(project_rpq_source_batch_answers(session.matrices, roots, 8, {99}, true),
                 std::out_of_range);
    EXPECT_THROW(project_rpq_source_batch_answers(session.matrices, {}, 8, {}, true),
                 std::invalid_argument);
    EXPECT_THROW(project_rpq_source_batch_answers(session.matrices, {1}, 8, {0}, true),
                 std::invalid_argument);
}

} // namespace

TEST(RPQSameVertex, ExactBatchProjectionCPU) { check_projection(false); }
TEST(RPQSameVertex, ExactBatchProjectionGPU) { check_projection(true); }
