#include <gtest/gtest.h>

#include <cubool/cubool.h>

#include <algorithm>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace {
struct ScopedFastPath {
    std::string old_fastpath;
    std::string old_force;
    bool had_fastpath{false};
    bool had_force{false};

    ScopedFastPath() {
        if (const char* value = std::getenv("NSPARSE_SINGLE_ROW_FASTPATH")) {
            old_fastpath = value;
            had_fastpath = true;
        }
        if (const char* value = std::getenv("NSPARSE_SINGLE_ROW_FASTPATH_FORCE")) {
            old_force = value;
            had_force = true;
        }
        setenv("NSPARSE_SINGLE_ROW_FASTPATH", "1", 1);
        setenv("NSPARSE_SINGLE_ROW_FASTPATH_FORCE", "1", 1);
    }

    ~ScopedFastPath() {
        if (had_fastpath) setenv("NSPARSE_SINGLE_ROW_FASTPATH", old_fastpath.c_str(), 1);
        else unsetenv("NSPARSE_SINGLE_ROW_FASTPATH");
        if (had_force) setenv("NSPARSE_SINGLE_ROW_FASTPATH_FORCE", old_force.c_str(), 1);
        else unsetenv("NSPARSE_SINGLE_ROW_FASTPATH_FORCE");
    }
};
}  // namespace

TEST(CuBoolSpGEMM, SingleRowFastPathPreservesExactPairs) {
    ScopedFastPath fastpath;
    ASSERT_EQ(cuBool_Initialize(CUBOOL_HINT_NO), CUBOOL_STATUS_SUCCESS);
    cuBool_DeviceCaps caps{};
    ASSERT_EQ(cuBool_GetDeviceCaps(&caps), CUBOOL_STATUS_SUCCESS);
    if (!caps.cudaSupported) {
        EXPECT_EQ(cuBool_Finalize(), CUBOOL_STATUS_SUCCESS);
        GTEST_SKIP() << "cuBool selected CPU fallback; CUDA SpGEMM was not tested";
    }

    cuBool_Matrix left = nullptr;
    cuBool_Matrix right = nullptr;
    cuBool_Matrix product = nullptr;
    ASSERT_EQ(cuBool_Matrix_New(&left, 4, 6), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_New(&right, 6, 8), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_New(&product, 4, 8), CUBOOL_STATUS_SUCCESS);

    const std::vector<cuBool_Index> left_rows{0, 1, 1, 2, 2, 2};
    const std::vector<cuBool_Index> left_cols{1, 0, 1, 0, 1, 2};
    ASSERT_EQ(cuBool_Matrix_Build(left, left_rows.data(), left_cols.data(),
                                  left_rows.size(), CUBOOL_HINT_NO), CUBOOL_STATUS_SUCCESS);
    const std::vector<cuBool_Index> right_rows{0, 0, 0, 1, 1, 1, 2, 2};
    const std::vector<cuBool_Index> right_cols{1, 3, 5, 2, 3, 6, 0, 7};
    ASSERT_EQ(cuBool_Matrix_Build(right, right_rows.data(), right_cols.data(),
                                  right_rows.size(), CUBOOL_HINT_NO), CUBOOL_STATUS_SUCCESS);

    ASSERT_EQ(cuBool_MxM(product, left, right, CUBOOL_HINT_NO), CUBOOL_STATUS_SUCCESS);
    cuBool_Index count = 0;
    ASSERT_EQ(cuBool_Matrix_Nvals(product, &count), CUBOOL_STATUS_SUCCESS);
    EXPECT_EQ(count, 15);
    std::vector<cuBool_Index> rows(count), cols(count);
    ASSERT_EQ(cuBool_Matrix_ExtractPairs(product, rows.data(), cols.data(), &count),
              CUBOOL_STATUS_SUCCESS);
    std::vector<std::pair<cuBool_Index, cuBool_Index>> actual;
    for (cuBool_Index i = 0; i < count; ++i) actual.emplace_back(rows[i], cols[i]);
    std::sort(actual.begin(), actual.end());
    const std::vector<std::pair<cuBool_Index, cuBool_Index>> expected{
            {0, 2}, {0, 3}, {0, 6},
            {1, 1}, {1, 2}, {1, 3}, {1, 5}, {1, 6},
            {2, 0}, {2, 1}, {2, 2}, {2, 3}, {2, 5}, {2, 6}, {2, 7}};
    EXPECT_EQ(actual, expected);

    cuBool_Matrix_Free(product);
    cuBool_Matrix_Free(right);
    cuBool_Matrix_Free(left);
    EXPECT_EQ(cuBool_Finalize(), CUBOOL_STATUS_SUCCESS);
}

TEST(CuBoolSpGEMM, SingleRowFastPathHandlesOnlySingleRows) {
    ScopedFastPath fastpath;
    ASSERT_EQ(cuBool_Initialize(CUBOOL_HINT_NO), CUBOOL_STATUS_SUCCESS);
    cuBool_DeviceCaps caps{};
    ASSERT_EQ(cuBool_GetDeviceCaps(&caps), CUBOOL_STATUS_SUCCESS);
    if (!caps.cudaSupported) {
        EXPECT_EQ(cuBool_Finalize(), CUBOOL_STATUS_SUCCESS);
        GTEST_SKIP() << "cuBool selected CPU fallback; CUDA SpGEMM was not tested";
    }

    cuBool_Matrix left = nullptr;
    cuBool_Matrix right = nullptr;
    cuBool_Matrix product = nullptr;
    ASSERT_EQ(cuBool_Matrix_New(&left, 3, 6), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_New(&right, 6, 8), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_New(&product, 3, 8), CUBOOL_STATUS_SUCCESS);
    const std::vector<cuBool_Index> left_rows{0, 1};
    const std::vector<cuBool_Index> left_cols{1, 0};
    ASSERT_EQ(cuBool_Matrix_Build(left, left_rows.data(), left_cols.data(),
                                  left_rows.size(), CUBOOL_HINT_NO), CUBOOL_STATUS_SUCCESS);
    const std::vector<cuBool_Index> right_rows{0, 0, 0, 1, 1, 1};
    const std::vector<cuBool_Index> right_cols{1, 3, 5, 2, 3, 6};
    ASSERT_EQ(cuBool_Matrix_Build(right, right_rows.data(), right_cols.data(),
                                  right_rows.size(), CUBOOL_HINT_NO), CUBOOL_STATUS_SUCCESS);

    ASSERT_EQ(cuBool_MxM(product, left, right, CUBOOL_HINT_NO), CUBOOL_STATUS_SUCCESS);
    cuBool_Index count = 0;
    ASSERT_EQ(cuBool_Matrix_Nvals(product, &count), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(count, 6);
    std::vector<cuBool_Index> rows(count), cols(count);
    ASSERT_EQ(cuBool_Matrix_ExtractPairs(product, rows.data(), cols.data(), &count),
              CUBOOL_STATUS_SUCCESS);
    std::vector<std::pair<cuBool_Index, cuBool_Index>> actual;
    for (cuBool_Index i = 0; i < count; ++i) actual.emplace_back(rows[i], cols[i]);
    std::sort(actual.begin(), actual.end());
    const std::vector<std::pair<cuBool_Index, cuBool_Index>> expected{
            {0, 2}, {0, 3}, {0, 6}, {1, 1}, {1, 3}, {1, 5}};
    EXPECT_EQ(actual, expected);

    cuBool_Matrix_Free(product);
    cuBool_Matrix_Free(right);
    cuBool_Matrix_Free(left);
    EXPECT_EQ(cuBool_Finalize(), CUBOOL_STATUS_SUCCESS);
}

TEST(CuBoolSpGEMM, SingleRowFastPathFallsBackWithoutSingleRows) {
    ScopedFastPath fastpath;
    ASSERT_EQ(cuBool_Initialize(CUBOOL_HINT_NO), CUBOOL_STATUS_SUCCESS);
    cuBool_DeviceCaps caps{};
    ASSERT_EQ(cuBool_GetDeviceCaps(&caps), CUBOOL_STATUS_SUCCESS);
    if (!caps.cudaSupported) {
        EXPECT_EQ(cuBool_Finalize(), CUBOOL_STATUS_SUCCESS);
        GTEST_SKIP() << "cuBool selected CPU fallback; CUDA SpGEMM was not tested";
    }

    cuBool_Matrix left = nullptr;
    cuBool_Matrix right = nullptr;
    cuBool_Matrix product = nullptr;
    ASSERT_EQ(cuBool_Matrix_New(&left, 2, 4), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_New(&right, 4, 6), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_New(&product, 2, 6), CUBOOL_STATUS_SUCCESS);
    const std::vector<cuBool_Index> left_rows{0, 0, 1, 1};
    const std::vector<cuBool_Index> left_cols{0, 1, 1, 2};
    ASSERT_EQ(cuBool_Matrix_Build(left, left_rows.data(), left_cols.data(),
                                  left_rows.size(), CUBOOL_HINT_NO), CUBOOL_STATUS_SUCCESS);
    const std::vector<cuBool_Index> right_rows{0, 0, 1, 1, 2, 2};
    const std::vector<cuBool_Index> right_cols{0, 2, 2, 3, 3, 5};
    ASSERT_EQ(cuBool_Matrix_Build(right, right_rows.data(), right_cols.data(),
                                  right_rows.size(), CUBOOL_HINT_NO), CUBOOL_STATUS_SUCCESS);

    ASSERT_EQ(cuBool_MxM(product, left, right, CUBOOL_HINT_NO), CUBOOL_STATUS_SUCCESS);
    cuBool_Index count = 0;
    ASSERT_EQ(cuBool_Matrix_Nvals(product, &count), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(count, 6);
    std::vector<cuBool_Index> rows(count), cols(count);
    ASSERT_EQ(cuBool_Matrix_ExtractPairs(product, rows.data(), cols.data(), &count),
              CUBOOL_STATUS_SUCCESS);
    std::vector<std::pair<cuBool_Index, cuBool_Index>> actual;
    for (cuBool_Index i = 0; i < count; ++i) actual.emplace_back(rows[i], cols[i]);
    std::sort(actual.begin(), actual.end());
    const std::vector<std::pair<cuBool_Index, cuBool_Index>> expected{
            {0, 0}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {1, 5}};
    EXPECT_EQ(actual, expected);

    cuBool_Matrix_Free(product);
    cuBool_Matrix_Free(right);
    cuBool_Matrix_Free(left);
    EXPECT_EQ(cuBool_Finalize(), CUBOOL_STATUS_SUCCESS);
}

TEST(CuBoolSpGEMM, LargeRowRemovesDuplicateColumns) {
    ASSERT_EQ(cuBool_Initialize(CUBOOL_HINT_NO), CUBOOL_STATUS_SUCCESS);
    cuBool_DeviceCaps caps{};
    ASSERT_EQ(cuBool_GetDeviceCaps(&caps), CUBOOL_STATUS_SUCCESS);
    if (!caps.cudaSupported) {
        EXPECT_EQ(cuBool_Finalize(), CUBOOL_STATUS_SUCCESS);
        GTEST_SKIP() << "cuBool selected CPU fallback; CUDA SpGEMM was not tested";
    }

    constexpr cuBool_Index columns = 10000;
    cuBool_Matrix left = nullptr;
    cuBool_Matrix right = nullptr;
    cuBool_Matrix product = nullptr;
    ASSERT_EQ(cuBool_Matrix_New(&left, 1, columns), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_New(&right, columns, columns), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(cuBool_Matrix_New(&product, 1, columns), CUBOOL_STATUS_SUCCESS);

    const std::vector<cuBool_Index> left_rows{0, 0};
    const std::vector<cuBool_Index> left_cols{0, 1};
    ASSERT_EQ(cuBool_Matrix_Build(
                      left, left_rows.data(), left_cols.data(), left_rows.size(),
                      CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);

    std::vector<cuBool_Index> right_rows;
    std::vector<cuBool_Index> right_cols;
    right_rows.reserve(6000);
    right_cols.reserve(6000);
    for (cuBool_Index col = 0; col < 3000; ++col) {
        right_rows.push_back(0);
        right_cols.push_back(col);
    }
    for (cuBool_Index col = 2000; col < 5000; ++col) {
        right_rows.push_back(1);
        right_cols.push_back(col);
    }
    ASSERT_EQ(cuBool_Matrix_Build(
                      right, right_rows.data(), right_cols.data(), right_rows.size(),
                      CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);

    ASSERT_EQ(cuBool_MxM(product, left, right, CUBOOL_HINT_NO),
              CUBOOL_STATUS_SUCCESS);
    cuBool_Index count = 0;
    ASSERT_EQ(cuBool_Matrix_Nvals(product, &count), CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(count, 5000);
    std::vector<cuBool_Index> rows(count);
    std::vector<cuBool_Index> cols(count);
    ASSERT_EQ(cuBool_Matrix_ExtractPairs(
                      product, rows.data(), cols.data(), &count),
              CUBOOL_STATUS_SUCCESS);
    ASSERT_EQ(count, 5000);
    for (cuBool_Index col = 0; col < count; ++col) {
        EXPECT_EQ(rows[col], 0);
        EXPECT_EQ(cols[col], col);
    }

    cuBool_Matrix_Free(product);
    cuBool_Matrix_Free(right);
    cuBool_Matrix_Free(left);
    EXPECT_EQ(cuBool_Finalize(), CUBOOL_STATUS_SUCCESS);
}
