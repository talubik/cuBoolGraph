#include <gtest/gtest.h>
#include "../benchmark/answer_mapping.hpp"

TEST(BenchmarkOutput, RestoresExactForwardAndReverseBatchPairs) {
    for (bool reverse : {false, true}) {
        std::vector<uint32_t> rows{0, 0, 1, 2};
        std::vector<uint32_t> cols{1, 7, 3, 5};
        benchmark_output::restore_batch_pairs(rows, cols, {8, 2, 9}, reverse);
        std::vector<std::pair<uint32_t, uint32_t>> actual;
        for (size_t i = 0; i < rows.size(); ++i) actual.emplace_back(rows[i], cols[i]);
        const std::vector<std::pair<uint32_t, uint32_t>> expected = reverse
                ? std::vector<std::pair<uint32_t, uint32_t>>{{1,8}, {7,8}, {3,2}, {5,9}}
                : std::vector<std::pair<uint32_t, uint32_t>>{{8,1}, {8,7}, {2,3}, {9,5}};
        EXPECT_EQ(actual, expected);
    }
}

TEST(BenchmarkOutput, RestoresVectorAndFixedTargetPairs) {
    std::vector<uint32_t> rows(2), cols{2, 7};
    benchmark_output::restore_vector_pairs(rows, cols, 9, false, false, 0);
    EXPECT_EQ(rows, (std::vector<uint32_t>{9, 9}));
    EXPECT_EQ(cols, (std::vector<uint32_t>{2, 7}));
    cols = {2, 7};
    benchmark_output::restore_vector_pairs(rows, cols, 9, true, false, 0);
    EXPECT_EQ(rows, (std::vector<uint32_t>{2, 7}));
    EXPECT_EQ(cols, (std::vector<uint32_t>{9, 9}));
    rows.resize(1);
    cols = {0}; // One-element target projection uses local index zero.
    benchmark_output::restore_vector_pairs(rows, cols, 9, false, true, 6);
    EXPECT_EQ(rows, (std::vector<uint32_t>{9}));
    EXPECT_EQ(cols, (std::vector<uint32_t>{6}));
}

TEST(BenchmarkOutput, RejectsInvalidPairMapping) {
    std::vector<uint32_t> rows{1}, cols{2};
    EXPECT_THROW(benchmark_output::restore_batch_pairs(rows, cols, {7}, false), std::out_of_range);
    rows.clear();
    EXPECT_THROW(benchmark_output::restore_batch_pairs(rows, cols, {}, false), std::invalid_argument);
    EXPECT_THROW(benchmark_output::restore_vector_pairs(rows, cols, 0, false, false, 0),
                 std::invalid_argument);
}
