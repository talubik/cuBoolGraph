#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace benchmark_output {

// Restore global (source, destination) pairs in-place, preserving row identity.
inline void restore_batch_pairs(std::vector<uint32_t>& rows,
                                std::vector<uint32_t>& cols,
                                const std::vector<uint32_t>& sources,
                                bool reversed) {
    if (rows.size() != cols.size()) throw std::invalid_argument("pair buffer sizes differ");
    for (std::size_t i = 0; i < rows.size(); ++i) {
        rows[i] = sources.at(rows[i]);
        if (reversed) std::swap(rows[i], cols[i]);
    }
}

inline void restore_vector_pairs(std::vector<uint32_t>& rows,
                                 std::vector<uint32_t>& cols,
                                 uint32_t root, bool reversed,
                                 bool fixed_pair, uint32_t fixed_target) {
    if (rows.size() != cols.size()) throw std::invalid_argument("pair buffer sizes differ");
    for (std::size_t i = 0; i < rows.size(); ++i) {
        rows[i] = root;
        if (fixed_pair) cols[i] = fixed_target;
        if (reversed) std::swap(rows[i], cols[i]);
    }
}

} // namespace benchmark_output
