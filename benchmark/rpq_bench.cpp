#include <cubool/cubool.h>
#include <cuda_runtime_api.h>
#include <fast_matrix_market/fast_matrix_market.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "regular_path_query.hpp"
#include "rpq_parser.hpp"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

enum class BatchDirection { auto_select, forward, reverse };
enum class TimeScope { compute, query };

struct Options {
    fs::path              graph_directory;
    fs::path              queries_file;
    std::optional<fs::path> expected_file;
    uint32_t              warmup{3};
    uint32_t              repeat{10};
    std::optional<size_t> query_line;
    bool                  cpu_backend{false};
    bool                  vector_engine{false};
    bool                  download_output{false};
    bool                  batch_engine{false};
    bool                  auto_engine{false};
    bool                  minimize_automaton{false};
    uint32_t              dfa_max_states{4096};
    uint32_t              dfa_max_transitions{65536};
    uint32_t              batch_size{128};
    BatchDirection        batch_direction{BatchDirection::auto_select};
    TimeScope             time_scope{TimeScope::compute};
    bool                  profile_batches{false};
};

struct ExpectedResult {
    uint64_t id{};
    uint64_t cardinality{};
    uint64_t reference_time{};
};

[[noreturn]] void usage(std::string_view error = {}) {
    if (!error.empty()) {
        std::cerr << "error: " << error << "\n\n";
    }
    std::cerr
            << "Usage: rpq_bench --graph DIR --queries FILE [options]\n"
            << "Options:\n"
            << "  --expected FILE   RPQBench expected results\n"
            << "  --warmup N        warm-up runs per query (default: 3)\n"
            << "  --repeat N        measured runs per query (default: 10)\n"
            << "  --query N         run only the 1-based query line N\n"
            << "  --backend NAME    gpu (default) or cpu\n"
            << "  --engine NAME     matrix (default), vectors, batches or auto\n"
            << "  --automaton NAME  nfa (default) or min-dfa\n"
            << "  --dfa-max-states N       subset construction limit (default: 4096)\n"
            << "  --dfa-max-transitions N  transition limit (default: 65536)\n"
            << "  --batch-size N    sources per batch for any-any (default: 128)\n"
            << "  --batch-direction NAME  auto (default), forward or reverse\n"
            << "  --time-scope NAME  compute (default) or query (batches only)\n"
            << "  --profile-batches yes|no  synchronized batch phase statistics (default: no)\n"
            << "  --download-output yes|no  transfer answer to CPU inside timing (default: no)\n";
    std::exit(error.empty() ? 0 : 2);
}

uint32_t parse_uint(std::string_view value, std::string_view option) {
    size_t parsed = 0;
    const unsigned long result = std::stoul(std::string(value), &parsed);
    if (parsed != value.size()) {
        usage(std::string(option) + " expects an integer");
    }
    return static_cast<uint32_t>(result);
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view argument(argv[i]);
        if (argument == "--help" || argument == "-h") {
            usage();
        }
        if (i + 1 >= argc) {
            usage(std::string(argument) + " requires a value");
        }
        const std::string_view value(argv[++i]);
        if (argument == "--graph") {
            options.graph_directory = value;
        } else if (argument == "--queries") {
            options.queries_file = value;
        } else if (argument == "--expected") {
            options.expected_file = fs::path(value);
        } else if (argument == "--warmup") {
            options.warmup = parse_uint(value, argument);
        } else if (argument == "--repeat") {
            options.repeat = parse_uint(value, argument);
        } else if (argument == "--query") {
            const uint32_t line = parse_uint(value, argument);
            if (line == 0) {
                usage("--query is 1-based");
            }
            options.query_line = line;
        } else if (argument == "--backend") {
            if (value == "cpu") {
                options.cpu_backend = true;
            } else if (value == "gpu") {
                options.cpu_backend = false;
            } else {
                usage("--backend must be gpu or cpu");
            }
        } else if (argument == "--engine") {
            if (value == "vectors") {
                options.vector_engine = true;
            } else if (value == "matrix") {
                options.vector_engine = false;
            } else if (value == "batches") {
                options.batch_engine = true;
            } else if (value == "auto") {
                options.auto_engine = true;
            } else {
                usage("--engine must be matrix, vectors, batches or auto");
            }
        } else if (argument == "--automaton") {
            if (value != "nfa" && value != "min-dfa") usage("--automaton must be nfa or min-dfa");
            options.minimize_automaton = value == "min-dfa";
        } else if (argument == "--dfa-max-states") {
            options.dfa_max_states = parse_uint(value, argument);
        } else if (argument == "--dfa-max-transitions") {
            options.dfa_max_transitions = parse_uint(value, argument);
        } else if (argument == "--batch-size") {
            options.batch_size = parse_uint(value, argument);
            if (options.batch_size == 0) {
                usage("--batch-size must be greater than zero");
            }
        } else if (argument == "--batch-direction") {
            if (value == "auto") {
                options.batch_direction = BatchDirection::auto_select;
            } else if (value == "forward") {
                options.batch_direction = BatchDirection::forward;
            } else if (value == "reverse") {
                options.batch_direction = BatchDirection::reverse;
            } else {
                usage("--batch-direction must be auto, forward or reverse");
            }
        } else if (argument == "--time-scope") {
            if (value == "compute") {
                options.time_scope = TimeScope::compute;
            } else if (value == "query") {
                options.time_scope = TimeScope::query;
            } else {
                usage("--time-scope must be compute or query");
            }
        } else if (argument == "--profile-batches") {
            if (value == "yes") {
                options.profile_batches = true;
            } else if (value != "no") {
                usage("--profile-batches must be yes or no");
            }
        } else if (argument == "--download-output") {
            if (value == "yes") {
                options.download_output = true;
            } else if (value != "no") {
                usage("--download-output must be yes or no");
            }
        } else {
            usage("unknown option: " + std::string(argument));
        }
    }
    if (options.graph_directory.empty() || options.queries_file.empty()) {
        usage("--graph and --queries are required");
    }
    if (options.repeat == 0) {
        usage("--repeat must be greater than zero");
    }
    if (options.minimize_automaton && !options.vector_engine &&
        !options.batch_engine && !options.auto_engine) {
        usage("--automaton min-dfa requires --engine vectors, batches or auto");
    }
    if (options.time_scope == TimeScope::query && !options.batch_engine) {
        usage("--time-scope query currently requires explicit --engine batches");
    }
    return options;
}

void check(cuBool_Status status, std::string_view operation) {
    if (status != CUBOOL_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed with cuBool status " +
                                 std::to_string(status));
    }
}

void synchronize(bool cpu_backend) {
    if (cpu_backend) {
        return;
    }
    const cudaError_t status = cudaDeviceSynchronize();
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA synchronization failed: ") +
                                 cudaGetErrorString(status));
    }
}

double milliseconds(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

std::vector<RpqQuery> load_queries(const fs::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot open queries file: " + path.string());
    }
    std::vector<RpqQuery> queries;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty()) {
            queries.push_back(parse_rpqbench_query(line));
        }
    }
    return queries;
}

std::vector<ExpectedResult> load_expected(const fs::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot open expected file: " + path.string());
    }
    std::vector<ExpectedResult> values;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty()) {
            continue;
        }
        std::replace(line.begin(), line.end(), ';', ' ');
        std::istringstream row(line);
        ExpectedResult value;
        if (!(row >> value.id >> value.cardinality >> value.reference_time)) {
            throw std::runtime_error("invalid expected row: " + line);
        }
        values.push_back(value);
    }
    return values;
}

std::unordered_map<std::string, uint32_t> load_labels(const fs::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot open labels file: " + path.string());
    }
    std::unordered_map<std::string, uint32_t> labels;
    std::string token;
    uint32_t id = 0;
    while (input >> token >> id) {
        if (token.size() < 3 || token.front() != '<' || token.back() != '>' || id == 0) {
            throw std::runtime_error("invalid label mapping in " + path.string());
        }
        labels.emplace(token.substr(1, token.size() - 2), id - 1);
    }
    return labels;
}

std::unordered_map<std::string, uint32_t> load_needed_vertices(
        const fs::path& path, const std::unordered_set<std::string>& needed) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot open vertices file: " + path.string());
    }
    std::unordered_map<std::string, uint32_t> vertices;
    std::string token;
    uint64_t id = 0;
    while (input >> token >> id) {
        if (token.size() >= 3 && token.front() == '<' && token.back() == '>') {
            std::string name = token.substr(1, token.size() - 2);
            if (needed.contains(name)) {
                if (id == 0 || id > std::numeric_limits<uint32_t>::max()) {
                    throw std::runtime_error("vertex id is outside uint32 range");
                }
                vertices.emplace(std::move(name), static_cast<uint32_t>(id - 1));
            }
        }
    }
    return vertices;
}

cuBool_Matrix load_matrix_market(const fs::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot open matrix: " + path.string());
    }
    int64_t nrows = 0;
    int64_t ncols = 0;
    std::vector<cuBool_Index> rows;
    std::vector<cuBool_Index> cols;
    std::vector<bool> values;
    fast_matrix_market::read_matrix_market_triplet(input, nrows, ncols, rows, cols, values);

    cuBool_Matrix matrix{};
    check(cuBool_Matrix_New(&matrix, nrows, ncols),
          "cuBool_Matrix_New for " + path.string());
    const cuBool_Status build_status = cuBool_Matrix_Build(
            matrix, rows.data(), cols.data(), rows.size(), CUBOOL_HINT_NO);
    if (build_status != CUBOOL_STATUS_SUCCESS) {
        cuBool_Matrix_Free(matrix);
        check(build_status, "cuBool_Matrix_Build for " + path.string());
    }
    return matrix;
}

std::vector<cuBool_Matrix> transpose_matrices(const std::vector<cuBool_Matrix>& matrices) {
    std::vector<cuBool_Matrix> result(matrices.size(), nullptr);
    for (size_t i = 0; i < matrices.size(); ++i) {
        if (matrices[i] == nullptr) {
            continue;
        }
        cuBool_Index rows = 0;
        cuBool_Index cols = 0;
        check(cuBool_Matrix_Nrows(matrices[i], &rows), "cuBool_Matrix_Nrows");
        check(cuBool_Matrix_Ncols(matrices[i], &cols), "cuBool_Matrix_Ncols");
        check(cuBool_Matrix_New(&result[i], cols, rows), "cuBool_Matrix_New transpose");
        check(cuBool_Matrix_Transpose(result[i], matrices[i], CUBOOL_HINT_NO),
              "cuBool_Matrix_Transpose");
    }
    return result;
}

void free_matrices(std::vector<cuBool_Matrix>& matrices) {
    for (cuBool_Matrix matrix : matrices) {
        if (matrix != nullptr) {
            cuBool_Matrix_Free(matrix);
        }
    }
    matrices.clear();
}

std::vector<cuBool_Matrix> build_automaton(
        const RpqAutomaton& automaton,
        const std::unordered_map<std::string, uint32_t>& labels,
        size_t label_count) {
    std::vector<std::vector<cuBool_Index>> rows(label_count);
    std::vector<std::vector<cuBool_Index>> cols(label_count);
    for (const RpqAutomatonTransition& transition : automaton.transitions) {
        const auto label = labels.find(transition.label);
        if (label == labels.end()) {
            // A label outside the graph alphabet denotes the empty relation.
            continue;
        }
        if (transition.inverted) {
            throw std::runtime_error(
                    "inverse labels require the vectors or batches engine");
        }
        rows[label->second].push_back(transition.from);
        cols[label->second].push_back(transition.to);
    }

    std::vector<cuBool_Matrix> matrices(label_count, nullptr);
    for (size_t i = 0; i < label_count; ++i) {
        if (rows[i].empty()) {
            continue;
        }
        check(cuBool_Matrix_New(&matrices[i], automaton.states_count, automaton.states_count),
              "create automaton matrix");
        check(cuBool_Matrix_Build(
                      matrices[i], rows[i].data(), cols[i].data(), rows[i].size(), CUBOOL_HINT_NO),
              "build automaton matrix");
    }
    return matrices;
}

std::vector<std::vector<RpqStateTransition>> build_transitions(
        const RpqAutomaton& automaton,
        const std::unordered_map<std::string, uint32_t>& labels,
        size_t label_count) {
    std::vector<std::vector<RpqStateTransition>> result(label_count);
    for (const RpqAutomatonTransition& transition : automaton.transitions) {
        const auto label = labels.find(transition.label);
        if (label == labels.end()) {
            continue;
        }
        result[label->second].push_back(
                {transition.from, transition.to, transition.inverted});
    }
    return result;
}

// Used only for an all-missing-label any-any query: its empty-word answer
// needs the graph domain size, but no adjacency data needs to be uploaded.
cuBool_Index read_graph_domain_size(
        const fs::path& directory,
        const std::unordered_map<std::string, uint32_t>& labels) {
    std::set<uint32_t> ids;
    for (const auto& [name, id] : labels) ids.insert(id);
    for (uint32_t id : ids) {
        const fs::path path = directory / (std::to_string(id + 1) + ".txt");
        if (!fs::exists(path)) continue;
        std::ifstream input(path);
        std::string line;
        if (!std::getline(input, line) ||
            !line.starts_with("%%MatrixMarket matrix coordinate ")) {
            throw std::runtime_error("invalid graph matrix header: " + path.string());
        }
        while (std::getline(input, line)) {
            const auto first = line.find_first_not_of(" \t\r");
            if (first == std::string::npos || line[first] == '%') continue;
            uint64_t rows = 0, cols = 0, entries = 0;
            std::istringstream dimensions(line);
            if (!(dimensions >> rows >> cols >> entries) || rows == 0 ||
                rows != cols || rows > std::numeric_limits<cuBool_Index>::max()) {
                throw std::runtime_error("invalid graph dimensions: " + path.string());
            }
            return static_cast<cuBool_Index>(rows);
        }
        throw std::runtime_error("missing graph dimensions: " + path.string());
    }
    throw std::runtime_error("cannot determine graph domain size from matrix headers");
}

struct MatrixOrientationNeeds {
    std::set<uint32_t> forward;
    std::set<uint32_t> transposed;

    [[nodiscard]] std::set<uint32_t> labels() const {
        std::set<uint32_t> result = forward;
        result.insert(transposed.begin(), transposed.end());
        return result;
    }
};

void add_plan_orientations(
        MatrixOrientationNeeds& needs, const RpqExecutionPlan& plan) {
    for (const RpqLabelExecutionPlan& label : plan.labels) {
        const bool use_transpose = label.inverted != plan.reversed;
        (use_transpose ? needs.transposed : needs.forward)
                .insert(label.graph_label);
    }
}

MatrixOrientationNeeds query_matrix_orientations(
        const RpqQuery& query,
        const std::unordered_map<std::string, uint32_t>& labels,
        size_t label_count, const Options& options, const std::string& kind) {
    const auto transitions = build_transitions(query.automaton, labels, label_count);
    MatrixOrientationNeeds needs;
    const bool batch_engine = options.batch_engine ||
            (options.auto_engine && kind == "any-any");
    const bool fixed_pair = kind == "con-con";
    const bool vector_engine = options.vector_engine || options.auto_engine || fixed_pair;

    if (batch_engine) {
        if (options.batch_direction != BatchDirection::reverse) {
            add_plan_orientations(
                    needs, build_rpq_execution_plan(
                                   transitions, query.automaton.states_count, false));
        }
        if (options.batch_direction != BatchDirection::forward) {
            add_plan_orientations(
                    needs, build_rpq_execution_plan(
                                   transitions, query.automaton.states_count, true));
        }
        return needs;
    }

    if (vector_engine) {
        add_plan_orientations(
                needs, build_rpq_execution_plan(
                               transitions, query.automaton.states_count,
                               kind == "any-con"));
        return needs;
    }

    // The legacy matrix-product implementation expects both graph arrays.
    for (size_t label = 0; label < transitions.size(); ++label) {
        if (!transitions[label].empty()) {
            needs.forward.insert(static_cast<uint32_t>(label));
            needs.transposed.insert(static_cast<uint32_t>(label));
        }
    }
    return needs;
}

struct LoadedGraph {
    std::vector<cuBool_Matrix> forward;
    std::vector<cuBool_Matrix> transposed;
    cuBool_Index graph_size{};
    double load_ms{};
    double transpose_ms{};
    size_t label_count{};

    explicit LoadedGraph(size_t size)
        : forward(size, nullptr), transposed(size, nullptr) {}
    LoadedGraph(const LoadedGraph&) = delete;
    LoadedGraph& operator=(const LoadedGraph&) = delete;
    LoadedGraph(LoadedGraph&& other) noexcept
        : forward(std::move(other.forward)),
          transposed(std::move(other.transposed)),
          graph_size(std::exchange(other.graph_size, 0)),
          load_ms(std::exchange(other.load_ms, 0.0)),
          transpose_ms(std::exchange(other.transpose_ms, 0.0)),
          label_count(std::exchange(other.label_count, 0)) {}
    ~LoadedGraph() {
        free_matrices(transposed);
        free_matrices(forward);
    }
};

LoadedGraph load_query_graph(
        const fs::path& directory, size_t label_count,
        const MatrixOrientationNeeds& needs, bool cpu_backend) {
    LoadedGraph result(label_count);
    const std::set<uint32_t> needed_labels = needs.labels();
    if (needed_labels.empty()) {
        throw std::runtime_error("query does not use any graph labels");
    }
    result.label_count = needed_labels.size();

    for (uint32_t label : needed_labels) {
        const fs::path path = directory / (std::to_string(label + 1) + ".txt");
        const auto load_start = Clock::now();
        result.forward.at(label) = load_matrix_market(path);
        synchronize(cpu_backend);
        result.load_ms += milliseconds(load_start, Clock::now());

        cuBool_Index rows = 0;
        cuBool_Index cols = 0;
        check(cuBool_Matrix_Nrows(result.forward[label], &rows),
              "get graph matrix rows");
        check(cuBool_Matrix_Ncols(result.forward[label], &cols),
              "get graph matrix columns");
        if (rows != cols || (result.graph_size != 0 && rows != result.graph_size)) {
            throw std::runtime_error(
                    "graph matrix " + std::to_string(label + 1) +
                    ".txt has inconsistent dimensions");
        }
        result.graph_size = rows;

        if (needs.transposed.contains(label)) {
            const auto transpose_start = Clock::now();
            check(cuBool_Matrix_New(&result.transposed[label], cols, rows),
                  "create graph transpose");
            check(cuBool_Matrix_Transpose(
                          result.transposed[label], result.forward[label],
                          CUBOOL_HINT_NO),
                  "transpose graph matrix");
            synchronize(cpu_backend);
            result.transpose_ms += milliseconds(transpose_start, Clock::now());
        }
        if (!needs.forward.contains(label)) {
            check(cuBool_Matrix_Free(result.forward[label]),
                  "free unneeded graph orientation");
            result.forward[label] = nullptr;
        }
    }
    return result;
}

uint64_t count_answers(
        cuBool_Matrix answer, cuBool_Index graph_size, uint32_t automaton_size,
        const std::vector<uint32_t>& final_states, bool download_output) {
    cuBool_Vector final_vector{};
    cuBool_Vector projected{};
    check(cuBool_Vector_New(&final_vector, automaton_size), "create final-state vector");
    check(cuBool_Vector_New(&projected, graph_size), "create projected vector");
    check(cuBool_Vector_Build(
                  final_vector, final_states.data(), final_states.size(), CUBOOL_HINT_NO),
          "build final-state vector");
    check(cuBool_VxM(projected, final_vector, answer, CUBOOL_HINT_NO), "project result");
    cuBool_Index count = 0;
    check(cuBool_Vector_Nvals(projected, &count), "count projected result");
    if (download_output && count > 0) {
        std::vector<cuBool_Index> values(count);
        cuBool_Index extracted = count;
        check(cuBool_Vector_ExtractValues(projected, values.data(), &extracted),
              "download projected result");
    }
    cuBool_Vector_Free(projected);
    cuBool_Vector_Free(final_vector);
    return count;
}

uint64_t count_answers(
        const std::vector<cuBool_Vector>& answer, cuBool_Index graph_size,
        const std::vector<uint32_t>& final_states, bool download_output) {
    cuBool_Vector accumulated = nullptr;
    cuBool_Vector scratch = nullptr;
    check(cuBool_Vector_New(&accumulated, graph_size), "create accumulated result");
    check(cuBool_Vector_New(&scratch, graph_size), "create result scratch vector");
    for (uint32_t state : final_states) {
        check(cuBool_Vector_EWiseAdd(
                      scratch, accumulated, answer.at(state), CUBOOL_HINT_NO),
              "combine final-state vectors");
        std::swap(accumulated, scratch);
    }
    cuBool_Index count = 0;
    check(cuBool_Vector_Nvals(accumulated, &count), "count vector result");
    if (download_output && count > 0) {
        std::vector<cuBool_Index> values(count);
        cuBool_Index extracted = count;
        check(cuBool_Vector_ExtractValues(accumulated, values.data(), &extracted),
              "download vector result");
    }
    cuBool_Vector_Free(scratch);
    cuBool_Vector_Free(accumulated);
    return count;
}

uint64_t count_fixed_target(
        const std::vector<cuBool_Vector>& answer, cuBool_Index graph_size,
        const std::vector<uint32_t>& final_states, cuBool_Index target,
        bool download_output) {
    if (target >= graph_size) {
        throw std::out_of_range("RPQ target vertex is out of range");
    }
    cuBool_Vector projected = nullptr;
    check(cuBool_Vector_New(&projected, 1), "create fixed-target projection");
    for (uint32_t state : final_states) {
        check(cuBool_Vector_ExtractSubVector(
                      projected, answer.at(state), target, 1, CUBOOL_HINT_NO),
              "extract fixed target");
        cuBool_Index count = 0;
        check(cuBool_Vector_Nvals(projected, &count), "count fixed target");
        if (count != 0) {
            if (download_output) {
                cuBool_Index value = 0;
                cuBool_Index extracted = 1;
                check(cuBool_Vector_ExtractValues(projected, &value, &extracted),
                      "download fixed target");
            }
            cuBool_Vector_Free(projected);
            return 1;
        }
    }
    cuBool_Vector_Free(projected);
    return 0;
}

void free_vectors(std::vector<cuBool_Vector>& vectors) {
    for (cuBool_Vector vector : vectors) {
        if (vector != nullptr) {
            cuBool_Vector_Free(vector);
        }
    }
    vectors.clear();
}

uint64_t count_batch_answers(
        const std::vector<cuBool_Matrix>& answer, cuBool_Index batch_size,
        cuBool_Index graph_size, const std::vector<uint32_t>& final_states,
        bool download_output) {
    cuBool_Matrix accumulated = nullptr;
    cuBool_Matrix scratch = nullptr;
    check(cuBool_Matrix_New(&accumulated, batch_size, graph_size),
          "create batch answer");
    check(cuBool_Matrix_New(&scratch, batch_size, graph_size),
          "create batch answer scratch");
    for (uint32_t state : final_states) {
        check(cuBool_Matrix_EWiseAdd(
                      scratch, accumulated, answer.at(state), CUBOOL_HINT_NO),
              "combine final-state matrices");
        std::swap(accumulated, scratch);
    }
    cuBool_Index count = 0;
    check(cuBool_Matrix_Nvals(accumulated, &count), "count batch answer");
    if (download_output && count > 0) {
        std::vector<cuBool_Index> rows(count);
        std::vector<cuBool_Index> cols(count);
        cuBool_Index extracted = count;
        check(cuBool_Matrix_ExtractPairs(
                      accumulated, rows.data(), cols.data(), &extracted),
              "download batch answer");
    }
    cuBool_Matrix_Free(scratch);
    cuBool_Matrix_Free(accumulated);
    return count;
}

struct BatchSourceSelection {
    std::vector<cuBool_Index> sources;
    uint64_t isolated_identity_pairs{};
};

BatchSourceSelection select_batch_sources(
        const std::vector<cuBool_Matrix>& graph,
        const std::vector<cuBool_Matrix>& graph_transposed,
        cuBool_Index graph_size,
        const RpqExecutionPlan& plan,
        const std::vector<uint32_t>& start_states,
        const std::vector<uint32_t>& final_states) {
    BatchSourceSelection result;
    std::vector<bool> is_start(plan.automaton_states, false);
    for (uint32_t state : start_states) {
        is_start.at(state) = true;
    }
    const bool accepts_empty = std::any_of(
            final_states.begin(), final_states.end(),
            [&](uint32_t state) { return is_start.at(state); });

    const auto& oriented_graph = plan.reversed ? graph_transposed : graph;
    cuBool_Vector candidates = nullptr;
    cuBool_Vector scratch = nullptr;
    cuBool_Vector label_sources = nullptr;
    check(cuBool_Vector_New(&candidates, graph_size), "create batch sources");
    check(cuBool_Vector_New(&scratch, graph_size), "create batch sources scratch");
    check(cuBool_Vector_New(&label_sources, graph_size), "create label sources");
    for (const RpqLabelExecutionPlan& label_plan : plan.labels) {
        const size_t graph_label = label_plan.graph_label;
        if (graph_label >= oriented_graph.size()) {
            throw std::out_of_range("RPQ graph label is out of range");
        }
        const auto& groups = label_plan.by_source;
        const bool can_start = std::any_of(
                groups.begin(), groups.end(),
                [&](const RpqTransitionGroup& group) { return is_start.at(group.key); });
        const bool use_transpose = label_plan.inverted != plan.reversed;
        const auto& directed_graph = use_transpose ? graph_transposed : graph;
        if (!can_start || directed_graph[graph_label] == nullptr) {
            continue;
        }
        check(cuBool_Matrix_Reduce(
                      label_sources, directed_graph[graph_label], CUBOOL_HINT_NO),
              "find sources for first label");
        check(cuBool_Vector_EWiseAdd(
                      scratch, candidates, label_sources, CUBOOL_HINT_NO),
              "combine batch sources");
        std::swap(candidates, scratch);
    }
    cuBool_Index count = 0;
    check(cuBool_Vector_Nvals(candidates, &count), "count batch sources");
    result.sources.resize(count);
    if (count > 0) {
        cuBool_Index extracted = count;
        check(cuBool_Vector_ExtractValues(
                      candidates, result.sources.data(), &extracted),
              "download batch sources");
        result.sources.resize(extracted);
    }
    if (accepts_empty) {
        result.isolated_identity_pairs = graph_size - result.sources.size();
    }
    cuBool_Vector_Free(label_sources);
    cuBool_Vector_Free(scratch);
    cuBool_Vector_Free(candidates);
    return result;
}

struct PreparedBatchQuery {
    RpqExecutionPlan plan;
    std::vector<uint32_t> starts;
    std::vector<uint32_t> finals;
    BatchSourceSelection selection;
    size_t forward_candidates{};
    size_t reverse_candidates{};
};

PreparedBatchQuery prepare_batch_query(
        const RpqAutomaton& automaton,
        const RpqAutomaton& reversed_automaton,
        const std::unordered_map<std::string, uint32_t>& labels,
        size_t label_count,
        const std::vector<cuBool_Matrix>& graph,
        const std::vector<cuBool_Matrix>& graph_transposed,
        cuBool_Index graph_size, BatchDirection direction) {
    const auto transitions = build_transitions(automaton, labels, label_count);
    PreparedBatchQuery result;
    if (direction != BatchDirection::reverse) {
        result.plan = build_rpq_execution_plan(
                transitions, automaton.states_count);
        result.selection = select_batch_sources(
                graph, graph_transposed, graph_size, result.plan,
                automaton.start_states, automaton.final_states);
        result.forward_candidates = result.selection.sources.size();
        result.starts = automaton.start_states;
        result.finals = automaton.final_states;
    }
    if (direction != BatchDirection::forward) {
        RpqExecutionPlan reverse_plan = build_rpq_execution_plan(
                build_transitions(reversed_automaton, labels, label_count),
                reversed_automaton.states_count);
        reverse_plan.reversed = true;
        BatchSourceSelection reverse_selection = select_batch_sources(
                graph, graph_transposed, graph_size, reverse_plan,
                reversed_automaton.start_states, reversed_automaton.final_states);
        result.reverse_candidates = reverse_selection.sources.size();
        if (direction == BatchDirection::reverse ||
            result.reverse_candidates < result.forward_candidates) {
            result.plan = std::move(reverse_plan);
            result.selection = std::move(reverse_selection);
            result.starts = reversed_automaton.start_states;
            result.finals = reversed_automaton.final_states;
        }
    }
    return result;
}

struct BatchRun {
    double milliseconds{};
    uint64_t cardinality{};
};

BatchRun run_batches(
        const std::vector<cuBool_Matrix>& graph,
        const std::vector<cuBool_Matrix>& graph_transposed,
        cuBool_Index graph_size, const RpqExecutionPlan& plan,
        const BatchSourceSelection& selection,
        const std::vector<uint32_t>& start_states,
        const std::vector<uint32_t>& final_states,
        uint32_t batch_size, bool cpu_backend, bool download_output,
        bool count_result, RpqBatchProfile* profile) {
    BatchRun result;
    result.cardinality = selection.isolated_identity_pairs;
    for (size_t first = 0; first < selection.sources.size(); first += batch_size) {
        const cuBool_Index size = static_cast<cuBool_Index>(
                std::min<size_t>(batch_size, selection.sources.size() - first));
        std::vector<cuBool_Index> sources(
                selection.sources.begin() + first,
                selection.sources.begin() + first + size);

        synchronize(cpu_backend);
        const auto start = Clock::now();
        auto answer = regular_path_query_source_batch_with_plan(
                graph, sources, plan, start_states, graph_transposed, {}, profile);
        synchronize(cpu_backend);
        uint64_t batch_cardinality = 0;
        if (download_output) {
            batch_cardinality = count_batch_answers(
                    answer, size, graph_size, final_states, true);
        }
        const auto end = Clock::now();
        result.milliseconds += milliseconds(start, end);
        if (count_result && !download_output) {
            batch_cardinality = count_batch_answers(
                    answer, size, graph_size, final_states, false);
        }
        result.cardinality += batch_cardinality;
        if (profile != nullptr) {
            std::cerr << "batch_profile_result first=" << first
                      << " size=" << size
                      << " sources=" << sources.front() << '-' << sources.back()
                      << " pairs=" << batch_cardinality << '\n';
        }
        free_matrices(answer);
    }
    return result;
}

double percentile(std::vector<double> values, double fraction) {
    std::sort(values.begin(), values.end());
    const size_t index = static_cast<size_t>(fraction * static_cast<double>(values.size() - 1));
    return values[index];
}

std::string query_kind(const RpqQuery& query) {
    if (query.source.kind == RpqEndpointKind::vertex &&
        query.target.kind == RpqEndpointKind::variable) {
        return "con-any";
    }
    if (query.source.kind == RpqEndpointKind::variable &&
        query.target.kind == RpqEndpointKind::vertex) {
        return "any-con";
    }
    if (query.source.kind == RpqEndpointKind::variable &&
        query.target.kind == RpqEndpointKind::variable) {
        return "any-any";
    }
    return "con-con";
}

void print_benchmark_row(
        size_t query_line, const RpqQuery& query, const std::string& kind,
        double setup_ms, double median_ms, double p95_ms, uint64_t actual,
        const ExpectedResult* expected) {
    std::cout << std::fixed << std::setprecision(3)
              << query_line << ',' << (expected != nullptr ? expected->id : 0) << ','
              << kind << ',' << query.automaton.states_count << ','
              << query.automaton.transitions.size() << ',' << setup_ms << ','
              << median_ms << ',' << p95_ms << ',' << actual << ',';
    if (expected != nullptr) {
        std::cout << expected->cardinality << ','
                  << (actual == expected->cardinality ? "yes" : "no") << ','
                  << expected->reference_time;
    } else {
        std::cout << ",,";
    }
    std::cout << '\n';
}

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        const auto program_start = Clock::now();
        const std::vector<RpqQuery> queries = load_queries(options.queries_file);
        const std::vector<ExpectedResult> expected =
                options.expected_file ? load_expected(*options.expected_file)
                                      : std::vector<ExpectedResult>{};
        if (!expected.empty() && expected.size() != queries.size()) {
            throw std::runtime_error("expected rows count does not match queries count");
        }
        if (options.query_line && *options.query_line > queries.size()) {
            throw std::runtime_error("query line is outside the queries file");
        }

        const auto query_is_selected = [&](size_t query_index) {
            return !options.query_line || *options.query_line == query_index + 1;
        };

        std::unordered_set<std::string> needed_vertices;
        for (size_t query_index = 0; query_index < queries.size(); ++query_index) {
            if (!query_is_selected(query_index)) {
                continue;
            }
            const RpqQuery& query = queries[query_index];
            if (query.source.kind == RpqEndpointKind::vertex) {
                needed_vertices.insert(query.source.value);
            }
            if (query.target.kind == RpqEndpointKind::vertex) {
                needed_vertices.insert(query.target.value);
            }
        }

        const auto labels = load_labels(options.graph_directory / "edges.txt");
        const auto vertices = load_needed_vertices(
                options.graph_directory / "vertices.txt", needed_vertices);
        size_t label_count = 0;
        for (const auto& [name, id] : labels) {
            label_count = std::max(label_count, static_cast<size_t>(id + 1));
        }
        check(cuBool_Initialize(
                      options.cpu_backend ? CUBOOL_HINT_CPU_BACKEND : CUBOOL_HINT_NO),
              "cuBool_Initialize");
        cuBool_DeviceCaps device_caps{};
        check(cuBool_GetDeviceCaps(&device_caps), "cuBool_GetDeviceCaps");
        if (!options.cpu_backend && !device_caps.cudaSupported) {
            cuBool_Finalize();
            throw std::runtime_error(
                    "GPU backend requested, but cuBool selected its CPU fallback");
        }
        std::cerr << std::fixed << std::setprecision(3)
                  << "backend=" << (options.cpu_backend ? "cpu" : "gpu")
                  << " engine=" << (options.auto_engine ? "auto" :
                                     options.batch_engine ? "batches" :
                                     options.vector_engine ? "vectors" : "matrix")
                  << " time_scope=" << (options.time_scope == TimeScope::query
                                           ? "query" : "compute")
                  << " graph_loading=per-query"
                  << " startup_ms=" << milliseconds(program_start, Clock::now()) << '\n';
        std::cout
                << "query_line,expected_id,kind,states,transitions,setup_ms,median_ms,p95_ms,"
                   "actual,expected,correct,reference_time\n";

        std::optional<cuBool_Index> graph_domain_size;
        for (size_t query_index = 0; query_index < queries.size(); ++query_index) {
            const size_t query_line = query_index + 1;
            if (options.query_line && *options.query_line != query_line) {
                continue;
            }
            const RpqQuery& query = queries[query_index];
            const std::string kind = query_kind(query);
            const ExpectedResult* expected_result = expected.empty()
                    ? nullptr : &expected[query_index];
            const bool use_batch_engine = options.batch_engine ||
                    (options.auto_engine && kind == "any-any");
            if (use_batch_engine && kind != "any-any") {
                std::cerr << "skip query line " << query_line << " (" << kind
                          << "): batches engine supports any-any queries\n";
                continue;
            }
            if (!use_batch_engine && kind == "any-any") {
                std::cerr << "skip query line " << query_line << " (" << kind
                          << "): use --engine batches or auto for any-any\n";
                continue;
            }

            std::optional<std::string_view> missing_vertex;
            if (query.source.kind == RpqEndpointKind::vertex &&
                !vertices.contains(query.source.value)) {
                missing_vertex = query.source.value;
            }
            if (query.target.kind == RpqEndpointKind::vertex &&
                !vertices.contains(query.target.value)) {
                missing_vertex = query.target.value;
            }
            if (missing_vertex) {
                std::cerr << "query line " << query_line << ": fixed vertex "
                          << *missing_vertex
                          << " is absent from the graph; result is empty\n";
                print_benchmark_row(
                        query_line, query, kind, 0.0, 0.0, 0.0, 0,
                        expected_result);
                continue;
            }

            std::set<std::string> missing_labels;
            for (const auto& transition : query.automaton.transitions) {
                if (!labels.contains(transition.label)) {
                    missing_labels.insert(transition.label);
                }
            }
            for (const auto& label : missing_labels) {
                std::cerr << "query line " << query_line << ": graph label " << label
                          << " is absent; its transitions denote an empty relation\n";
            }

            const MatrixOrientationNeeds orientations = query_matrix_orientations(
                    query, labels, label_count, options, kind);
            if (orientations.labels().empty()) {
                // Removing empty-relation transitions leaves only epsilon
                // acceptance, already encoded by shared start/final states.
                const bool accepts_empty = std::any_of(
                        query.automaton.start_states.begin(),
                        query.automaton.start_states.end(), [&](uint32_t state) {
                            return std::find(query.automaton.final_states.begin(),
                                             query.automaton.final_states.end(), state)
                                    != query.automaton.final_states.end();
                        });
                uint64_t actual = 0;
                if (accepts_empty) {
                    if (kind == "any-any") {
                        if (!graph_domain_size) {
                            graph_domain_size = read_graph_domain_size(
                                    options.graph_directory, labels);
                        }
                        actual = *graph_domain_size;
                    } else if (kind == "con-con") {
                        actual = vertices.at(query.source.value) ==
                                 vertices.at(query.target.value) ? 1 : 0;
                    } else {
                        actual = 1;
                    }
                }
                print_benchmark_row(query_line, query, kind, 0.0, 0.0, 0.0,
                                    actual, expected_result);
                continue;
            }
            LoadedGraph loaded_graph = load_query_graph(
                    options.graph_directory, label_count, orientations,
                    options.cpu_backend);
            const auto& graph = loaded_graph.forward;
            const auto& graph_transposed = loaded_graph.transposed;
            const cuBool_Index graph_size = loaded_graph.graph_size;
            if (graph_domain_size && *graph_domain_size != graph_size) {
                throw std::runtime_error("graph matrices have inconsistent domain sizes");
            }
            graph_domain_size = graph_size;
            std::cerr << "query_graph line=" << query_line
                      << " labels=" << loaded_graph.label_count
                      << " forward=" << orientations.forward.size()
                      << " transposed=" << orientations.transposed.size()
                      << " load_ms=" << loaded_graph.load_ms
                      << " transpose_ms=" << loaded_graph.transpose_ms << '\n';

            const auto compile_start = Clock::now();
            auto compile_automaton = [&](bool reversed) {
                RpqAutomaton input = reversed
                        ? reverse_rpq_automaton(query.automaton) : query.automaton;
                if (!options.minimize_automaton) return input;
                auto result = minimize_rpq_automaton(
                        input, options.dfa_max_states, options.dfa_max_transitions);
                std::cerr << "automaton query=" << query_line
                          << " direction=" << (reversed ? "reverse" : "forward")
                          << " input_states=" << input.states_count
                          << " input_transitions=" << input.transitions.size()
                          << " states=" << result.automaton.states_count
                          << " transitions=" << result.automaton.transitions.size()
                          << " fallback=" << (result.fallback ? "yes" : "no");
                if (result.fallback) std::cerr << " reason=" << result.reason;
                std::cerr << '\n';
                return std::move(result.automaton);
            };
            const RpqAutomaton forward_automaton = compile_automaton(false);
            const RpqAutomaton reverse_automaton = compile_automaton(true);
            if (options.minimize_automaton) {
                std::cerr << "automaton_setup query=" << query_line
                          << " ms=" << milliseconds(compile_start, Clock::now()) << '\n';
            }

            if (use_batch_engine) {
                std::vector<double> timings;
                timings.reserve(options.repeat);
                RpqBatchProfile profile;
                profile.synchronize_gpu = !options.cpu_backend;
                uint64_t actual = 0;
                double setup_ms = 0.0;

                auto log_candidates = [&](const PreparedBatchQuery& prepared) {
                    std::cerr << "query line " << query_line << ": direction="
                              << (prepared.plan.reversed ? "reverse" : "forward")
                              << " sources=" << prepared.selection.sources.size()
                              << '/' << graph_size;
                    if (options.batch_direction == BatchDirection::auto_select) {
                        std::cerr << " forward=" << prepared.forward_candidates
                                  << " reverse=" << prepared.reverse_candidates;
                    }
                    std::cerr << " candidate batch sources\n";
                };
                auto execute = [&](const PreparedBatchQuery& prepared,
                                   bool count_result, RpqBatchProfile* run_profile) {
                    return run_batches(
                            graph, graph_transposed, graph_size, prepared.plan,
                            prepared.selection, prepared.starts, prepared.finals, options.batch_size,
                            options.cpu_backend, options.download_output,
                            count_result, run_profile);
                };

                if (options.time_scope == TimeScope::compute) {
                    const auto setup_start = Clock::now();
                    const PreparedBatchQuery prepared = prepare_batch_query(
                            forward_automaton, reverse_automaton, labels, label_count, graph,
                            graph_transposed, graph_size, options.batch_direction);
                    synchronize(options.cpu_backend);
                    setup_ms = milliseconds(setup_start, Clock::now());
                    log_candidates(prepared);

                    for (uint32_t run = 0; run < options.warmup; ++run) {
                        execute(prepared, false, nullptr);
                    }
                    for (uint32_t run = 0; run < options.repeat; ++run) {
                        const BatchRun result = execute(
                                prepared, run + 1 == options.repeat,
                                options.profile_batches && run + 1 == options.repeat
                                        ? &profile : nullptr);
                        timings.push_back(result.milliseconds);
                        if (run + 1 == options.repeat) {
                            actual = result.cardinality;
                        }
                    }
                } else {
                    std::vector<double> setup_timings;
                    setup_timings.reserve(options.repeat);
                    const uint64_t runs =
                            static_cast<uint64_t>(options.warmup) + options.repeat;
                    for (uint64_t run = 0; run < runs; ++run) {
                        const bool measured = run >= options.warmup;
                        synchronize(options.cpu_backend);
                        const auto start = Clock::now();
                        const PreparedBatchQuery prepared = prepare_batch_query(
                                forward_automaton, reverse_automaton, labels, label_count, graph,
                                graph_transposed, graph_size, options.batch_direction);
                        synchronize(options.cpu_backend);
                        const auto setup_end = Clock::now();
                        if (run == options.warmup) {
                            log_candidates(prepared);
                        }
                        const BatchRun result = execute(
                                prepared, true,
                                options.profile_batches && run + 1 == runs
                                        ? &profile : nullptr);
                        synchronize(options.cpu_backend);
                        const auto end = Clock::now();
                        if (measured) {
                            setup_timings.push_back(milliseconds(start, setup_end));
                            timings.push_back(milliseconds(start, end));
                        }
                        if (run + 1 == runs) {
                            actual = result.cardinality;
                        }
                    }
                    setup_ms = percentile(setup_timings, 0.5);
                }

                if (options.profile_batches) {
                    std::cerr << std::fixed << std::setprecision(3)
                              << "batch_profile query=" << query_line
                              << " batches=" << profile.batches
                              << " iterations=" << profile.iterations
                              << " mxm=" << profile.mxm_calls
                              << " scatter=" << profile.scatter_calls
                              << " source_unions=" << profile.source_union_calls
                              << " masks=" << profile.mask_calls
                              << " reachable_add=" << profile.reachable_add_calls
                              << " generated_pairs=" << profile.generated_pairs
                              << " new_pairs=" << profile.new_pairs
                              << " peak_frontier=" << profile.max_frontier_pairs << '\n'
                              << "batch_profile_ms init=" << profile.initialization_ms
                              << " clear=" << profile.clear_ms
                              << " update=" << profile.update_ms
                              << " update_nvals=" << profile.update_nvals_ms
                              << " update_mask=" << profile.update_mask_ms
                              << " update_add=" << profile.update_add_ms
                              << " cleanup=" << profile.cleanup_ms << '\n';
                    for (size_t label = 0; label < profile.label_mxm_calls.size(); ++label) {
                        if (profile.label_mxm_calls[label] == 0) {
                            continue;
                        }
                        std::cerr << "batch_profile_label label=" << label + 1
                                  << " mxm=" << profile.label_mxm_calls[label]
                                  << " scatter=" << profile.label_scatter_calls[label]
                                  << " source_unions=" << profile.label_source_union_calls[label]
                                  << " ms=" << profile.label_ms[label]
                                  << " mxm_ms=" << profile.label_mxm_ms[label]
                                  << " scatter_ms=" << profile.label_scatter_ms[label] << '\n';
                    }
                    for (size_t depth = 0; depth < profile.batches_at_depth.size(); ++depth) {
                        std::cerr << "batch_profile_depth depth=" << depth
                                  << " batches=" << profile.batches_at_depth[depth]
                                  << " new_pairs=" << profile.new_pairs_at_depth[depth]
                                  << '\n';
                    }
                }

                print_benchmark_row(
                        query_line, query, kind, setup_ms,
                        percentile(timings, 0.5), percentile(timings, 0.95),
                        actual, expected_result);
                continue;
            }

            const bool reversed = kind == "any-con";
            const bool fixed_pair = kind == "con-con";
            const bool use_vector_engine = options.vector_engine ||
                    options.auto_engine || fixed_pair;
            const auto query_setup_start = Clock::now();
            std::vector<cuBool_Matrix> automaton;
            std::vector<cuBool_Matrix> automaton_transposed;
            RpqExecutionPlan execution_plan;
            const auto& directed_automaton = reversed ? reverse_automaton : forward_automaton;
            if (use_vector_engine) {
                auto transitions = build_transitions(directed_automaton, labels, label_count);
                execution_plan = build_rpq_execution_plan(
                        transitions, directed_automaton.states_count);
                execution_plan.reversed = reversed;
            } else {
                automaton = build_automaton(query.automaton, labels, label_count);
                automaton_transposed = transpose_matrices(automaton);
            }
            synchronize(options.cpu_backend);
            const auto query_setup_end = Clock::now();

            const std::string& endpoint_name = reversed ? query.target.value : query.source.value;
            const std::vector<cuBool_Index> sources{vertices.at(endpoint_name)};
            const cuBool_Index fixed_target = fixed_pair
                    ? vertices.at(query.target.value) : 0;
            const std::vector<cuBool_Index>& starts =
                    use_vector_engine ? directed_automaton.start_states :
                    (reversed ? query.automaton.final_states : query.automaton.start_states);
            const std::vector<uint32_t>& finals =
                    use_vector_engine ? directed_automaton.final_states :
                    (reversed ? query.automaton.start_states : query.automaton.final_states);

            for (uint32_t run = 0; run < options.warmup; ++run) {
                if (use_vector_engine) {
                    auto answer = regular_path_query_state_vectors_with_plan(
                            graph, sources, execution_plan, starts, graph_transposed);
                    synchronize(options.cpu_backend);
                    free_vectors(answer);
                } else {
                    cuBool_Matrix answer = regular_path_query_with_transposed(
                            graph, sources, automaton, starts, graph_transposed,
                            automaton_transposed, {}, reversed);
                    synchronize(options.cpu_backend);
                    cuBool_Matrix_Free(answer);
                }
            }

            std::vector<double> timings;
            timings.reserve(options.repeat);
            uint64_t actual = 0;
            for (uint32_t run = 0; run < options.repeat; ++run) {
                synchronize(options.cpu_backend);
                const auto start = Clock::now();
                if (use_vector_engine) {
                    auto answer = regular_path_query_state_vectors_with_plan(
                            graph, sources, execution_plan, starts, graph_transposed);
                    synchronize(options.cpu_backend);
                    if (options.download_output) {
                        actual = fixed_pair
                                ? count_fixed_target(
                                          answer, graph_size, finals, fixed_target, true)
                                : count_answers(answer, graph_size, finals, true);
                    }
                    const auto end = Clock::now();
                    timings.push_back(milliseconds(start, end));
                    if (!options.download_output && run + 1 == options.repeat) {
                        actual = fixed_pair
                                ? count_fixed_target(
                                          answer, graph_size, finals, fixed_target, false)
                                : count_answers(answer, graph_size, finals, false);
                    }
                    free_vectors(answer);
                } else {
                    cuBool_Matrix answer = regular_path_query_with_transposed(
                            graph, sources, automaton, starts, graph_transposed,
                            automaton_transposed, {}, reversed);
                    synchronize(options.cpu_backend);
                    if (options.download_output) {
                        actual = count_answers(
                                answer, graph_size, query.automaton.states_count, finals, true);
                    }
                    const auto end = Clock::now();
                    timings.push_back(milliseconds(start, end));
                    if (!options.download_output && run + 1 == options.repeat) {
                        actual = count_answers(
                                answer, graph_size, query.automaton.states_count, finals, false);
                    }
                    cuBool_Matrix_Free(answer);
                }
            }

            print_benchmark_row(
                    query_line, query, kind,
                    milliseconds(query_setup_start, query_setup_end),
                    percentile(timings, 0.5), percentile(timings, 0.95),
                    actual, expected_result);

            free_matrices(automaton_transposed);
            free_matrices(automaton);
        }

        check(cuBool_Finalize(), "cuBool_Finalize");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "rpq_bench: " << error.what() << '\n';
        return 1;
    }
}
