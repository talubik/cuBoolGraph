#include <algorithm>
#include <chrono>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <iostream>
#include <limits>
#include <nvToolsExt.h>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include "regular_path_query.hpp"

namespace {

class NvtxRange {
public:
    explicit NvtxRange(const char* name) { nvtxRangePushA(name); }
    explicit NvtxRange(const std::string& name) { nvtxRangePushA(name.c_str()); }
    ~NvtxRange() { nvtxRangePop(); }

    NvtxRange(const NvtxRange&) = delete;
    NvtxRange& operator=(const NvtxRange&) = delete;
};

void check_status(cuBool_Status status, const char* operation) {
    if (status != CUBOOL_STATUS_SUCCESS) {
        throw std::runtime_error(
                std::string(operation) + " failed with cuBool status " +
                std::to_string(static_cast<int>(status)));
    }
}

template <typename F>
class ScopeExit {
public:
    explicit ScopeExit(F callback) : mCallback(std::move(callback)) {}
    ~ScopeExit() noexcept { mCallback(); }
    ScopeExit(const ScopeExit&) = delete;
    ScopeExit& operator=(const ScopeExit&) = delete;

private:
    F mCallback;
};

void free_matrices(const std::vector<cuBool_Matrix>& matrices) noexcept {
    for (cuBool_Matrix matrix : matrices) {
        if (matrix != nullptr) cuBool_Matrix_Free(matrix);
    }
}

void free_vectors(const std::vector<cuBool_Vector>& vectors) noexcept {
    for (cuBool_Vector vector : vectors) {
        if (vector != nullptr) cuBool_Vector_Free(vector);
    }
}

} // namespace

cuBool_Matrix project_rpq_source_batch_answers(
        const std::vector<cuBool_Matrix>& answer,
        const std::vector<cuBool_Index>& source_vertices,
        cuBool_Index graph_size, const std::vector<cuBool_Index>& final_states,
        bool same_vertex) {
    if (source_vertices.empty() || graph_size == 0 ||
        source_vertices.size() > std::numeric_limits<cuBool_Index>::max()) {
        throw std::invalid_argument("invalid RPQ answer dimensions");
    }
    const auto batch_size = static_cast<cuBool_Index>(source_vertices.size());
    for (cuBool_Index source : source_vertices) {
        if (source >= graph_size) throw std::out_of_range("RPQ answer source is out of range");
    }
    for (cuBool_Index state : final_states) {
        cuBool_Index rows = 0, cols = 0;
        auto matrix = answer.at(state);
        check_status(cuBool_Matrix_Nrows(matrix, &rows), "answer nrows");
        check_status(cuBool_Matrix_Ncols(matrix, &cols), "answer ncols");
        if (rows != batch_size || cols != graph_size) {
            throw std::invalid_argument("RPQ answer shape does not match source mapping");
        }
    }
    cuBool_Matrix result = nullptr, scratch = nullptr, mask = nullptr;
    ScopeExit cleanup([&] {
        for (auto matrix : {result, scratch, mask}) {
            if (matrix != nullptr) cuBool_Matrix_Free(matrix);
        }
    });
    check_status(cuBool_Matrix_New(&result, batch_size, graph_size), "create projected batch");
    check_status(cuBool_Matrix_New(&scratch, batch_size, graph_size), "create projection scratch");
    for (cuBool_Index state : final_states) {
        check_status(cuBool_Matrix_EWiseAdd(scratch, result, answer.at(state), CUBOOL_HINT_NO),
                     "union accepting batch states");
        std::swap(result, scratch);
    }
    if (same_vertex) {
        std::vector<cuBool_Index> rows(batch_size);
        for (cuBool_Index i = 0; i < batch_size; ++i) rows[i] = i;
        check_status(cuBool_Matrix_New(&mask, batch_size, graph_size), "create same-vertex mask");
        check_status(cuBool_Matrix_Build(mask, rows.data(), source_vertices.data(), batch_size,
                                       CUBOOL_HINT_NO), "build same-vertex mask");
        check_status(cuBool_Matrix_EWiseMult(scratch, result, mask, CUBOOL_HINT_NO),
                     "project equal RPQ endpoints");
        std::swap(result, scratch);
    }
    return std::exchange(result, nullptr);
}

cuBool_Matrix regular_path_query_with_transposed(
        // vector of sparse graph matrices for each label
        const std::vector<cuBool_Matrix>& graph, const std::vector<cuBool_Index>& source_vertices,
        // vector of sparse automaton matrices for each label
        const std::vector<cuBool_Matrix>& automaton, const std::vector<cuBool_Index>& start_states,
        // transposed matrices for graph and automaton
        const std::vector<cuBool_Matrix>& graph_transposed,
        const std::vector<cuBool_Matrix>& automaton_transposed,

        const std::vector<bool>& inversed_labels_input, bool all_labels_are_inversed) {
    const NvtxRange rpq_range("rpq");
    cuBool_Status status;

    auto inversed_labels = inversed_labels_input;
    inversed_labels.resize(std::max(graph.size(), automaton.size()));

    for (uint32_t i = 0; i < inversed_labels.size(); i++) {
        bool is_inverse = inversed_labels[i];
        is_inverse ^= all_labels_are_inversed;
        inversed_labels[i] = is_inverse;
    }

    cuBool_Index graph_nodes_number     = 0;
    cuBool_Index automaton_nodes_number = 0;

    // get number of graph nodes
    for (auto label_matrix : graph) {
        if (label_matrix != nullptr) {
            check_status(cuBool_Matrix_Nrows(label_matrix, &graph_nodes_number),
                         "graph nrows");
            break;
        }
    }

    // get number of automaton nodes
    for (auto label_matrix : automaton) {
        if (label_matrix != nullptr) {
            check_status(cuBool_Matrix_Nrows(label_matrix, &automaton_nodes_number),
                         "automaton nrows");
            break;
        }
    }

    // this will be answer
    cuBool_Matrix reacheble{};
    cuBool_Matrix frontier{}, symbol_frontier{}, next_frontier{}, result{};
    ScopeExit cleanup([&] {
        for (cuBool_Matrix matrix : {next_frontier, frontier, symbol_frontier,
                                     result, reacheble}) {
            if (matrix != nullptr) cuBool_Matrix_Free(matrix);
        }
    });
    status = cuBool_Matrix_New(&reacheble, automaton_nodes_number, graph_nodes_number);
    check_status(status, "create reachable matrix");

    // allocate neccessary for algorithm matrices
    status = cuBool_Matrix_New(&next_frontier, automaton_nodes_number, graph_nodes_number);
    check_status(status, "create next frontier matrix");
    status = cuBool_Matrix_New(&frontier, automaton_nodes_number, graph_nodes_number);
    check_status(status, "create frontier matrix");
    status = cuBool_Matrix_New(&symbol_frontier, automaton_nodes_number, graph_nodes_number);
    check_status(status, "create symbol frontier matrix");

    // init start values of algorithm matricies
    for (const auto state : start_states) {
        for (const auto vert : source_vertices) {
            if (state >= automaton_nodes_number || vert >= graph_nodes_number) {
                throw std::out_of_range("RPQ start state or vertex is out of range");
            }
            check_status(cuBool_Matrix_SetElement(next_frontier, state, vert),
                         "set next frontier start element");
            check_status(cuBool_Matrix_SetElement(reacheble, state, vert),
                         "set reachable start element");
        }
    }

    cuBool_Index states = source_vertices.size();

    // temporary matrix for write result of cubool functions
    status = cuBool_Matrix_New(&result, automaton_nodes_number, graph_nodes_number);
    check_status(status, "create result matrix");

    const auto label_number = std::min(graph.size(), automaton.size());
    uint32_t iteration = 0;
    while (states > 0) {
        const NvtxRange iteration_range("rpq/iteration/" + std::to_string(iteration));
        std::swap(frontier, next_frontier);

        // clear next_frontier
        status = cuBool_Matrix_Build(next_frontier, nullptr, nullptr, 0, CUBOOL_HINT_NO);
        check_status(status, "clear next frontier matrix");

        for (int i = 0; i < label_number; i++) {
            if (graph[i] == nullptr || automaton[i] == nullptr) {
                continue;
            }

            const NvtxRange label_range("rpq/label/" + std::to_string(i));

            cuBool_Matrix automaton_matrix = all_labels_are_inversed ? automaton[i] : automaton_transposed[i];
            {
                const NvtxRange operation_range("rpq/automaton_mxm");
                status = cuBool_MxM(symbol_frontier, automaton_matrix, frontier, CUBOOL_HINT_NO);
            }
            check_status(status, "automaton MxM");

            // next_frontier += (symbol_frontier * graph[i]) & (!reachible)
            // multiply 2 matrices
            cuBool_Matrix graph_matrix = inversed_labels[i] ? graph_transposed[i] : graph[i];
            {
                const NvtxRange operation_range("rpq/graph_mxm");
                status = cuBool_MxM(
                        next_frontier, symbol_frontier, graph_matrix, CUBOOL_HINT_ACCUMULATE);
            }
            check_status(status, "graph MxM");

            // Keep the accumulated frontier small before processing the next
            // label. Delaying this equivalent mask until after the label loop
            // did not improve the measured large sparse workload.
            {
                const NvtxRange operation_range("rpq/mask");
                status = cuBool_Matrix_EWiseMulInverted(
                        result, next_frontier, reacheble, CUBOOL_HINT_NO);
            }
            check_status(status, "reachable inverted mask");
            std::swap(result, next_frontier);
        }

        {
            const NvtxRange operation_range("rpq/reachable_update");
            status = cuBool_Matrix_EWiseAdd(result, reacheble, next_frontier, CUBOOL_HINT_NO);
        }
        check_status(status, "reachable union");
        std::swap(result, reacheble);

        {
            const NvtxRange operation_range("rpq/nvals");
            check_status(cuBool_Matrix_Nvals(next_frontier, &states),
                         "next frontier cardinality");
        }
        ++iteration;
    }

    return std::exchange(reacheble, nullptr);
}

cuBool_Matrix regular_path_query(
        // vector of sparse graph matrices for each label
        const std::vector<cuBool_Matrix>& graph, const std::vector<cuBool_Index>& source_vertices,
        // vector of sparse automaton matrices for each label
        const std::vector<cuBool_Matrix>& automaton, const std::vector<cuBool_Index>& start_states,
        // work with inverted labels
        const std::vector<bool>& inversed_labels_input, bool all_labels_are_inversed) {
    // transpose graph matrices
    std::vector<cuBool_Matrix> graph_transposed;
    std::vector<cuBool_Matrix> automaton_transposed;
    ScopeExit cleanup([&] {
        free_matrices(graph_transposed);
        free_matrices(automaton_transposed);
    });
    graph_transposed.reserve(graph.size());
    for (uint32_t i = 0; i < graph.size(); i++) {
        graph_transposed.emplace_back();

        auto label_matrix = graph[i];
        if (label_matrix == nullptr) {
            continue;
        }

        cuBool_Index nrows, ncols;
        check_status(cuBool_Matrix_Nrows(label_matrix, &nrows), "graph nrows");
        check_status(cuBool_Matrix_Ncols(label_matrix, &ncols), "graph ncols");

        check_status(cuBool_Matrix_New(&graph_transposed.back(), ncols, nrows),
                     "create transposed graph matrix");
        check_status(cuBool_Matrix_Transpose(graph_transposed.back(), label_matrix,
                                             CUBOOL_HINT_NO), "transpose graph matrix");
    }

    // transpose automaton matrices
    automaton_transposed.reserve(automaton.size());
    for (auto label_matrix : automaton) {
        automaton_transposed.emplace_back();
        if (label_matrix == nullptr) {
            continue;
        }

        cuBool_Index nrows, ncols;
        check_status(cuBool_Matrix_Nrows(label_matrix, &nrows), "automaton nrows");
        check_status(cuBool_Matrix_Ncols(label_matrix, &ncols), "automaton ncols");

        check_status(cuBool_Matrix_New(&automaton_transposed.back(), ncols, nrows),
                     "create transposed automaton matrix");
        check_status(cuBool_Matrix_Transpose(automaton_transposed.back(), label_matrix,
                                             CUBOOL_HINT_NO), "transpose automaton matrix");
    }

    auto result = regular_path_query_with_transposed(
            graph, source_vertices,
            automaton, start_states,
            graph_transposed, automaton_transposed,
            inversed_labels_input, all_labels_are_inversed);

    return result;
}

RpqExecutionPlan build_rpq_execution_plan(
        const std::vector<std::vector<RpqStateTransition>>& transitions_by_label,
        cuBool_Index automaton_states,
        bool reversed) {
    RpqExecutionPlan plan{
            .automaton_states = automaton_states,
            .reversed = reversed,
            .labels = {}};

    auto make_groups = [](std::vector<std::vector<cuBool_Index>>& grouped) {
        std::vector<RpqTransitionGroup> result;
        for (cuBool_Index key = 0; key < grouped.size(); ++key) {
            auto& states = grouped[key];
            if (states.empty()) {
                continue;
            }
            std::sort(states.begin(), states.end());
            states.erase(std::unique(states.begin(), states.end()), states.end());
            result.push_back({key, std::move(states)});
        }
        return result;
    };

    for (size_t graph_label = 0; graph_label < transitions_by_label.size(); ++graph_label) {
        for (bool inverted : {false, true}) {
            std::vector<std::vector<cuBool_Index>> destinations(automaton_states);
            std::vector<std::vector<cuBool_Index>> sources(automaton_states);
            bool has_transitions = false;
            for (const RpqStateTransition& transition :
                 transitions_by_label[graph_label]) {
                if (transition.inverted != inverted) {
                    continue;
                }
                has_transitions = true;
                const cuBool_Index from = reversed ? transition.to : transition.from;
                const cuBool_Index to = reversed ? transition.from : transition.to;
                if (from >= automaton_states || to >= automaton_states) {
                    throw std::out_of_range("RPQ automaton transition is out of range");
                }
                destinations[from].push_back(to);
                sources[to].push_back(from);
            }
            if (!has_transitions) {
                continue;
            }

            plan.labels.push_back({
                    .graph_label = static_cast<cuBool_Index>(graph_label),
                    .inverted = inverted,
                    .by_source = make_groups(destinations),
                    .by_destination = make_groups(sources)});
        }
    }
    return plan;
}

std::vector<cuBool_Vector> regular_path_query_state_vectors_with_plan(
        const std::vector<cuBool_Matrix>& graph,
        const std::vector<cuBool_Index>& source_vertices,
        const RpqExecutionPlan& plan,
        const std::vector<cuBool_Index>& start_states,
        const std::vector<cuBool_Matrix>& graph_transposed,
        const std::vector<bool>& inversed_labels_input) {
    const NvtxRange rpq_range("rpq_vectors");
    const cuBool_Index automaton_states = plan.automaton_states;

    cuBool_Index graph_nodes_number = 0;
    for (const auto& matrices : {&graph, &graph_transposed}) {
        for (cuBool_Matrix matrix : *matrices) {
            if (matrix != nullptr) {
                check_status(cuBool_Matrix_Nrows(matrix, &graph_nodes_number),
                             "graph nrows");
                break;
            }
        }
        if (graph_nodes_number != 0) {
            break;
        }
    }
    if (graph_nodes_number == 0) {
        throw std::invalid_argument("RPQ graph must contain a matrix");
    }

    std::vector<bool> inversed_labels = inversed_labels_input;
    inversed_labels.resize(graph.size());

    std::vector<cuBool_Vector> reachable(automaton_states, nullptr);
    std::vector<cuBool_Vector> frontier(automaton_states, nullptr);
    std::vector<cuBool_Vector> next_frontier(automaton_states, nullptr);
    cuBool_Vector product = nullptr;
    cuBool_Vector scratch = nullptr;
    ScopeExit cleanup([&] {
        free_vectors(reachable);
        free_vectors(frontier);
        free_vectors(next_frontier);
        if (product != nullptr) cuBool_Vector_Free(product);
        if (scratch != nullptr) cuBool_Vector_Free(scratch);
    });
    auto new_vectors = [graph_nodes_number](std::vector<cuBool_Vector>& vectors) {
        for (cuBool_Vector& vector : vectors) {
            check_status(cuBool_Vector_New(&vector, graph_nodes_number),
                         "create state vector");
        }
    };

    new_vectors(reachable);
    new_vectors(frontier);
    new_vectors(next_frontier);
    std::vector<bool> frontier_active(automaton_states, false);
    std::vector<bool> next_active(automaton_states, false);
    std::vector<bool> reachable_active(automaton_states, false);
    std::vector<bool> destination_active(automaton_states, false);
    std::vector<cuBool_Index> active_destinations;
    active_destinations.reserve(automaton_states);
    cuBool_Status status = cuBool_Vector_New(&product, graph_nodes_number);
    check_status(status, "create product vector");
    status = cuBool_Vector_New(&scratch, graph_nodes_number);
    check_status(status, "create scratch vector");

    for (cuBool_Index state : start_states) {
        if (state >= automaton_states) {
            throw std::out_of_range("RPQ start state is out of range");
        }
        next_active[state] = !source_vertices.empty();
        reachable_active[state] = !source_vertices.empty();
        for (cuBool_Index vertex : source_vertices) {
            if (vertex >= graph_nodes_number) {
                throw std::out_of_range("RPQ source vertex is out of range");
            }
            check_status(cuBool_Vector_SetElement(next_frontier[state], vertex),
                         "set next frontier start element");
            check_status(cuBool_Vector_SetElement(reachable[state], vertex),
                         "set reachable start element");
        }
    }

    cuBool_Index active = start_states.empty() || source_vertices.empty() ? 0 : 1;
    uint32_t iteration = 0;
    while (active > 0) {
        const NvtxRange iteration_range("rpq_vectors/iteration/" + std::to_string(iteration));
        frontier.swap(next_frontier);
        frontier_active.swap(next_active);
        std::fill(next_active.begin(), next_active.end(), false);
        for (cuBool_Vector vector : next_frontier) {
            status = cuBool_Vector_Build(vector, nullptr, 0, CUBOOL_HINT_NO);
            check_status(status, "clear next frontier vector");
        }

        for (const RpqLabelExecutionPlan& label_plan : plan.labels) {
            const size_t graph_label = label_plan.graph_label;
            if (graph_label >= graph.size()) {
                throw std::out_of_range("RPQ graph label is out of range");
            }
            if (label_plan.by_source.empty()) {
                continue;
            }
            const NvtxRange label_range(
                    "rpq_vectors/label/" + std::to_string(graph_label));
            const bool use_transpose = inversed_labels[graph_label] !=
                    label_plan.inverted != plan.reversed;
            cuBool_Matrix graph_matrix = use_transpose
                    ? graph_transposed.at(graph_label)
                    : graph[graph_label];
            if (graph_matrix == nullptr) {
                continue;
            }
            std::fill(destination_active.begin(), destination_active.end(), false);
            active_destinations.clear();

            size_t source_count = 0;
            for (const RpqTransitionGroup& group : label_plan.by_source) {
                source_count += frontier_active[group.key] ? 1 : 0;
            }

            for (const RpqTransitionGroup& group : label_plan.by_destination) {
                const bool is_active = std::any_of(
                        group.states.begin(), group.states.end(),
                        [&frontier_active](cuBool_Index source) {
                            return frontier_active[source];
                        });
                if (is_active) {
                    destination_active[group.key] = true;
                    active_destinations.push_back(group.key);
                }
            }
            const size_t destination_count = active_destinations.size();
            if (source_count == 0) {
                continue;
            }

            if (source_count <= destination_count) {
                // (f_q G_l) is shared by all transitions with the same source q.
                for (const RpqTransitionGroup& group : label_plan.by_source) {
                    if (!frontier_active[group.key]) {
                        continue;
                    }
                    {
                        const NvtxRange operation_range("rpq_vectors/vxm");
                        status = cuBool_VxM(
                                product, frontier[group.key], graph_matrix, CUBOOL_HINT_NO);
                    }
                    check_status(status, "frontier VxM");
                    for (cuBool_Index destination : group.states) {
                        status = cuBool_Vector_EWiseAdd(
                                scratch, next_frontier[destination], product, CUBOOL_HINT_NO);
                        check_status(status, "scatter frontier vector");
                        std::swap(scratch, next_frontier[destination]);
                    }
                }
            }
            else {
                // Distributivity: OR_q(f_q G_l) = (OR_q f_q) G_l for one target.
                for (const RpqTransitionGroup& group : label_plan.by_destination) {
                    if (!destination_active[group.key]) {
                        continue;
                    }
                    status = cuBool_Vector_Build(product, nullptr, 0, CUBOOL_HINT_NO);
                    check_status(status, "clear merged frontier vector");
                    for (cuBool_Index source : group.states) {
                        if (!frontier_active[source]) {
                            continue;
                        }
                        status = cuBool_Vector_EWiseAdd(
                                scratch, product, frontier[source], CUBOOL_HINT_NO);
                        check_status(status, "merge source frontier vectors");
                        std::swap(scratch, product);
                    }
                    {
                        const NvtxRange operation_range("rpq_vectors/vxm");
                        status = cuBool_VxM(scratch, product, graph_matrix, CUBOOL_HINT_NO);
                    }
                    check_status(status, "merged frontier VxM");
                    std::swap(scratch, product);
                    status = cuBool_Vector_EWiseAdd(
                            scratch, next_frontier[group.key], product, CUBOOL_HINT_NO);
                    check_status(status, "scatter merged frontier vector");
                    std::swap(scratch, next_frontier[group.key]);
                }
            }

            for (cuBool_Index state : active_destinations) {
                if (!reachable_active[state]) {
                    continue;
                }
                const NvtxRange operation_range("rpq_vectors/mask");
                status = cuBool_Vector_EWiseMulInverted(
                        scratch, next_frontier[state], reachable[state], CUBOOL_HINT_NO);
                check_status(status, "frontier inverted mask");
                std::swap(scratch, next_frontier[state]);
            }
        }

        active = 0;
        for (cuBool_Index state = 0; state < automaton_states; ++state) {
            cuBool_Index state_active = 0;
            status = cuBool_Vector_Nvals(next_frontier[state], &state_active);
            check_status(status, "next frontier vector cardinality");
            next_active[state] = state_active > 0;
            active += state_active;

            if (state_active == 0) {
                continue;
            }
            status = cuBool_Vector_EWiseAdd(
                    scratch, reachable[state], next_frontier[state], CUBOOL_HINT_NO);
            check_status(status, "reachable vector union");
            std::swap(scratch, reachable[state]);
            reachable_active[state] = true;
        }
        ++iteration;
    }

    return std::exchange(reachable, {});
}

std::vector<cuBool_Vector> regular_path_query_state_vectors_with_transposed(
        const std::vector<cuBool_Matrix>& graph,
        const std::vector<cuBool_Index>& source_vertices,
        const std::vector<std::vector<RpqStateTransition>>& transitions_by_label,
        cuBool_Index automaton_states,
        const std::vector<cuBool_Index>& start_states,
        const std::vector<cuBool_Matrix>& graph_transposed,
        const std::vector<bool>& inversed_labels,
        bool all_labels_are_inversed) {
    const RpqExecutionPlan plan = build_rpq_execution_plan(
            transitions_by_label, automaton_states, all_labels_are_inversed);
    return regular_path_query_state_vectors_with_plan(
            graph, source_vertices, plan, start_states, graph_transposed, inversed_labels);
}


std::vector<cuBool_Matrix> regular_path_query_source_batch_with_plan(
        const std::vector<cuBool_Matrix>& graph,
        const std::vector<cuBool_Index>& source_vertices,
        const RpqExecutionPlan& plan,
        const std::vector<cuBool_Index>& start_states,
        const std::vector<cuBool_Matrix>& graph_transposed,
        const std::vector<bool>& inversed_labels_input,
        RpqBatchProfile* profile) {
    const NvtxRange rpq_range("rpq_batches");
    using ProfileClock = std::chrono::steady_clock;
    const auto profile_start = ProfileClock::now();
    auto profile_sync = [&]() {
        if (profile != nullptr && profile->synchronize_gpu) {
            const cudaError_t error = cudaDeviceSynchronize();
            if (error != cudaSuccess) {
                throw std::runtime_error(
                        std::string("batch profile CUDA synchronization failed: ") +
                        cudaGetErrorString(error));
            }
        }
    };
    auto profile_ms = [](ProfileClock::time_point start) {
        return std::chrono::duration<double, std::milli>(
                ProfileClock::now() - start).count();
    };
    if (profile != nullptr) {
        ++profile->batches;
        profile->label_mxm_calls.resize(graph.size(), 0);
        profile->label_scatter_calls.resize(graph.size(), 0);
        profile->label_source_union_calls.resize(graph.size(), 0);
        profile->label_ms.resize(graph.size(), 0.0);
        profile->label_mxm_ms.resize(graph.size(), 0.0);
        profile->label_scatter_ms.resize(graph.size(), 0.0);
    }
    if (source_vertices.empty()) {
        throw std::invalid_argument("RPQ source batch must not be empty");
    }

    cuBool_Index graph_size = 0;
    for (const auto& matrices : {&graph, &graph_transposed}) {
        for (cuBool_Matrix matrix : *matrices) {
            if (matrix != nullptr) {
                check_status(cuBool_Matrix_Nrows(matrix, &graph_size), "graph nrows");
                break;
            }
        }
        if (graph_size != 0) {
            break;
        }
    }
    if (graph_size == 0) {
        throw std::invalid_argument("RPQ graph must contain a matrix");
    }
    const cuBool_Index batch_size = static_cast<cuBool_Index>(source_vertices.size());
    const cuBool_Index states_count = plan.automaton_states;

    std::vector<cuBool_Matrix> reachable(states_count, nullptr);
    std::vector<cuBool_Matrix> frontier(states_count, nullptr);
    std::vector<cuBool_Matrix> next_frontier(states_count, nullptr);
    cuBool_Matrix product = nullptr;
    cuBool_Matrix scratch = nullptr;
    cuBool_Matrix source_union_a = nullptr;
    cuBool_Matrix source_union_b = nullptr;
    ScopeExit cleanup([&] {
        free_matrices(reachable);
        free_matrices(frontier);
        free_matrices(next_frontier);
        for (cuBool_Matrix matrix : {product, scratch, source_union_a, source_union_b}) {
            if (matrix != nullptr) cuBool_Matrix_Free(matrix);
        }
    });
    auto new_matrices = [batch_size, graph_size](std::vector<cuBool_Matrix>& matrices) {
        for (cuBool_Matrix& matrix : matrices) {
            check_status(cuBool_Matrix_New(&matrix, batch_size, graph_size),
                         "create state matrix");
        }
    };

    new_matrices(reachable);
    new_matrices(frontier);
    new_matrices(next_frontier);
    cuBool_Status status = cuBool_Matrix_New(&product, batch_size, graph_size);
    check_status(status, "create product matrix");
    status = cuBool_Matrix_New(&scratch, batch_size, graph_size);
    check_status(status, "create scratch matrix");

    std::vector<cuBool_Index> rows(batch_size);
    for (cuBool_Index row = 0; row < batch_size; ++row) {
        rows[row] = row;
        if (source_vertices[row] >= graph_size) {
            throw std::out_of_range("RPQ source vertex is out of range");
        }
    }
    for (cuBool_Index state : start_states) {
        if (state >= states_count) {
            throw std::out_of_range("RPQ start state is out of range");
        }
        status = cuBool_Matrix_Build(
                next_frontier[state], rows.data(), source_vertices.data(),
                batch_size, CUBOOL_HINT_NO);
        check_status(status, "build next frontier start matrix");
        status = cuBool_Matrix_Build(
                reachable[state], rows.data(), source_vertices.data(),
                batch_size, CUBOOL_HINT_NO);
        check_status(status, "build reachable start matrix");
    }

    std::vector<bool> inverted = inversed_labels_input;
    inverted.resize(graph.size(), false);

    std::vector<bool> frontier_active(states_count, false);
    std::vector<bool> next_active(states_count, false);
    std::vector<bool> reachable_active(states_count, false);
    for (cuBool_Index state : start_states) {
        next_active[state] = true;
        reachable_active[state] = true;
    }

    uint64_t active = start_states.empty() ? 0 : batch_size;
    std::vector<bool> coalesce_label(plan.labels.size(), false);
    for (size_t plan_index = 0; plan_index < plan.labels.size(); ++plan_index) {
        const auto& label_plan = plan.labels[plan_index];
        coalesce_label[plan_index] = std::all_of(
                label_plan.by_source.begin(), label_plan.by_source.end(),
                [](const RpqTransitionGroup& group) {
                    return group.states.size() == 1;
                }) && std::any_of(
                label_plan.by_destination.begin(), label_plan.by_destination.end(),
                [](const RpqTransitionGroup& group) {
                    return group.states.size() > 1;
                });
    }
    if (profile != nullptr) {
        profile_sync();
        profile->initialization_ms += profile_ms(profile_start);
    }
    size_t depth = 0;
    while (active > 0) {
        if (profile != nullptr) {
            ++profile->iterations;
            if (profile->batches_at_depth.size() <= depth) {
                profile->batches_at_depth.resize(depth + 1, 0);
                profile->new_pairs_at_depth.resize(depth + 1, 0);
            }
            ++profile->batches_at_depth[depth];
        }
        const auto clear_start = ProfileClock::now();
        frontier.swap(next_frontier);
        frontier_active.swap(next_active);
        std::fill(next_active.begin(), next_active.end(), false);
        for (cuBool_Matrix matrix : next_frontier) {
            status = cuBool_Matrix_Build(matrix, nullptr, nullptr, 0, CUBOOL_HINT_NO);
            check_status(status, "clear next frontier matrix");
        }

        if (profile != nullptr) {
            profile_sync();
            profile->clear_ms += profile_ms(clear_start);
        }

        for (size_t plan_index = 0; plan_index < plan.labels.size(); ++plan_index) {
            const RpqLabelExecutionPlan& label_plan = plan.labels[plan_index];
            const size_t graph_label = label_plan.graph_label;
            if (graph_label >= graph.size()) {
                throw std::out_of_range("RPQ graph label is out of range");
            }
            const bool use_transpose = inverted[graph_label] !=
                    label_plan.inverted != plan.reversed;
            const cuBool_Matrix graph_matrix = use_transpose
                    ? graph_transposed.at(graph_label)
                    : graph[graph_label];
            if (graph_matrix == nullptr) {
                continue;
            }
            const auto label_start = ProfileClock::now();
            auto multiply_and_scatter = [&](cuBool_Matrix left,
                                            const std::vector<cuBool_Index>& destinations) {
                const auto mxm_start = ProfileClock::now();
                status = cuBool_MxM(
                        product, left, graph_matrix,
                        CUBOOL_HINT_NO);
                check_status(status, "batch graph MxM");
                if (profile != nullptr) {
                    profile_sync();
                    profile->label_mxm_ms[graph_label] += profile_ms(mxm_start);
                    ++profile->mxm_calls;
                    ++profile->label_mxm_calls[graph_label];
                }
                const auto scatter_start = ProfileClock::now();
                for (cuBool_Index destination : destinations) {
                    status = cuBool_Matrix_EWiseAdd(
                            scratch, next_frontier[destination], product, CUBOOL_HINT_NO);
                    check_status(status, "scatter batch product");
                    std::swap(scratch, next_frontier[destination]);
                    if (profile != nullptr) {
                        ++profile->scatter_calls;
                        ++profile->label_scatter_calls[graph_label];
                    }
                }
                if (profile != nullptr) {
                    profile_sync();
                    profile->label_scatter_ms[graph_label] += profile_ms(scatter_start);
                }
            };

            if (coalesce_label[plan_index]) {
                // (F1 | F2) * G = (F1 * G) | (F2 * G) over the Boolean semiring.
                // All source groups have one destination, so no product is
                // recomputed for another automaton state.
                for (const RpqTransitionGroup& group :
                     label_plan.by_destination) {
                    cuBool_Matrix merged = nullptr;
                    for (cuBool_Index source : group.states) {
                        if (!frontier_active[source]) {
                            continue;
                        }
                        if (merged == nullptr) {
                            merged = frontier[source];
                            continue;
                        }
                        if (source_union_a == nullptr) {
                            status = cuBool_Matrix_New(
                                    &source_union_a, batch_size, graph_size);
                            check_status(status, "create source union matrix");
                            status = cuBool_Matrix_New(
                                    &source_union_b, batch_size, graph_size);
                            check_status(status, "create source union scratch matrix");
                        }
                        cuBool_Matrix target = merged == source_union_a
                                ? source_union_b : source_union_a;
                        status = cuBool_Matrix_EWiseAdd(
                                target, merged, frontier[source], CUBOOL_HINT_NO);
                        check_status(status, "merge batch source frontiers");
                        merged = target;
                        if (profile != nullptr) {
                            ++profile->source_union_calls;
                            ++profile->label_source_union_calls[graph_label];
                        }
                    }
                    if (merged != nullptr) {
                        multiply_and_scatter(merged, {group.key});
                    }
                }
            } else {
                for (const RpqTransitionGroup& group :
                     label_plan.by_source) {
                    if (frontier_active[group.key]) {
                        multiply_and_scatter(frontier[group.key], group.states);
                    }
                }
            }
            if (profile != nullptr) {
                profile_sync();
                profile->label_ms[graph_label] += profile_ms(label_start);
            }
        }

        const auto update_start = ProfileClock::now();
        active = 0;
        for (cuBool_Index state = 0; state < states_count; ++state) {
            cuBool_Index count = 0;
            const auto nvals_start = profile != nullptr
                    ? ProfileClock::now() : ProfileClock::time_point{};
            status = cuBool_Matrix_Nvals(next_frontier[state], &count);
            check_status(status, "batch frontier cardinality");
            if (profile != nullptr) {
                profile_sync();
                profile->update_nvals_ms += profile_ms(nvals_start);
            }
            if (count == 0) {
                continue;
            }
            if (profile != nullptr) {
                profile->generated_pairs += count;
            }
            if (reachable_active[state]) {
                const auto mask_start = profile != nullptr
                        ? ProfileClock::now() : ProfileClock::time_point{};
                status = cuBool_Matrix_EWiseMulInverted(
                        scratch, next_frontier[state], reachable[state], CUBOOL_HINT_NO);
                check_status(status, "batch frontier inverted mask");
                std::swap(scratch, next_frontier[state]);
                if (profile != nullptr) {
                    profile_sync();
                    profile->update_mask_ms += profile_ms(mask_start);
                    ++profile->mask_calls;
                }
                const auto filtered_nvals_start = profile != nullptr
                        ? ProfileClock::now() : ProfileClock::time_point{};
                status = cuBool_Matrix_Nvals(next_frontier[state], &count);
                check_status(status, "masked batch frontier cardinality");
                if (profile != nullptr) {
                    profile_sync();
                    profile->update_nvals_ms += profile_ms(filtered_nvals_start);
                }
                if (count == 0) {
                    continue;
                }
            }
            const auto add_start = profile != nullptr
                    ? ProfileClock::now() : ProfileClock::time_point{};
            status = cuBool_Matrix_EWiseAdd(
                    scratch, reachable[state], next_frontier[state], CUBOOL_HINT_NO);
            check_status(status, "batch reachable union");
            std::swap(scratch, reachable[state]);
            if (profile != nullptr) {
                profile_sync();
                profile->update_add_ms += profile_ms(add_start);
                ++profile->reachable_add_calls;
            }
            reachable_active[state] = true;
            next_active[state] = true;
            active += count;
        }
        if (profile != nullptr) {
            profile_sync();
            profile->update_ms += profile_ms(update_start);
            profile->new_pairs += active;
            profile->new_pairs_at_depth[depth] += active;
            profile->max_frontier_pairs =
                    std::max(profile->max_frontier_pairs, active);
        }
        ++depth;
    }

    const auto cleanup_start = ProfileClock::now();
    free_matrices(frontier);
    frontier.clear();
    free_matrices(next_frontier);
    next_frontier.clear();
    for (cuBool_Matrix matrix : {product, scratch, source_union_a, source_union_b}) {
        if (matrix != nullptr) cuBool_Matrix_Free(matrix);
    }
    product = scratch = source_union_a = source_union_b = nullptr;
    if (profile != nullptr) {
        profile_sync();
        profile->cleanup_ms += profile_ms(cleanup_start);
    }
    return std::exchange(reachable, {});
}
