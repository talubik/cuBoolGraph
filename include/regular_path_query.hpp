#include <vector>
#include <utility>

#include <cubool/cubool.h>

cuBool_Matrix regular_path_query_with_transposed(
        // vector of sparse graph matrices for each label
        const std::vector<cuBool_Matrix>& graph, const std::vector<cuBool_Index>& source_vertices,
        // vector of sparse automaton matrices for each label
        const std::vector<cuBool_Matrix>& automaton, const std::vector<cuBool_Index>& start_states,
        // transposed matrices for graph and automaton
        const std::vector<cuBool_Matrix>& graph_transposed,
        const std::vector<cuBool_Matrix>& automaton_transposed,

        const std::vector<bool>& inversed_labels = {}, bool all_labels_are_inversed = false);

cuBool_Matrix regular_path_query(
        // vector of sparse graph matrices for each label
        const std::vector<cuBool_Matrix>& graph, const std::vector<cuBool_Index>& source_vertices,
        // vector of sparse automaton matrices for each label
        const std::vector<cuBool_Matrix>& automaton, const std::vector<cuBool_Index>& start_states,

        const std::vector<bool>& inversed_labels = {}, bool all_labels_are_inversed = false);

struct RpqStateTransition {
    cuBool_Index from{};
    cuBool_Index to{};
    bool inverted{};
};

struct RpqTransitionGroup {
    cuBool_Index key{};
    std::vector<cuBool_Index> states;
};

struct RpqLabelExecutionPlan {
    cuBool_Index graph_label{};
    bool inverted{};
    std::vector<RpqTransitionGroup> by_source;
    std::vector<RpqTransitionGroup> by_destination;
};

struct RpqExecutionPlan {
    cuBool_Index automaton_states{};
    bool reversed{};
    std::vector<RpqLabelExecutionPlan> labels;
};

RpqExecutionPlan build_rpq_execution_plan(
        const std::vector<std::vector<RpqStateTransition>>& transitions_by_label,
        cuBool_Index automaton_states,
        bool reversed = false);

std::vector<cuBool_Vector> regular_path_query_state_vectors_with_plan(
        const std::vector<cuBool_Matrix>& graph,
        const std::vector<cuBool_Index>& source_vertices,
        const RpqExecutionPlan& plan,
        const std::vector<cuBool_Index>& start_states,
        const std::vector<cuBool_Matrix>& graph_transposed,
        const std::vector<bool>& inversed_labels = {});

struct RpqBatchProfile {
    bool synchronize_gpu{};
    uint64_t batches{};
    uint64_t iterations{};
    uint64_t mxm_calls{};
    uint64_t scatter_calls{};
    uint64_t source_union_calls{};
    uint64_t mask_calls{};
    uint64_t reachable_add_calls{};
    uint64_t generated_pairs{};
    uint64_t new_pairs{};
    uint64_t max_frontier_pairs{};
    double initialization_ms{};
    double clear_ms{};
    double update_ms{};
    double update_nvals_ms{};
    double update_mask_ms{};
    double update_add_ms{};
    double cleanup_ms{};
    std::vector<uint64_t> label_mxm_calls;
    std::vector<uint64_t> label_scatter_calls;
    std::vector<uint64_t> label_source_union_calls;
    std::vector<double> label_ms;
    std::vector<double> label_mxm_ms;
    std::vector<double> label_scatter_ms;
    std::vector<uint64_t> batches_at_depth;
    std::vector<uint64_t> new_pairs_at_depth;
};

// All-pairs RPQ for one source batch. Row i belongs to source_vertices[i];
// columns are graph vertices. The caller owns the returned matrices.
std::vector<cuBool_Matrix> regular_path_query_source_batch_with_plan(
        const std::vector<cuBool_Matrix>& graph,
        const std::vector<cuBool_Index>& source_vertices,
        const RpqExecutionPlan& plan,
        const std::vector<cuBool_Index>& start_states,
        const std::vector<cuBool_Matrix>& graph_transposed,
        const std::vector<bool>& inversed_labels = {},
        RpqBatchProfile* profile = nullptr);

// Union accepting states into a batch x graph matrix. If same_vertex is set,
// retain only (row i, column source_vertices[i]), NOT the local matrix diagonal.
// Apply only to final answers, never to traversal frontiers. Valid for either
// traversal orientation; source=target is symmetric. Caller owns the result.
cuBool_Matrix project_rpq_source_batch_answers(
        const std::vector<cuBool_Matrix>& answer,
        const std::vector<cuBool_Index>& source_vertices,
        cuBool_Index graph_size,
        const std::vector<cuBool_Index>& final_states,
        bool same_vertex = false);


// State-partitioned formulation: one sparse graph-vertex vector per automaton state.
// The caller owns every vector in the returned array and must free it with
// cuBool_Vector_Free.
std::vector<cuBool_Vector> regular_path_query_state_vectors_with_transposed(
        const std::vector<cuBool_Matrix>& graph,
        const std::vector<cuBool_Index>& source_vertices,
        const std::vector<std::vector<RpqStateTransition>>& transitions_by_label,
        cuBool_Index automaton_states,
        const std::vector<cuBool_Index>& start_states,
        const std::vector<cuBool_Matrix>& graph_transposed,
        const std::vector<bool>& inversed_labels = {},
        bool all_labels_are_inversed = false);
