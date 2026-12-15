#include <gtest/gtest.h>
#include "rpq_parser.hpp"
#include "regular_path_query.hpp"
#include <algorithm>
#include <set>
#include <tuple>

namespace {
using Symbol = std::pair<std::string, bool>;
bool accepts(const RpqAutomaton& a, const std::vector<Symbol>& word) {
    std::set<uint32_t> current(a.start_states.begin(), a.start_states.end());
    for (const auto& symbol : word) {
        std::set<uint32_t> next;
        for (const auto& edge : a.transitions) {
            if (current.contains(edge.from) && symbol == Symbol{edge.label, edge.inverted})
                next.insert(edge.to);
        }
        current = std::move(next);
    }
    return std::any_of(a.final_states.begin(), a.final_states.end(),
                       [&](auto state) { return current.contains(state); });
}
}

TEST(RpqAutomaton, PreservesLanguagesInBothDirections) {
    const std::vector<std::string> expressions{
        "(<a>/<a>)/(<a>)+", "((<a>|^<a>)?/<b>)*", "(<a>/<b>)|(<a>/^<a>)",
        "(<a>)*|(<b>)+", "(^<a>)+/(<b>)?"};
    const std::vector<Symbol> alphabet{{"a", false}, {"a", true}, {"b", false}};
    for (const auto& expression : expressions) {
        SCOPED_TRACE(expression);
        auto original = parse_rpqbench_query("1,?s " + expression + " ?t").automaton;
        for (bool reverse : {false, true}) {
            auto input = reverse ? reverse_rpq_automaton(original) : original;
            auto optimized = minimize_rpq_automaton(input);
            ASSERT_FALSE(optimized.fallback);
            std::vector<std::vector<Symbol>> words{{}};
            for (size_t length = 0; length <= 6; ++length) {
                std::vector<std::vector<Symbol>> next;
                for (auto word : words) {
                    EXPECT_EQ(accepts(input, word), accepts(optimized.automaton, word));
                    if (reverse) {
                        const std::vector<Symbol> reversed_word(word.rbegin(), word.rend());
                        EXPECT_EQ(accepts(input, word), accepts(original, reversed_word));
                    }
                    if (length < 6) for (const auto& symbol : alphabet) {
                        auto extended = word;
                        extended.push_back(symbol);
                        next.push_back(std::move(extended));
                    }
                }
                words = std::move(next);
            }
        }
    }
}

TEST(RpqAutomaton, MinimizesUnaryQueryAndFallsBackAtLimits) {
    const auto input = parse_rpqbench_query(
            "1,?s (<a>/<a>)/(<a>)+ ?t").automaton;
    for (auto a : {input, reverse_rpq_automaton(input)}) {
        auto result = minimize_rpq_automaton(a);
        ASSERT_FALSE(result.fallback);
        EXPECT_EQ(result.automaton.states_count, 4);
        EXPECT_EQ(result.automaton.transitions.size(), 4);
        auto limited = minimize_rpq_automaton(a, 2);
        EXPECT_TRUE(limited.fallback);
        EXPECT_EQ(limited.automaton.states_count, a.states_count);
        EXPECT_EQ(limited.automaton.transitions.size(), a.transitions.size());
        EXPECT_TRUE(minimize_rpq_automaton(a, 4096, 1).fallback);
    }
    RpqAutomaton empty{2, {0}, {1}, {{0, 0, "a", false}}};
    auto result = minimize_rpq_automaton(empty);
    EXPECT_EQ(result.automaton.states_count, 1);
    EXPECT_TRUE(result.automaton.final_states.empty());
    EXPECT_TRUE(result.automaton.transitions.empty());
    RpqAutomaton epsilon{1, {0}, {0}, {}};
    EXPECT_TRUE(accepts(minimize_rpq_automaton(epsilon).automaton, {}));
}

class RpqAutomatonPairs : public testing::TestWithParam<bool> {};
TEST_P(RpqAutomatonPairs, MatchesProductGraphOracle) {
    const bool gpu = GetParam();
    ASSERT_EQ(cuBool_Initialize(gpu ? CUBOOL_HINT_NO : CUBOOL_HINT_CPU_BACKEND),
              CUBOOL_STATUS_SUCCESS);
    struct Session { ~Session() { cuBool_Finalize(); } } session;
    cuBool_DeviceCaps caps{};
    ASSERT_EQ(cuBool_GetDeviceCaps(&caps), CUBOOL_STATUS_SUCCESS);
    if (gpu && !caps.cudaSupported) GTEST_SKIP() << "CUDA backend unavailable";
    using Edge = std::tuple<uint32_t, uint32_t, uint32_t>;
    const std::vector<Edge> edges{{0,0,1},{0,1,2},{0,2,2},{0,2,3},
                                  {1,1,0},{1,3,1},{1,0,3}};
    std::vector<cuBool_Matrix> graph(2), transposed(2);
    struct Matrices {
        std::vector<cuBool_Matrix>& a; std::vector<cuBool_Matrix>& b;
        ~Matrices() { for (auto m : a) if (m) cuBool_Matrix_Free(m);
                      for (auto m : b) if (m) cuBool_Matrix_Free(m); }
    } matrices{graph, transposed};
    for (uint32_t label = 0; label < 2; ++label) {
        ASSERT_EQ(cuBool_Matrix_New(&graph[label], 4, 4), CUBOOL_STATUS_SUCCESS);
        ASSERT_EQ(cuBool_Matrix_New(&transposed[label], 4, 4), CUBOOL_STATUS_SUCCESS);
        std::vector<cuBool_Index> rows, cols;
        for (auto [l, from, to] : edges) if (l == label) { rows.push_back(from); cols.push_back(to); }
        ASSERT_EQ(cuBool_Matrix_Build(graph[label], rows.data(), cols.data(), rows.size(), CUBOOL_HINT_NO),
                  CUBOOL_STATUS_SUCCESS);
        ASSERT_EQ(cuBool_Matrix_Transpose(transposed[label], graph[label], CUBOOL_HINT_NO),
                  CUBOOL_STATUS_SUCCESS);
    }
    for (const std::string expression : {"(<a>/<a>)/(<a>)+", "((<a>|^<a>)?/<b>)*",
                                         "(^<a>)+/(<b>)?"}) {
        SCOPED_TRACE(expression);
        auto original = parse_rpqbench_query("1,?s " + expression + " ?t").automaton;
        std::set<std::pair<uint32_t,uint32_t>> expected;
        for (uint32_t root = 0; root < 4; ++root) {
            std::set<std::pair<uint32_t,uint32_t>> seen;
            std::vector<std::pair<uint32_t,uint32_t>> queue;
            for (auto state : original.start_states) {
                seen.insert({state, root}); queue.push_back({state, root});
            }
            for (size_t i = 0; i < queue.size(); ++i) {
                auto [state, vertex] = queue[i];
                if (std::find(original.final_states.begin(), original.final_states.end(), state)
                        != original.final_states.end()) expected.insert({root, vertex});
                for (const auto& transition : original.transitions) if (transition.from == state) {
                    for (auto [label, from, to] : edges) {
                        if (transition.inverted) std::swap(from, to);
                        if (transition.label == (label == 0 ? "a" : "b") && from == vertex &&
                            seen.insert({transition.to, to}).second) queue.push_back({transition.to, to});
                    }
                }
            }
        }
        for (bool reverse : {false, true}) for (bool minimize : {false, true}) {
            auto a = reverse ? reverse_rpq_automaton(original) : original;
            if (minimize) a = minimize_rpq_automaton(a).automaton;
            std::vector<std::vector<RpqStateTransition>> transitions(2);
            for (const auto& edge : a.transitions)
                transitions[edge.label == "a" ? 0 : 1].push_back({edge.from, edge.to, edge.inverted});
            auto plan = build_rpq_execution_plan(transitions, a.states_count);
            plan.reversed = reverse;
            auto answer = regular_path_query_source_batch_with_plan(
                    graph, {0,1,2,3}, plan, a.start_states, transposed);
            std::set<std::pair<uint32_t,uint32_t>> actual;
            for (auto state : a.final_states) {
                cuBool_Index count = 0;
                EXPECT_EQ(cuBool_Matrix_Nvals(answer[state], &count), CUBOOL_STATUS_SUCCESS);
                std::vector<cuBool_Index> rows(count), cols(count);
                if (count) EXPECT_EQ(cuBool_Matrix_ExtractPairs(
                        answer[state], rows.data(), cols.data(), &count), CUBOOL_STATUS_SUCCESS);
                for (uint32_t i = 0; i < count; ++i)
                    actual.insert(reverse ? std::pair{cols[i],rows[i]} : std::pair{rows[i],cols[i]});
            }
            EXPECT_EQ(actual, expected);
            for (auto m : answer) cuBool_Matrix_Free(m);
        }
    }
}
INSTANTIATE_TEST_SUITE_P(Backends, RpqAutomatonPairs, testing::Values(false, true));
