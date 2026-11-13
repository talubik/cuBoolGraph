#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

enum class RpqEndpointKind {
    variable,
    vertex,
};

struct RpqEndpoint {
    RpqEndpointKind kind{RpqEndpointKind::variable};
    std::string     value;
};

struct RpqAutomatonTransition {
    uint32_t    from{};
    uint32_t    to{};
    std::string label;
};

// Epsilon-free NFA. A transition (u, label, v) becomes an entry (u, v)
// in the Boolean adjacency matrix for that label.
struct RpqAutomaton {
    uint32_t                            states_count{};
    std::vector<uint32_t>               start_states;
    std::vector<uint32_t>               final_states;
    std::vector<RpqAutomatonTransition> transitions;
};

struct RpqQuery {
    uint32_t    variant{};
    RpqEndpoint source;
    RpqEndpoint target;
    std::string expression;
    RpqAutomaton automaton;
};

// Parses one RPQBench query, including '/', '|', parentheses, '*' and '+'.
// Vertex and label names are returned without angle brackets.
RpqQuery parse_rpqbench_query(std::string_view line);
