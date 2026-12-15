#include "rpq_parser.hpp"

#include <algorithm>
#include <cctype>
#include <deque>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace {

std::string_view trim(std::string_view value) {
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.front()))) {
        value.remove_prefix(1);
    }
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back()))) {
        value.remove_suffix(1);
    }
    return value;
}

RpqEndpoint parse_endpoint(std::string_view text) {
    text = trim(text);
    if (text.size() >= 2 && text.front() == '<' && text.back() == '>') {
        return {RpqEndpointKind::vertex, std::string(text.substr(1, text.size() - 2))};
    }
    if (text.size() >= 2 && text.front() == '?') {
        return {RpqEndpointKind::variable, std::string(text.substr(1))};
    }
    throw std::runtime_error("invalid RPQ endpoint: " + std::string(text));
}

struct Edge {
    uint32_t    from{};
    uint32_t    to{};
    std::string label; // Empty label means epsilon.
    bool        inverted{};
};

struct Fragment {
    uint32_t start{};
    uint32_t final{};
};

class RegexParser {
public:
    explicit RegexParser(std::string_view input) : m_input(trim(input)) {}

    RpqAutomaton parse() {
        const Fragment expression = parse_alternation();
        skip_spaces();
        if (m_position != m_input.size()) {
            fail("unexpected token");
        }
        return remove_epsilon(expression);
    }

private:
    uint32_t new_state() { return m_states_count++; }

    void skip_spaces() {
        while (m_position < m_input.size() &&
               std::isspace(static_cast<unsigned char>(m_input[m_position]))) {
            ++m_position;
        }
    }

    bool consume(char token) {
        skip_spaces();
        if (m_position < m_input.size() && m_input[m_position] == token) {
            ++m_position;
            return true;
        }
        return false;
    }

    [[noreturn]] void fail(std::string_view message) const {
        throw std::runtime_error(
                std::string(message) + " at offset " + std::to_string(m_position) +
                " in regex: " + std::string(m_input));
    }

    Fragment parse_alternation() {
        Fragment left = parse_concatenation();
        while (consume('|')) {
            Fragment right = parse_concatenation();
            const uint32_t start = new_state();
            const uint32_t final = new_state();
            m_edges.push_back({start, left.start, {}});
            m_edges.push_back({start, right.start, {}});
            m_edges.push_back({left.final, final, {}});
            m_edges.push_back({right.final, final, {}});
            left = {start, final};
        }
        return left;
    }

    Fragment parse_concatenation() {
        Fragment left = parse_repetition();
        while (consume('/')) {
            Fragment right = parse_repetition();
            m_edges.push_back({left.final, right.start, {}});
            left.final = right.final;
        }
        return left;
    }

    Fragment parse_repetition() {
        Fragment value = parse_atom();
        while (true) {
            if (consume('*')) {
                const uint32_t start = new_state();
                const uint32_t final = new_state();
                m_edges.push_back({start, value.start, {}});
                m_edges.push_back({start, final, {}});
                m_edges.push_back({value.final, value.start, {}});
                m_edges.push_back({value.final, final, {}});
                value = {start, final};
            } else if (consume('+')) {
                const uint32_t start = new_state();
                const uint32_t final = new_state();
                m_edges.push_back({start, value.start, {}});
                m_edges.push_back({value.final, value.start, {}});
                m_edges.push_back({value.final, final, {}});
                value = {start, final};
            } else if (consume('?')) {
                const uint32_t start = new_state();
                const uint32_t final = new_state();
                m_edges.push_back({start, value.start, {}});
                m_edges.push_back({start, final, {}});
                m_edges.push_back({value.final, final, {}});
                value = {start, final};
            } else {
                break;
            }
        }
        return value;
    }

    Fragment parse_atom() {
        skip_spaces();
        if (consume('(')) {
            Fragment value = parse_alternation();
            if (!consume(')')) {
                fail("expected ')'");
            }
            return value;
        }

        const bool inverted = consume('^');
        skip_spaces();
        if (m_position >= m_input.size() || m_input[m_position] != '<') {
            fail("expected label or '('");
        }
        const size_t closing = m_input.find('>', m_position + 1);
        if (closing == std::string_view::npos) {
            fail("unterminated label");
        }

        std::string label(m_input.substr(m_position + 1, closing - m_position - 1));
        if (label.empty()) {
            fail("empty label");
        }
        m_position = closing + 1;
        const uint32_t start = new_state();
        const uint32_t final = new_state();
        m_edges.push_back({start, final, std::move(label), inverted});
        return {start, final};
    }

    RpqAutomaton remove_epsilon(Fragment expression) const {
        std::vector<std::vector<uint32_t>> epsilon(m_states_count);
        for (const Edge& edge : m_edges) {
            if (edge.label.empty()) {
                epsilon[edge.from].push_back(edge.to);
            }
        }

        std::vector<std::vector<uint32_t>> closure(m_states_count);
        for (uint32_t state = 0; state < m_states_count; ++state) {
            std::vector<bool> seen(m_states_count, false);
            std::deque<uint32_t> queue{state};
            seen[state] = true;
            while (!queue.empty()) {
                const uint32_t current = queue.front();
                queue.pop_front();
                closure[state].push_back(current);
                for (uint32_t next : epsilon[current]) {
                    if (!seen[next]) {
                        seen[next] = true;
                        queue.push_back(next);
                    }
                }
            }
        }

        std::set<std::tuple<uint32_t, uint32_t, std::string, bool>> transitions;
        for (uint32_t from = 0; from < m_states_count; ++from) {
            for (uint32_t epsilon_state : closure[from]) {
                for (const Edge& edge : m_edges) {
                    if (edge.from != epsilon_state || edge.label.empty()) {
                        continue;
                    }
                    for (uint32_t to : closure[edge.to]) {
                        transitions.emplace(from, to, edge.label, edge.inverted);
                    }
                }
            }
        }

        RpqAutomaton result;
        result.states_count = m_states_count;
        result.start_states = {expression.start};
        for (uint32_t state = 0; state < m_states_count; ++state) {
            if (std::ranges::find(closure[state], expression.final) != closure[state].end()) {
                result.final_states.push_back(state);
            }
        }
        result.transitions.reserve(transitions.size());
        for (const auto& [from, to, label, inverted] : transitions) {
            result.transitions.push_back({from, to, label, inverted});
        }
        return result;
    }

    std::string_view m_input;
    size_t           m_position{};
    uint32_t         m_states_count{};
    std::vector<Edge> m_edges;
};

} // namespace

RpqQuery parse_rpqbench_query(std::string_view line) {
    line = trim(line);
    const size_t comma = line.find(',');
    if (comma == std::string_view::npos) {
        throw std::runtime_error("RPQBench query does not contain ','");
    }

    const std::string variant_text(trim(line.substr(0, comma)));
    size_t parsed_chars = 0;
    const unsigned long variant = std::stoul(variant_text, &parsed_chars);
    if (parsed_chars != variant_text.size()) {
        throw std::runtime_error("invalid query variant: " + variant_text);
    }

    std::string_view body = trim(line.substr(comma + 1));
    const size_t first_space = body.find_first_of(" \t");
    const size_t last_space = body.find_last_of(" \t");
    if (first_space == std::string_view::npos || last_space == first_space) {
        throw std::runtime_error("query must contain source, expression and target");
    }

    RpqQuery result;
    result.variant = static_cast<uint32_t>(variant);
    result.source = parse_endpoint(body.substr(0, first_space));
    result.target = parse_endpoint(body.substr(last_space + 1));
    result.expression = std::string(trim(body.substr(first_space, last_space - first_space)));
    result.automaton = RegexParser(result.expression).parse();
    return result;
}
