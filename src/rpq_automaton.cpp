#include "rpq_parser.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

RpqAutomaton reverse_rpq_automaton(const RpqAutomaton& input) {
    RpqAutomaton result = input;
    std::swap(result.start_states, result.final_states);
    for (auto& edge : result.transitions) std::swap(edge.from, edge.to);
    return result;
}

RpqAutomatonOptimization minimize_rpq_automaton(
        const RpqAutomaton& input, uint32_t max_states, uint32_t max_transitions) {
    auto fallback = [&](const char* reason) {
        return RpqAutomatonOptimization{input, true, reason};
    };
    if (max_states == 0) return fallback("DFA state limit");
    using Symbol = std::pair<std::string, bool>;
    std::map<Symbol, uint32_t> symbols;
    auto validate = [&](uint32_t state) {
        if (state >= input.states_count) throw std::invalid_argument("invalid NFA state");
    };
    for (auto state : input.start_states) validate(state);
    for (auto state : input.final_states) validate(state);
    for (const auto& edge : input.transitions) {
        validate(edge.from);
        validate(edge.to);
        symbols.emplace(Symbol{edge.label, edge.inverted}, 0);
    }
    std::vector<Symbol> alphabet;
    for (auto& [symbol, index] : symbols) {
        index = static_cast<uint32_t>(alphabet.size());
        alphabet.push_back(symbol);
    }
    constexpr uint32_t missing = std::numeric_limits<uint32_t>::max();
    constexpr size_t max_cells = 1024 * 1024;
    constexpr size_t max_work = 16 * 1024 * 1024;
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> outgoing(input.states_count);
    for (const auto& edge : input.transitions) {
        outgoing[edge.from].push_back({symbols.at({edge.label, edge.inverted}), edge.to});
    }
    std::vector<bool> nfa_final(input.states_count, false);
    for (auto state : input.final_states) nfa_final[state] = true;
    std::vector<uint32_t> start = input.start_states;
    std::sort(start.begin(), start.end());
    start.erase(std::unique(start.begin(), start.end()), start.end());
    std::map<std::vector<uint32_t>, uint32_t> ids{{start, 0}};
    std::vector<std::vector<uint32_t>> subsets{start};
    std::vector<std::vector<uint32_t>> table;
    std::vector<bool> final;
    size_t transition_count = 0, work = 0, subset_entries = start.size();
    for (size_t state = 0; state < subsets.size(); ++state) {
        if ((state + 1) * (alphabet.size() + 1) > max_cells)
            return fallback("DFA table limit");
        std::map<uint32_t, std::vector<uint32_t>> targets;
        bool accepting = false;
        for (auto nfa_state : subsets[state]) {
            accepting = accepting || nfa_final[nfa_state];
            for (auto [symbol, to] : outgoing[nfa_state]) {
                if (++work > max_work) return fallback("DFA construction work limit");
                targets[symbol].push_back(to);
            }
        }
        final.push_back(accepting);
        std::vector<uint32_t> row(alphabet.size(), missing);
        for (auto& [symbol, target] : targets) {
            if (++transition_count > max_transitions) return fallback("DFA transition limit");
            std::sort(target.begin(), target.end());
            target.erase(std::unique(target.begin(), target.end()), target.end());
            auto found = ids.find(target);
            if (found == ids.end()) {
                if (subsets.size() >= max_states) return fallback("DFA state limit");
                subset_entries += target.size();
                if (subset_entries > max_cells) return fallback("DFA subset storage limit");
                const auto next = static_cast<uint32_t>(subsets.size());
                found = ids.emplace(target, next).first;
                subsets.push_back(target);
            }
            row[symbol] = found->second;
        }
        table.push_back(std::move(row));
    }

    // Complete the DFA with a rejecting sink for partition refinement.
    const uint32_t sink = static_cast<uint32_t>(table.size());
    for (auto& row : table) for (auto& to : row) if (to == missing) to = sink;
    table.emplace_back(alphabet.size(), sink);
    final.push_back(false);
    std::vector<uint32_t> groups(final.size());
    for (size_t i = 0; i < final.size(); ++i) groups[i] = final[i] ? 1 : 0;
    for (;;) {
        std::map<std::vector<uint32_t>, uint32_t> signatures;
        std::vector<uint32_t> next(groups.size());
        for (size_t state = 0; state < table.size(); ++state) {
            std::vector<uint32_t> signature{groups[state]};
            for (auto to : table[state]) {
                if (++work > max_work) return fallback("DFA minimization work limit");
                signature.push_back(groups[to]);
            }
            auto [entry, inserted] = signatures.emplace(
                    std::move(signature), static_cast<uint32_t>(signatures.size()));
            next[state] = entry->second;
        }
        if (next == groups) break;
        groups = std::move(next);
    }

    // Drop the sink-equivalent class, except when the whole language is empty.
    if (groups[0] == groups[sink]) {
        return {{1, {0}, {}, {}}, false, {}};
    }
    std::map<uint32_t, uint32_t> compact;
    std::vector<uint32_t> representatives;
    for (uint32_t state = 0; state < sink; ++state) {
        if (groups[state] == groups[sink]) continue;
        auto [entry, inserted] = compact.emplace(
                groups[state], static_cast<uint32_t>(compact.size()));
        if (inserted) representatives.push_back(state);
    }
    RpqAutomaton result;
    result.states_count = static_cast<uint32_t>(compact.size());
    result.start_states = {compact.at(groups[0])};
    for (uint32_t state : representatives) {
        const uint32_t from = compact.at(groups[state]);
        if (final[state]) result.final_states.push_back(from);
        for (size_t symbol = 0; symbol < alphabet.size(); ++symbol) {
            const auto to_group = groups[table[state][symbol]];
            if (to_group == groups[sink]) continue;
            result.transitions.push_back({from, compact.at(to_group),
                                          alphabet[symbol].first, alphabet[symbol].second});
        }
    }
    return {std::move(result), false, {}};
}
