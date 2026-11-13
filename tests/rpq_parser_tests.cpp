#include <gtest/gtest.h>

#include <set>
#include <string>
#include <vector>

#include "rpq_parser.hpp"

namespace {

bool accepts(const RpqAutomaton& automaton, const std::vector<std::string>& word) {
    std::set<uint32_t> current(automaton.start_states.begin(), automaton.start_states.end());
    for (const std::string& label : word) {
        std::set<uint32_t> next;
        for (const auto& transition : automaton.transitions) {
            if (current.contains(transition.from) && transition.label == label) {
                next.insert(transition.to);
            }
        }
        current = std::move(next);
    }
    for (uint32_t final_state : automaton.final_states) {
        if (current.contains(final_state)) {
            return true;
        }
    }
    return false;
}

} // namespace

TEST(RpqParser, ParsesRpqBenchMetadata) {
    const RpqQuery query = parse_rpqbench_query(
            "2,<Article20> <references>/<cite>/<creator> ?obj");

    EXPECT_EQ(query.variant, 2);
    EXPECT_EQ(query.source.kind, RpqEndpointKind::vertex);
    EXPECT_EQ(query.source.value, "Article20");
    EXPECT_EQ(query.target.kind, RpqEndpointKind::variable);
    EXPECT_EQ(query.target.value, "obj");
    EXPECT_EQ(query.expression, "<references>/<cite>/<creator>");
}

TEST(RpqParser, CompilesConcatenationAndAlternation) {
    const auto automaton = parse_rpqbench_query(
            "1,?sub (<a>/<b>)|(<c>) ?obj").automaton;

    EXPECT_TRUE(accepts(automaton, {"a", "b"}));
    EXPECT_TRUE(accepts(automaton, {"c"}));
    EXPECT_FALSE(accepts(automaton, {}));
    EXPECT_FALSE(accepts(automaton, {"a"}));
    EXPECT_FALSE(accepts(automaton, {"a", "c"}));
}

TEST(RpqParser, CompilesKleeneStarAndPlus) {
    const auto star = parse_rpqbench_query("1,?sub (<a>)* ?obj").automaton;
    const auto plus = parse_rpqbench_query("1,?sub (<a>)+ ?obj").automaton;

    EXPECT_TRUE(accepts(star, {}));
    EXPECT_TRUE(accepts(star, {"a", "a"}));
    EXPECT_FALSE(accepts(star, {"b"}));
    EXPECT_FALSE(accepts(plus, {}));
    EXPECT_TRUE(accepts(plus, {"a"}));
    EXPECT_TRUE(accepts(plus, {"a", "a"}));
}

TEST(RpqParser, RejectsMalformedInput) {
    EXPECT_THROW(parse_rpqbench_query("?sub <a> ?obj"), std::runtime_error);
    EXPECT_THROW(parse_rpqbench_query("1,?sub (<a> ?obj"), std::runtime_error);
    EXPECT_THROW(parse_rpqbench_query("1,?sub <> ?obj"), std::runtime_error);
}
