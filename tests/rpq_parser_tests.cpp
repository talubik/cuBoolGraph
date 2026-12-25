#include <gtest/gtest.h>

#include <algorithm>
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

TEST(RpqParser, RecognizesRepeatedEndpointVariablesWithoutChangingExpression) {
    const auto same = parse_rpqbench_query("117,?x1 <a>/<a> ?x1");
    EXPECT_TRUE(same.requires_equal_endpoints());
    EXPECT_EQ(same.source.value, "x1");
    EXPECT_EQ(same.target.value, "x1");
    EXPECT_EQ(same.expression, "<a>/<a>");
    EXPECT_FALSE(parse_rpqbench_query("1,?x1 <a> ?x2").requires_equal_endpoints());
    EXPECT_FALSE(parse_rpqbench_query("1,<x1> <a> ?x1").requires_equal_endpoints());
    EXPECT_FALSE(parse_rpqbench_query("1,?x1 <a> <x1>").requires_equal_endpoints());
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

TEST(RpqParser, CompilesOptionalPath) {
    const auto optional = parse_rpqbench_query("1,?sub (<a>)? ?obj").automaton;

    EXPECT_TRUE(accepts(optional, {}));
    EXPECT_TRUE(accepts(optional, {"a"}));
    EXPECT_FALSE(accepts(optional, {"a", "a"}));
    EXPECT_FALSE(accepts(optional, {"b"}));
}

TEST(RpqParser, ComposesOptionalPathAndAlternation) {
    const auto concatenated =
            parse_rpqbench_query("1,?sub (<a>)?/<b> ?obj").automaton;
    const auto alternation =
            parse_rpqbench_query("1,?sub ((<a>|<b>))? ?obj").automaton;

    EXPECT_TRUE(accepts(concatenated, {"b"}));
    EXPECT_TRUE(accepts(concatenated, {"a", "b"}));
    EXPECT_FALSE(accepts(concatenated, {"a"}));
    EXPECT_FALSE(accepts(concatenated, {"a", "a", "b"}));

    EXPECT_TRUE(accepts(alternation, {}));
    EXPECT_TRUE(accepts(alternation, {"a"}));
    EXPECT_TRUE(accepts(alternation, {"b"}));
    EXPECT_FALSE(accepts(alternation, {"a", "b"}));
}

TEST(RpqParser, ParsesWikidataOptionalChain) {
    const auto automaton = parse_rpqbench_query(
            "3,<Q111> (((<P31>/(<P279>)?)/(<P279>)?)/(<P279>)?) ?x1")
                                   .automaton;

    EXPECT_TRUE(accepts(automaton, {"P31"}));
    EXPECT_TRUE(accepts(automaton, {"P31", "P279", "P279", "P279"}));
    EXPECT_FALSE(accepts(automaton, {}));
    EXPECT_FALSE(accepts(automaton, {"P31", "P279", "P279", "P279", "P279"}));
}

TEST(RpqParser, PreservesInverseDirectionThroughEpsilonRemoval) {
    const auto automaton =
            parse_rpqbench_query("1,?sub (^<a>)/(<a>)? ?obj").automaton;

    const bool has_inverse = std::any_of(
            automaton.transitions.begin(), automaton.transitions.end(),
            [](const RpqAutomatonTransition& transition) {
                return transition.label == "a" && transition.inverted;
            });
    const bool has_forward = std::any_of(
            automaton.transitions.begin(), automaton.transitions.end(),
            [](const RpqAutomatonTransition& transition) {
                return transition.label == "a" && !transition.inverted;
            });
    EXPECT_TRUE(has_inverse);
    EXPECT_TRUE(has_forward);
}

TEST(RpqParser, RejectsMalformedInput) {
    EXPECT_THROW(parse_rpqbench_query("?sub <a> ?obj"), std::runtime_error);
    EXPECT_THROW(parse_rpqbench_query("1,?sub (<a> ?obj"), std::runtime_error);
    EXPECT_THROW(parse_rpqbench_query("1,?sub <> ?obj"), std::runtime_error);
}
