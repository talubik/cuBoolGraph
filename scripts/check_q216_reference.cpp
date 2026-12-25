// Independent reference for ?s P1050/(P31/P279*)* TARGET.
// No cuBool, CUDA, RPQ parser or DFA minimization. Matrix Market is one-based.
// Build: c++ -std=c++17 -O2 scripts/check_q216_reference.cpp -o /tmp/check-q216
// Run: /tmp/check-q216 GRAPH_DIR Q194101 > reference.tsv 2> reference.log
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using Index = uint32_t;
std::string unquote(std::string value) {
    if (value.size() > 1 && value.front() == '<' && value.back() == '>')
        return value.substr(1, value.size() - 2);
    return value;
}
std::ifstream open(const fs::path& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open " + path.string());
    return input;
}
struct Shape { Index n; uint64_t edges; };
Shape header(std::ifstream& input) {
    while (input.peek() == '%') {
        std::string line;
        std::getline(input, line);
    }
    uint64_t rows, cols, edges;
    if (!(input >> rows >> cols >> edges) || !rows || rows != cols ||
        rows > std::numeric_limits<Index>::max() ||
        edges > std::numeric_limits<Index>::max())
        throw std::runtime_error("unsupported matrix shape");
    std::string rest;
    std::getline(input, rest);
    return {static_cast<Index>(rows), edges};
}
// Consume one complete coordinate line, accepting optional pattern values.
std::pair<Index, Index> coordinate(std::ifstream& input, Index n) {
    uint64_t a, b;
    if (!(input >> a >> b) || !a || !b || a > n || b > n)
        throw std::runtime_error("invalid/truncated matrix coordinate");
    input.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    return {static_cast<Index>(a - 1), static_cast<Index>(b - 1)};
}
struct Incoming {
    Index n;
    std::vector<Index> offsets, sources;
    explicit Incoming(const fs::path& path) {
        auto input = open(path);
        const auto shape = header(input);
        n = shape.n;
        offsets.resize(static_cast<size_t>(n) + 1);
        for (uint64_t i = 0; i < shape.edges; ++i) {
            auto [from, to] = coordinate(input, n);
            (void)from;
            ++offsets[static_cast<size_t>(to) + 1];
        }
        for (size_t i = 1; i < offsets.size(); ++i) offsets[i] += offsets[i - 1];
        sources.resize(shape.edges);
        auto cursor = offsets;
        input = open(path);
        const auto second = header(input);
        if (second.n != n || second.edges != shape.edges)
            throw std::runtime_error("matrix changed while reading");
        for (uint64_t i = 0; i < shape.edges; ++i) {
            auto [from, to] = coordinate(input, n);
            sources[cursor[to]++] = from;
        }
        std::cerr << "loaded=" << path << " vertices=" << n
                  << " edges=" << shape.edges << '\n';
    }
    template<class Function> void each(Index to, Function visit) const {
        for (uint64_t i = offsets[to]; i < offsets[static_cast<size_t>(to) + 1]; ++i)
            visit(sources[i]);
    }
};

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("usage: check-q216 GRAPH_DIR TARGET_NAME");
        const fs::path graph = argv[1];
        auto matrix = [&](const std::string& label) {
            auto input = open(graph / "edges.txt");
            std::string name;
            uint64_t id;
            while (input >> name >> id)
                if (unquote(name) == label) return graph / (std::to_string(id) + ".txt");
            throw std::runtime_error("missing label " + label);
        };
        Index target = 0;
        bool found = false;
        {
            auto input = open(graph / "vertices.txt");
            std::string name;
            uint64_t id;
            while (input >> name >> id) if (unquote(name) == unquote(argv[2])) {
                if (!id || id > std::numeric_limits<Index>::max())
                    throw std::runtime_error("invalid one-based vertex ID");
                target = static_cast<Index>(id - 1);
                found = true;
                break;
            }
        }
        if (!found) throw std::runtime_error("target absent from vertices.txt");
        Incoming a(matrix("P1050")), c(matrix("P31")), b(matrix("P279"));
        if (a.n != b.n || a.n != c.n || target >= a.n)
            throw std::runtime_error("inconsistent vertex domains");
        // Reverse suffix (P279^-* / P31^-)*. Boundary state 0 accepts;
        // state 1 has consumed P279^- but still needs a P31^- edge.
        std::vector<uint8_t> boundary(a.n), inside(a.n), answer(a.n);
        std::vector<std::pair<Index, bool>> queue;
        boundary[target] = 1;
        queue.emplace_back(target, false);
        uint64_t suffix_count = 0, count = 0;
        for (size_t i = 0; i < queue.size(); ++i) {
            auto [node, intermediate] = queue[i];
            if (!intermediate) {
                ++suffix_count;
                a.each(node, [&](Index source) {
                    if (!answer[source]) { answer[source] = 1; ++count; }
                });
            }
            b.each(node, [&](Index source) {
                if (!inside[source]) { inside[source] = 1; queue.emplace_back(source, true); }
            });
            c.each(node, [&](Index source) {
                if (!boundary[source]) { boundary[source] = 1; queue.emplace_back(source, false); }
            });
        }
        std::cerr << "suffix_vertices=" << suffix_count << " actual=" << count << '\n';
        std::cout << "vertex_id\tvertex\n";
        auto input = open(graph / "vertices.txt");
        std::string name;
        uint64_t id, named = 0;
        while (input >> name >> id) if (id && id <= a.n && answer[id - 1]) {
            std::cout << id - 1 << '\t' << name << '\n';
            ++named;
        }
        if (named != count) throw std::runtime_error("answer contains unnamed or multiply named vertices");
    } catch (const std::exception& error) {
        std::cerr << "check-q216: " << error.what() << '\n';
        return 1;
    }
}
