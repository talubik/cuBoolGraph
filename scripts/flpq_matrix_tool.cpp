// Streaming base conversion and exact (not checksum-only) external pair comparison.
// Build: c++ -O3 -std=c++17 scripts/flpq_matrix_tool.cpp -o build/flpq_matrix_tool
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct Input {
    FILE* file;
    char buffer[1 << 20];
    size_t position = 0, length = 0;
    explicit Input(const char* path) : file(std::fopen(path, "rb")) {
        if (!file) throw std::runtime_error(std::string("cannot open ") + path);
    }
    ~Input() { std::fclose(file); }
    int get() {
        if (position == length) {
            length = std::fread(buffer, 1, sizeof buffer, file); position = 0;
            if (!length) {
                if (std::ferror(file)) throw std::runtime_error("read failed");
                return EOF;
            }
        }
        return static_cast<unsigned char>(buffer[position++]);
    }
    bool number(uint64_t& value) {
        int c;
        do { c = get(); } while (c != EOF && c <= ' ');
        if (c == EOF) return false;
        value = 0;
        do {
            if (c < '0' || c > '9' || value > (UINT64_MAX - (c - '0')) / 10)
                throw std::runtime_error("invalid unsigned integer");
            value = value * 10 + c - '0'; c = get();
        } while (c != EOF && c > ' ');
        return true;
    }
    uint64_t required() {
        uint64_t v;
        if (!number(v)) throw std::runtime_error("truncated pair data");
        return v;
    }
};

struct Header { uint64_t domain, count; };
Header header(Input& in) {
    char line[4096];
    if (!std::fgets(line, sizeof line, in.file) ||
        std::string(line).find("%%MatrixMarket matrix coordinate pattern general") != 0)
        throw std::runtime_error("unsupported matrix header");
    while (std::fgets(line, sizeof line, in.file)) {
        if (line[0] == '%' || line[0] == '\n' || line[0] == '\r') continue;
        unsigned long long rows, cols, count;
        if (std::sscanf(line, "%llu %llu %llu", &rows, &cols, &count) != 3 ||
            rows != cols || !rows || rows > UINT32_MAX)
            throw std::runtime_error("invalid matrix dimensions");
        return {rows, count};
    }
    throw std::runtime_error("missing matrix dimensions");
}

uint64_t pair(Input& in, uint64_t domain, uint64_t first) {
    auto second = in.required();
    if (first >= domain || second >= domain) throw std::runtime_error("coordinate outside domain");
    return (first << 32) | second;
}

void convert(const char* source, const char* destination) {
    Input in(source); auto h = header(in);
    FILE* out = std::fopen(destination, "wbx"); // never overwrite an existing conversion
    if (!out) throw std::runtime_error("cannot create new output matrix");
    try {
        if (std::fprintf(out, "%%%%MatrixMarket matrix coordinate pattern general\n%llu %llu %llu\n",
                (unsigned long long)h.domain, (unsigned long long)h.domain,
                (unsigned long long)h.count) < 0) throw std::runtime_error("write failed");
        std::string block; block.reserve(1 << 20);
        auto flush = [&] {
            if (std::fwrite(block.data(), 1, block.size(), out) != block.size())
                throw std::runtime_error("write failed");
            block.clear();
        };
        for (uint64_t i = 0; i < h.count; ++i) {
            const auto first = in.required(); auto p = pair(in, h.domain, first);
            char text[64]; auto a = std::to_chars(text, text + 20, (p >> 32) + 1);
            *a.ptr++ = ' '; auto b = std::to_chars(a.ptr, text + 60, (p & UINT32_MAX) + 1);
            *b.ptr++ = '\n'; block.append(text, b.ptr);
            if (block.size() >= (1 << 20)) flush();
        }
        uint64_t extra;
        if (in.number(extra)) throw std::runtime_error("matrix has trailing coordinates");
        flush();
    } catch (...) { std::fclose(out); throw; }
    if (std::fclose(out)) throw std::runtime_error("close failed");
}

void compare(const char* reference, const char* answer) {
    Input ref(reference); auto h = header(ref);
    std::vector<uint64_t> expected; expected.reserve(h.count);
    for (uint64_t i = 0; i < h.count; ++i) {
        auto first = ref.required(); expected.push_back(pair(ref, h.domain, first));
    }
    uint64_t extra;
    if (ref.number(extra)) throw std::runtime_error("reference has trailing coordinates");
    Input tsv(answer); char line[4096];
    if (!std::fgets(line, sizeof line, tsv.file) || std::string(line) != "source\ttarget\n")
        throw std::runtime_error("unexpected TSV header");
    std::vector<uint64_t> actual; actual.reserve(h.count);
    uint64_t first;
    while (tsv.number(first)) actual.push_back(pair(tsv, h.domain, first));
    auto deduplicate = [](auto& v) {
        if (!std::is_sorted(v.begin(), v.end())) std::sort(v.begin(), v.end());
        auto end = std::unique(v.begin(), v.end());
        uint64_t duplicates = v.end() - end; v.erase(end, v.end()); return duplicates;
    };
    const uint64_t rows = actual.size();
    const auto ref_dups = deduplicate(expected), duplicates = deduplicate(actual);
    uint64_t missing = 0, surplus = 0; size_t i = 0, j = 0;
    while (i < expected.size() || j < actual.size()) {
        if (j == actual.size() || (i < expected.size() && expected[i] < actual[j])) { ++missing; ++i; }
        else if (i == expected.size() || actual[j] < expected[i]) { ++surplus; ++j; }
        else { ++i; ++j; }
    }
    bool equal = !missing && !surplus && !duplicates && !ref_dups;
    std::cout << "{\"domain\":" << h.domain << ",\"expected\":" << expected.size()
              << ",\"rows\":" << rows << ",\"unique\":" << actual.size()
              << ",\"reference_duplicates\":" << ref_dups << ",\"duplicates\":" << duplicates
              << ",\"missing\":" << missing << ",\"extra\":" << surplus
              << ",\"exact_match\":" << (equal ? "true" : "false") << "}\n";
}

int main(int argc, char** argv) {
    try {
        if (argc != 4) throw std::runtime_error("usage: flpq_matrix_tool convert|compare INPUT OUTPUT");
        if (!std::strcmp(argv[1], "convert")) convert(argv[2], argv[3]);
        else if (!std::strcmp(argv[1], "compare")) compare(argv[2], argv[3]);
        else throw std::runtime_error("unknown operation");
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
