#include "graph.h"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

static CSRGraph build_csr(int n, std::vector<std::pair<int,int>> edges) {
    CSRGraph g;
    g.num_vertices = n;
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

    g.row_offsets.assign(static_cast<std::size_t>(n) + 1, 0);
    for (const auto& e : edges) {
        if (e.first < 0 || e.second < 0 || e.first >= n || e.second >= n)
            throw std::runtime_error("Edge endpoint is outside the declared vertex range.");
        ++g.row_offsets[static_cast<std::size_t>(e.first) + 1];
    }
    for (int i = 0; i < n; ++i)
        g.row_offsets[i + 1] += g.row_offsets[i];

    g.col_indices.resize(edges.size());
    std::vector<int> cursor = g.row_offsets;
    for (const auto& e : edges)
        g.col_indices[cursor[e.first]++] = e.second;

    g.num_edges = edges.size();
    return g;
}

Graph load_graph(const std::string& path, int declared_vertices) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Could not open graph file: " + path);

    std::vector<std::pair<int,int>> edges;
    int max_vertex = -1;
    std::string line;
    while (std::getline(input, line)) {
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#') continue;
        std::istringstream row(line);
        int u, v;
        if (!(row >> u >> v))
            throw std::runtime_error("Invalid edge-list line: " + line);
        if (u < 0 || v < 0) throw std::runtime_error("Vertex IDs must be non-negative.");
        edges.emplace_back(u, v);
        max_vertex = std::max(max_vertex, std::max(u, v));
    }
    const int n = std::max(declared_vertices, max_vertex + 1);
    if (n < 0) throw std::runtime_error("Invalid vertex count.");

    Graph result;
    result.outgoing = build_csr(n, edges);
    std::vector<std::pair<int,int>> reversed;
    reversed.reserve(edges.size());
    for (const auto& e : edges) reversed.emplace_back(e.second, e.first);
    result.incoming = build_csr(n, std::move(reversed));
    return result;
}
