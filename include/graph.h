#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct CSRGraph {
    int num_vertices = 0;
    std::uint64_t num_edges = 0;
    std::vector<int> row_offsets;
    std::vector<int> col_indices;
};

struct Graph {
    CSRGraph outgoing;
    CSRGraph incoming;
};

Graph load_graph(const std::string& path, int declared_vertices = 0);
