#include "algorithms.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <queue>
#include <stdexcept>

std::vector<int> bfs_cpu(const CSRGraph& graph, int source) {
    const int n = graph.num_vertices;
    if (source < 0 || source >= n) throw std::runtime_error("BFS source is out of range.");
    std::vector<int> distance(n, -1);
    std::queue<int> q;
    distance[source] = 0;
    q.push(source);

    while (!q.empty()) {
        const int u = q.front();
        q.pop();
        for (int e = graph.row_offsets[u]; e < graph.row_offsets[u + 1]; ++e) {
            const int v = graph.col_indices[e];
            if (distance[v] == -1) {
                distance[v] = distance[u] + 1;
                q.push(v);
            }
        }
    }
    return distance;
}

std::vector<double> pagerank_cpu(const Graph& graph, int iterations,
                                 double damping, double tolerance) {
    const int n = graph.outgoing.num_vertices;
    if (n == 0) return {};
    if (iterations < 1 || damping <= 0.0 || damping >= 1.0 || tolerance < 0.0)
        throw std::runtime_error("Invalid PageRank parameters.");

    std::vector<double> rank(n, 1.0 / n), next(n, 0.0);
    for (int it = 0; it < iterations; ++it) {
        double dangling_mass = 0.0;
        for (int u = 0; u < n; ++u)
            if (graph.outgoing.row_offsets[u] == graph.outgoing.row_offsets[u + 1])
                dangling_mass += rank[u];

        const double base = (1.0 - damping) / n + damping * dangling_mass / n;
        double max_delta = 0.0;
        for (int v = 0; v < n; ++v) {
            double incoming_sum = 0.0;
            for (int e = graph.incoming.row_offsets[v];
                 e < graph.incoming.row_offsets[v + 1]; ++e) {
                const int u = graph.incoming.col_indices[e];
                const int degree = graph.outgoing.row_offsets[u + 1] -
                                   graph.outgoing.row_offsets[u];
                if (degree > 0) incoming_sum += rank[u] / degree;
            }
            next[v] = base + damping * incoming_sum;
            max_delta = std::max(max_delta, std::abs(next[v] - rank[v]));
        }
        rank.swap(next);
        if (max_delta <= tolerance) break;
    }
    return rank;
}

void print_bfs_summary(const std::vector<int>& distances) {
    int reached = 0, max_distance = 0;
    for (int d : distances) if (d >= 0) {
        ++reached;
        max_distance = std::max(max_distance, d);
    }
    std::cout << "Reached vertices: " << reached << "/" << distances.size()
              << "\nMaximum BFS level: " << max_distance << "\n";
}

void print_pagerank_summary(const std::vector<double>& ranks) {
    double sum = 0.0;
    for (double x : ranks) sum += x;
    std::cout << "Rank sum: " << sum << "\nTop vertices (up to 10):\n";
    std::vector<int> ids(ranks.size());
    for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int>(i);
    const std::size_t k = std::min<std::size_t>(10, ids.size());
    std::partial_sort(ids.begin(), ids.begin() + k, ids.end(),
        [&](int a, int b) { return ranks[a] > ranks[b]; });
    for (std::size_t i = 0; i < k; ++i)
        std::cout << "  " << ids[i] << ": " << ranks[ids[i]] << "\n";
}
