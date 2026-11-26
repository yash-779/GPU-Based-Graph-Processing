#include "algorithms.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) \
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err__)); \
} while (0)

template <typename T>
static T* device_copy(const std::vector<T>& src) {
    T* ptr = nullptr;
    if (!src.empty()) {
        CUDA_CHECK(cudaMalloc(&ptr, src.size() * sizeof(T)));
        CUDA_CHECK(cudaMemcpy(ptr, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    return ptr;
}

__global__ void bfs_level_kernel(int n, const int* row, const int* col,
                                 const int* frontier, int* next_frontier,
                                 int* visited, int* distance, int level,
                                 int* changed) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n || !frontier[u]) return;
    for (int e = row[u]; e < row[u + 1]; ++e) {
        const int v = col[e];
        if (atomicCAS(&visited[v], 0, 1) == 0) {
            distance[v] = level + 1;
            next_frontier[v] = 1;
            atomicExch(changed, 1);
        }
    }
}

std::vector<int> bfs_gpu(const CSRGraph& graph, int source) {
    const int n = graph.num_vertices;
    if (source < 0 || source >= n) throw std::runtime_error("BFS source is out of range.");
    if (n == 0) return {};

    int *d_row = nullptr, *d_col = nullptr, *d_frontier = nullptr;
    int *d_next = nullptr, *d_visited = nullptr, *d_dist = nullptr, *d_changed = nullptr;
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    std::vector<int> zero(n, 0), distance(n, -1);
    std::vector<int> visited(n, 0), frontier(n, 0);
    visited[source] = 1;
    frontier[source] = 1;
    distance[source] = 0;

    try {
        d_row = device_copy(graph.row_offsets);
        d_col = device_copy(graph.col_indices);
        d_frontier = device_copy(frontier);
        d_next = device_copy(zero);
        d_visited = device_copy(visited);
        d_dist = device_copy(distance);
        CUDA_CHECK(cudaMalloc(&d_changed, sizeof(int)));

        int level = 0;
        while (true) {
            int changed = 0;
            CUDA_CHECK(cudaMemcpy(d_changed, &changed, sizeof(int), cudaMemcpyHostToDevice));
            bfs_level_kernel<<<blocks, threads>>>(n, d_row, d_col, d_frontier,
                d_next, d_visited, d_dist, level, d_changed);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(&changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost));
            if (!changed) break;

            std::swap(d_frontier, d_next);
            CUDA_CHECK(cudaMemset(d_next, 0, static_cast<std::size_t>(n) * sizeof(int)));
            ++level;
        }
        CUDA_CHECK(cudaMemcpy(distance.data(), d_dist,
                              static_cast<std::size_t>(n) * sizeof(int), cudaMemcpyDeviceToHost));
    } catch (...) {
        cudaFree(d_row); cudaFree(d_col); cudaFree(d_frontier); cudaFree(d_next);
        cudaFree(d_visited); cudaFree(d_dist); cudaFree(d_changed);
        throw;
    }
    cudaFree(d_row); cudaFree(d_col); cudaFree(d_frontier); cudaFree(d_next);
    cudaFree(d_visited); cudaFree(d_dist); cudaFree(d_changed);
    return distance;
}

__global__ void pagerank_gather_kernel(int n, const int* in_row, const int* in_col,
                                       const int* out_row, const double* rank,
                                       double* next, double base, double damping) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    double sum = 0.0;
    for (int e = in_row[v]; e < in_row[v + 1]; ++e) {
        const int u = in_col[e];
        const int degree = out_row[u + 1] - out_row[u];
        if (degree > 0) sum += rank[u] / static_cast<double>(degree);
    }
    next[v] = base + damping * sum;
}

std::vector<double> pagerank_gpu(const Graph& graph, int iterations,
                                 double damping, double tolerance) {
    const int n = graph.outgoing.num_vertices;
    if (n == 0) return {};
    if (iterations < 1 || damping <= 0.0 || damping >= 1.0 || tolerance < 0.0)
        throw std::runtime_error("Invalid PageRank parameters.");

    int *d_in_row = nullptr, *d_in_col = nullptr, *d_out_row = nullptr;
    double *d_rank = nullptr, *d_next = nullptr;
    std::vector<double> rank(n, 1.0 / n), next(n, 0.0);
    try {
        d_in_row = device_copy(graph.incoming.row_offsets);
        d_in_col = device_copy(graph.incoming.col_indices);
        d_out_row = device_copy(graph.outgoing.row_offsets);
        CUDA_CHECK(cudaMalloc(&d_rank, static_cast<std::size_t>(n) * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_next, static_cast<std::size_t>(n) * sizeof(double)));
        CUDA_CHECK(cudaMemcpy(d_rank, rank.data(), static_cast<std::size_t>(n) * sizeof(double),
                              cudaMemcpyHostToDevice));

        const int threads = 256;
        const int blocks = (n + threads - 1) / threads;
        for (int it = 0; it < iterations; ++it) {
            double dangling_mass = 0.0;
            for (int u = 0; u < n; ++u) {
                if (graph.outgoing.row_offsets[u] == graph.outgoing.row_offsets[u + 1])
                    dangling_mass += rank[u];
            }
            const double base = (1.0 - damping) / n + damping * dangling_mass / n;
            pagerank_gather_kernel<<<blocks, threads>>>(n, d_in_row, d_in_col, d_out_row,
                                                        d_rank, d_next, base, damping);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(next.data(), d_next, static_cast<std::size_t>(n) * sizeof(double),
                                  cudaMemcpyDeviceToHost));
            double max_delta = 0.0;
            for (int v = 0; v < n; ++v)
                max_delta = std::max(max_delta, std::abs(next[v] - rank[v]));
            rank.swap(next);
            CUDA_CHECK(cudaMemcpy(d_rank, rank.data(), static_cast<std::size_t>(n) * sizeof(double),
                                  cudaMemcpyHostToDevice));
            if (max_delta <= tolerance) break;
        }
    } catch (...) {
        cudaFree(d_in_row); cudaFree(d_in_col); cudaFree(d_out_row);
        cudaFree(d_rank); cudaFree(d_next);
        throw;
    }
    cudaFree(d_in_row); cudaFree(d_in_col); cudaFree(d_out_row);
    cudaFree(d_rank); cudaFree(d_next);
    return rank;
}
