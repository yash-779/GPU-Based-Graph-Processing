#include "algorithms.h"
#include "graph.h"

#include <chrono>
#include <cmath>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

template <typename Function>
double timed_ms(Function&& fn) {
    const auto start = Clock::now();
    fn();
    const auto stop = Clock::now();
    return std::chrono::duration<double, std::milli>(stop - start).count();
}

static void usage(const char* exe) {
    std::cerr << "Usage:\n"
              << "  " << exe << " bfs-cpu|bfs-gpu EDGE_FILE SOURCE [VERTEX_COUNT]\n"
              << "  " << exe << " pagerank-cpu|pagerank-gpu EDGE_FILE ITERATIONS DAMPING TOLERANCE [VERTEX_COUNT]\n";
}

int main(int argc, char** argv) {
    if (argc < 4) { usage(argv[0]); return 1; }
    try {
        const std::string mode = argv[1];
        const std::string path = argv[2];

        if (mode == "bfs-cpu" || mode == "bfs-gpu") {
            if (argc < 4 || argc > 5) { usage(argv[0]); return 1; }
            const int source = std::stoi(argv[3]);
            const int vertices = argc == 5 ? std::stoi(argv[4]) : 0;
            Graph graph = load_graph(path, vertices);
            std::vector<int> result;
            const double ms = timed_ms([&] {
                result = mode == "bfs-cpu" ? bfs_cpu(graph.outgoing, source)
                                           : bfs_gpu(graph.outgoing, source);
            });
            std::cout << "Algorithm: " << mode << "\nVertices: " << graph.outgoing.num_vertices
                      << "\nEdges: " << graph.outgoing.num_edges
                      << "\nElapsed time (ms): " << ms << "\n";
            print_bfs_summary(result);
            if (mode == "bfs-gpu") {
                const auto ref = bfs_cpu(graph.outgoing, source);
                if (ref != result) {
                    std::cerr << "Correctness check FAILED: GPU BFS differs from CPU BFS.\n";
                    return 2;
                }
                std::cout << "CPU/GPU correctness: PASS\n";
            }
        } else if (mode == "pagerank-cpu" || mode == "pagerank-gpu") {
            if (argc < 6 || argc > 7) { usage(argv[0]); return 1; }
            const int iterations = std::stoi(argv[3]);
            const double damping = std::stod(argv[4]);
            const double tolerance = std::stod(argv[5]);
            const int vertices = argc == 7 ? std::stoi(argv[6]) : 0;
            Graph graph = load_graph(path, vertices);
            std::vector<double> result;
            const double ms = timed_ms([&] {
                result = mode == "pagerank-cpu"
                    ? pagerank_cpu(graph, iterations, damping, tolerance)
                    : pagerank_gpu(graph, iterations, damping, tolerance);
            });
            std::cout << "Algorithm: " << mode << "\nVertices: " << graph.outgoing.num_vertices
                      << "\nEdges: " << graph.outgoing.num_edges
                      << "\nElapsed time (ms): " << ms << "\n";
            print_pagerank_summary(result);
            if (mode == "pagerank-gpu") {
                const auto ref = pagerank_cpu(graph, iterations, damping, tolerance);
                double max_error = 0.0;
                for (std::size_t i = 0; i < ref.size(); ++i)
                    max_error = std::max(max_error, std::abs(ref[i] - result[i]));
                std::cout << "Maximum CPU/GPU absolute error: " << max_error << "\n";
                std::cout << "CPU/GPU correctness: " << (max_error < 1e-8 ? "PASS" : "CHECK") << "\n";
            }
        } else {
            usage(argv[0]);
            return 1;
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
