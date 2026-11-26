#pragma once
#include "graph.h"
#include <string>
#include <vector>

std::vector<int> bfs_cpu(const CSRGraph& graph, int source);
std::vector<double> pagerank_cpu(const Graph& graph, int iterations,
                                 double damping, double tolerance);

std::vector<int> bfs_gpu(const CSRGraph& graph, int source);
std::vector<double> pagerank_gpu(const Graph& graph, int iterations,
                                 double damping, double tolerance);

void print_bfs_summary(const std::vector<int>& distances);
void print_pagerank_summary(const std::vector<double>& ranks);
