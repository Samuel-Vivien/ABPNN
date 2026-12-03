#pragma once

#include <array>
#include <cstdint>

#include <torch/torch.h>

namespace abpnn {

class Rng;

// Topology classes of an edge j -> i (spec §4.2), from the layer difference
// d = layer(i) - layer(j):
//   d = 1: forward-adjacent    d >= 2: forward long-range    d = 0: lateral
//   d = -1: backward-adjacent  d <= -2: backward long-range
enum class EdgeClass : int { ForwardAdjacent = 0, ForwardLong = 1, Lateral = 2, BackwardAdjacent = 3, BackwardLong = 4 };
constexpr int kEdgeClasses = 5;

using ClassCounts = std::array<int64_t, kEdgeClasses>;
using ClassWeights = std::array<double, kEdgeClasses>;

// Configuration keys: "forward_adjacent", "forward_long", "lateral", "backward_adjacent", "backward_long".
const char* edge_class_key(int edge_class);
EdgeClass classify_edge(int64_t source_layer, int64_t target_layer);

// The initial allocation of §11: 50% forward-adjacent, 20% long-range split evenly between
// the two directions, 15% lateral, 15% backward-adjacent.
constexpr ClassWeights kDefaultAllocation{0.50, 0.10, 0.15, 0.15, 0.10};

// Splits `budget` edges across classes in proportion to `weights` (decision D24). A class
// whose share exceeds its capacity is filled and the excess goes to the other weighted
// classes; rounding uses largest remainders, so the counts sum exactly to the budget.
// Classes with weight 0 get no edges; that is how an ablation removes a mechanism.
ClassCounts allocate_by_class(const ClassCounts& capacity, const ClassWeights& weights, int64_t budget);

// Neurons are numbered layer by layer: neuron n is in layer n / width + 1.
struct LayerGrid {
  int64_t layers = 4;
  int64_t width = 64;
  int64_t neurons() const { return layers * width; }
  int64_t layer_of(int64_t neuron) const { return neuron / width + 1; }
};

// A fixed edge set: mask[i][j] = 1 for an edge j -> i. No self-connections (D7).
struct Topology {
  torch::Tensor mask;    // [N, N] float32
  ClassCounts counts{};  // Edges per class.
  ClassCounts capacity{};  // Possible edges per class.
};

// Samples a topology: per class, the allocated number of edges drawn uniformly from that
// class's possible edges. With exclude_layer1_targets (clamped input, §4.5) no edge ends in
// layer 1, because clamped neurons ignore their inputs.
Topology sample_topology(const LayerGrid& grid, const ClassWeights& weights, int64_t budget,
                         bool exclude_layer1_targets, Rng& rng);

ClassCounts count_by_class(const LayerGrid& grid, const torch::Tensor& mask);

// [N, N] float tensor, 1 where an edge j -> i would be lateral or backward (layer(i) <= layer(j), i != j).
torch::Tensor recurrent_selector(const LayerGrid& grid);

}  // namespace abpnn
