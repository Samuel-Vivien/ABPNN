#include "abpnn/models/topology.hpp"

#include <cmath>
#include <string>
#include <vector>

#include "abpnn/common/config.hpp"
#include "abpnn/common/rng.hpp"

namespace abpnn {

const char* edge_class_key(int edge_class) {
  static const char* const kKeys[kEdgeClasses] = {"forward_adjacent", "forward_long", "lateral", "backward_adjacent",
                                                  "backward_long"};
  return kKeys[edge_class];
}

EdgeClass classify_edge(int64_t source_layer, int64_t target_layer) {
  const int64_t d = target_layer - source_layer;
  if (d == 0) return EdgeClass::Lateral;
  if (d == 1) return EdgeClass::ForwardAdjacent;
  if (d >= 2) return EdgeClass::ForwardLong;
  if (d == -1) return EdgeClass::BackwardAdjacent;
  return EdgeClass::BackwardLong;
}

ClassCounts allocate_by_class(const ClassCounts& capacity, const ClassWeights& weights, int64_t budget) {
  std::array<bool, kEdgeClasses> open{};
  int64_t available = 0;
  for (int c = 0; c < kEdgeClasses; ++c) {
    if (weights[c] < 0.0) throw ConfigError("model.allocation weights must not be negative");
    open[c] = weights[c] > 0.0 && capacity[c] > 0;
    if (open[c]) available += capacity[c];
  }
  if (budget < 0 || budget > available) {
    throw ConfigError("model.edge_budget " + std::to_string(budget) + " exceeds the " + std::to_string(available) +
                      " possible edges in the enabled classes");
  }

  ClassCounts out{};
  int64_t remaining = budget;
  // Fill every class whose proportional share would exceed its capacity. Filling a class can
  // only raise the others' shares, so repeat until no class overflows.
  for (;;) {
    double total = 0.0;
    for (int c = 0; c < kEdgeClasses; ++c) {
      if (open[c]) total += weights[c];
    }
    if (total == 0.0) break;
    std::array<bool, kEdgeClasses> overflow{};
    bool any = false;
    for (int c = 0; c < kEdgeClasses; ++c) {
      overflow[c] = open[c] && static_cast<double>(remaining) * weights[c] / total >= static_cast<double>(capacity[c]);
      any = any || overflow[c];
    }
    if (!any) break;
    for (int c = 0; c < kEdgeClasses; ++c) {
      if (!overflow[c]) continue;
      out[c] = capacity[c];
      remaining -= capacity[c];
      open[c] = false;
    }
  }

  double total = 0.0;
  for (int c = 0; c < kEdgeClasses; ++c) {
    if (open[c]) total += weights[c];
  }
  if (total > 0.0) {
    std::array<double, kEdgeClasses> remainder{};
    int64_t assigned = 0;
    for (int c = 0; c < kEdgeClasses; ++c) {
      if (!open[c]) continue;
      const double exact = static_cast<double>(remaining) * weights[c] / total;
      out[c] = static_cast<int64_t>(std::floor(exact));
      remainder[c] = exact - static_cast<double>(out[c]);
      assigned += out[c];
    }
    while (assigned < remaining) {  // Largest remainder first; ties go to the lower class index.
      int best = -1;
      for (int c = 0; c < kEdgeClasses; ++c) {
        if (open[c] && out[c] < capacity[c] && (best < 0 || remainder[c] > remainder[best])) best = c;
      }
      ++out[best];
      remainder[best] = -1.0;
      ++assigned;
    }
  }
  return out;
}

Topology sample_topology(const LayerGrid& grid, const ClassWeights& weights, int64_t budget,
                         bool exclude_layer1_targets, Rng& rng) {
  const int64_t n = grid.neurons();
  std::array<std::vector<int64_t>, kEdgeClasses> candidates;
  for (int64_t i = 0; i < n; ++i) {  // Target.
    const int64_t target_layer = grid.layer_of(i);
    if (exclude_layer1_targets && target_layer == 1) continue;
    for (int64_t j = 0; j < n; ++j) {  // Source.
      if (i == j) continue;
      candidates[static_cast<int>(classify_edge(grid.layer_of(j), target_layer))].push_back(i * n + j);
    }
  }
  Topology t;
  for (int c = 0; c < kEdgeClasses; ++c) t.capacity[c] = static_cast<int64_t>(candidates[c].size());
  t.counts = allocate_by_class(t.capacity, weights, budget);

  std::vector<float> mask(static_cast<size_t>(n * n), 0.0f);
  for (int c = 0; c < kEdgeClasses; ++c) {
    for (int64_t pick : rng.sample(t.capacity[c], t.counts[c])) {
      mask[static_cast<size_t>(candidates[c][static_cast<size_t>(pick)])] = 1.0f;
    }
  }
  t.mask = torch::from_blob(mask.data(), {n, n}, torch::kFloat32).clone();
  return t;
}

ClassCounts count_by_class(const LayerGrid& grid, const torch::Tensor& mask) {
  const int64_t n = grid.neurons();
  const torch::Tensor m = mask.to(torch::kFloat32).contiguous();
  const auto a = m.accessor<float, 2>();
  ClassCounts counts{};
  for (int64_t i = 0; i < n; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      if (i != j && a[i][j] != 0.0f) ++counts[static_cast<int>(classify_edge(grid.layer_of(j), grid.layer_of(i)))];
    }
  }
  return counts;
}

torch::Tensor recurrent_selector(const LayerGrid& grid) {
  const int64_t n = grid.neurons();
  const torch::Tensor layer = torch::arange(n, torch::kInt64).div(grid.width, "floor");
  const torch::Tensor target = layer.unsqueeze(1), source = layer.unsqueeze(0);
  const torch::Tensor not_self = torch::eye(n, torch::kBool).logical_not();
  return target.le(source).logical_and(not_self).to(torch::kFloat32);
}

}  // namespace abpnn
