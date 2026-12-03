#pragma once

#include <string>
#include <utility>
#include <vector>

#include "abpnn/common/rng.hpp"
#include "abpnn/models/model.hpp"

namespace abpnn {

// Connectivity schedule of the sparse baselines (§9.2):
//   Static: a fixed random edge set ("static random sparse network").
//   Set:    every update_interval steps, drop the weakest edges and grow random new ones
//           (SET; Mocanu et al. 2018).
//   RigL:   drop the weakest edges and grow those with the largest dense gradient
//           (Evci et al. 2020).
enum class SparseMode { Static, Set, RigL };
SparseMode parse_sparse_mode(const std::string& name);

struct SparseOptions {
  std::vector<int64_t> hidden{128, 128, 128};
  int64_t edge_budget = 12288;       // Active weights across all hidden layers.
  std::string distribution = "erk";  // Per-layer density: "erk" (Erdos-Renyi-Kernel) or "uniform".
  SparseMode mode = SparseMode::Static;
  int64_t update_interval = 100;     // Steps between topology updates (RigL's delta T).
  double drop_fraction = 0.3;        // Initial fraction rewired per update, cosine-annealed.
  double end_fraction = 0.75;        // No updates after this fraction of training.
  Activation activation = Activation::Tanh;
  uint64_t seed = 0;
};

// Edge counts per layer that sum exactly to budget. shapes holds (out, in) for each layer.
std::vector<int64_t> allocate_edges(const std::vector<std::pair<int64_t, int64_t>>& shapes, int64_t budget,
                                    const std::string& distribution);

// MLP whose hidden layers are sparse under a fixed edge budget. The readout is dense, as in
// ABPNN, where the readout is separate from E_max. Inactive weights are kept at exactly zero.
class SparseMLP final : public Model {
 public:
  SparseMLP(int64_t in_features, int64_t num_classes, SparseOptions options);

  torch::Tensor forward(const torch::Tensor& x) override;
  double macs(int64_t seq_len) const override;
  int64_t learned_params() const override;
  std::string describe() const override;

  void on_train_begin(int64_t total_steps) override;
  void on_step_begin(int64_t step) override;
  bool on_after_backward(int64_t step, AdamW& optimizer) override;
  nlohmann::json stats() const override;

  int64_t active_edges() const;
  bool is_update_step(int64_t step) const;
  // Rewires each layer. For RigL, requires the dense gradient from the preceding backward pass.
  void update_topology(int64_t step, AdamW& optimizer);

  const std::vector<torch::Tensor>& masks() const { return masks_; }
  const std::vector<torch::Tensor>& weights() const { return weights_; }

 private:
  SparseOptions options_;
  int64_t in_features_;
  int64_t num_classes_;
  std::vector<std::pair<int64_t, int64_t>> shapes_;
  std::vector<torch::Tensor> weights_, biases_, masks_;
  std::vector<torch::Tensor> effective_;  // Masked weights with retained gradients (RigL update steps).
  torch::nn::Linear readout_{nullptr};
  Rng rng_;
  int64_t total_steps_ = 0;
  int64_t updates_ = 0;
  int64_t rewired_ = 0;
  bool retain_dense_grad_ = false;
};

}  // namespace abpnn
