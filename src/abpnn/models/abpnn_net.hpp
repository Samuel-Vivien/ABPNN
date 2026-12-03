#pragma once

#include <string>
#include <vector>

#include "abpnn/models/model.hpp"
#include "abpnn/models/topology.hpp"

namespace abpnn {

// Options of the ABPNN core engine (Phase 1). Defaults follow spec §11.
struct AbpnnOptions {
  int64_t layers = 4;
  int64_t width = 64;     // Neurons per layer. Layer 1 has one neuron per input feature.
  int64_t steps = 10;     // Inner steps K per input.
  double alpha = 0.5;     // Leak rate, in (0, 1].
  Activation activation = Activation::Tanh;
  bool clamp_input = false;  // false: drive mode (default, §4.5); true: clamp mode.
  int64_t edge_budget = 12288;  // E_max.
  ClassWeights allocation = kDefaultAllocation;
  double spectral_radius = 0.9;  // At initialization, lateral and backward strengths are scaled
                                 // down until the spectral radius is at most this; <= 0 disables.
  bool train_edges = true;  // false: reservoir baseline, with fixed strengths and biases and a trained readout.
  uint64_t seed = 0;        // Topology seed.
};

// The ABPNN core engine of Phase 1 (spec §4): a time-stepped recurrent network over N = L x W
// neurons with a fixed, budgeted edge set and no fast traces or structural plasticity yet.
//
//   z(t)   = S x(t) + b + I        S = W * M (slow weights, masked by the edge set)
//   x(t+1) = (1 - alpha) x(t) + alpha f(z(t))
//
// Drive mode adds the input to layer 1's pre-activation; clamp mode fixes layer 1 to the
// input. The state starts at 0, runs K steps, and a linear readout reads layer L.
// Tier 1 uses a dense masked N x N matrix (§12.2).
class AbpnnNet final : public Model {
 public:
  AbpnnNet(const ModelIO& io, AbpnnOptions options);

  torch::Tensor forward(const torch::Tensor& x) override;
  double macs(int64_t seq_len) const override;  // K * edges + readout
  int64_t learned_params() const override;
  std::string describe() const override;
  // Spectral radius of S and, from the last evaluation batch, the final-step residual
  // RMS(x(K) - x(K-1)), the activation RMS, and the oscillation fraction (§7.3).
  nlohmann::json stats() const override;
  nlohmann::json structure() const override;  // Edge counts and initialization details.

  // Runs `steps` inner steps from rest on a static input [B, width]. Returns x(steps) [B, N];
  // if trajectory is given it receives x(1) .. x(steps).
  torch::Tensor settle(const torch::Tensor& input, int64_t steps, std::vector<torch::Tensor>* trajectory = nullptr) const;
  torch::Tensor output_layer(const torch::Tensor& state) const;
  torch::Tensor strengths() const;  // S = W * M
  double spectral_radius() const;
  int64_t active_edges() const;

  const AbpnnOptions& options() const { return options_; }
  const LayerGrid& grid() const { return grid_; }
  torch::Tensor& weight() { return weight_; }
  torch::Tensor& bias() { return bias_; }
  const torch::Tensor& mask() const { return mask_; }
  torch::nn::Linear& readout() { return readout_; }

 private:
  void record_dynamics(const std::vector<torch::Tensor>& trajectory);

  AbpnnOptions options_;
  LayerGrid grid_;
  int64_t num_classes_;
  torch::Tensor weight_, bias_, mask_;
  torch::nn::Linear readout_{nullptr};
  ClassCounts counts_{}, capacity_{};
  double initial_radius_ = 0.0;      // Before rescaling.
  double recurrent_scale_ = 1.0;     // Factor applied to lateral and backward strengths.
  double residual_ = 0.0, activation_rms_ = 0.0, oscillation_ = 0.0;
};

}  // namespace abpnn
