#pragma once

#include <string>
#include <vector>

#include "abpnn/models/model.hpp"
#include "abpnn/models/topology.hpp"

namespace abpnn {

// How lateral and backward signals combine with forward input (spec §7.2, decision O7).
//   Driving:    every edge adds to the pre-activation: f(S x + b + I).
//   Modulatory: forward edges and the input drive the neuron, while lateral and backward
//               edges scale it: f(z_drive) * (1 + gamma * tanh(z_mod)), with a learned
//               per-neuron gamma in (0, 1).
//   Predictive: backward edges carry predictions p = S_b x of each neuron's activity, and
//               forward edges carry the prediction errors e = x - p instead of activities:
//               f(S_f e + S_l x + b + I).
enum class FeedbackMode { Driving, Modulatory, Predictive };
FeedbackMode parse_feedback(const std::string& name);
const char* feedback_name(FeedbackMode mode);

// Options of the ABPNN engine. Defaults follow spec §11.
struct AbpnnOptions {
  int64_t layers = 4;
  int64_t width = 64;     // Neurons per layer. Layer 1 has one neuron per input feature.
  int64_t steps = 10;     // Inner steps K per input.
  double alpha = 0.5;     // Leak rate, in (0, 1].
  Activation activation = Activation::Tanh;
  bool clamp_input = false;  // false: drive mode (default, §4.5); true: clamp mode.
  int64_t edge_budget = 12288;  // E_max.
  ClassWeights allocation = kDefaultAllocation;
  FeedbackMode feedback = FeedbackMode::Driving;
  double spectral_radius = 0.9;   // At initialization, lateral and backward strengths are scaled down until
                                  // the recurrence's spectral radius is at most this; <= 0 disables.
  double constrain_radius = 0.0;  // > 0: also enforce this bound during training (Phase 2 safeguard).
  int64_t constrain_every = 20;   // Optimizer steps between enforcements.
  bool train_edges = true;  // false: reservoir baseline, with fixed strengths and biases and a trained readout.
  uint64_t seed = 0;        // Topology seed.
};

// The ABPNN engine (spec §4): a time-stepped recurrent network over N = L x W neurons with a
// fixed, budgeted edge set; no fast traces or structural plasticity yet.
//
//   x(t+1) = (1 - alpha) x(t) + alpha g(x(t))      g: the feedback mode's update
//
// The state starts at 0 and runs K steps; a linear readout reads layer L. Drive mode adds the
// input to layer 1's pre-activation; clamp mode fixes layer 1 to the input. Tier 1 uses dense
// masked N x N matrices (§12.2).
//
// Stability (§7.1): the spectral radius of the recurrence's linearization at x = 0 is kept at
// or below spectral_radius at initialization and, if constrain_radius > 0, during training, by
// scaling the lateral and backward strengths. The linearization is S (driving), the forward
// part S_f (modulatory; nilpotent, so radius 0), or S_f - S_f S_b + S_l (predictive).
class AbpnnNet final : public Model {
 public:
  AbpnnNet(const ModelIO& io, AbpnnOptions options);

  torch::Tensor forward(const torch::Tensor& x) override;
  double macs(int64_t seq_len) const override;  // K * edges + readout; every edge is used once per step.
  int64_t learned_params() const override;
  std::string describe() const override;
  void on_step_end(int64_t step) override;  // Enforces constrain_radius every constrain_every steps.
  void on_checkpoint() override;            // Enforces constrain_radius before every evaluation.
  // Spectral radius of the recurrence's linearization and, from the last evaluation batch: the
  // final-step residual RMS(x(K) - x(K-1)), the residual at every inner step, the activation
  // RMS, and the oscillation fraction (§7.3).
  nlohmann::json stats() const override;
  nlohmann::json structure() const override;  // Edge counts and initialization details.

  // Adaptive halting (§4.6): each example stops at the first inner step t with
  // RMS(x(t) - x(t-1)) < threshold, or at K, and is read out from that state.
  bool can_halt() const override { return true; }
  torch::Tensor forward_halting(const torch::Tensor& x, double threshold, torch::Tensor& steps) override;

  // Runs `steps` inner steps from rest on a static input [B, width]. Returns x(steps) [B, N];
  // if trajectory is given it receives x(1) .. x(steps).
  torch::Tensor settle(const torch::Tensor& input, int64_t steps, std::vector<torch::Tensor>* trajectory = nullptr) const;
  // One inner step from an arbitrary state [B, N] (for tests and analysis).
  torch::Tensor advance_state(const torch::Tensor& input, const torch::Tensor& state) const {
    return advance(prepare(input), state);
  }
  torch::Tensor output_layer(const torch::Tensor& state) const;
  torch::Tensor strengths() const;           // S = W * M
  torch::Tensor linearized_operator() const;  // See the class comment.
  double spectral_radius() const;             // Of linearized_operator().
  int64_t active_edges() const;

  const AbpnnOptions& options() const { return options_; }
  const LayerGrid& grid() const { return grid_; }
  torch::Tensor& weight() { return weight_; }
  torch::Tensor& bias() { return bias_; }
  const torch::Tensor& mask() const { return mask_; }
  torch::Tensor gamma() const;  // Modulatory gains in (0, 1); undefined in other modes.
  torch::nn::Linear& readout() { return readout_; }

 private:
  // Precomputed per call: transposed masked matrices and the constant drive (bias plus input).
  struct Prepared {
    torch::Tensor all_t, forward_t, recurrent_t, backward_t, lateral_t, drive, gamma, input;
  };
  Prepared prepare(const torch::Tensor& input) const;
  torch::Tensor initial_state(const Prepared& p) const;
  torch::Tensor advance(const Prepared& p, const torch::Tensor& x) const;
  // Scales lateral and backward strengths until spectral_radius() <= target. Returns the factor.
  double enforce_radius(double target);
  void record_dynamics(const std::vector<torch::Tensor>& trajectory);

  AbpnnOptions options_;
  LayerGrid grid_;
  int64_t num_classes_;
  torch::Tensor weight_, bias_, mask_, gamma_raw_;
  torch::Tensor forward_sel_, backward_sel_, lateral_sel_;  // [N, N] 0/1 selectors by edge direction.
  torch::nn::Linear readout_{nullptr};
  ClassCounts counts_{}, capacity_{};
  double initial_radius_ = 0.0;   // Before rescaling at initialization.
  double recurrent_scale_ = 1.0;  // Factor applied at initialization.
  int64_t enforcements_ = 0;      // Training-time enforcements that changed the weights.
  double residual_ = 0.0, activation_rms_ = 0.0, oscillation_ = 0.0;
  std::vector<double> residual_curve_;
};

}  // namespace abpnn
