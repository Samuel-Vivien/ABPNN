#pragma once

#include <vector>

#include <torch/torch.h>

namespace abpnn {

struct AdamWOptions {
  double lr = 1e-3;
  double beta1 = 0.9;
  double beta2 = 0.999;
  double eps = 1e-8;
  double weight_decay = 1e-4;
  // By default only matrices (weights) are decayed, not biases or normalization gains.
  bool decay_all = false;
};

// AdamW (Loshchilov & Hutter 2019), numerically the same update as torch::optim::AdamW, plus
// two operations the built-in optimizer lacks:
//   - reset_state: clear the moments of individual weights when a connection is rewired.
//   - set_lr_scale: per-weight learning-rate scales, for protected learning rates (§5.5).
class AdamW {
 public:
  AdamW(const std::vector<torch::Tensor>& params, AdamWOptions options);

  void zero_grad();
  void step();

  // Zeroes both moment estimates of param at the given flat indices.
  void reset_state(const torch::Tensor& param, const torch::Tensor& flat_indices);
  // Scales the learning rate and weight decay of each element of param (scale has param's shape).
  void set_lr_scale(const torch::Tensor& param, const torch::Tensor& scale);

  const std::vector<torch::Tensor>& params() const { return params_; }
  const torch::Tensor& exp_avg(const torch::Tensor& param) const;
  const torch::Tensor& exp_avg_sq(const torch::Tensor& param) const;
  double lr() const { return options_.lr; }
  void set_lr(double lr) { options_.lr = lr; }

 private:
  struct State {
    torch::Tensor param, m, v, lr_scale;
    int64_t step = 0;
    bool decay = true;
  };
  State& state_for(const torch::Tensor& param);
  const State& state_for(const torch::Tensor& param) const;

  AdamWOptions options_;
  std::vector<State> states_;
  std::vector<torch::Tensor> params_;
};

// Rescales gradients so their global L2 norm is at most max_norm (no clipping if max_norm <= 0).
// Returns the norm before clipping.
double clip_grad_norm(const std::vector<torch::Tensor>& params, double max_norm);

}  // namespace abpnn
