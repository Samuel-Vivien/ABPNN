#pragma once

#include <vector>

#include "abpnn/models/model.hpp"

namespace abpnn {

// Skip connections for the MLP baseline (§9.2).
//   None:     h_l = f(W_l h_{l-1} + b_l)
//   Residual: h_l = f(W_l h_{l-1} + b_l) + h_{l-1}   (identity, no extra parameters)
//   Dense:    h_l = f(W_l [x; h_1; ...; h_{l-1}] + b_l)   (learned skips, like long-range edges)
enum class SkipMode { None, Residual, Dense };
SkipMode parse_skip(const std::string& name);

// Feedforward baseline. With hidden = {64, 64, 64} on 64 inputs it has exactly the 12,288
// hidden weights of the ABPNN Tier 1 edge budget E_max (§11).
class MLP final : public Model {
 public:
  MLP(int64_t in_features, std::vector<int64_t> hidden, int64_t num_classes, Activation activation, SkipMode skip);

  torch::Tensor forward(const torch::Tensor& x) override;
  double macs(int64_t seq_len) const override;
  std::string describe() const override;

 private:
  std::vector<torch::nn::Linear> layers_;
  torch::nn::Linear readout_{nullptr};
  int64_t in_features_;
  std::vector<int64_t> widths_;
  std::vector<int64_t> fan_in_;
  int64_t num_classes_;
  Activation activation_;
  SkipMode skip_;
};

}  // namespace abpnn
