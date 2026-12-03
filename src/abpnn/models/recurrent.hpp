#pragma once

#include <string>

#include "abpnn/models/model.hpp"

namespace abpnn {

struct RecurrentOptions {
  std::string cell = "gru";  // "gru" or "rnn" (tanh)
  int64_t hidden = 40;
  int64_t steps = 10;        // Features: steps the static input is presented for (like ABPNN's K).
  int64_t embed_dim = 16;    // Tokens: embedding width.
};

// Dense recurrent baseline (§9.2). On feature inputs it receives the same image for `steps`
// steps and is read out after the last one, mirroring ABPNN's iterative inference on static
// inputs (§4.6). On token inputs it is a standard one-step-per-token language model.
//
// On 8x8 digits, a GRU with hidden = 40 and an RNN with hidden = 83 have about the same
// parameter count as the 64-64-64-64 MLP (13,130), and with steps = 10 about the same
// multiply-accumulates as ABPNN with K = 10 at the Tier 1 edge budget.
class RecurrentNet final : public Model {
 public:
  RecurrentNet(const ModelIO& io, RecurrentOptions options);

  torch::Tensor forward(const torch::Tensor& x) override;
  double macs(int64_t seq_len) const override;
  std::string describe() const override;

 private:
  ModelIO io_;
  RecurrentOptions options_;
  int64_t input_size_;
  torch::nn::GRU gru_{nullptr};
  torch::nn::RNN rnn_{nullptr};
  torch::nn::Embedding embed_{nullptr};
  torch::nn::Linear readout_{nullptr};
};

}  // namespace abpnn
