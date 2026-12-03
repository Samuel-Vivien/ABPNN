#pragma once

#include <memory>
#include <vector>

#include "abpnn/models/model.hpp"

namespace abpnn {

struct TransformerOptions {
  int64_t d_model = 24;
  int64_t layers = 2;
  int64_t heads = 2;
  int64_t d_ff = 64;
};

// Pre-LayerNorm block: x + Attention(LN(x)), then + MLP(LN(x)) with GELU.
class TransformerBlock : public torch::nn::Module {
 public:
  TransformerBlock(int64_t d_model, int64_t heads, int64_t d_ff);
  // future_mask is [T, T] bool, true where a position must not attend (later positions).
  torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& future_mask);

 private:
  int64_t heads_;
  torch::nn::LayerNorm ln1_{nullptr}, ln2_{nullptr};
  torch::nn::Linear qkv_{nullptr}, proj_{nullptr}, fc1_{nullptr}, fc2_{nullptr};
};

// Small decoder-only (causal) Transformer with learned positional embeddings: the
// architecture behind current LLMs, as a Tier 1 sequence baseline (§9.2).
class Transformer final : public Model {
 public:
  Transformer(const ModelIO& io, TransformerOptions options);

  torch::Tensor forward(const torch::Tensor& tokens) override;
  // Per token, averaged over positions 1..seq_len under causal masking.
  double macs(int64_t seq_len) const override;
  std::string describe() const override;

 private:
  ModelIO io_;
  TransformerOptions options_;
  torch::nn::Embedding token_embed_{nullptr}, position_embed_{nullptr};
  std::vector<std::shared_ptr<TransformerBlock>> blocks_;
  torch::nn::LayerNorm final_norm_{nullptr};
  torch::nn::Linear head_{nullptr};
};

}  // namespace abpnn
