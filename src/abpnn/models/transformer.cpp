#include "abpnn/models/transformer.hpp"

#include <cmath>
#include <limits>
#include <sstream>

#include "abpnn/common/config.hpp"

namespace abpnn {

TransformerBlock::TransformerBlock(int64_t d_model, int64_t heads, int64_t d_ff) : heads_(heads) {
  if (heads < 1 || d_model % heads != 0) throw ConfigError("model.d_model must be divisible by model.heads");
  ln1_ = register_module("ln1", torch::nn::LayerNorm(torch::nn::LayerNormOptions({d_model})));
  ln2_ = register_module("ln2", torch::nn::LayerNorm(torch::nn::LayerNormOptions({d_model})));
  qkv_ = register_module("qkv", torch::nn::Linear(d_model, 3 * d_model));
  proj_ = register_module("proj", torch::nn::Linear(d_model, d_model));
  fc1_ = register_module("fc1", torch::nn::Linear(d_model, d_ff));
  fc2_ = register_module("fc2", torch::nn::Linear(d_ff, d_model));
  for (auto* layer : {&qkv_, &proj_, &fc1_, &fc2_}) init_linear(*layer);
}

torch::Tensor TransformerBlock::forward(const torch::Tensor& x, const torch::Tensor& future_mask) {
  const int64_t batch = x.size(0), length = x.size(1), d_model = x.size(2), d_head = d_model / heads_;
  const torch::Tensor qkv =
      qkv_->forward(ln1_->forward(x)).view({batch, length, 3, heads_, d_head}).permute({2, 0, 3, 1, 4});
  const torch::Tensor q = qkv.select(0, 0), k = qkv.select(0, 1), v = qkv.select(0, 2);  // [B, H, T, Dh]
  torch::Tensor scores = torch::matmul(q, k.transpose(-2, -1)) / std::sqrt(static_cast<double>(d_head));
  scores = scores.masked_fill(future_mask, -std::numeric_limits<float>::infinity());
  const torch::Tensor attended =
      torch::matmul(torch::softmax(scores, -1), v).transpose(1, 2).reshape({batch, length, d_model});
  const torch::Tensor h = x + proj_->forward(attended);
  return h + fc2_->forward(torch::gelu(fc1_->forward(ln2_->forward(h))));
}

Transformer::Transformer(const ModelIO& io, TransformerOptions options) : io_(io), options_(options) {
  if (io_.max_len < 1) throw ConfigError("transformer needs a positive maximum sequence length");
  if (options_.layers < 1 || options_.d_model < 1 || options_.d_ff < 1) {
    throw ConfigError("model.layers, model.d_model and model.d_ff must be positive");
  }
  token_embed_ = register_module("token_embed", torch::nn::Embedding(io_.vocab_in, options_.d_model));
  position_embed_ = register_module("position_embed", torch::nn::Embedding(io_.max_len, options_.d_model));
  for (int64_t l = 0; l < options_.layers; ++l) {
    blocks_.push_back(register_module("block" + std::to_string(l),
                                      std::make_shared<TransformerBlock>(options_.d_model, options_.heads, options_.d_ff)));
  }
  final_norm_ = register_module("final_norm", torch::nn::LayerNorm(torch::nn::LayerNormOptions({options_.d_model})));
  head_ = register_module("head", torch::nn::Linear(options_.d_model, io_.vocab_out));
  init_linear(head_);
}

torch::Tensor Transformer::forward(const torch::Tensor& tokens) {
  const int64_t length = tokens.size(1);
  TORCH_CHECK(length <= io_.max_len, "sequence length ", length, " exceeds the model's max_len ", io_.max_len);
  const torch::Tensor positions = torch::arange(length, torch::TensorOptions().dtype(torch::kInt64));
  torch::Tensor h = token_embed_->forward(tokens) + position_embed_->forward(positions);
  const torch::Tensor future = torch::ones({length, length}, torch::kFloat32).triu(1).to(torch::kBool);
  for (auto& block : blocks_) h = block->forward(h, future);
  return head_->forward(final_norm_->forward(h));
}

double Transformer::macs(int64_t seq_len) const {
  const double d = static_cast<double>(options_.d_model);
  const double t = static_cast<double>(std::max<int64_t>(1, seq_len));
  // Per layer: QKV and output projections (4 d^2), MLP (2 d d_ff), and attention scores plus
  // weighted values, (t + 1) d on average per position under causal masking.
  const double per_layer = 4.0 * d * d + 2.0 * d * static_cast<double>(options_.d_ff) + (t + 1.0) * d;
  return static_cast<double>(options_.layers) * per_layer + d * static_cast<double>(io_.vocab_out);
}

std::string Transformer::describe() const {
  std::ostringstream os;
  os << "transformer d_model " << options_.d_model << ", " << options_.layers << " layers, " << options_.heads
     << " heads, d_ff " << options_.d_ff << ", max_len " << io_.max_len;
  return os.str();
}

}  // namespace abpnn
