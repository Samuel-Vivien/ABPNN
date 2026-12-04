#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include <nlohmann/json.hpp>
#include <torch/torch.h>

namespace abpnn {

class AdamW;
class Config;

enum class InputKind { Features, Tokens };

// What a model reads and predicts.
//   Features: x [B, in_features] float -> logits [B, num_classes]
//   Tokens:   x [B, T] int64 -> logits [B, T, vocab_out], with T <= max_len
struct ModelIO {
  InputKind kind = InputKind::Features;
  int64_t in_features = 0;
  int64_t num_classes = 0;
  int64_t vocab_in = 0;
  int64_t vocab_out = 0;
  int64_t max_len = 0;
};

enum class Activation { Tanh, Relu };
Activation parse_activation(const std::string& name);
const char* activation_name(Activation activation);
torch::Tensor activate(const torch::Tensor& x, Activation activation);

// Glorot (Xavier) uniform weights and zero bias: the initialization used throughout (§11).
void init_linear(torch::nn::Linear& layer);

// Base class for every model the harness trains: the baselines now, ABPNN from Phase 1.
class Model : public torch::nn::Module {
 public:
  virtual torch::Tensor forward(const torch::Tensor& x) = 0;

  // Inference multiply-accumulates per example (Features) or per token at sequence length
  // seq_len (Tokens). Only matrix products are counted (§9.3).
  virtual double macs(int64_t seq_len) const = 0;

  // Learned parameters in use. Sparse models count only active weights.
  virtual int64_t learned_params() const;

  virtual std::string describe() const = 0;

  // Hooks for models that change their own structure: dynamic sparse training now, ABPNN's
  // structural plasticity in Phase 5. on_after_backward runs after the backward pass and
  // returns true when it used the step itself; the trainer then skips the optimizer update.
  virtual void on_train_begin(int64_t total_steps) {}
  virtual void on_step_begin(int64_t step) {}
  virtual bool on_after_backward(int64_t step, AdamW& optimizer) { return false; }
  // Runs after each training step, for constraints that project the parameters.
  virtual void on_step_end(int64_t step) {}
  // Runs before each evaluation whose parameters may be kept (the end of every epoch, task or
  // evaluation interval), so that constraints hold exactly for every evaluated checkpoint.
  virtual void on_checkpoint() {}

  // Adaptive halting (§4.6), for models that can stop early on easy inputs. Returns the logits
  // and writes the inner steps used by each example into `steps`.
  virtual bool can_halt() const { return false; }
  virtual torch::Tensor forward_halting(const torch::Tensor& x, double threshold, torch::Tensor& steps) {
    throw std::logic_error("this model does not support adaptive halting");
  }

  // Model-specific statistics, logged with every evaluation (for example, edge counts).
  virtual nlohmann::json stats() const { return nlohmann::json::object(); }

  // Static structure (for example, edges per topology class), stored once in the run summary.
  virtual nlohmann::json structure() const { return nlohmann::json::object(); }
};

using ModelPtr = std::shared_ptr<Model>;

// Builds the model described by the "model" section of cfg. seed drives random choices made
// outside LibTorch's generator, such as sparse connectivity.
ModelPtr make_model(Config& cfg, const ModelIO& io, uint64_t seed);

}  // namespace abpnn
