#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <torch/torch.h>

#include "abpnn/data/digits.hpp"
#include "abpnn/train/optim.hpp"

namespace abpnn {

class Config;
class Model;

// The "train" settings shared by all trainers. Defaults follow §11.
struct TrainSettings {
  int64_t batch_size = 64;
  double lr = 1e-3;
  double weight_decay = 1e-4;
  double grad_clip = 1.0;

  static TrainSettings from(Config& cfg);
  AdamWOptions adamw() const;
};

// Copies of a module's parameters and buffers, for returning to the checkpoint chosen on
// validation data.
class Snapshot {
 public:
  explicit Snapshot(const torch::nn::Module& module);
  void restore(torch::nn::Module& module) const;

 private:
  std::vector<torch::Tensor> values_;
};

struct EvalResult {
  double loss = 0.0;
  double acc = 0.0;
  int64_t count = 0;
};

// Sets the logits of classes outside `allowed` ([C] or [B, C] bool) to -inf. Returns logits
// unchanged when allowed is undefined.
torch::Tensor restrict_logits(const torch::Tensor& logits, const torch::Tensor& allowed);

// Loss and accuracy of a feature model, optionally restricted to the classes in `allowed`.
EvalResult evaluate(Model& model, const Dataset& data, const torch::Tensor& allowed = {});

struct HaltResult {
  double acc = 0.0;
  double mean_steps = 0.0;  // Inner steps per example.
};
// Accuracy and mean inner steps with adaptive halting at `threshold` (Model::forward_halting).
HaltResult evaluate_halting(Model& model, const Dataset& data, double threshold);

// Reads task.val_fraction and task.split_seed and loads data/optdigits.
DigitsData load_digits_from_config(Config& cfg, const std::filesystem::path& data_dir);

torch::Tensor index_tensor(const std::vector<int64_t>& order, int64_t begin, int64_t end);
bool is_finite(const torch::Tensor& scalar);
void save_checkpoint(const Model& model, const std::filesystem::path& path);
// Description, parameter counts and MACs, stored in each run's summary.
nlohmann::json model_info(const Model& model, int64_t seq_len);

}  // namespace abpnn
