#include "abpnn/train/common.hpp"

#include <cmath>
#include <limits>

#include "abpnn/common/config.hpp"
#include "abpnn/models/model.hpp"

namespace abpnn {

TrainSettings TrainSettings::from(Config& cfg) {
  TrainSettings s;
  s.batch_size = cfg.get<int64_t>("train.batch_size", s.batch_size);
  s.lr = cfg.get("train.lr", s.lr);
  s.weight_decay = cfg.get("train.weight_decay", s.weight_decay);
  s.grad_clip = cfg.get("train.grad_clip", s.grad_clip);
  if (s.batch_size < 1) throw ConfigError("train.batch_size must be positive");
  if (!(s.lr > 0.0)) throw ConfigError("train.lr must be positive");
  return s;
}

AdamWOptions TrainSettings::adamw() const {
  AdamWOptions o;
  o.lr = lr;
  o.weight_decay = weight_decay;
  return o;
}

Snapshot::Snapshot(const torch::nn::Module& module) {
  torch::NoGradGuard no_grad;
  for (const auto& p : module.parameters()) values_.push_back(p.detach().clone());
  for (const auto& b : module.buffers()) values_.push_back(b.detach().clone());
}

void Snapshot::restore(torch::nn::Module& module) const {
  torch::NoGradGuard no_grad;
  size_t i = 0;
  for (auto& p : module.parameters()) p.copy_(values_.at(i++));
  for (auto& b : module.buffers()) b.copy_(values_.at(i++));
}

torch::Tensor restrict_logits(const torch::Tensor& logits, const torch::Tensor& allowed) {
  if (!allowed.defined()) return logits;
  return logits.masked_fill(allowed.logical_not(), -std::numeric_limits<float>::infinity());
}

EvalResult evaluate(Model& model, const Dataset& data, const torch::Tensor& allowed) {
  EvalResult result;
  const int64_t n = data.size();
  if (n == 0) return result;
  torch::NoGradGuard no_grad;
  const bool was_training = model.is_training();
  model.eval();
  double loss_sum = 0.0;
  int64_t correct = 0;
  constexpr int64_t kChunk = 1024;
  for (int64_t start = 0; start < n; start += kChunk) {
    const int64_t end = std::min(n, start + kChunk);
    const torch::Tensor y = data.y.slice(0, start, end);
    const torch::Tensor logits = restrict_logits(model.forward(data.x.slice(0, start, end)), allowed);
    loss_sum += torch::nn::functional::cross_entropy(
                    logits, y, torch::nn::functional::CrossEntropyFuncOptions().reduction(torch::kSum))
                    .item<double>();
    correct += (logits.argmax(1) == y).sum().item<int64_t>();
  }
  model.train(was_training);
  result.count = n;
  result.loss = loss_sum / static_cast<double>(n);
  result.acc = static_cast<double>(correct) / static_cast<double>(n);
  return result;
}

HaltResult evaluate_halting(Model& model, const Dataset& data, double threshold) {
  HaltResult result;
  const int64_t n = data.size();
  if (n == 0) return result;
  torch::NoGradGuard no_grad;
  const bool was_training = model.is_training();
  model.eval();
  int64_t correct = 0;
  double steps_sum = 0.0;
  constexpr int64_t kChunk = 1024;
  for (int64_t start = 0; start < n; start += kChunk) {
    const int64_t end = std::min(n, start + kChunk);
    torch::Tensor steps;
    const torch::Tensor logits = model.forward_halting(data.x.slice(0, start, end), threshold, steps);
    correct += (logits.argmax(1) == data.y.slice(0, start, end)).sum().item<int64_t>();
    steps_sum += steps.to(torch::kFloat64).sum().item<double>();
  }
  model.train(was_training);
  result.acc = static_cast<double>(correct) / static_cast<double>(n);
  result.mean_steps = steps_sum / static_cast<double>(n);
  return result;
}

DigitsData load_digits_from_config(Config& cfg, const std::filesystem::path& data_dir) {
  const double val_fraction = cfg.get("task.val_fraction", 0.15);
  const auto split_seed = cfg.get<uint64_t>("task.split_seed", 0);
  if (!(val_fraction > 0.0 && val_fraction < 1.0)) throw ConfigError("task.val_fraction must be in (0, 1)");
  return load_digits(data_dir / "optdigits", val_fraction, split_seed);
}

torch::Tensor index_tensor(const std::vector<int64_t>& order, int64_t begin, int64_t end) {
  return torch::from_blob(const_cast<int64_t*>(order.data() + begin), {end - begin}, torch::kInt64).clone();
}

bool is_finite(const torch::Tensor& scalar) { return std::isfinite(scalar.item<double>()); }

void save_checkpoint(const Model& model, const std::filesystem::path& path) {
  torch::serialize::OutputArchive archive;
  model.save(archive);
  archive.save_to(path.string());
}

nlohmann::json model_info(const Model& model, int64_t seq_len) {
  int64_t total = 0;
  for (const auto& p : model.parameters()) total += p.numel();
  nlohmann::json info = {{"model", model.describe()},
                         {"params", model.learned_params()},
                         {"params_allocated", total},
                         {"macs", model.macs(seq_len)},
                         {"stats", model.stats()}};
  const nlohmann::json structure = model.structure();
  if (!structure.empty()) info["structure"] = structure;
  return info;
}

}  // namespace abpnn
