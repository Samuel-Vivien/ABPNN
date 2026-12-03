#include "abpnn/models/sparse_mlp.hpp"

#include <cmath>
#include <limits>
#include <numbers>
#include <sstream>

#include "abpnn/common/config.hpp"
#include "abpnn/train/optim.hpp"

namespace abpnn {

SparseMode parse_sparse_mode(const std::string& name) {
  if (name == "static") return SparseMode::Static;
  if (name == "set") return SparseMode::Set;
  if (name == "rigl") return SparseMode::RigL;
  throw ConfigError("unknown model.mode '" + name + "' (expected static, set or rigl)");
}

std::vector<int64_t> allocate_edges(const std::vector<std::pair<int64_t, int64_t>>& shapes, int64_t budget,
                                    const std::string& distribution) {
  int64_t total = 0;
  for (const auto& [out, in] : shapes) total += out * in;
  if (shapes.empty() || budget < 1 || budget > total) {
    throw ConfigError("model.edge_budget must be between 1 and " + std::to_string(total));
  }
  const size_t n_layers = shapes.size();
  std::vector<double> raw(n_layers, 1.0);  // Uniform: the same density everywhere.
  if (distribution == "erk") {
    // Erdos-Renyi-Kernel: density proportional to (fan_in + fan_out) / (fan_in * fan_out).
    for (size_t l = 0; l < n_layers; ++l) {
      const auto [out, in] = shapes[l];
      raw[l] = static_cast<double>(out + in) / static_cast<double>(out * in);
    }
  } else if (distribution != "uniform") {
    throw ConfigError("unknown model.distribution '" + distribution + "' (expected erk or uniform)");
  }

  // Find the scale so that sum(min(1, scale * raw) * size) == budget. Layers that would exceed
  // density 1 become dense and drop out of the scaling.
  std::vector<bool> dense(n_layers, false);
  double scale = 0.0;
  for (;;) {
    double remaining = static_cast<double>(budget), weighted = 0.0;
    for (size_t l = 0; l < n_layers; ++l) {
      const double size = static_cast<double>(shapes[l].first * shapes[l].second);
      if (dense[l]) remaining -= size;
      else weighted += raw[l] * size;
    }
    if (weighted == 0.0) break;
    scale = remaining / weighted;
    bool changed = false;
    for (size_t l = 0; l < n_layers; ++l) {
      if (!dense[l] && scale * raw[l] > 1.0) {
        dense[l] = true;
        changed = true;
      }
    }
    if (!changed) break;
  }

  std::vector<int64_t> counts(n_layers);
  int64_t assigned = 0;
  size_t largest = n_layers;
  for (size_t l = 0; l < n_layers; ++l) {
    const int64_t size = shapes[l].first * shapes[l].second;
    counts[l] = dense[l] ? size : std::llround(scale * raw[l] * static_cast<double>(size));
    assigned += counts[l];
    if (!dense[l] && (largest == n_layers || size > shapes[largest].first * shapes[largest].second)) largest = l;
  }
  if (largest < n_layers) counts[largest] += budget - assigned;  // Absorb rounding.
  for (size_t l = 0; l < n_layers; ++l) {
    if (counts[l] < 0 || counts[l] > shapes[l].first * shapes[l].second) {
      throw ConfigError("edge allocation failed; check model.edge_budget");
    }
  }
  return counts;
}

SparseMLP::SparseMLP(int64_t in_features, int64_t num_classes, SparseOptions options)
    : options_(std::move(options)), in_features_(in_features), num_classes_(num_classes), rng_(options_.seed) {
  if (options_.hidden.empty()) throw ConfigError("model.hidden must list at least one layer width");
  if (options_.mode != SparseMode::Static && options_.update_interval < 1) {
    throw ConfigError("model.update_interval must be positive");
  }
  int64_t previous = in_features;
  for (int64_t width : options_.hidden) {
    shapes_.emplace_back(width, previous);
    previous = width;
  }
  const auto counts = allocate_edges(shapes_, options_.edge_budget, options_.distribution);

  torch::NoGradGuard no_grad;
  for (size_t l = 0; l < shapes_.size(); ++l) {
    const auto [out, in] = shapes_[l];
    std::vector<float> mask_values(static_cast<size_t>(out * in), 0.0f);
    for (int64_t idx : rng_.sample(out * in, counts[l])) mask_values[static_cast<size_t>(idx)] = 1.0f;
    torch::Tensor mask = torch::from_blob(mask_values.data(), {out, in}, torch::kFloat32).clone();
    // Glorot uniform computed from the expected active fan-in and fan-out.
    const double density = static_cast<double>(counts[l]) / static_cast<double>(out * in);
    const double bound = std::sqrt(6.0 / std::max(1e-12, density * static_cast<double>(in + out)));
    torch::Tensor weight = torch::empty({out, in}).uniform_(-bound, bound) * mask;
    const std::string suffix = std::to_string(l);
    weights_.push_back(register_parameter("weight" + suffix, weight));
    biases_.push_back(register_parameter("bias" + suffix, torch::zeros({out})));
    masks_.push_back(register_buffer("mask" + suffix, mask));
    effective_.emplace_back();
  }
  readout_ = register_module("readout", torch::nn::Linear(previous, num_classes));
  init_linear(readout_);
}

torch::Tensor SparseMLP::forward(const torch::Tensor& x) {
  torch::Tensor h = x;
  for (size_t l = 0; l < weights_.size(); ++l) {
    torch::Tensor w = weights_[l] * masks_[l];
    if (retain_dense_grad_ && w.requires_grad()) {
      w.retain_grad();  // RigL grows edges by the gradient of the masked weight, which is dense.
      effective_[l] = w;
    }
    h = activate(torch::nn::functional::linear(h, w, biases_[l]), options_.activation);
  }
  return readout_->forward(h);
}

double SparseMLP::macs(int64_t) const {
  return static_cast<double>(active_edges() + options_.hidden.back() * num_classes_);
}

int64_t SparseMLP::learned_params() const {
  int64_t n = active_edges();
  for (const auto& b : biases_) n += b.numel();
  for (const auto& p : readout_->parameters()) n += p.numel();
  return n;
}

std::string SparseMLP::describe() const {
  std::ostringstream os;
  os << "sparse_mlp " << in_features_;
  for (int64_t w : options_.hidden) os << "-" << w;
  os << " -> " << num_classes_ << " (" << options_.edge_budget << " edges, " << options_.distribution << ", "
     << (options_.mode == SparseMode::Static ? "static" : options_.mode == SparseMode::Set ? "set" : "rigl") << ", "
     << activation_name(options_.activation) << ")";
  return os.str();
}

void SparseMLP::on_train_begin(int64_t total_steps) { total_steps_ = total_steps; }

bool SparseMLP::is_update_step(int64_t step) const {
  if (options_.mode == SparseMode::Static || step <= 0 || step % options_.update_interval != 0) return false;
  return static_cast<double>(step) < options_.end_fraction * static_cast<double>(total_steps_);
}

void SparseMLP::on_step_begin(int64_t step) {
  retain_dense_grad_ = options_.mode == SparseMode::RigL && is_update_step(step);
}

bool SparseMLP::on_after_backward(int64_t step, AdamW& optimizer) {
  if (!is_update_step(step)) return false;
  update_topology(step, optimizer);
  retain_dense_grad_ = false;
  for (auto& e : effective_) e = torch::Tensor();
  return true;  // As in RigL, the update step replaces the optimizer step.
}

void SparseMLP::update_topology(int64_t step, AdamW& optimizer) {
  torch::NoGradGuard no_grad;
  const double t_end = options_.end_fraction * static_cast<double>(total_steps_);
  const double fraction =
      0.5 * options_.drop_fraction * (1.0 + std::cos(std::numbers::pi * static_cast<double>(step) / t_end));
  constexpr float kInf = std::numeric_limits<float>::infinity();

  for (size_t l = 0; l < weights_.size(); ++l) {
    torch::Tensor mask = masks_[l].view(-1);
    torch::Tensor weight = weights_[l].view(-1);
    const auto active = static_cast<int64_t>(std::llround(mask.sum().item<double>()));
    if (active == mask.numel()) continue;  // A dense layer has nothing to rewire.
    const auto k = static_cast<int64_t>(std::floor(fraction * static_cast<double>(active)));
    if (k <= 0) continue;

    // Drop the k active edges with the smallest magnitude.
    const torch::Tensor drop_score = weight.abs().masked_fill(mask == 0, kInf);
    const torch::Tensor drop = std::get<1>(drop_score.topk(k, 0, /*largest=*/false));
    torch::Tensor next = mask.clone();
    next.index_fill_(0, drop, 0.0f);

    // Grow k edges among the inactive ones (just-dropped edges included, as in RigL).
    torch::Tensor grow_score;
    if (options_.mode == SparseMode::RigL) {
      TORCH_CHECK(effective_[l].defined() && effective_[l].grad().defined(),
                  "RigL update without a dense gradient; call on_step_begin before forward");
      grow_score = effective_[l].grad().abs().reshape(-1).clone();
    } else {
      std::vector<float> scores(static_cast<size_t>(mask.numel()));
      for (auto& s : scores) s = static_cast<float>(rng_.uniform());
      grow_score = torch::from_blob(scores.data(), {mask.numel()}, torch::kFloat32).clone();
    }
    grow_score.masked_fill_(next > 0, -kInf);
    const torch::Tensor grow = std::get<1>(grow_score.topk(k, 0, /*largest=*/true));
    next.index_fill_(0, grow, 1.0f);

    // Dropped and grown weights restart from zero with fresh optimizer state.
    const torch::Tensor changed = torch::cat({drop, grow});
    weight.index_fill_(0, changed, 0.0f);
    optimizer.reset_state(weights_[l], changed);
    rewired_ += (next != mask).sum().item<int64_t>() / 2;
    mask.copy_(next);
  }
  ++updates_;
}

int64_t SparseMLP::active_edges() const {
  int64_t n = 0;
  for (const auto& m : masks_) n += static_cast<int64_t>(std::llround(m.sum().item<double>()));
  return n;
}

nlohmann::json SparseMLP::stats() const {
  return {{"active_edges", active_edges()}, {"topology_updates", updates_}, {"rewired_edges", rewired_}};
}

}  // namespace abpnn
