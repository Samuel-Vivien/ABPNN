#include "abpnn/models/mlp.hpp"

#include <sstream>

#include "abpnn/common/config.hpp"

namespace abpnn {

SkipMode parse_skip(const std::string& name) {
  if (name == "none") return SkipMode::None;
  if (name == "residual") return SkipMode::Residual;
  if (name == "dense") return SkipMode::Dense;
  throw ConfigError("unknown model.skip '" + name + "' (expected none, residual or dense)");
}

MLP::MLP(int64_t in_features, std::vector<int64_t> hidden, int64_t num_classes, Activation activation, SkipMode skip)
    : in_features_(in_features),
      widths_(std::move(hidden)),
      num_classes_(num_classes),
      activation_(activation),
      skip_(skip) {
  if (widths_.empty()) throw ConfigError("model.hidden must list at least one layer width");
  int64_t previous = in_features;
  int64_t concatenated = in_features;
  for (size_t l = 0; l < widths_.size(); ++l) {
    if (widths_[l] < 1) throw ConfigError("model.hidden widths must be positive");
    const int64_t fan_in = skip_ == SkipMode::Dense ? concatenated : previous;
    torch::nn::Linear layer = register_module("hidden" + std::to_string(l), torch::nn::Linear(fan_in, widths_[l]));
    init_linear(layer);
    layers_.push_back(layer);
    fan_in_.push_back(fan_in);
    previous = widths_[l];
    concatenated += widths_[l];
  }
  readout_ = register_module("readout", torch::nn::Linear(previous, num_classes));
  init_linear(readout_);
}

torch::Tensor MLP::forward(const torch::Tensor& x) {
  torch::Tensor h = x;
  std::vector<torch::Tensor> history{x};
  for (auto& layer : layers_) {
    const torch::Tensor input = skip_ == SkipMode::Dense ? torch::cat(history, 1) : h;
    torch::Tensor next = activate(layer->forward(input), activation_);
    if (skip_ == SkipMode::Residual && next.size(1) == h.size(1)) next = next + h;
    h = next;
    if (skip_ == SkipMode::Dense) history.push_back(h);
  }
  return readout_->forward(h);
}

double MLP::macs(int64_t) const {
  double total = 0.0;
  for (size_t l = 0; l < widths_.size(); ++l) total += static_cast<double>(fan_in_[l] * widths_[l]);
  return total + static_cast<double>(widths_.back() * num_classes_);
}

std::string MLP::describe() const {
  std::ostringstream os;
  os << "mlp " << in_features_;
  for (int64_t w : widths_) os << "-" << w;
  os << " -> " << num_classes_ << " (" << activation_name(activation_) << ", skip "
     << (skip_ == SkipMode::None ? "none" : skip_ == SkipMode::Residual ? "residual" : "dense") << ")";
  return os.str();
}

}  // namespace abpnn
