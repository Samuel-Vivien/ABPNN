#include "abpnn/models/abpnn_net.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

#include "abpnn/common/config.hpp"
#include "abpnn/common/rng.hpp"

namespace abpnn {
namespace {

double spectral_radius_of(const torch::Tensor& s) {
  torch::NoGradGuard no_grad;
  return torch::linalg_eigvals(s.detach().to(torch::kFloat64)).abs().max().item<double>();
}

}  // namespace

AbpnnNet::AbpnnNet(const ModelIO& io, AbpnnOptions options)
    : options_(options), grid_{options.layers, options.width}, num_classes_(io.num_classes) {
  if (io.kind != InputKind::Features) {
    throw ConfigError("model.type 'abpnn' reads feature vectors only; token input arrives in Phase 3");
  }
  if (options_.layers < 2 || options_.width < 1) throw ConfigError("model.layers must be >= 2 and model.width >= 1");
  if (io.in_features != options_.width) {
    throw ConfigError("model.width must equal the number of input features (" + std::to_string(io.in_features) +
                      "): layer 1 has one neuron per input");
  }
  if (options_.steps < 1) throw ConfigError("model.steps must be positive");
  if (!(options_.alpha > 0.0 && options_.alpha <= 1.0)) throw ConfigError("model.alpha must be in (0, 1]");

  Rng rng(options_.seed);
  const Topology topology = sample_topology(grid_, options_.allocation, options_.edge_budget, options_.clamp_input, rng);
  counts_ = topology.counts;
  capacity_ = topology.capacity;
  const int64_t n = grid_.neurons();

  torch::Tensor w;
  {
    torch::NoGradGuard no_grad;
    const torch::Tensor& m = topology.mask;
    // Glorot uniform per edge, from the target's fan-in and the source's fan-out (§11).
    const torch::Tensor fan = m.sum(1).unsqueeze(1) + m.sum(0).unsqueeze(0);
    const torch::Tensor bound = (6.0 / fan.clamp_min(1.0)).sqrt();
    w = (torch::rand({n, n}) * 2.0 - 1.0) * bound * m;

    // Forward edges alone form no cycle, so the spectral radius comes from lateral and backward
    // edges. Scale those down until it is at most the target (§7.1, §11).
    initial_radius_ = spectral_radius_of(w);
    double radius = initial_radius_;
    if (options_.spectral_radius > 0.0 && radius > options_.spectral_radius) {
      const torch::Tensor recurrent = recurrent_selector(grid_);
      const torch::Tensor forward_part = w * (1.0 - recurrent);
      const torch::Tensor recurrent_part = w * recurrent;
      for (int it = 0; it < 200 && radius > options_.spectral_radius; ++it) {
        recurrent_scale_ *= std::max(0.5, 0.99 * options_.spectral_radius / radius);
        w = forward_part + recurrent_scale_ * recurrent_part;
        radius = spectral_radius_of(w);
      }
      if (radius > options_.spectral_radius) throw std::runtime_error("could not reach the target spectral radius");
    }
  }
  weight_ = register_parameter("weight", w, options_.train_edges);
  bias_ = register_parameter("bias", torch::zeros({n}), options_.train_edges);
  mask_ = register_buffer("mask", topology.mask);
  readout_ = register_module("readout", torch::nn::Linear(options_.width, num_classes_));
  init_linear(readout_);
}

torch::Tensor AbpnnNet::strengths() const { return weight_ * mask_; }

torch::Tensor AbpnnNet::settle(const torch::Tensor& input, int64_t steps, std::vector<torch::Tensor>* trajectory) const {
  TORCH_CHECK(input.dim() == 2 && input.size(1) == grid_.width, "ABPNN expects input of shape [B, ", grid_.width, "]");
  const int64_t batch = input.size(0), n = grid_.neurons(), w = grid_.width;
  const torch::Tensor strengths_t = strengths().t();  // z = x S^T for row-vector states.
  const torch::Tensor rest = torch::zeros({batch, n - w}, input.options());
  torch::Tensor drive, x;
  if (options_.clamp_input) {
    drive = bias_;
    x = torch::cat({input, rest}, 1);
  } else {
    drive = torch::cat({input, rest}, 1) + bias_;
    x = torch::zeros({batch, n}, input.options());
  }
  for (int64_t t = 0; t < steps; ++t) {
    const torch::Tensor f = activate(torch::addmm(drive, x, strengths_t), options_.activation);
    torch::Tensor next = options_.alpha == 1.0 ? f : torch::lerp(x, f, options_.alpha);
    if (options_.clamp_input) next = torch::cat({input, next.slice(1, w, n)}, 1);
    x = next;
    if (trajectory) trajectory->push_back(x);
  }
  return x;
}

torch::Tensor AbpnnNet::output_layer(const torch::Tensor& state) const {
  return state.slice(1, (grid_.layers - 1) * grid_.width, grid_.neurons());
}

torch::Tensor AbpnnNet::forward(const torch::Tensor& x) {
  if (is_training()) return readout_->forward(output_layer(settle(x, options_.steps)));
  std::vector<torch::Tensor> trajectory;
  const torch::Tensor state = settle(x, options_.steps, &trajectory);
  record_dynamics(trajectory);
  return readout_->forward(output_layer(state));
}

void AbpnnNet::record_dynamics(const std::vector<torch::Tensor>& trajectory) {
  torch::NoGradGuard no_grad;
  const size_t k = trajectory.size();
  const torch::Tensor& last = trajectory[k - 1];
  activation_rms_ = last.pow(2).mean().sqrt().item<double>();
  if (k >= 2) {
    const torch::Tensor step = last - trajectory[k - 2];
    residual_ = step.pow(2).mean(1).sqrt().mean().item<double>();
    if (k >= 3) {
      // Fraction of neurons whose change reverses direction between the last two steps.
      const torch::Tensor before = trajectory[k - 2] - trajectory[k - 3];
      oscillation_ = (step * before).lt(0).to(torch::kFloat64).mean().item<double>();
    }
  }
}

double AbpnnNet::spectral_radius() const { return spectral_radius_of(strengths()); }

int64_t AbpnnNet::active_edges() const { return static_cast<int64_t>(std::llround(mask_.sum().item<double>())); }

double AbpnnNet::macs(int64_t) const {
  return static_cast<double>(options_.steps * active_edges() + grid_.width * num_classes_);
}

int64_t AbpnnNet::learned_params() const {
  int64_t n = grid_.width * num_classes_ + num_classes_;
  if (options_.train_edges) {
    // In clamp mode layer 1's biases have no effect and are not counted.
    n += active_edges() + grid_.neurons() - (options_.clamp_input ? grid_.width : 0);
  }
  return n;
}

std::string AbpnnNet::describe() const {
  std::ostringstream os;
  os << "abpnn " << grid_.layers << "x" << grid_.width << ", K " << options_.steps << ", alpha " << options_.alpha << ", "
     << activation_name(options_.activation) << ", " << (options_.clamp_input ? "clamp" : "drive") << ", "
     << active_edges() << " edges (";
  for (int c = 0; c < kEdgeClasses; ++c) os << (c ? " " : "") << edge_class_key(c) << " " << counts_[c];
  os << ")";
  if (!options_.train_edges) os << ", reservoir";
  return os.str();
}

nlohmann::json AbpnnNet::stats() const {
  return {{"spectral_radius", spectral_radius()},
          {"residual", residual_},
          {"activation_rms", activation_rms_},
          {"oscillation", oscillation_}};
}

nlohmann::json AbpnnNet::structure() const {
  nlohmann::json edges, capacity;
  for (int c = 0; c < kEdgeClasses; ++c) {
    edges[edge_class_key(c)] = counts_[c];
    capacity[edge_class_key(c)] = capacity_[c];
  }
  return {{"edges", edges},
          {"possible_edges", capacity},
          {"initial_spectral_radius", initial_radius_},
          {"recurrent_scale", recurrent_scale_}};
}

}  // namespace abpnn
