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

// [N, N] 0/1 selector of edges j -> i by layer relation: +1 forward, 0 lateral, -1 backward.
torch::Tensor direction_selector(const LayerGrid& grid, int direction) {
  const int64_t n = grid.neurons();
  const torch::Tensor layer = torch::arange(n, torch::kInt64).div(grid.width, "floor");
  const torch::Tensor target = layer.unsqueeze(1), source = layer.unsqueeze(0);
  torch::Tensor sel = direction > 0 ? target.gt(source) : direction < 0 ? target.lt(source) : target.eq(source);
  if (direction == 0) sel = sel.logical_and(torch::eye(n, torch::kBool).logical_not());
  return sel.to(torch::kFloat32);
}

}  // namespace

FeedbackMode parse_feedback(const std::string& name) {
  if (name == "driving") return FeedbackMode::Driving;
  if (name == "modulatory") return FeedbackMode::Modulatory;
  if (name == "predictive") return FeedbackMode::Predictive;
  throw ConfigError("unknown model.feedback '" + name + "' (expected driving, modulatory or predictive)");
}

const char* feedback_name(FeedbackMode mode) {
  return mode == FeedbackMode::Driving ? "driving" : mode == FeedbackMode::Modulatory ? "modulatory" : "predictive";
}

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
  if (options_.constrain_every < 1) throw ConfigError("model.constrain_every must be positive");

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
  }
  weight_ = register_parameter("weight", w, options_.train_edges);
  bias_ = register_parameter("bias", torch::zeros({n}), options_.train_edges);
  mask_ = register_buffer("mask", topology.mask);
  forward_sel_ = register_buffer("forward_selector", direction_selector(grid_, +1));
  backward_sel_ = register_buffer("backward_selector", direction_selector(grid_, -1));
  lateral_sel_ = register_buffer("lateral_selector", direction_selector(grid_, 0));
  if (options_.feedback == FeedbackMode::Modulatory) {
    gamma_raw_ = register_parameter("gamma", torch::zeros({n}), options_.train_edges);  // gamma = 0.5
  }
  readout_ = register_module("readout", torch::nn::Linear(options_.width, num_classes_));
  init_linear(readout_);

  initial_radius_ = spectral_radius();
  if (options_.spectral_radius > 0.0) recurrent_scale_ = enforce_radius(options_.spectral_radius);
}

torch::Tensor AbpnnNet::strengths() const { return weight_ * mask_; }

torch::Tensor AbpnnNet::gamma() const { return gamma_raw_.defined() ? torch::sigmoid(gamma_raw_) : torch::Tensor(); }

torch::Tensor AbpnnNet::linearized_operator() const {
  const torch::Tensor s = strengths();
  switch (options_.feedback) {
    case FeedbackMode::Driving:
      return s;
    case FeedbackMode::Modulatory:
      return s * forward_sel_;
    case FeedbackMode::Predictive: {
      const torch::Tensor f = s * forward_sel_;
      return f - torch::matmul(f, s * backward_sel_) + s * lateral_sel_;
    }
  }
  return s;
}

double AbpnnNet::spectral_radius() const { return spectral_radius_of(linearized_operator()); }

double AbpnnNet::enforce_radius(double target) {
  torch::NoGradGuard no_grad;
  double radius = spectral_radius();
  if (radius <= target) return 1.0;
  const torch::Tensor recurrent = backward_sel_ + lateral_sel_;
  const torch::Tensor forward_part = weight_ * (1.0 - recurrent);
  const torch::Tensor recurrent_part = weight_ * recurrent;
  double scale = 1.0;
  for (int it = 0; it < 200 && radius > target; ++it) {
    scale *= std::max(0.5, 0.99 * target / radius);
    weight_.copy_(forward_part + scale * recurrent_part);
    radius = spectral_radius();
  }
  if (radius > target) throw std::runtime_error("could not reach the target spectral radius");
  return scale;
}

void AbpnnNet::on_step_end(int64_t step) {
  if (options_.constrain_radius <= 0.0 || !options_.train_edges || (step + 1) % options_.constrain_every != 0) return;
  if (enforce_radius(options_.constrain_radius) != 1.0) ++enforcements_;
}

void AbpnnNet::on_checkpoint() {
  if (options_.constrain_radius <= 0.0 || !options_.train_edges) return;
  if (enforce_radius(options_.constrain_radius) != 1.0) ++enforcements_;
}

AbpnnNet::Prepared AbpnnNet::prepare(const torch::Tensor& input) const {
  TORCH_CHECK(input.dim() == 2 && input.size(1) == grid_.width, "ABPNN expects input of shape [B, ", grid_.width, "]");
  const int64_t batch = input.size(0), n = grid_.neurons(), w = grid_.width;
  Prepared p;
  p.input = input;
  const torch::Tensor s = strengths();
  switch (options_.feedback) {
    case FeedbackMode::Driving:
      p.all_t = s.t();
      break;
    case FeedbackMode::Modulatory:
      p.forward_t = (s * forward_sel_).t();
      p.recurrent_t = (s * (backward_sel_ + lateral_sel_)).t();
      p.gamma = torch::sigmoid(gamma_raw_);
      break;
    case FeedbackMode::Predictive:
      p.forward_t = (s * forward_sel_).t();
      p.backward_t = (s * backward_sel_).t();
      p.lateral_t = (s * lateral_sel_).t();
      break;
  }
  if (options_.clamp_input) p.drive = bias_;
  else p.drive = torch::cat({input, torch::zeros({batch, n - w}, input.options())}, 1) + bias_;
  return p;
}

torch::Tensor AbpnnNet::initial_state(const Prepared& p) const {
  const int64_t batch = p.input.size(0), n = grid_.neurons(), w = grid_.width;
  if (options_.clamp_input) return torch::cat({p.input, torch::zeros({batch, n - w}, p.input.options())}, 1);
  return torch::zeros({batch, n}, p.input.options());
}

torch::Tensor AbpnnNet::advance(const Prepared& p, const torch::Tensor& x) const {
  torch::Tensor g;
  switch (options_.feedback) {
    case FeedbackMode::Driving:
      g = activate(torch::addmm(p.drive, x, p.all_t), options_.activation);
      break;
    case FeedbackMode::Modulatory:
      g = activate(torch::addmm(p.drive, x, p.forward_t), options_.activation) *
          (1.0 + p.gamma * torch::tanh(torch::matmul(x, p.recurrent_t)));
      break;
    case FeedbackMode::Predictive: {
      const torch::Tensor error = x - torch::matmul(x, p.backward_t);
      g = activate(torch::addmm(p.drive, error, p.forward_t) + torch::matmul(x, p.lateral_t), options_.activation);
      break;
    }
  }
  torch::Tensor next = options_.alpha == 1.0 ? g : torch::lerp(x, g, options_.alpha);
  if (options_.clamp_input) next = torch::cat({p.input, next.slice(1, grid_.width, grid_.neurons())}, 1);
  return next;
}

torch::Tensor AbpnnNet::settle(const torch::Tensor& input, int64_t steps, std::vector<torch::Tensor>* trajectory) const {
  const Prepared p = prepare(input);
  torch::Tensor x = initial_state(p);
  for (int64_t t = 0; t < steps; ++t) {
    x = advance(p, x);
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

torch::Tensor AbpnnNet::forward_halting(const torch::Tensor& input, double threshold, torch::Tensor& steps) {
  torch::NoGradGuard no_grad;
  const Prepared p = prepare(input);
  torch::Tensor x = initial_state(p);
  torch::Tensor result = x.clone();
  torch::Tensor done = torch::zeros({input.size(0)}, torch::TensorOptions().dtype(torch::kBool));
  steps = torch::full({input.size(0)}, options_.steps, torch::kInt64);
  for (int64_t t = 1; t <= options_.steps; ++t) {
    const torch::Tensor next = advance(p, x);
    const torch::Tensor residual = (next - x).pow(2).mean(1).sqrt();
    // Examples that stop now, plus every example still running at the last step.
    torch::Tensor stop = residual.lt(threshold).logical_and(done.logical_not());
    if (t == options_.steps) stop = done.logical_not();
    steps.masked_fill_(stop.logical_and(residual.lt(threshold)), t);
    result = torch::where(stop.unsqueeze(1), next, result);
    done = done.logical_or(stop);
    x = next;
    if (done.all().item<bool>()) break;
  }
  return readout_->forward(output_layer(result));
}

void AbpnnNet::record_dynamics(const std::vector<torch::Tensor>& trajectory) {
  torch::NoGradGuard no_grad;
  const size_t k = trajectory.size();
  residual_curve_.clear();
  for (size_t t = 0; t < k; ++t) {
    const torch::Tensor change = t == 0 ? trajectory[0] : trajectory[t] - trajectory[t - 1];
    residual_curve_.push_back(change.pow(2).mean(1).sqrt().mean().item<double>());
  }
  const torch::Tensor& last = trajectory[k - 1];
  activation_rms_ = last.pow(2).mean().sqrt().item<double>();
  residual_ = residual_curve_.back();
  if (k >= 3) {
    // Fraction of neurons whose change reverses direction between the last two steps.
    const torch::Tensor step = last - trajectory[k - 2];
    const torch::Tensor before = trajectory[k - 2] - trajectory[k - 3];
    oscillation_ = (step * before).lt(0).to(torch::kFloat64).mean().item<double>();
  }
}

int64_t AbpnnNet::active_edges() const { return static_cast<int64_t>(std::llround(mask_.sum().item<double>())); }

double AbpnnNet::macs(int64_t) const {
  return static_cast<double>(options_.steps * active_edges() + grid_.width * num_classes_);
}

int64_t AbpnnNet::learned_params() const {
  int64_t n = grid_.width * num_classes_ + num_classes_;
  if (options_.train_edges) {
    // In clamp mode layer 1's biases have no effect and are not counted.
    n += active_edges() + grid_.neurons() - (options_.clamp_input ? grid_.width : 0);
    if (gamma_raw_.defined()) n += gamma_raw_.numel();
  }
  return n;
}

std::string AbpnnNet::describe() const {
  std::ostringstream os;
  os << "abpnn " << grid_.layers << "x" << grid_.width << ", K " << options_.steps << ", alpha " << options_.alpha << ", "
     << activation_name(options_.activation) << ", " << (options_.clamp_input ? "clamp" : "drive") << ", "
     << feedback_name(options_.feedback) << ", " << active_edges() << " edges (";
  for (int c = 0; c < kEdgeClasses; ++c) os << (c ? " " : "") << edge_class_key(c) << " " << counts_[c];
  os << ")";
  if (options_.constrain_radius > 0.0) os << ", radius <= " << options_.constrain_radius << " in training";
  if (!options_.train_edges) os << ", reservoir";
  return os.str();
}

nlohmann::json AbpnnNet::stats() const {
  return {{"spectral_radius", spectral_radius()},
          {"residual", residual_},
          {"residual_curve", residual_curve_},
          {"activation_rms", activation_rms_},
          {"oscillation", oscillation_},
          {"radius_enforcements", enforcements_}};
}

nlohmann::json AbpnnNet::structure() const {
  nlohmann::json edges, capacity;
  for (int c = 0; c < kEdgeClasses; ++c) {
    edges[edge_class_key(c)] = counts_[c];
    capacity[edge_class_key(c)] = capacity_[c];
  }
  return {{"edges", edges},
          {"possible_edges", capacity},
          {"feedback", feedback_name(options_.feedback)},
          {"initial_spectral_radius", initial_radius_},
          {"recurrent_scale", recurrent_scale_}};
}

}  // namespace abpnn
