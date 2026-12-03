#include "abpnn/train/optim.hpp"

#include <cmath>
#include <stdexcept>

namespace abpnn {

AdamW::AdamW(const std::vector<torch::Tensor>& params, AdamWOptions options) : options_(options) {
  torch::NoGradGuard no_grad;
  for (const auto& p : params) {
    if (!p.requires_grad()) continue;
    State s;
    s.param = p;
    s.m = torch::zeros_like(p);
    s.v = torch::zeros_like(p);
    s.decay = options_.decay_all || p.dim() >= 2;
    states_.push_back(std::move(s));
    params_.push_back(p);
  }
}

void AdamW::zero_grad() {
  for (auto& s : states_) {
    if (s.param.grad().defined()) s.param.mutable_grad().reset();
  }
}

void AdamW::step() {
  torch::NoGradGuard no_grad;
  for (auto& s : states_) {
    const torch::Tensor& grad = s.param.grad();
    if (!grad.defined()) continue;
    ++s.step;
    const double bias_correction1 = 1.0 - std::pow(options_.beta1, static_cast<double>(s.step));
    const double bias_correction2 = 1.0 - std::pow(options_.beta2, static_cast<double>(s.step));
    if (s.decay && options_.weight_decay != 0.0) {
      const double decay = options_.lr * options_.weight_decay;
      if (s.lr_scale.defined()) s.param.mul_((s.lr_scale * -decay).add_(1.0));
      else s.param.mul_(1.0 - decay);
    }
    s.m.mul_(options_.beta1).add_(grad, 1.0 - options_.beta1);
    s.v.mul_(options_.beta2).addcmul_(grad, grad, 1.0 - options_.beta2);
    const torch::Tensor denom = (s.v.sqrt() / std::sqrt(bias_correction2)).add_(options_.eps);
    const double step_size = options_.lr / bias_correction1;
    if (s.lr_scale.defined()) s.param.addcdiv_(s.m * s.lr_scale, denom, -step_size);
    else s.param.addcdiv_(s.m, denom, -step_size);
  }
}

AdamW::State& AdamW::state_for(const torch::Tensor& param) {
  for (auto& s : states_) {
    if (s.param.unsafeGetTensorImpl() == param.unsafeGetTensorImpl()) return s;
  }
  throw std::invalid_argument("AdamW: tensor is not one of the optimizer's parameters");
}

const AdamW::State& AdamW::state_for(const torch::Tensor& param) const {
  return const_cast<AdamW*>(this)->state_for(param);
}

void AdamW::reset_state(const torch::Tensor& param, const torch::Tensor& flat_indices) {
  torch::NoGradGuard no_grad;
  State& s = state_for(param);
  s.m.view(-1).index_fill_(0, flat_indices, 0.0);
  s.v.view(-1).index_fill_(0, flat_indices, 0.0);
}

void AdamW::set_lr_scale(const torch::Tensor& param, const torch::Tensor& scale) {
  State& s = state_for(param);
  if (!scale.sizes().equals(param.sizes())) throw std::invalid_argument("AdamW: lr scale must match the parameter's shape");
  s.lr_scale = scale.detach().clone();
}

const torch::Tensor& AdamW::exp_avg(const torch::Tensor& param) const { return state_for(param).m; }

const torch::Tensor& AdamW::exp_avg_sq(const torch::Tensor& param) const { return state_for(param).v; }

double clip_grad_norm(const std::vector<torch::Tensor>& params, double max_norm) {
  torch::NoGradGuard no_grad;
  double total_sq = 0.0;
  for (const auto& p : params) {
    if (p.grad().defined()) total_sq += p.grad().pow(2).sum().item<double>();
  }
  const double norm = std::sqrt(total_sq);
  if (max_norm > 0.0 && norm > max_norm) {
    const double scale = max_norm / (norm + 1e-6);
    for (const auto& p : params) {
      if (p.grad().defined()) p.mutable_grad().mul_(scale);
    }
  }
  return norm;
}

}  // namespace abpnn
