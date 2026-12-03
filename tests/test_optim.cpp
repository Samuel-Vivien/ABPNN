#include "abpnn/train/optim.hpp"
#include "test_framework.hpp"

using namespace abpnn;

TEST_CASE(adamw_matches_libtorch_adamw) {
  torch::manual_seed(0);
  const torch::Tensor w0 = torch::randn({5, 3}), b0 = torch::randn({5});
  const torch::Tensor x = torch::randn({8, 3}), y = torch::randn({8, 5});
  auto loss_of = [&](const torch::Tensor& w, const torch::Tensor& b) {
    return (torch::matmul(x, w.t()) + b - y).pow(2).mean();
  };

  torch::Tensor w1 = w0.clone().requires_grad_(true), b1 = b0.clone().requires_grad_(true);
  AdamWOptions options;
  options.lr = 0.01;
  options.weight_decay = 0.1;
  options.decay_all = true;  // torch::optim::AdamW decays every parameter.
  AdamW ours({w1, b1}, options);

  torch::Tensor w2 = w0.clone().requires_grad_(true), b2 = b0.clone().requires_grad_(true);
  torch::optim::AdamW reference({w2, b2}, torch::optim::AdamWOptions(0.01).weight_decay(0.1));

  for (int i = 0; i < 20; ++i) {
    ours.zero_grad();
    loss_of(w1, b1).backward();
    ours.step();
    reference.zero_grad();
    loss_of(w2, b2).backward();
    reference.step();
  }
  EXPECT(torch::allclose(w1, w2, 1e-5, 1e-6));
  EXPECT(torch::allclose(b1, b2, 1e-5, 1e-6));
}

TEST_CASE(adamw_decays_only_matrices_by_default) {
  torch::Tensor w = torch::ones({2, 2}).requires_grad_(true), b = torch::ones({2}).requires_grad_(true);
  AdamWOptions options;
  options.lr = 0.1;
  options.weight_decay = 0.5;
  AdamW opt({w, b}, options);
  w.mutable_grad() = torch::zeros({2, 2});
  b.mutable_grad() = torch::zeros({2});
  opt.step();
  EXPECT_NEAR(w[0][0].item<double>(), 1.0 - 0.1 * 0.5, 1e-6);
  EXPECT_NEAR(b[0].item<double>(), 1.0, 1e-7);
}

TEST_CASE(adamw_reset_state_clears_selected_moments) {
  torch::Tensor w = torch::zeros({4}).requires_grad_(true);
  AdamW opt({w}, AdamWOptions{});
  w.mutable_grad() = torch::ones({4});
  opt.step();
  opt.reset_state(w, torch::tensor({1, 3}, torch::kInt64));
  const torch::Tensor m = opt.exp_avg(w);
  EXPECT(m[0].item<float>() > 0.0f && m[2].item<float>() > 0.0f);
  EXPECT_EQ(m[1].item<float>(), 0.0f);
  EXPECT_EQ(opt.exp_avg_sq(w)[3].item<float>(), 0.0f);
}

TEST_CASE(adamw_lr_scale_freezes_protected_weights) {
  torch::Tensor w = torch::zeros({3}).requires_grad_(true);
  AdamW opt({w}, AdamWOptions{});
  opt.set_lr_scale(w, torch::tensor({1.0f, 0.0f, 0.5f}));
  w.mutable_grad() = torch::ones({3});
  opt.step();
  EXPECT(w[0].item<float>() < 0.0f);
  EXPECT_EQ(w[1].item<float>(), 0.0f);
  EXPECT_NEAR(w[2].item<float>(), 0.5 * w[0].item<float>(), 1e-7);
}

TEST_CASE(clip_grad_norm_rescales_to_the_limit) {
  torch::Tensor a = torch::zeros({2}).requires_grad_(true), b = torch::zeros({1}).requires_grad_(true);
  a.mutable_grad() = torch::tensor({3.0f, 0.0f});
  b.mutable_grad() = torch::tensor({4.0f});
  const double norm = clip_grad_norm({a, b}, 1.0);
  EXPECT_NEAR(norm, 5.0, 1e-6);
  EXPECT_NEAR(a.grad()[0].item<float>(), 0.6, 1e-5);
  EXPECT_NEAR(b.grad()[0].item<float>(), 0.8, 1e-5);
}
