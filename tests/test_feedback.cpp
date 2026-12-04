// Phase 2: feedback modes (§7.2), the training-time spectral constraint, adaptive halting (§4.6),
// and the contrast statistics used for H3.

#include "abpnn/common/stats.hpp"
#include "abpnn/models/abpnn_net.hpp"
#include "test_framework.hpp"

using namespace abpnn;

namespace {

ModelIO features(int64_t in, int64_t classes) {
  ModelIO io;
  io.kind = InputKind::Features;
  io.in_features = in;
  io.num_classes = classes;
  return io;
}

AbpnnOptions tiny(FeedbackMode mode) {
  AbpnnOptions o;
  o.layers = 3;
  o.width = 3;
  o.edge_budget = 50;
  o.steps = 4;
  o.feedback = mode;
  o.seed = 7;
  return o;
}

// One update written out from the definitions in §7.2, for state x [B, N] and input I on layer 1.
torch::Tensor reference_step(AbpnnNet& net, const torch::Tensor& input, const torch::Tensor& x) {
  const int64_t n = net.grid().neurons(), w = net.grid().width;
  const torch::Tensor s = net.strengths();
  const torch::Tensor layer = torch::arange(n, torch::kInt64).div(w, "floor");
  const torch::Tensor target = layer.unsqueeze(1), source = layer.unsqueeze(0);
  const torch::Tensor fwd = s * target.gt(source), bwd = s * target.lt(source), lat = s * target.eq(source);
  const torch::Tensor drive = torch::cat({input, torch::zeros({input.size(0), n - w}, input.options())}, 1) + net.bias();
  torch::Tensor g;
  switch (net.options().feedback) {
    case FeedbackMode::Driving:
      g = torch::tanh(torch::matmul(x, s.t()) + drive);
      break;
    case FeedbackMode::Modulatory:
      g = torch::tanh(torch::matmul(x, fwd.t()) + drive) * (1 + net.gamma() * torch::tanh(torch::matmul(x, (bwd + lat).t())));
      break;
    case FeedbackMode::Predictive: {
      const torch::Tensor e = x - torch::matmul(x, bwd.t());
      g = torch::tanh(torch::matmul(e, fwd.t()) + torch::matmul(x, lat.t()) + drive);
      break;
    }
  }
  const double a = net.options().alpha;
  return (1 - a) * x + a * g;
}

}  // namespace

TEST_CASE(feedback_modes_follow_their_definitions) {
  for (const FeedbackMode mode : {FeedbackMode::Driving, FeedbackMode::Modulatory, FeedbackMode::Predictive}) {
    AbpnnNet net(features(3, 2), tiny(mode));
    net.to(torch::kFloat64);
    torch::NoGradGuard no_grad;
    net.bias().uniform_(-0.5, 0.5);
    const torch::Tensor input = torch::rand({4, 3}, torch::kFloat64);
    const torch::Tensor x = torch::rand({4, 9}, torch::kFloat64) * 2 - 1;
    EXPECT(torch::allclose(net.advance_state(input, x), reference_step(net, input, x), 1e-12, 1e-12));
    // settle() is K applications of the same update from rest.
    torch::Tensor state = torch::zeros({4, 9}, torch::kFloat64);
    for (int t = 0; t < 4; ++t) state = reference_step(net, input, state);
    EXPECT(torch::allclose(net.settle(input, 4), state, 1e-12, 1e-12));
  }
}

TEST_CASE(linearized_operator_matches_the_jacobian_at_rest) {
  for (const FeedbackMode mode : {FeedbackMode::Driving, FeedbackMode::Modulatory, FeedbackMode::Predictive}) {
    AbpnnOptions o = tiny(mode);
    o.alpha = 1.0;
    AbpnnNet net(features(3, 2), o);
    net.to(torch::kFloat64);
    torch::NoGradGuard no_grad;
    const torch::Tensor input = torch::zeros({1, 3}, torch::kFloat64);  // Zero drive: the expansion point is x = 0.
    const torch::Tensor op = net.linearized_operator();
    constexpr double eps = 1e-7;
    double worst = 0.0;
    for (int64_t j = 0; j < 9; ++j) {
      torch::Tensor dx = torch::zeros({1, 9}, torch::kFloat64);
      dx[0][j].fill_(eps);
      const torch::Tensor column = (net.advance_state(input, dx) - net.advance_state(input, dx * 0)) / eps;
      worst = std::max(worst, (column.squeeze(0) - op.select(1, j)).abs().max().item<double>());
    }
    EXPECT(worst < 1e-5);
  }
}

TEST_CASE(modulatory_mode_has_one_learned_gain_per_neuron) {
  AbpnnOptions o;
  o.feedback = FeedbackMode::Modulatory;
  AbpnnNet net(features(64, 10), o);
  const torch::Tensor g = net.gamma();
  EXPECT_EQ(g.numel(), int64_t{256});
  EXPECT(g.gt(0).all().item<bool>() && g.lt(1).all().item<bool>());
  EXPECT_EQ(net.learned_params(), int64_t{12288 + 256 + 256 + 650});
  EXPECT_NEAR(net.spectral_radius(), 0.0, 1e-9);  // Only the nilpotent forward part is linear at rest.
}

TEST_CASE(training_constraint_restores_the_spectral_radius) {
  for (const FeedbackMode mode : {FeedbackMode::Driving, FeedbackMode::Predictive}) {
    AbpnnOptions o = tiny(mode);
    o.constrain_radius = 0.5;
    o.constrain_every = 3;
    AbpnnNet net(features(3, 2), o);
    {
      torch::NoGradGuard no_grad;
      net.weight().mul_(4.0);  // As if training had grown every strength.
    }
    const torch::Tensor forward_before = net.strengths().detach().clone();
    EXPECT(net.spectral_radius() > 0.5);
    net.on_step_end(0);  // Not an enforcement step (every 3 steps: steps 2, 5, ...).
    EXPECT(net.spectral_radius() > 0.5);
    net.on_step_end(2);
    EXPECT(net.spectral_radius() <= 0.5 + 1e-9);
    // Only lateral and backward strengths were scaled.
    const int64_t n = net.grid().neurons(), w = net.grid().width;
    const torch::Tensor layer = torch::arange(n, torch::kInt64).div(w, "floor");
    const torch::Tensor forward = layer.unsqueeze(1).gt(layer.unsqueeze(0));
    EXPECT(torch::equal(net.strengths().masked_select(forward), forward_before.masked_select(forward)));
    EXPECT_EQ(net.stats()["radius_enforcements"].get<int64_t>(), int64_t{1});
  }
}

TEST_CASE(halting_at_zero_threshold_is_fixed_k_and_large_threshold_stops_at_step_one) {
  AbpnnNet net(features(3, 2), tiny(FeedbackMode::Driving));
  net.eval();
  torch::NoGradGuard no_grad;
  const torch::Tensor x = torch::rand({5, 3});
  torch::Tensor steps;
  EXPECT(torch::allclose(net.forward_halting(x, 0.0, steps), net.forward(x), 1e-6, 1e-6));
  EXPECT(steps.eq(4).all().item<bool>());
  const torch::Tensor first = net.readout()->forward(net.output_layer(net.settle(x, 1)));
  EXPECT(torch::allclose(net.forward_halting(x, 1e9, steps), first, 1e-6, 1e-6));
  EXPECT(steps.eq(1).all().item<bool>());
}

TEST_CASE(halting_stops_examples_independently) {
  // Forward edges only, alpha = 1 and clamped input: with 3 layers the state is exactly constant
  // after 2 steps, so a tiny threshold stops every example at step 3, the first step with zero change.
  AbpnnOptions o = tiny(FeedbackMode::Driving);
  o.allocation = {0.7, 0.3, 0.0, 0.0, 0.0};
  o.edge_budget = 20;
  o.alpha = 1.0;
  o.clamp_input = true;
  o.steps = 8;
  AbpnnNet net(features(3, 2), o);
  net.eval();
  torch::NoGradGuard no_grad;
  const torch::Tensor x = torch::rand({6, 3});
  torch::Tensor steps;
  const torch::Tensor halted = net.forward_halting(x, 1e-12, steps);
  EXPECT(steps.eq(3).all().item<bool>());
  EXPECT(torch::allclose(halted, net.forward(x), 1e-6, 1e-6));
}

TEST_CASE(stats_contrast_is_a_difference_of_differences) {
  const std::vector<double> a{5, 6, 7}, b{1, 2, 3}, c{4, 4.5, 5}, d{2, 2.5, 3};
  const auto w = stats::contrast({a, b, c, d}, {1, -1, -1, 1});
  EXPECT_NEAR(w.diff, (6.0 - 2.0) - (4.5 - 2.5), 1e-12);
  // Variances 1, 1, 0.25, 0.25 over n = 3: se^2 = (1 + 1 + 0.25 + 0.25) / 3.
  EXPECT_NEAR(w.se, std::sqrt(2.5 / 3.0), 1e-12);
  EXPECT(w.p_greater < 0.05);
  const auto two = stats::contrast({a, b}, {1, -1});
  const auto welch = stats::welch(a, b);
  EXPECT_NEAR(two.t, welch.t, 1e-12);
  EXPECT_NEAR(two.df, welch.df, 1e-12);
}
