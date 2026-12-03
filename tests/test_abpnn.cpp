// Correctness invariants of the ABPNN engine (spec §4.9) and the required tests of §12.4.

#include "abpnn/common/config.hpp"
#include "abpnn/models/abpnn_net.hpp"
#include "abpnn/models/mlp.hpp"
#include "abpnn/train/optim.hpp"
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

AbpnnOptions small(int64_t layers, int64_t width, int64_t budget) {
  AbpnnOptions o;
  o.layers = layers;
  o.width = width;
  o.edge_budget = budget;
  o.seed = 11;
  return o;
}

}  // namespace

TEST_CASE(allocation_matches_the_tier1_defaults) {
  AbpnnNet net(features(64, 10), AbpnnOptions{});
  const ClassCounts expected{6144, 1229, 1843, 1843, 1229};  // 50 / 10 / 15 / 15 / 10 percent of 12,288
  const ClassCounts counted = count_by_class(net.grid(), net.mask());
  for (int c = 0; c < kEdgeClasses; ++c) EXPECT_EQ(counted[c], expected[c]);
  EXPECT_EQ(net.active_edges(), int64_t{12288});
  EXPECT_EQ(net.learned_params(), int64_t{12288 + 256 + 650});
  EXPECT_NEAR(net.macs(0), 10.0 * 12288 + 640, 0.0);
  EXPECT_EQ(net.structure()["possible_edges"]["lateral"].get<int64_t>(), int64_t{4 * 64 * 63});
}

TEST_CASE(allocation_caps_full_classes_and_redistributes) {
  const ClassCounts capacity{10, 100, 100, 100, 100};
  const ClassCounts a = allocate_by_class(capacity, {0.9, 0.1, 0.0, 0.0, 0.0}, 50);
  EXPECT_EQ(a[0], int64_t{10});  // Filled; the excess goes to the other enabled class.
  EXPECT_EQ(a[1], int64_t{40});
  EXPECT_EQ(a[2] + a[3] + a[4], int64_t{0});
  bool threw = false;
  try {
    allocate_by_class(capacity, {1.0, 0.0, 0.0, 0.0, 0.0}, 11);  // More than the enabled class holds.
  } catch (const ConfigError&) {
    threw = true;
  }
  EXPECT(threw);
}

TEST_CASE(topology_has_no_self_edges_and_clamp_mode_skips_layer1_targets) {
  AbpnnNet drive(features(8, 3), small(4, 8, 200));
  EXPECT_EQ(drive.mask().diagonal().sum().item<float>(), 0.0f);
  EXPECT(drive.mask().slice(0, 0, 8).sum().item<float>() > 0.0f);  // Drive mode: edges into layer 1 exist.
  AbpnnOptions o = small(4, 8, 200);
  o.clamp_input = true;
  AbpnnNet clamp(features(8, 3), o);
  EXPECT_EQ(clamp.mask().slice(0, 0, 8).sum().item<float>(), 0.0f);
  EXPECT_EQ(clamp.active_edges(), int64_t{200});
}

// §4.9 invariant 1: with clamped input, only forward-adjacent edges, alpha = 1 and no fast
// traces, layer L after L - 1 inner steps equals the MLP with the same weights.
TEST_CASE(invariant_mlp_equivalence) {
  const int64_t w = 5;
  AbpnnOptions o = small(4, w, 3 * w * w);  // Every forward-adjacent edge.
  o.allocation = {1.0, 0.0, 0.0, 0.0, 0.0};
  o.alpha = 1.0;
  o.steps = 3;
  o.clamp_input = true;
  o.spectral_radius = 0.0;
  AbpnnNet net(features(w, 3), o);
  MLP mlp(w, {w, w, w}, 3, Activation::Tanh, SkipMode::None);
  net.to(torch::kFloat64);
  mlp.to(torch::kFloat64);
  {
    torch::NoGradGuard no_grad;
    net.bias().uniform_(-0.5, 0.5);
    auto params = mlp.named_parameters();
    for (int64_t l = 0; l < 3; ++l) {
      const std::string name = "hidden" + std::to_string(l);
      params[name + ".weight"].copy_(net.weight().slice(0, (l + 1) * w, (l + 2) * w).slice(1, l * w, (l + 1) * w));
      params[name + ".bias"].copy_(net.bias().slice(0, (l + 1) * w, (l + 2) * w));
    }
    params["readout.weight"].copy_(net.readout()->weight);
    params["readout.bias"].copy_(net.readout()->bias);
  }
  const torch::Tensor x = torch::rand({6, w}, torch::kFloat64);
  EXPECT(torch::allclose(net.forward(x), mlp.forward(x), 1e-12, 1e-12));
}

// §4.9 invariant 2: with only forward edges (and alpha = 1) the state stops changing after
// L - 1 inner steps with clamped input, or L steps in drive mode (one step to enter layer 1).
TEST_CASE(invariant_acyclic_settling) {
  for (const bool clamp : {true, false}) {
    AbpnnOptions o = small(4, 6, 60);
    o.allocation = {0.8, 0.2, 0.0, 0.0, 0.0};
    o.alpha = 1.0;
    o.clamp_input = clamp;
    AbpnnNet net(features(6, 3), o);
    torch::NoGradGuard no_grad;
    net.bias().uniform_(-0.5, 0.5);
    const torch::Tensor x = torch::rand({5, 6});
    const int64_t settle_steps = clamp ? 3 : 4;
    EXPECT(torch::equal(net.settle(x, settle_steps), net.settle(x, settle_steps + 6)));
    EXPECT(!torch::equal(net.settle(x, settle_steps - 1), net.settle(x, settle_steps)));
  }
}

// §4.9 invariant 3: absent edges carry no signal and receive no gradient.
TEST_CASE(invariant_masking) {
  AbpnnNet net(features(8, 3), small(4, 8, 150));
  net.eval();
  const torch::Tensor x = torch::rand({4, 8});
  torch::Tensor before;
  {
    torch::NoGradGuard no_grad;
    before = net.forward(x);
    net.weight().add_((1.0 - net.mask()) * 5.0);  // Write garbage into every absent edge.
    EXPECT(torch::equal(before, net.forward(x)));
  }
  net.train();
  torch::nn::functional::cross_entropy(net.forward(x), torch::tensor({0, 1, 2, 0}, torch::kInt64)).backward();
  EXPECT_EQ((net.weight().grad() * (1.0 - net.mask())).abs().max().item<float>(), 0.0f);
  EXPECT((net.weight().grad() * net.mask()).abs().max().item<float>() > 0.0f);
}

// §4.9 invariant 4 (Phase 1 form): the fixed edge set has exactly E_max edges with slow weights.
TEST_CASE(invariant_budget) {
  for (const int64_t budget : {1, 77, 500}) {
    AbpnnNet net(features(8, 3), small(4, 8, budget));
    EXPECT_EQ(net.active_edges(), budget);
  }
}

// §4.9 invariant 5: the same configuration and seed reproduce the same model.
TEST_CASE(invariant_determinism) {
  torch::manual_seed(5);
  AbpnnNet a(features(8, 3), small(4, 8, 150));
  torch::manual_seed(5);
  AbpnnNet b(features(8, 3), small(4, 8, 150));
  EXPECT(torch::equal(a.mask(), b.mask()) && torch::equal(a.weight(), b.weight()));
  AbpnnOptions other = small(4, 8, 150);
  other.seed = 12;
  torch::manual_seed(5);
  AbpnnNet c(features(8, 3), other);
  EXPECT(!torch::equal(a.mask(), c.mask()));
}

// §12.4: BPTT gradients against central finite differences on a small network (N = 9).
TEST_CASE(bptt_gradient_matches_finite_differences) {
  AbpnnOptions o = small(3, 3, 40);
  o.steps = 4;
  AbpnnNet net(features(3, 3), o);
  net.to(torch::kFloat64);
  {
    torch::NoGradGuard no_grad;
    net.bias().uniform_(-0.5, 0.5);
  }
  const torch::Tensor x = torch::rand({4, 3}, torch::kFloat64);
  const torch::Tensor y = torch::tensor({0, 2, 1, 2}, torch::kInt64);
  auto loss = [&]() { return torch::nn::functional::cross_entropy(net.forward(x), y); };
  loss().backward();
  const torch::Tensor grad_w = net.weight().grad().clone(), grad_b = net.bias().grad().clone();

  constexpr double eps = 1e-6;
  double worst = 0.0;
  auto check = [&](torch::Tensor& param, const torch::Tensor& analytic) {
    torch::NoGradGuard no_grad;
    torch::Tensor flat = param.view(-1);
    const torch::Tensor g = analytic.reshape(-1);
    for (int64_t k = 0; k < flat.numel(); ++k) {
      const double original = flat[k].item<double>();
      flat[k].fill_(original + eps);
      const double up = loss().item<double>();
      flat[k].fill_(original - eps);
      const double down = loss().item<double>();
      flat[k].fill_(original);
      worst = std::max(worst, std::fabs((up - down) / (2 * eps) - g[k].item<double>()));
    }
  };
  check(net.weight(), grad_w);
  check(net.bias(), grad_b);
  EXPECT(worst < 1e-8);
  EXPECT(grad_w.abs().max().item<double>() > 1e-4);  // The check is not vacuous.
}

// §12.4: activations stay bounded over 10,000 inner steps at initialization.
TEST_CASE(stability_smoke_10000_steps) {
  AbpnnNet net(features(64, 10), AbpnnOptions{});
  torch::NoGradGuard no_grad;
  const torch::Tensor x = net.settle(torch::rand({4, 64}), 10000);
  EXPECT(torch::isfinite(x).all().item<bool>());
  EXPECT(x.abs().max().item<float>() <= 1.0f);
  EXPECT(net.spectral_radius() <= 0.9 + 1e-9);
}

TEST_CASE(spectral_rescaling_touches_only_lateral_and_backward_edges) {
  AbpnnOptions forward_only = small(4, 8, 150);
  forward_only.allocation = {0.7, 0.3, 0.0, 0.0, 0.0};
  AbpnnNet acyclic(features(8, 3), forward_only);
  EXPECT(acyclic.spectral_radius() < 1e-6);  // No cycles: nilpotent strength matrix.
  EXPECT_NEAR(acyclic.structure()["recurrent_scale"].get<double>(), 1.0, 0.0);

  AbpnnOptions strong = small(4, 8, 400);
  strong.allocation = {0.1, 0.0, 0.9, 0.0, 0.0};
  strong.spectral_radius = 0.5;
  AbpnnNet scaled(features(8, 3), strong);
  EXPECT(scaled.spectral_radius() <= 0.5 + 1e-9);
  EXPECT(scaled.structure()["initial_spectral_radius"].get<double>() > 0.5);
}

TEST_CASE(reservoir_trains_only_the_readout) {
  AbpnnOptions o;
  o.train_edges = false;
  AbpnnNet net(features(64, 10), o);
  AdamW optimizer(net.parameters(), AdamWOptions{});
  EXPECT_EQ(optimizer.params().size(), size_t{2});
  EXPECT_EQ(net.learned_params(), int64_t{650});
}

TEST_CASE(abpnn_rejects_mismatched_input_width) {
  bool threw = false;
  try {
    AbpnnNet net(features(10, 3), AbpnnOptions{});
  } catch (const ConfigError&) {
    threw = true;
  }
  EXPECT(threw);
}
