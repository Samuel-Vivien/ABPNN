#include "abpnn/models/mlp.hpp"
#include "abpnn/models/recurrent.hpp"
#include "abpnn/models/sparse_mlp.hpp"
#include "abpnn/models/transformer.hpp"
#include "abpnn/train/optim.hpp"
#include "test_framework.hpp"

using namespace abpnn;

namespace {
ModelIO digits_io() {
  ModelIO io;
  io.kind = InputKind::Features;
  io.in_features = 64;
  io.num_classes = 10;
  return io;
}

ModelIO tokens_io(int64_t vocab, int64_t max_len) {
  ModelIO io;
  io.kind = InputKind::Tokens;
  io.vocab_in = vocab;
  io.vocab_out = vocab;
  io.max_len = max_len;
  return io;
}
}  // namespace

TEST_CASE(mlp_has_the_tier1_edge_budget) {
  MLP mlp(64, {64, 64, 64}, 10, Activation::Tanh, SkipMode::None);
  // 12,288 hidden weights (E_max), 192 biases, and a 64 -> 10 readout.
  EXPECT_EQ(mlp.learned_params(), int64_t{12288 + 192 + 650});
  EXPECT_NEAR(mlp.macs(0), 12288 + 640, 0.0);
  EXPECT(mlp.forward(torch::rand({5, 64})).sizes() == torch::IntArrayRef({5, 10}));
}

TEST_CASE(mlp_skip_variants) {
  MLP residual(64, {64, 64, 64}, 10, Activation::Tanh, SkipMode::Residual);
  EXPECT_EQ(residual.learned_params(), int64_t{13130});
  MLP dense(64, {64, 64, 64}, 10, Activation::Relu, SkipMode::Dense);
  EXPECT_NEAR(dense.macs(0), 64 * 64 + 128 * 64 + 192 * 64 + 640, 0.0);
  EXPECT(dense.forward(torch::rand({3, 64})).sizes() == torch::IntArrayRef({3, 10}));
}

TEST_CASE(recurrent_baselines_match_mlp_parameters_and_abpnn_compute) {
  RecurrentOptions gru;
  gru.cell = "gru";
  gru.hidden = 40;
  gru.steps = 10;
  RecurrentNet g(digits_io(), gru);
  EXPECT_EQ(g.learned_params(), int64_t{13130});  // Same as the MLP.
  EXPECT_NEAR(g.macs(0), 10 * 3 * (64 * 40 + 40 * 40) + 400, 0.0);
  EXPECT(g.forward(torch::rand({4, 64})).sizes() == torch::IntArrayRef({4, 10}));

  RecurrentOptions rnn;
  rnn.cell = "rnn";
  rnn.hidden = 83;
  rnn.steps = 10;
  RecurrentNet r(digits_io(), rnn);
  EXPECT_EQ(r.learned_params(), int64_t{83 * 64 + 83 * 83 + 2 * 83 + 830 + 10});
  RecurrentNet seq(tokens_io(12, 20), RecurrentOptions{});
  EXPECT(seq.forward(torch::randint(0, 12, {3, 7}, torch::kInt64)).sizes() == torch::IntArrayRef({3, 7, 12}));
}

TEST_CASE(transformer_is_causal) {
  Transformer t(tokens_io(10, 12), TransformerOptions{});
  t.eval();
  torch::NoGradGuard no_grad;
  const torch::Tensor a = torch::randint(0, 10, {2, 12}, torch::kInt64);
  torch::Tensor b = a.clone();
  b.slice(1, 8, 12).copy_((a.slice(1, 8, 12) + 1).remainder(10));  // Every token from position 8 on changes.
  const torch::Tensor ya = t.forward(a), yb = t.forward(b);
  EXPECT(ya.sizes() == torch::IntArrayRef({2, 12, 10}));
  EXPECT(torch::allclose(ya.slice(1, 0, 8), yb.slice(1, 0, 8), 1e-5, 1e-6));
  EXPECT(!torch::allclose(ya.slice(1, 8, 12), yb.slice(1, 8, 12), 1e-5, 1e-6));
}

TEST_CASE(edge_allocation_is_exact) {
  const std::vector<std::pair<int64_t, int64_t>> shapes{{128, 64}, {128, 128}, {128, 128}};
  for (const std::string dist : {"uniform", "erk"}) {
    const auto counts = allocate_edges(shapes, 12288, dist);
    EXPECT_EQ(counts[0] + counts[1] + counts[2], int64_t{12288});
  }
  const auto erk = allocate_edges(shapes, 12288, "erk");
  EXPECT(static_cast<double>(erk[0]) / (128 * 64) > static_cast<double>(erk[1]) / (128 * 128));
  // A budget large enough to make a layer dense.
  const auto dense = allocate_edges({{8, 2}, {100, 100}}, 5000, "erk");
  EXPECT_EQ(dense[0], int64_t{16});
  EXPECT_EQ(dense[0] + dense[1], int64_t{5000});
}

TEST_CASE(rigl_keeps_the_budget_and_inactive_weights_at_zero) {
  SparseOptions o;
  o.mode = SparseMode::RigL;
  o.update_interval = 3;
  SparseMLP model(64, 10, o);
  AdamW optimizer(model.parameters(), AdamWOptions{});
  model.on_train_begin(40);
  const auto initial = model.masks()[1].clone();
  const torch::Tensor x = torch::rand({32, 64});
  const torch::Tensor y = torch::randint(0, 10, {32}, torch::kInt64);
  int updates = 0;
  for (int64_t step = 0; step < 40; ++step) {
    model.on_step_begin(step);
    optimizer.zero_grad();
    torch::nn::functional::cross_entropy(model.forward(x), y).backward();
    if (model.on_after_backward(step, optimizer)) ++updates;
    else optimizer.step();
    EXPECT_EQ(model.active_edges(), int64_t{12288});
    for (size_t l = 0; l < model.weights().size(); ++l) {
      EXPECT_EQ((model.weights()[l] * (1 - model.masks()[l])).abs().max().item<float>(), 0.0f);
    }
  }
  EXPECT(updates > 0);
  EXPECT(!torch::equal(initial, model.masks()[1]));
  EXPECT(model.stats()["rewired_edges"].get<int64_t>() > 0);
}

TEST_CASE(static_sparse_network_never_rewires) {
  SparseOptions o;
  SparseMLP model(64, 10, o);
  model.on_train_begin(1000);
  for (int64_t step = 0; step < 1000; ++step) EXPECT(!model.is_update_step(step));
  EXPECT_EQ(model.learned_params(), int64_t{12288 + 3 * 128 + 128 * 10 + 10});
}
