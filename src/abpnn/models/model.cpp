#include "abpnn/models/model.hpp"

#include "abpnn/common/config.hpp"
#include "abpnn/common/rng.hpp"
#include "abpnn/models/abpnn_net.hpp"
#include "abpnn/models/mlp.hpp"
#include "abpnn/models/recurrent.hpp"
#include "abpnn/models/sparse_mlp.hpp"
#include "abpnn/models/transformer.hpp"

namespace abpnn {

Activation parse_activation(const std::string& name) {
  if (name == "tanh") return Activation::Tanh;
  if (name == "relu") return Activation::Relu;
  throw ConfigError("unknown activation '" + name + "' (expected tanh or relu)");
}

const char* activation_name(Activation activation) { return activation == Activation::Tanh ? "tanh" : "relu"; }

torch::Tensor activate(const torch::Tensor& x, Activation activation) {
  return activation == Activation::Tanh ? torch::tanh(x) : torch::relu(x);
}

void init_linear(torch::nn::Linear& layer) {
  torch::NoGradGuard no_grad;
  torch::nn::init::xavier_uniform_(layer->weight);
  if (layer->bias.defined()) torch::nn::init::zeros_(layer->bias);
}

int64_t Model::learned_params() const {
  int64_t n = 0;
  for (const auto& p : parameters()) n += p.numel();
  return n;
}

namespace {

void require_kind(const ModelIO& io, InputKind kind, const std::string& type) {
  if (io.kind != kind) {
    throw ConfigError("model.type '" + type + "' does not support this task's input (" +
                      (io.kind == InputKind::Features ? "feature vectors" : "token sequences") + ")");
  }
}

}  // namespace

ModelPtr make_model(Config& cfg, const ModelIO& io, uint64_t seed) {
  const auto type = cfg.get<std::string>("model.type", "mlp");

  if (type == "mlp") {
    require_kind(io, InputKind::Features, type);
    return std::make_shared<MLP>(io.in_features, cfg.get<std::vector<int64_t>>("model.hidden", {64, 64, 64}),
                                 io.num_classes, parse_activation(cfg.get<std::string>("model.activation", "tanh")),
                                 parse_skip(cfg.get<std::string>("model.skip", "none")));
  }

  if (type == "sparse_mlp") {
    require_kind(io, InputKind::Features, type);
    SparseOptions o;
    o.hidden = cfg.get<std::vector<int64_t>>("model.hidden", {128, 128, 128});
    o.edge_budget = cfg.get<int64_t>("model.edge_budget", 12288);
    o.distribution = cfg.get<std::string>("model.distribution", "erk");
    o.mode = parse_sparse_mode(cfg.get<std::string>("model.mode", "static"));
    if (o.mode != SparseMode::Static) {
      o.update_interval = cfg.get<int64_t>("model.update_interval", 100);
      o.drop_fraction = cfg.get("model.drop_fraction", 0.3);
      o.end_fraction = cfg.get("model.end_fraction", 0.75);
    }
    o.activation = parse_activation(cfg.get<std::string>("model.activation", "tanh"));
    o.seed = derive_seed(seed, "sparse-topology");
    return std::make_shared<SparseMLP>(io.in_features, io.num_classes, o);
  }

  if (type == "gru" || type == "rnn") {
    RecurrentOptions o;
    o.cell = type;
    o.hidden = cfg.get<int64_t>("model.hidden_size", 40);
    if (io.kind == InputKind::Features) o.steps = cfg.get<int64_t>("model.steps", 10);
    else o.embed_dim = cfg.get<int64_t>("model.embed_dim", 16);
    return std::make_shared<RecurrentNet>(io, o);
  }

  if (type == "transformer") {
    require_kind(io, InputKind::Tokens, type);
    TransformerOptions o;
    o.d_model = cfg.get<int64_t>("model.d_model", 24);
    o.layers = cfg.get<int64_t>("model.layers", 2);
    o.heads = cfg.get<int64_t>("model.heads", 2);
    o.d_ff = cfg.get<int64_t>("model.d_ff", 64);
    return std::make_shared<Transformer>(io, o);
  }

  if (type == "abpnn") {
    require_kind(io, InputKind::Features, type);
    AbpnnOptions o;
    o.layers = cfg.get<int64_t>("model.layers", o.layers);
    o.width = cfg.get<int64_t>("model.width", o.width);
    o.steps = cfg.get<int64_t>("model.steps", o.steps);
    o.alpha = cfg.get("model.alpha", o.alpha);
    o.activation = parse_activation(cfg.get<std::string>("model.activation", "tanh"));
    const auto input = cfg.get<std::string>("model.input", "drive");
    if (input != "drive" && input != "clamp") throw ConfigError("model.input must be 'drive' or 'clamp'");
    o.clamp_input = input == "clamp";
    o.edge_budget = cfg.get<int64_t>("model.edge_budget", o.edge_budget);
    for (int c = 0; c < kEdgeClasses; ++c) {
      o.allocation[c] = cfg.get(std::string("model.allocation.") + edge_class_key(c), kDefaultAllocation[c]);
    }
    o.feedback = parse_feedback(cfg.get<std::string>("model.feedback", "driving"));
    o.spectral_radius = cfg.get("model.spectral_radius", o.spectral_radius);
    o.constrain_radius = cfg.get("model.constrain_radius", o.constrain_radius);
    if (o.constrain_radius > 0.0) o.constrain_every = cfg.get<int64_t>("model.constrain_every", o.constrain_every);
    o.train_edges = cfg.get("model.train_edges", o.train_edges);
    o.seed = derive_seed(seed, "abpnn-topology");
    return std::make_shared<AbpnnNet>(io, o);
  }

  throw ConfigError("unknown model.type '" + type + "' (expected mlp, sparse_mlp, rnn, gru, transformer or abpnn)");
}

}  // namespace abpnn
