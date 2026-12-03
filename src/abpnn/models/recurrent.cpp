#include "abpnn/models/recurrent.hpp"

#include <sstream>

#include "abpnn/common/config.hpp"

namespace abpnn {

RecurrentNet::RecurrentNet(const ModelIO& io, RecurrentOptions options) : io_(io), options_(std::move(options)) {
  if (options_.hidden < 1) throw ConfigError("model.hidden_size must be positive");
  if (io_.kind == InputKind::Features) {
    if (options_.steps < 1) throw ConfigError("model.steps must be positive");
    input_size_ = io_.in_features;
  } else {
    if (options_.embed_dim < 1) throw ConfigError("model.embed_dim must be positive");
    input_size_ = options_.embed_dim;
    embed_ = register_module("embed", torch::nn::Embedding(io_.vocab_in, options_.embed_dim));
  }
  if (options_.cell == "gru") {
    gru_ = register_module("gru", torch::nn::GRU(torch::nn::GRUOptions(input_size_, options_.hidden).batch_first(true)));
  } else if (options_.cell == "rnn") {
    rnn_ = register_module("rnn", torch::nn::RNN(torch::nn::RNNOptions(input_size_, options_.hidden)
                                                     .nonlinearity(torch::kTanh)
                                                     .batch_first(true)));
  } else {
    throw ConfigError("unknown recurrent cell '" + options_.cell + "'");
  }
  const int64_t outputs = io_.kind == InputKind::Features ? io_.num_classes : io_.vocab_out;
  readout_ = register_module("readout", torch::nn::Linear(options_.hidden, outputs));
  init_linear(readout_);
}

torch::Tensor RecurrentNet::forward(const torch::Tensor& x) {
  torch::Tensor sequence;
  if (io_.kind == InputKind::Features) {
    sequence = x.unsqueeze(1).expand({x.size(0), options_.steps, x.size(1)}).contiguous();
  } else {
    sequence = embed_->forward(x);
  }
  const torch::Tensor out = !gru_.is_empty() ? std::get<0>(gru_->forward(sequence)) : std::get<0>(rnn_->forward(sequence));
  if (io_.kind == InputKind::Features) return readout_->forward(out.select(1, out.size(1) - 1));
  return readout_->forward(out);
}

double RecurrentNet::macs(int64_t) const {
  const double gates = options_.cell == "gru" ? 3.0 : 1.0;
  const double h = static_cast<double>(options_.hidden);
  const double per_step = gates * (static_cast<double>(input_size_) * h + h * h);
  if (io_.kind == InputKind::Features) {
    return static_cast<double>(options_.steps) * per_step + h * static_cast<double>(io_.num_classes);
  }
  return per_step + h * static_cast<double>(io_.vocab_out);
}

std::string RecurrentNet::describe() const {
  std::ostringstream os;
  os << options_.cell << " hidden " << options_.hidden;
  if (io_.kind == InputKind::Features) os << ", " << options_.steps << " steps on a static input";
  else os << ", embedding " << options_.embed_dim;
  return os.str();
}

}  // namespace abpnn
