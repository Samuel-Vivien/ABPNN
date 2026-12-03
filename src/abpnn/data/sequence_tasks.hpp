#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include <torch/torch.h>

namespace abpnn {

class Config;
class Rng;

// A batch of token sequences. tokens and targets are [B, T] int64. mask is [B, T] bool and
// marks the positions that carry a target; the loss and accuracy use only those positions.
struct SeqBatch {
  torch::Tensor tokens;
  torch::Tensor targets;
  torch::Tensor mask;
};

// Synthetic Tier 1 sequence tasks (§9.4). Each has a size parameter n:
//   copy:   n symbols, then a delimiter; the model must reproduce the n symbols.
//   recall: n key-value pairs, then queries; the model must return each queried key's value.
//   parity: n bits; the model must output their parity (XOR).
class SequenceTask {
 public:
  virtual ~SequenceTask() = default;
  virtual std::string name() const = 0;
  virtual int64_t vocab_in() const = 0;
  virtual int64_t vocab_out() const = 0;
  virtual int64_t length(int64_t n) const = 0;  // Tokens per sequence at size n.
  virtual SeqBatch sample(int64_t batch, int64_t n, Rng& rng) const = 0;
};

// Reads task.type and the task's options from the configuration.
std::unique_ptr<SequenceTask> make_sequence_task(Config& cfg);

// Tokens: symbols 0..alphabet-1, delimiter = alphabet, blank = alphabet + 1.
// Input  s1 .. sn DELIM BLANK .. BLANK (length 2n); targets s1 .. sn at positions n .. 2n-1.
std::unique_ptr<SequenceTask> make_copy_task(int64_t alphabet);

// Tokens: keys 0..keys-1, values keys..keys+values-1. Input k1 v1 .. kn vn q1 .. qQ, with
// distinct keys; each query is one of the n keys and its target is that key's value index.
std::unique_ptr<SequenceTask> make_recall_task(int64_t keys, int64_t values, int64_t queries);

// Tokens and targets are bits. running = false: one target, the parity of all n bits, at the
// last position. running = true: the parity of the prefix at every position.
std::unique_ptr<SequenceTask> make_parity_task(bool running);

}  // namespace abpnn
