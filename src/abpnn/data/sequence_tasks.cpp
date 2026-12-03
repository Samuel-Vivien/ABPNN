#include "abpnn/data/sequence_tasks.hpp"

#include <vector>

#include "abpnn/common/config.hpp"
#include "abpnn/common/rng.hpp"

namespace abpnn {
namespace {

// Builds tensors from row-major buffers of size batch * length.
class BatchBuilder {
 public:
  BatchBuilder(int64_t batch, int64_t length)
      : batch_(batch),
        length_(length),
        tokens_(static_cast<size_t>(batch * length), 0),
        targets_(static_cast<size_t>(batch * length), 0),
        mask_(static_cast<size_t>(batch * length), 0) {}

  void token(int64_t b, int64_t t, int64_t value) { tokens_[index(b, t)] = value; }
  void target(int64_t b, int64_t t, int64_t value) {
    targets_[index(b, t)] = value;
    mask_[index(b, t)] = 1;
  }

  SeqBatch build() {
    SeqBatch out;
    out.tokens = torch::from_blob(tokens_.data(), {batch_, length_}, torch::kInt64).clone();
    out.targets = torch::from_blob(targets_.data(), {batch_, length_}, torch::kInt64).clone();
    out.mask = torch::from_blob(mask_.data(), {batch_, length_}, torch::kUInt8).to(torch::kBool);
    return out;
  }

 private:
  size_t index(int64_t b, int64_t t) const { return static_cast<size_t>(b * length_ + t); }
  int64_t batch_, length_;
  std::vector<int64_t> tokens_, targets_;
  std::vector<uint8_t> mask_;
};

void check_size(int64_t n) {
  if (n < 1) throw ConfigError("sequence task sizes must be at least 1");
}

class CopyTask final : public SequenceTask {
 public:
  explicit CopyTask(int64_t alphabet) : alphabet_(alphabet) {
    if (alphabet_ < 2) throw ConfigError("task.alphabet must be at least 2");
  }
  std::string name() const override { return "copy"; }
  int64_t vocab_in() const override { return alphabet_ + 2; }
  int64_t vocab_out() const override { return alphabet_; }
  int64_t length(int64_t n) const override { return 2 * n; }

  SeqBatch sample(int64_t batch, int64_t n, Rng& rng) const override {
    check_size(n);
    BatchBuilder out(batch, length(n));
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t i = 0; i < n; ++i) {
        const auto symbol = static_cast<int64_t>(rng.below(static_cast<uint64_t>(alphabet_)));
        out.token(b, i, symbol);
        out.target(b, n + i, symbol);
      }
      out.token(b, n, alphabet_);  // Delimiter.
      for (int64_t t = n + 1; t < 2 * n; ++t) out.token(b, t, alphabet_ + 1);  // Blank.
    }
    return out.build();
  }

 private:
  int64_t alphabet_;
};

class RecallTask final : public SequenceTask {
 public:
  RecallTask(int64_t keys, int64_t values, int64_t queries) : keys_(keys), values_(values), queries_(queries) {
    if (keys_ < 1 || values_ < 2 || queries_ < 1) {
      throw ConfigError("recall needs task.keys >= 1, task.values >= 2 and task.queries >= 1");
    }
  }
  std::string name() const override { return "recall"; }
  int64_t vocab_in() const override { return keys_ + values_; }
  int64_t vocab_out() const override { return values_; }
  int64_t length(int64_t n) const override { return 2 * n + queries_; }

  SeqBatch sample(int64_t batch, int64_t n, Rng& rng) const override {
    check_size(n);
    if (n > keys_) throw ConfigError("recall size " + std::to_string(n) + " exceeds task.keys");
    BatchBuilder out(batch, length(n));
    std::vector<int64_t> values(static_cast<size_t>(n));
    for (int64_t b = 0; b < batch; ++b) {
      const auto keys = rng.sample(keys_, n);
      for (int64_t i = 0; i < n; ++i) {
        values[static_cast<size_t>(i)] = static_cast<int64_t>(rng.below(static_cast<uint64_t>(values_)));
        out.token(b, 2 * i, keys[static_cast<size_t>(i)]);
        out.token(b, 2 * i + 1, keys_ + values[static_cast<size_t>(i)]);
      }
      for (int64_t j = 0; j < queries_; ++j) {
        const auto i = static_cast<size_t>(rng.below(static_cast<uint64_t>(n)));
        out.token(b, 2 * n + j, keys[i]);
        out.target(b, 2 * n + j, values[i]);
      }
    }
    return out.build();
  }

 private:
  int64_t keys_, values_, queries_;
};

class ParityTask final : public SequenceTask {
 public:
  explicit ParityTask(bool running) : running_(running) {}
  std::string name() const override { return "parity"; }
  int64_t vocab_in() const override { return 2; }
  int64_t vocab_out() const override { return 2; }
  int64_t length(int64_t n) const override { return n; }

  SeqBatch sample(int64_t batch, int64_t n, Rng& rng) const override {
    check_size(n);
    BatchBuilder out(batch, n);
    for (int64_t b = 0; b < batch; ++b) {
      int64_t parity = 0;
      for (int64_t t = 0; t < n; ++t) {
        const auto bit = static_cast<int64_t>(rng.below(2));
        parity ^= bit;
        out.token(b, t, bit);
        if (running_ || t == n - 1) out.target(b, t, parity);
      }
    }
    return out.build();
  }

 private:
  bool running_;
};

}  // namespace

std::unique_ptr<SequenceTask> make_copy_task(int64_t alphabet) { return std::make_unique<CopyTask>(alphabet); }

std::unique_ptr<SequenceTask> make_recall_task(int64_t keys, int64_t values, int64_t queries) {
  return std::make_unique<RecallTask>(keys, values, queries);
}

std::unique_ptr<SequenceTask> make_parity_task(bool running) { return std::make_unique<ParityTask>(running); }

std::unique_ptr<SequenceTask> make_sequence_task(Config& cfg) {
  const auto type = cfg.get<std::string>("task.type", "copy");
  if (type == "copy") return make_copy_task(cfg.get<int64_t>("task.alphabet", 8));
  if (type == "recall") {
    return make_recall_task(cfg.get<int64_t>("task.keys", 16), cfg.get<int64_t>("task.values", 16),
                            cfg.get<int64_t>("task.queries", 4));
  }
  if (type == "parity") {
    const auto mode = cfg.get<std::string>("task.mode", "final");
    if (mode != "final" && mode != "running") throw ConfigError("task.mode must be 'final' or 'running'");
    return make_parity_task(mode == "running");
  }
  throw ConfigError("unknown sequence task '" + type + "' (expected copy, recall or parity)");
}

}  // namespace abpnn
