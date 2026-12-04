// Synthetic sequence tasks (Tier 1; Phase 3 and hypothesis H4): copy, associative recall and
// parity, trained on a mix of sizes and evaluated separately at each size, which gives the
// "recall vs. sequence length" curves of §9.4.

#include <cstdio>
#include <optional>

#include "abpnn/common/config.hpp"
#include "abpnn/common/io.hpp"
#include "abpnn/common/rng.hpp"
#include "abpnn/data/sequence_tasks.hpp"
#include "abpnn/models/model.hpp"
#include "abpnn/train/common.hpp"
#include "abpnn/train/optim.hpp"
#include "abpnn/train/trainers.hpp"

namespace abpnn {
namespace {

struct SeqEval {
  double loss = 0.0;
  double token_acc = 0.0;  // Fraction of target positions predicted correctly.
  double seq_acc = 0.0;    // Fraction of sequences with every target correct.
};

SeqEval evaluate_sequences(Model& model, const SeqBatch& batch) {
  torch::NoGradGuard no_grad;
  const bool was_training = model.is_training();
  model.eval();
  const int64_t n = batch.tokens.size(0);
  constexpr int64_t kChunk = 250;
  double loss_sum = 0.0;
  int64_t correct = 0, targets = 0, sequences_ok = 0;
  for (int64_t start = 0; start < n; start += kChunk) {
    const int64_t end = std::min(n, start + kChunk);
    const torch::Tensor tokens = batch.tokens.slice(0, start, end);
    const torch::Tensor target = batch.targets.slice(0, start, end);
    const torch::Tensor mask = batch.mask.slice(0, start, end);
    const torch::Tensor logits = model.forward(tokens);
    const torch::Tensor hit = (logits.argmax(-1) == target).logical_and(mask);
    correct += hit.sum().item<int64_t>();
    targets += mask.sum().item<int64_t>();
    sequences_ok += hit.logical_or(mask.logical_not()).all(1).sum().item<int64_t>();
    loss_sum += torch::nn::functional::cross_entropy(logits.index({mask}), target.index({mask}),
                                                     torch::nn::functional::CrossEntropyFuncOptions().reduction(torch::kSum))
                    .item<double>();
  }
  model.train(was_training);
  SeqEval out;
  out.loss = loss_sum / static_cast<double>(std::max<int64_t>(1, targets));
  out.token_acc = static_cast<double>(correct) / static_cast<double>(std::max<int64_t>(1, targets));
  out.seq_acc = static_cast<double>(sequences_ok) / static_cast<double>(n);
  return out;
}

}  // namespace

nlohmann::json train_sequence(RunContext& ctx) {
  Config& cfg = ctx.cfg;
  const auto task = make_sequence_task(cfg);
  const auto train_sizes = cfg.get<std::vector<int64_t>>("task.train_sizes", {2, 4, 6, 8});
  const auto eval_sizes = cfg.get<std::vector<int64_t>>("task.eval_sizes", train_sizes);
  const int64_t eval_count = cfg.get<int64_t>("task.eval_count", 1000);
  const auto data_seed = cfg.get<uint64_t>("task.data_seed", 0);
  const TrainSettings settings = TrainSettings::from(cfg);
  const int64_t steps = cfg.get<int64_t>("train.steps", 10000);
  const int64_t eval_every = cfg.get<int64_t>("train.eval_every", 500);
  const bool save = cfg.get("train.save_checkpoint", true);
  if (train_sizes.empty() || eval_sizes.empty()) throw ConfigError("task.train_sizes and task.eval_sizes must not be empty");
  if (steps < 1 || eval_every < 1 || eval_count < 1) {
    throw ConfigError("train.steps, train.eval_every and task.eval_count must be positive");
  }

  int64_t max_len = 0;
  for (int64_t n : train_sizes) max_len = std::max(max_len, task->length(n));
  for (int64_t n : eval_sizes) max_len = std::max(max_len, task->length(n));
  ModelIO io;
  io.kind = InputKind::Tokens;
  io.vocab_in = task->vocab_in();
  io.vocab_out = task->vocab_out();
  io.max_len = max_len;
  ModelPtr model = make_model(cfg, io, ctx.seed);
  ctx.log.info("model: " + model->describe() + ", " + std::to_string(model->learned_params()) + " learned parameters");

  // Fixed evaluation sets, independent of the run seed: every model and seed sees the same sequences.
  std::vector<SeqBatch> val_sets, test_sets;
  for (int64_t n : eval_sizes) {
    Rng val_rng(derive_seed(data_seed, task->name() + "-validation", static_cast<uint64_t>(n)));
    Rng test_rng(derive_seed(data_seed, task->name() + "-test", static_cast<uint64_t>(n)));
    val_sets.push_back(task->sample(eval_count, n, val_rng));
    test_sets.push_back(task->sample(eval_count, n, test_rng));
  }

  AdamW optimizer(model->parameters(), settings.adamw());
  model->on_train_begin(steps);
  Rng rng(derive_seed(ctx.seed, "sequence-train"));
  std::optional<Snapshot> best;
  double best_val = -1.0, grad_norm_max = 0.0, train_macs = 0.0, loss_window = 0.0;
  int64_t best_step = 0, steps_run = 0, window = 0;
  bool diverged = false;
  Stopwatch clock;

  for (int64_t step = 0; step < steps; ++step) {
    const int64_t n = train_sizes[static_cast<size_t>(rng.below(train_sizes.size()))];
    const SeqBatch batch = task->sample(settings.batch_size, n, rng);
    model->train();
    model->on_step_begin(step);
    optimizer.zero_grad();
    const torch::Tensor logits = model->forward(batch.tokens);
    const torch::Tensor loss =
        torch::nn::functional::cross_entropy(logits.index({batch.mask}), batch.targets.index({batch.mask}));
    if (!is_finite(loss)) {
      diverged = true;
      ctx.log.info("loss is not finite at step " + std::to_string(step) + "; stopping");
      break;
    }
    loss.backward();
    if (!model->on_after_backward(step, optimizer)) {
      grad_norm_max = std::max(grad_norm_max, clip_grad_norm(optimizer.params(), settings.grad_clip));
      optimizer.step();
    }
    model->on_step_end(step);
    const int64_t length = batch.tokens.size(1);
    train_macs += 3.0 * model->macs(length) * static_cast<double>(batch.tokens.numel());
    loss_window += loss.item<double>();
    ++window;
    steps_run = step + 1;

    if (steps_run % eval_every == 0 || steps_run == steps) {
      model->on_checkpoint();
      double val_acc = 0.0;
      nlohmann::json row = {{"step", steps_run}, {"train_loss", loss_window / static_cast<double>(window)}};
      for (size_t i = 0; i < eval_sizes.size(); ++i) {
        const SeqEval e = evaluate_sequences(*model, val_sets[i]);
        row["val_acc@" + std::to_string(eval_sizes[i])] = e.token_acc;
        val_acc += e.token_acc;
      }
      val_acc /= static_cast<double>(eval_sizes.size());
      row["val_acc"] = val_acc;
      row["time_s"] = clock.seconds();
      ctx.log.metrics(row);
      char line[128];
      std::snprintf(line, sizeof line, "step %6lld  train loss %.4f  val acc %.2f%%", static_cast<long long>(steps_run),
                    loss_window / static_cast<double>(window), 100.0 * val_acc);
      ctx.log.info(line);
      loss_window = 0.0;
      window = 0;
      if (val_acc > best_val) {
        best_val = val_acc;
        best_step = steps_run;
        best.emplace(*model);
      }
    }
  }

  if (best) best->restore(*model);
  nlohmann::json metrics;
  double test_acc = 0.0, test_seq_acc = 0.0, test_loss = 0.0, val_acc = 0.0;
  for (size_t i = 0; i < eval_sizes.size(); ++i) {
    const SeqEval e = evaluate_sequences(*model, test_sets[i]);
    const SeqEval v = evaluate_sequences(*model, val_sets[i]);
    metrics["test_acc@" + std::to_string(eval_sizes[i])] = e.token_acc;
    metrics["test_seq_acc@" + std::to_string(eval_sizes[i])] = e.seq_acc;
    test_acc += e.token_acc;
    test_seq_acc += e.seq_acc;
    test_loss += e.loss;
    val_acc += v.token_acc;
  }
  const double k = static_cast<double>(eval_sizes.size());
  metrics["test_acc"] = test_acc / k;
  metrics["test_seq_acc"] = test_seq_acc / k;
  metrics["test_loss"] = test_loss / k;
  metrics["val_acc"] = val_acc / k;
  metrics["best_step"] = best_step;
  metrics["steps"] = steps_run;
  metrics["grad_norm_max"] = grad_norm_max;
  metrics["train_time_s"] = clock.seconds();
  metrics["train_macs"] = train_macs;
  if (save) save_checkpoint(*model, ctx.dir / "model.pt");
  ctx.log.info("selected step " + std::to_string(best_step) + ": test acc " + std::to_string(100.0 * test_acc / k) + "%");

  nlohmann::json info = model_info(*model, max_len);
  info["task"] = task->name();
  info["vocab_in"] = task->vocab_in();
  info["vocab_out"] = task->vocab_out();
  info["max_len"] = max_len;
  info["train_sizes"] = train_sizes;
  info["eval_sizes"] = eval_sizes;
  return {{"status", diverged ? "diverged" : "ok"},
          {"task_family", "sequence"},
          {"primary", "test_acc"},
          {"metrics", metrics},
          {"info", info}};
}

}  // namespace abpnn
