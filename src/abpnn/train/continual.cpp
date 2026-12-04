// Continual learning on split digits (Tier 1; hypotheses H6 and H7): tasks are learned one
// after another, and every task is re-tested after each one.
//
// Scenarios: "task" (task-incremental) restricts predictions to the current task's classes;
// "class" (class-incremental) always predicts among all ten digits.
// Strategies: "naive" (no protection), "ewc" (Kirkpatrick et al. 2017) and "replay" (a small
// memory of earlier examples mixed into every batch).

#include <cstdio>

#include "abpnn/common/config.hpp"
#include "abpnn/common/io.hpp"
#include "abpnn/common/rng.hpp"
#include "abpnn/data/digits.hpp"
#include "abpnn/eval/metrics.hpp"
#include "abpnn/models/model.hpp"
#include "abpnn/train/common.hpp"
#include "abpnn/train/optim.hpp"
#include "abpnn/train/trainers.hpp"

namespace abpnn {
namespace {

struct EwcTerm {
  std::vector<torch::Tensor> fisher;
  std::vector<torch::Tensor> anchor;
};

// Diagonal Fisher information on up to max_samples examples, one example at a time.
// expected = true averages over the model's own predictive distribution (the true Fisher);
// expected = false uses the labels (the empirical Fisher).
std::vector<torch::Tensor> fisher_diagonal(Model& model, const Dataset& data, const torch::Tensor& allowed,
                                           int64_t max_samples, bool expected, Rng& rng) {
  const auto params = model.parameters();
  std::vector<torch::Tensor> fisher;
  for (const auto& p : params) fisher.push_back(torch::zeros_like(p));
  std::vector<int64_t> picks = data.size() > max_samples ? rng.sample(data.size(), max_samples) : rng.permutation(data.size());
  std::vector<int64_t> classes;
  for (int64_t c = 0; c < allowed.size(0); ++c) {
    if (allowed[c].item<bool>()) classes.push_back(c);
  }
  const bool was_training = model.is_training();
  model.eval();
  for (int64_t i : picks) {
    const torch::Tensor log_probs =
        torch::log_softmax(restrict_logits(model.forward(data.x[i].unsqueeze(0)), allowed), 1).squeeze(0);
    auto accumulate = [&](int64_t c, double weight) {
      const auto grads = torch::autograd::grad({log_probs[c]}, params, {}, /*retain_graph=*/true,
                                               /*create_graph=*/false, /*allow_unused=*/true);
      torch::NoGradGuard no_grad;
      for (size_t k = 0; k < params.size(); ++k) {
        if (grads[k].defined()) fisher[k].add_(grads[k].pow(2), weight);
      }
    };
    if (expected) {
      const torch::Tensor probs = log_probs.detach().exp();
      for (int64_t c : classes) accumulate(c, probs[c].item<double>());
    } else {
      accumulate(data.y[i].item<int64_t>(), 1.0);
    }
  }
  model.train(was_training);
  torch::NoGradGuard no_grad;
  for (auto& f : fisher) f.div_(static_cast<double>(std::max<size_t>(1, picks.size())));
  return fisher;
}

torch::Tensor ewc_penalty(const std::vector<torch::Tensor>& params, const std::vector<EwcTerm>& terms, double lambda) {
  torch::Tensor total = torch::zeros({});
  for (const auto& term : terms) {
    for (size_t k = 0; k < params.size(); ++k) {
      total = total + (term.fisher[k] * (params[k] - term.anchor[k]).pow(2)).sum();
    }
  }
  return 0.5 * lambda * total;
}

std::string row_text(const std::vector<double>& row, size_t upto) {
  std::string out;
  char cell[16];
  for (size_t j = 0; j <= upto && j < row.size(); ++j) {
    std::snprintf(cell, sizeof cell, "%s%.1f", j ? " " : "", 100.0 * row[j]);
    out += cell;
  }
  return out;
}

}  // namespace

nlohmann::json train_continual(RunContext& ctx) {
  Config& cfg = ctx.cfg;
  const DigitsData data = load_digits_from_config(cfg, ctx.data_dir);
  const auto task_classes =
      cfg.get<std::vector<std::vector<int64_t>>>("task.tasks", {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {8, 9}});
  const auto scenario = cfg.get<std::string>("task.scenario", "task");
  const auto strategy = cfg.get<std::string>("continual.strategy", "naive");
  const int64_t epochs = cfg.get<int64_t>("continual.epochs_per_task", 20);
  const bool reset_optimizer = cfg.get("continual.reset_optimizer", true);
  const bool save = cfg.get("train.save_checkpoint", true);
  if (scenario != "task" && scenario != "class") throw ConfigError("task.scenario must be 'task' or 'class'");
  if (task_classes.empty()) throw ConfigError("task.tasks must list at least one task");
  if (epochs < 1) throw ConfigError("continual.epochs_per_task must be positive");

  double ewc_lambda = 0.0, ewc_gamma = 1.0;
  int64_t fisher_samples = 0, replay_per_task = 0, replay_batch = 0;
  bool fisher_expected = true, ewc_online = false;
  if (strategy == "ewc") {
    ewc_lambda = cfg.get("continual.ewc.lambda", 100.0);
    fisher_samples = cfg.get<int64_t>("continual.ewc.samples", 500);
    const auto fisher = cfg.get<std::string>("continual.ewc.fisher", "expected");
    const auto mode = cfg.get<std::string>("continual.ewc.mode", "separate");
    if (fisher != "expected" && fisher != "empirical") throw ConfigError("continual.ewc.fisher must be 'expected' or 'empirical'");
    if (mode != "separate" && mode != "online") throw ConfigError("continual.ewc.mode must be 'separate' or 'online'");
    fisher_expected = fisher == "expected";
    ewc_online = mode == "online";
    if (ewc_online) ewc_gamma = cfg.get("continual.ewc.gamma", 1.0);
  } else if (strategy == "replay") {
    replay_per_task = cfg.get<int64_t>("continual.replay.per_task", 50);
    replay_batch = cfg.get<int64_t>("continual.replay.batch_size", 64);
  } else if (strategy != "naive") {
    throw ConfigError("continual.strategy must be 'naive', 'ewc' or 'replay'");
  }

  // Per-task data and the classes each task may predict.
  const auto n_tasks = static_cast<int64_t>(task_classes.size());
  torch::Tensor allowed = torch::zeros({n_tasks, kDigitClasses}, torch::kBool);
  std::vector<Dataset> train, val, test;
  for (int64_t t = 0; t < n_tasks; ++t) {
    for (int64_t c : task_classes[static_cast<size_t>(t)]) {
      if (c < 0 || c >= kDigitClasses) throw ConfigError("task.tasks contains an invalid class");
      allowed[t][c].fill_(true);
    }
    if (scenario == "class") allowed[t].fill_(true);
    train.push_back(filter_classes(data.train, task_classes[static_cast<size_t>(t)]));
    val.push_back(filter_classes(data.val, task_classes[static_cast<size_t>(t)]));
    test.push_back(filter_classes(data.test, task_classes[static_cast<size_t>(t)]));
  }

  ModelIO io;
  io.kind = InputKind::Features;
  io.in_features = kDigitPixels;
  io.num_classes = kDigitClasses;
  ModelPtr model = make_model(cfg, io, ctx.seed);
  ctx.log.info("model: " + model->describe() + "; " + std::to_string(n_tasks) + " tasks, " + scenario +
               "-incremental, strategy " + strategy);
  const TrainSettings settings = TrainSettings::from(cfg);
  int64_t total_steps = 0;
  for (const auto& d : train) total_steps += epochs * ((d.size() + settings.batch_size - 1) / settings.batch_size);
  model->on_train_begin(total_steps);

  // Accuracy of the untrained model, the reference for forward transfer.
  std::vector<double> untrained_test(static_cast<size_t>(n_tasks)), untrained_val(static_cast<size_t>(n_tasks));
  for (int64_t j = 0; j < n_tasks; ++j) {
    untrained_test[static_cast<size_t>(j)] = evaluate(*model, test[static_cast<size_t>(j)], allowed[j]).acc;
    untrained_val[static_cast<size_t>(j)] = evaluate(*model, val[static_cast<size_t>(j)], allowed[j]).acc;
  }

  std::vector<std::vector<double>> acc_test(static_cast<size_t>(n_tasks), std::vector<double>(static_cast<size_t>(n_tasks)));
  auto acc_val = acc_test;
  const auto params = model->parameters();
  Rng shuffle_rng(derive_seed(ctx.seed, "shuffle"));
  Rng replay_rng(derive_seed(ctx.seed, "replay"));
  Rng fisher_rng(derive_seed(ctx.seed, "fisher"));
  std::vector<EwcTerm> ewc_terms;
  torch::Tensor memory_x, memory_y, memory_task;
  std::unique_ptr<AdamW> optimizer;
  int64_t step = 0;
  double examples_seen = 0.0;
  bool diverged = false;
  Stopwatch clock;

  for (int64_t t = 0; t < n_tasks && !diverged; ++t) {
    if (!optimizer || reset_optimizer) optimizer = std::make_unique<AdamW>(params, settings.adamw());
    const Dataset& d = train[static_cast<size_t>(t)];
    for (int64_t epoch = 1; epoch <= epochs && !diverged; ++epoch) {
      model->train();
      const auto order = shuffle_rng.permutation(d.size());
      for (int64_t start = 0; start < d.size(); start += settings.batch_size) {
        const int64_t end = std::min(d.size(), start + settings.batch_size);
        const torch::Tensor idx = index_tensor(order, start, end);
        torch::Tensor x = d.x.index_select(0, idx);
        torch::Tensor y = d.y.index_select(0, idx);
        torch::Tensor batch_allowed = allowed[t].unsqueeze(0).expand({end - start, kDigitClasses});
        if (memory_y.defined() && replay_batch > 0) {
          std::vector<int64_t> picks(static_cast<size_t>(replay_batch));
          for (auto& p : picks) p = static_cast<int64_t>(replay_rng.below(static_cast<uint64_t>(memory_y.size(0))));
          const torch::Tensor ridx = index_tensor(picks, 0, replay_batch);
          x = torch::cat({x, memory_x.index_select(0, ridx)});
          y = torch::cat({y, memory_y.index_select(0, ridx)});
          batch_allowed = torch::cat({batch_allowed, allowed.index_select(0, memory_task.index_select(0, ridx))});
        }
        model->on_step_begin(step);
        optimizer->zero_grad();
        torch::Tensor loss = torch::nn::functional::cross_entropy(restrict_logits(model->forward(x), batch_allowed), y);
        if (!ewc_terms.empty()) loss = loss + ewc_penalty(params, ewc_terms, ewc_lambda);
        if (!is_finite(loss)) {
          diverged = true;
          ctx.log.info("loss is not finite during task " + std::to_string(t) + "; stopping");
          break;
        }
        loss.backward();
        if (!model->on_after_backward(step, *optimizer)) {
          clip_grad_norm(optimizer->params(), settings.grad_clip);
          optimizer->step();
        }
        examples_seen += static_cast<double>(x.size(0));
        model->on_step_end(step);
        ++step;
      }
    }

    model->on_checkpoint();
    for (int64_t j = 0; j < n_tasks; ++j) {
      acc_test[static_cast<size_t>(t)][static_cast<size_t>(j)] = evaluate(*model, test[static_cast<size_t>(j)], allowed[j]).acc;
      acc_val[static_cast<size_t>(t)][static_cast<size_t>(j)] = evaluate(*model, val[static_cast<size_t>(j)], allowed[j]).acc;
    }
    ctx.log.metrics({{"task", t}, {"step", step}, {"test_acc", acc_test[static_cast<size_t>(t)]},
                     {"val_acc", acc_val[static_cast<size_t>(t)]}, {"time_s", clock.seconds()}});
    ctx.log.info("after task " + std::to_string(t) + ", test accuracy on tasks 0.." + std::to_string(t) + ": " +
                 row_text(acc_test[static_cast<size_t>(t)], static_cast<size_t>(t)));

    if (strategy == "ewc") {
      EwcTerm term;
      term.fisher = fisher_diagonal(*model, d, allowed[t], fisher_samples, fisher_expected, fisher_rng);
      for (const auto& p : params) term.anchor.push_back(p.detach().clone());
      if (ewc_online && !ewc_terms.empty()) {
        torch::NoGradGuard no_grad;
        for (size_t k = 0; k < params.size(); ++k) ewc_terms[0].fisher[k].mul_(ewc_gamma).add_(term.fisher[k]);
        ewc_terms[0].anchor = term.anchor;
      } else {
        ewc_terms.push_back(std::move(term));
      }
    }
    if (strategy == "replay") {
      const auto picks = replay_rng.sample(d.size(), std::min(replay_per_task, d.size()));
      const torch::Tensor idx = index_tensor(picks, 0, static_cast<int64_t>(picks.size()));
      const torch::Tensor task_ids = torch::full({static_cast<int64_t>(picks.size())}, t, torch::kInt64);
      memory_x = memory_x.defined() ? torch::cat({memory_x, d.x.index_select(0, idx)}) : d.x.index_select(0, idx);
      memory_y = memory_y.defined() ? torch::cat({memory_y, d.y.index_select(0, idx)}) : d.y.index_select(0, idx);
      memory_task = memory_task.defined() ? torch::cat({memory_task, task_ids}) : task_ids;
    }
  }

  const ContinualMetrics m = continual_metrics(acc_test, untrained_test);
  const ContinualMetrics mv = continual_metrics(acc_val, untrained_val);
  if (save) save_checkpoint(*model, ctx.dir / "model.pt");
  ctx.log.info("final: ACC " + std::to_string(100.0 * m.acc) + "%, BWT " + std::to_string(100.0 * m.bwt) + " points");

  nlohmann::json info = model_info(*model, 0);
  info["data"] = data.fingerprint;
  info["scenario"] = scenario;
  info["strategy"] = strategy;
  info["test_accuracy_matrix"] = acc_test;
  info["val_accuracy_matrix"] = acc_val;
  return {{"status", diverged ? "diverged" : "ok"},
          {"task_family", "continual"},
          {"primary", "acc"},
          {"metrics",
           {{"acc", m.acc},
            {"bwt", m.bwt},
            {"fwt", m.fwt},
            {"forgetting", m.forgetting},
            {"val_acc", mv.acc},
            {"val_bwt", mv.bwt},
            {"steps", step},
            {"train_time_s", clock.seconds()},
            {"train_macs", 3.0 * model->macs(0) * examples_seen}}},
          {"info", info}};
}

}  // namespace abpnn
