// Digit classification, clean or occluded (Tier 1; hypotheses H1-H3 and H5).

#include <cstdio>
#include <optional>

#include "abpnn/common/config.hpp"
#include "abpnn/common/io.hpp"
#include "abpnn/common/rng.hpp"
#include "abpnn/data/digits.hpp"
#include "abpnn/models/model.hpp"
#include "abpnn/train/common.hpp"
#include "abpnn/train/optim.hpp"
#include "abpnn/train/trainers.hpp"

namespace abpnn {
namespace {

// Occluded digits: one square patch per image is overwritten. Training images get fresh
// occluders every batch (from the run seed). Validation and test occluders are fixed by
// task.occlusion.seed, so every model and seed is evaluated on identical images.
struct Occlusion {
  bool enabled = false;
  int64_t patch = 4;
  float fill = 0.0f;
  bool train = true;
  bool eval = true;
  uint64_t seed = 0;
};

Occlusion read_occlusion(Config& cfg) {
  Occlusion o;
  if (!cfg.has("task.occlusion")) return o;
  o.enabled = true;
  o.patch = cfg.get<int64_t>("task.occlusion.patch", o.patch);
  o.fill = static_cast<float>(cfg.get("task.occlusion.fill", 0.0));
  o.train = cfg.get("task.occlusion.train", o.train);
  o.eval = cfg.get("task.occlusion.eval", o.eval);
  o.seed = cfg.get<uint64_t>("task.occlusion.seed", o.seed);
  if (o.patch < 1 || o.patch > kDigitSide) throw ConfigError("task.occlusion.patch must be in [1, 8]");
  return o;
}

}  // namespace

nlohmann::json train_digits(RunContext& ctx) {
  Config& cfg = ctx.cfg;
  DigitsData data = load_digits_from_config(cfg, ctx.data_dir);
  const Occlusion occlusion = read_occlusion(cfg);
  if (occlusion.enabled && occlusion.eval) {
    Rng val_rng(derive_seed(occlusion.seed, "occlusion-validation"));
    Rng test_rng(derive_seed(occlusion.seed, "occlusion-test"));
    data.val.x = occlude(data.val.x, occlusion.patch, occlusion.fill, val_rng);
    data.test.x = occlude(data.test.x, occlusion.patch, occlusion.fill, test_rng);
  }

  const TrainSettings settings = TrainSettings::from(cfg);
  const int64_t epochs = cfg.get<int64_t>("train.epochs", 100);
  const int64_t log_every = cfg.get<int64_t>("train.log_every", 10);
  const auto select = cfg.get<std::string>("train.select", "best_val");
  const bool save = cfg.get("train.save_checkpoint", true);
  if (epochs < 1) throw ConfigError("train.epochs must be positive");
  if (select != "best_val" && select != "last") throw ConfigError("train.select must be 'best_val' or 'last'");

  ModelIO io;
  io.kind = InputKind::Features;
  io.in_features = kDigitPixels;
  io.num_classes = kDigitClasses;
  ModelPtr model = make_model(cfg, io, ctx.seed);
  const auto halt_thresholds = cfg.get<std::vector<double>>("eval.halt_thresholds", {});
  if (!halt_thresholds.empty() && !model->can_halt()) {
    throw ConfigError("eval.halt_thresholds needs a model that supports adaptive halting");
  }
  ctx.log.info("model: " + model->describe() + ", " + std::to_string(model->learned_params()) + " learned parameters");
  ctx.log.info("data: " + data.describe() + (occlusion.enabled ? ", occluded" : ""));

  AdamW optimizer(model->parameters(), settings.adamw());
  const int64_t n = data.train.size();
  const int64_t steps_per_epoch = (n + settings.batch_size - 1) / settings.batch_size;
  model->on_train_begin(epochs * steps_per_epoch);

  Rng shuffle_rng(derive_seed(ctx.seed, "shuffle"));
  Rng occlusion_rng(derive_seed(ctx.seed, "occlusion-train"));
  std::optional<Snapshot> best;
  double best_val = -1.0;
  int64_t best_epoch = 0, step = 0, epochs_run = 0, examples_seen = 0;
  double grad_norm_max = 0.0;
  bool diverged = false;
  Stopwatch clock;

  for (int64_t epoch = 1; epoch <= epochs && !diverged; ++epoch) {
    model->train();
    const auto order = shuffle_rng.permutation(n);
    double loss_sum = 0.0, grad_norm_sum = 0.0;
    int64_t correct = 0, clipped_steps = 0;
    for (int64_t start = 0; start < n; start += settings.batch_size) {
      const int64_t end = std::min(n, start + settings.batch_size);
      const torch::Tensor idx = index_tensor(order, start, end);
      torch::Tensor x = data.train.x.index_select(0, idx);
      const torch::Tensor y = data.train.y.index_select(0, idx);
      if (occlusion.enabled && occlusion.train) x = occlude(x, occlusion.patch, occlusion.fill, occlusion_rng);

      model->on_step_begin(step);
      optimizer.zero_grad();
      const torch::Tensor logits = model->forward(x);
      const torch::Tensor loss = torch::nn::functional::cross_entropy(logits, y);
      if (!is_finite(loss)) {
        diverged = true;
        ctx.log.info("loss is not finite at epoch " + std::to_string(epoch) + "; stopping");
        break;
      }
      loss.backward();
      if (!model->on_after_backward(step, optimizer)) {
        const double norm = clip_grad_norm(optimizer.params(), settings.grad_clip);
        grad_norm_sum += norm;
        grad_norm_max = std::max(grad_norm_max, norm);
        ++clipped_steps;
        optimizer.step();
      }
      loss_sum += loss.item<double>() * static_cast<double>(end - start);
      correct += (logits.argmax(1) == y).sum().item<int64_t>();
      examples_seen += end - start;
      model->on_step_end(step);
      ++step;
    }
    if (diverged) break;
    epochs_run = epoch;

    model->on_checkpoint();
    const EvalResult val = evaluate(*model, data.val);
    nlohmann::json row = {{"epoch", epoch},
                          {"step", step},
                          {"train_loss", loss_sum / static_cast<double>(n)},
                          {"train_acc", static_cast<double>(correct) / static_cast<double>(n)},
                          {"val_loss", val.loss},
                          {"val_acc", val.acc},
                          {"grad_norm", clipped_steps ? grad_norm_sum / static_cast<double>(clipped_steps) : 0.0},
                          {"time_s", clock.seconds()}};
    row.update(model->stats());
    ctx.log.metrics(row);
    if (val.acc > best_val) {
      best_val = val.acc;
      best_epoch = epoch;
      best.emplace(*model);
    }
    if (epoch % log_every == 0 || epoch == epochs) {
      char line[160];
      std::snprintf(line, sizeof line, "epoch %4lld  train loss %.4f acc %.2f%%  val loss %.4f acc %.2f%%",
                    static_cast<long long>(epoch), loss_sum / static_cast<double>(n),
                    100.0 * static_cast<double>(correct) / static_cast<double>(n), val.loss, 100.0 * val.acc);
      ctx.log.info(line);
    }
  }

  if (select == "best_val" && best) best->restore(*model);
  const EvalResult test = evaluate(*model, data.test);
  // Evaluated last, so the model's dynamics statistics (info.stats) describe the validation set.
  const EvalResult val = evaluate(*model, data.val);
  const double train_time = clock.seconds();
  if (save) save_checkpoint(*model, ctx.dir / "model.pt");
  ctx.log.info("selected epoch " + std::to_string(best_epoch) + ": test acc " + std::to_string(100.0 * test.acc) + "%");

  nlohmann::json metrics = {{"test_acc", test.acc},
                            {"test_loss", test.loss},
                            {"val_acc", val.acc},
                            {"val_loss", val.loss},
                            {"best_epoch", best_epoch},
                            {"epochs_run", epochs_run},
                            {"steps", step},
                            {"grad_norm_max", grad_norm_max},
                            {"train_time_s", train_time},
                            // Forward plus backward is about 3x the forward cost (§9.3).
                            {"train_macs", 3.0 * model->macs(0) * static_cast<double>(examples_seen)}};
  // Adaptive halting (§4.6) is evaluated on the trained model at each threshold.
  for (double threshold : halt_thresholds) {
    const HaltResult v = evaluate_halting(*model, data.val, threshold);
    const HaltResult t = evaluate_halting(*model, data.test, threshold);
    const std::string tag = "@halt=" + nlohmann::json(threshold).dump();
    metrics["val_acc" + tag] = v.acc;
    metrics["val_steps" + tag] = v.mean_steps;
    metrics["test_acc" + tag] = t.acc;
    metrics["test_steps" + tag] = t.mean_steps;
  }

  nlohmann::json info = model_info(*model, 0);
  info["data"] = data.fingerprint;
  info["train_examples"] = data.train.size();
  info["occluded"] = occlusion.enabled;
  return {{"status", diverged ? "diverged" : "ok"},
          {"task_family", "digits"},
          {"primary", "test_acc"},
          {"metrics", metrics},
          {"info", info}};
}

}  // namespace abpnn
