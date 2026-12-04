// End-to-end checks of the experiment harness: run directories, caching, determinism,
// typo detection and reports.

#include <filesystem>
#include <fstream>

#include "abpnn/common/io.hpp"
#include "abpnn/eval/report.hpp"
#include "abpnn/experiment.hpp"
#include "test_framework.hpp"

using namespace abpnn;
using nlohmann::json;

namespace {

std::filesystem::path fresh_dir(const std::string& name) {
  const auto dir = std::filesystem::temp_directory_path() / ("abpnn_test_" + name);
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

std::filesystem::path write_config(const std::filesystem::path& dir, const json& cfg) {
  const auto path = dir / "config.json";
  std::ofstream(path) << cfg.dump(2);
  return path;
}

json tiny_copy_config() {
  return {{"name", "smoke"},
          {"task", {{"type", "copy"}, {"train_sizes", {2}}, {"eval_sizes", {2}}, {"eval_count", 50}}},
          {"model", {{"type", "gru"}, {"hidden_size", 16}, {"embed_dim", 8}}},
          {"train", {{"steps", 30}, {"eval_every", 10}, {"batch_size", 16}}},
          {"expect", {{"test_acc", {{"min", 0.0}}}}}};
}

RunOptions quiet_options(const std::filesystem::path& out) {
  RunOptions o;
  o.out_root = out;
  o.verbose = false;
  return o;
}

}  // namespace

TEST_CASE(sequence_run_writes_a_complete_run_directory) {
  const auto dir = fresh_dir("run_dir");
  const auto cfg = write_config(dir, tiny_copy_config());
  const RunOutcome r = run_single(cfg, 0, quiet_options(dir / "runs"));
  EXPECT_EQ(r.summary["status"].get<std::string>(), std::string("ok"));
  for (const char* file : {"config.json", "meta.json", "metrics.jsonl", "log.txt", "summary.json", "model.pt"}) {
    EXPECT(std::filesystem::exists(r.dir / file));
  }
  const json resolved = read_json(r.dir / "config.json");
  EXPECT_NEAR(resolved["train"]["lr"].get<double>(), 1e-3, 0.0);  // Defaults are recorded.
  EXPECT(read_json(r.dir / "meta.json")["build"].contains("git_commit"));
  EXPECT(run_single(cfg, 0, quiet_options(dir / "runs")).cached);

  const std::string report = build_report(dir / "runs");
  EXPECT(report.find("smoke") != std::string::npos);
  EXPECT(report.find("1 of 1 configurations meet their expectations") != std::string::npos);
}

TEST_CASE(same_seed_gives_identical_results) {
  const auto dir = fresh_dir("determinism");
  const auto cfg = write_config(dir, tiny_copy_config());
  const RunOutcome a = run_single(cfg, 3, quiet_options(dir / "a"));
  const RunOutcome b = run_single(cfg, 3, quiet_options(dir / "b"));
  const RunOutcome c = run_single(cfg, 4, quiet_options(dir / "c"));
  EXPECT_EQ(a.summary["metrics"]["test_loss"].get<double>(), b.summary["metrics"]["test_loss"].get<double>());
  EXPECT(a.summary["metrics"]["test_loss"].get<double>() != c.summary["metrics"]["test_loss"].get<double>());
}

TEST_CASE(editing_a_config_invalidates_its_finished_runs) {
  const auto dir = fresh_dir("stale");
  json config = tiny_copy_config();
  const auto path = write_config(dir, config);
  EXPECT(!run_single(path, 0, quiet_options(dir / "runs")).cached);
  EXPECT(run_single(path, 0, quiet_options(dir / "runs")).cached);
  config["train"]["steps"] = 40;  // Same file name and run name, different configuration.
  write_config(dir, config);
  const RunOutcome rerun = run_single(path, 0, quiet_options(dir / "runs"));
  EXPECT(!rerun.cached);
  EXPECT_EQ(rerun.summary["metrics"]["steps"].get<int64_t>(), int64_t{40});
  EXPECT(rerun.summary["config_input"] == config);
}

TEST_CASE(tune_expands_variants_and_compare_selects_the_best) {
  const auto dir = fresh_dir("tune");
  json config = tiny_copy_config();
  config["seeds"] = {0, 1};
  config["tune"] = {{"train.lr", {0.001, 0.003}}};
  const auto path = write_config(dir, config);
  RunOptions options = quiet_options(dir / "runs");
  options.progress = false;
  EXPECT_EQ(run_all({path}, options).size(), size_t{4});
  EXPECT(std::filesystem::exists(dir / "runs" / "smoke__train.lr=0.001" / "seed1" / "summary.json"));
  EXPECT(std::filesystem::exists(dir / "runs" / "smoke__train.lr=0.003" / "seed0" / "summary.json"));

  RunOptions pinned = options;  // A tuned key set with --set runs only that value (and reuses it).
  pinned.overrides = {"train.lr=0.003"};
  const auto rerun = run_all({path}, pinned);
  EXPECT_EQ(rerun.size(), size_t{2});
  EXPECT(rerun[0].cached && rerun[1].cached);

  std::string note;
  const auto chosen = select_variant(dir / "runs" / "smoke", "val_acc", &note);
  EXPECT(chosen.filename().string().rfind("smoke__train.lr=", 0) == 0);
  EXPECT(note.find("of 2 variants") != std::string::npos);
  EXPECT(build_report(dir / "runs").find("## Tuned configurations") != std::string::npos);
  CompareOptions compare;
  compare.a = dir / "runs" / "smoke";
  compare.b = dir / "runs" / "smoke";
  EXPECT(compare_runs(compare).find("selected smoke__train.lr=") != std::string::npos);
}

TEST_CASE(unstable_variants_are_never_selected) {
  // Pre-registration rule 6: a learning rate at which 2 of 5 seeds diverged is unstable, so it
  // must not win on the mean of its 3 surviving seeds, however accurate they are.
  const auto dir = fresh_dir("unstable");
  const auto write_runs = [&](const std::string& name, const std::vector<std::string>& statuses, double val) {
    for (size_t seed = 0; seed < statuses.size(); ++seed) {
      const auto run_dir = dir / name / ("seed" + std::to_string(seed));
      std::filesystem::create_directories(run_dir);
      json s = {{"name", name}, {"seed", seed}, {"status", statuses[seed]},
                {"task_family", "digits"}, {"task", "digits"}, {"primary", "test_acc"}};
      if (statuses[seed] == "ok") s["metrics"] = {{"val_acc", val}, {"test_acc", val - 0.04}};
      std::ofstream(run_dir / "summary.json") << s.dump();
    }
  };
  const std::vector<std::string> stable(5, "ok");
  write_runs("lr__train.lr=0.003", stable, 0.95);
  write_runs("lr__train.lr=0.01", {"ok", "diverged", "ok", "diverged", "ok"}, 0.99);
  write_runs("lr__train.lr=0.001", {"ok", "ok", "diverged", "ok", "ok"}, 0.93);  // 1 of 5 is allowed.

  std::string note;
  const auto chosen = select_variant(dir / "lr", "val_acc", &note);
  EXPECT_EQ(chosen.filename().string(), std::string("lr__train.lr=0.003"));
  EXPECT(note.find("of 3 variants") != std::string::npos);
  EXPECT(note.find("unstable, not eligible: lr__train.lr=0.01") != std::string::npos);
  EXPECT(note.find("lr__train.lr=0.001") == std::string::npos);
  const std::string report = build_report(dir);
  EXPECT(report.find("| lr | train.lr=0.003 | 95.00") != std::string::npos);

  write_runs("all__train.lr=0.01", {"diverged", "diverged", "ok", "ok", "ok"}, 0.99);
  write_runs("all__train.lr=0.003", {"ok", "failed", "diverged", "ok", "ok"}, 0.95);
  bool threw = false;
  try {
    select_variant(dir / "all", "val_acc", nullptr);
  } catch (const std::runtime_error& e) {
    threw = std::string(e.what()).find("rule 6") != std::string::npos;
  }
  EXPECT(threw);
  EXPECT(build_report(dir).find("| all | none: every variant is unstable") != std::string::npos);
}

TEST_CASE(unused_config_keys_are_reported) {
  const auto dir = fresh_dir("typo");
  json config = tiny_copy_config();
  config["train"]["learning_rate"] = 0.1;  // Typo for train.lr.
  const auto cfg = write_config(dir, config);
  const RunOutcome r = run_single(cfg, 0, quiet_options(dir / "runs"));
  const json unused = read_json(r.dir / "meta.json")["unused_config_keys"];
  EXPECT_EQ(unused.size(), size_t{1});
  EXPECT_EQ(unused[0].get<std::string>(), std::string("train.learning_rate"));
}

TEST_CASE(overrides_change_the_run_name) {
  const auto dir = fresh_dir("overrides");
  const auto cfg = write_config(dir, tiny_copy_config());
  RunOptions o = quiet_options(dir / "runs");
  o.overrides = {"train.lr=0.003"};
  const RunOutcome r = run_single(cfg, 0, o);
  EXPECT_EQ(r.name, std::string("smoke__train.lr=0.003"));
  EXPECT_NEAR(read_json(r.dir / "config.json")["train"]["lr"].get<double>(), 0.003, 0.0);
}

TEST_CASE(failed_runs_are_recorded_not_thrown) {
  const auto dir = fresh_dir("failure");
  json config = tiny_copy_config();
  config["model"]["type"] = "no_such_model";
  const RunOutcome r = run_single(write_config(dir, config), 0, quiet_options(dir / "runs"));
  EXPECT_EQ(r.summary["status"].get<std::string>(), std::string("failed"));
  EXPECT(r.summary["error"].get<std::string>().find("no_such_model") != std::string::npos);
}

TEST_CASE(digits_run_end_to_end) {
  if (!std::filesystem::exists("data/optdigits/optdigits.tra")) SKIP("digits not downloaded");
  const auto dir = fresh_dir("digits");
  const json config = {{"name", "digits_smoke"},
                       {"task", {{"type", "digits"}, {"occlusion", {{"patch", 2}}}}},
                       {"model", {{"type", "mlp"}, {"hidden", {32}}}},
                       {"train", {{"epochs", 3}}}};
  const RunOutcome r = run_single(write_config(dir, config), 0, quiet_options(dir / "runs"));
  EXPECT_EQ(r.summary["status"].get<std::string>(), std::string("ok"));
  EXPECT(r.summary["metrics"]["test_acc"].get<double>() > 0.5);
}

TEST_CASE(continual_run_end_to_end) {
  if (!std::filesystem::exists("data/optdigits/optdigits.tra")) SKIP("digits not downloaded");
  const auto dir = fresh_dir("continual");
  for (const std::string strategy : {"naive", "ewc", "replay"}) {
    const json config = {{"name", "split_" + strategy},
                         {"task", {{"type", "split_digits"}, {"tasks", {{0, 1}, {2, 3}, {4, 5}}}}},
                         {"model", {{"type", "mlp"}, {"hidden", {32}}}},
                         {"continual", {{"strategy", strategy}, {"epochs_per_task", 1}, {"ewc", {{"samples", 20}}}}}};
    const RunOutcome r = run_single(write_config(dir, config), 0, quiet_options(dir / "runs"));
    EXPECT_EQ(r.summary["status"].get<std::string>(), std::string("ok"));
    const auto& m = r.summary["metrics"];
    EXPECT(m["acc"].get<double>() > 0.5 && m["acc"].get<double>() <= 1.0);
    EXPECT(r.summary["info"]["test_accuracy_matrix"].size() == 3);
  }
}
