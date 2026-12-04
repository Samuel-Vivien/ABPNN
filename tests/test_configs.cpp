// Every shipped configuration must load, run end to end on a tiny budget, and read every key
// it sets (an unread key is usually a typo).

#include <algorithm>
#include <filesystem>
#include <fstream>

#include "abpnn/common/io.hpp"
#include "abpnn/eval/report.hpp"
#include "abpnn/experiment.hpp"
#include "test_framework.hpp"

using namespace abpnn;
using nlohmann::json;

namespace {

// Runs every configuration in dir once (seed 0, tiny budget) and returns how many ran.
int smoke_test_configs(const std::filesystem::path& dir, const std::filesystem::path& out) {
  const bool have_digits = std::filesystem::exists("data/optdigits/optdigits.tra");
  int ran = 0;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(dir)) {
    if (entry.path().extension() != ".json") continue;
    const json cfg = read_json(entry.path());
    const std::string type = cfg["task"]["type"].get<std::string>();
    RunOptions options;
    options.out_root = out;
    options.verbose = false;
    if (type == "digits") {
      if (!have_digits) continue;
      options.overrides = {"train.epochs=1"};
    } else if (type == "split_digits") {
      if (!have_digits) continue;
      options.overrides = {"continual.epochs_per_task=1"};
      if (cfg["continual"]["strategy"] == "ewc") options.overrides.push_back("continual.ewc.samples=10");
    } else {
      options.overrides = {"train.steps=20", "train.eval_every=10", "task.eval_count=20"};
    }
    const RunOutcome r = run_single(entry.path(), 0, options);
    const std::string file = entry.path().filename().string();
    if (r.summary.value("status", "") != "ok") ABPNN_TEST_FAIL(file << ": " << r.summary.value("error", "not ok"));
    const json unused = read_json(r.dir / "meta.json")["unused_config_keys"];
    if (!unused.empty()) ABPNN_TEST_FAIL(file << " sets keys that are never read: " << unused.dump());
    ++ran;
  }
  return ran;
}

}  // namespace

TEST_CASE(phase0_configs_run_and_use_every_key) {
  const std::filesystem::path dir = "configs/phase0";
  if (!std::filesystem::exists(dir)) SKIP("run the tests from the repository root");
  const auto out = std::filesystem::temp_directory_path() / "abpnn_test_configs";
  std::filesystem::remove_all(out);
  const int ran = smoke_test_configs(dir, out);
  EXPECT(ran > 0);

  // The report covers every run; it is left in the temporary directory for inspection.
  std::string csv;
  const std::string report = build_report(out, &csv);
  std::ofstream(out / "report.md") << report;
  EXPECT(std::count(csv.begin(), csv.end(), '\n') == ran + 1);
  if (std::filesystem::exists("data/optdigits/optdigits.tra")) {
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
      if (entry.path().extension() == ".json") EXPECT(report.find(entry.path().stem().string()) != std::string::npos);
    }
  }
}

TEST_CASE(phase1_configs_run_and_use_every_key) {
  const std::filesystem::path dir = "configs/phase1";
  if (!std::filesystem::exists(dir)) SKIP("run the tests from the repository root");
  if (!std::filesystem::exists("data/optdigits/optdigits.tra")) SKIP("digits not downloaded");
  const auto out = std::filesystem::temp_directory_path() / "abpnn_test_configs_phase1";
  std::filesystem::remove_all(out);
  EXPECT(smoke_test_configs(dir, out) > 0);
}

TEST_CASE(phase2_configs_run_and_use_every_key) {
  const std::filesystem::path dir = "configs/phase2";
  if (!std::filesystem::exists(dir)) SKIP("run the tests from the repository root");
  if (!std::filesystem::exists("data/optdigits/optdigits.tra")) SKIP("digits not downloaded");
  const auto out = std::filesystem::temp_directory_path() / "abpnn_test_configs_phase2";
  std::filesystem::remove_all(out);
  EXPECT(smoke_test_configs(dir, out) > 0);
}
