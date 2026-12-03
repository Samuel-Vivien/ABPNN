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

TEST_CASE(phase0_configs_run_and_use_every_key) {
  const std::filesystem::path dir = "configs/phase0";
  if (!std::filesystem::exists(dir)) SKIP("run the tests from the repository root");
  const bool have_digits = std::filesystem::exists("data/optdigits/optdigits.tra");
  const auto out = std::filesystem::temp_directory_path() / "abpnn_test_configs";
  std::filesystem::remove_all(out);

  int ran = 0;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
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
  EXPECT(ran > 0);

  // The report covers every run; it is left in the temporary directory for inspection.
  std::string csv;
  const std::string report = build_report(out, &csv);
  std::ofstream(out / "report.md") << report;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (entry.path().extension() != ".json") continue;
    if (!have_digits && read_json(entry.path())["task"]["type"] != "copy" &&
        read_json(entry.path())["task"]["type"] != "recall" && read_json(entry.path())["task"]["type"] != "parity") {
      continue;
    }
    EXPECT(report.find(entry.path().stem().string()) != std::string::npos);
  }
  EXPECT(std::count(csv.begin(), csv.end(), '\n') == ran + 1);
}
