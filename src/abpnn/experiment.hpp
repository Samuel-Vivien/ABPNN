#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace abpnn {

struct RunOptions {
  std::filesystem::path out_root = "runs/adhoc";
  std::filesystem::path data_dir = "data";
  std::vector<std::string> overrides;          // "key=value", applied to every configuration
  std::optional<std::vector<uint64_t>> seeds;  // Replaces each configuration's "seeds".
  std::string name;                            // Replaces the configuration's "name".
  int jobs = 1;                                // Parallel runs (child processes).
  bool force = false;                          // Re-run seeds that already finished.
  bool verbose = true;                         // Echo training progress to the console.
  bool progress = true;                        // Print one line per finished run.
};

struct RunOutcome {
  std::string name;
  uint64_t seed = 0;
  std::filesystem::path dir;
  nlohmann::json summary;
  bool cached = false;  // An earlier successful run was reused.
};

// Runs one seed of one configuration in this process. The run directory
// <out_root>/<name>/seed<k>/ receives (§12.3):
//   config.json    the resolved configuration, defaults included
//   meta.json      git commit, LibTorch and compiler versions, timing, unused keys
//   metrics.jsonl  one line per evaluation
//   log.txt        the console log
//   summary.json   final metrics and status
//   model.pt       final (validation-selected) parameters and buffers
RunOutcome run_single(const std::filesystem::path& config_path, uint64_t seed, const RunOptions& options);

// Runs every seed of every configuration. With jobs > 1 the runs execute in parallel child
// processes (one LibTorch thread each) and only progress lines are printed.
std::vector<RunOutcome> run_all(const std::vector<std::filesystem::path>& configs, const RunOptions& options);

// "digits_mlp seed 0: ok, test_acc 97.33% (12.1 s)"
std::string one_line(const RunOutcome& outcome);

}  // namespace abpnn
