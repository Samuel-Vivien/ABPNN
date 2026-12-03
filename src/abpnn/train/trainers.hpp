#pragma once

#include <cstdint>
#include <filesystem>

#include <nlohmann/json.hpp>

namespace abpnn {

class Config;
class RunLogger;

struct RunContext {
  Config& cfg;
  uint64_t seed;
  std::filesystem::path dir;       // This run's output directory.
  std::filesystem::path data_dir;  // Root of the downloaded datasets.
  RunLogger& log;
};

// Each trainer returns the run summary:
//   status       "ok" or "diverged"
//   task_family  "digits", "continual" or "sequence"
//   primary      name of the headline metric
//   metrics      final metrics (numbers)
//   info         model description, parameter count, MACs, data fingerprint
nlohmann::json train_digits(RunContext& ctx);      // task.type "digits", optionally occluded
nlohmann::json train_continual(RunContext& ctx);   // task.type "split_digits"
nlohmann::json train_sequence(RunContext& ctx);    // task.type "copy", "recall" or "parity"

}  // namespace abpnn
