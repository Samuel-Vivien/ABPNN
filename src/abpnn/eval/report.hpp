#pragma once

#include <filesystem>
#include <string>

namespace abpnn {

// Metrics whose names contain acc, bwt, fwt or forgetting are fractions and print as percentages.
bool is_percent_metric(const std::string& key);
std::string format_metric(const std::string& key, double value);

// Aggregates every summary.json under runs_dir into a Markdown report: expectation checks
// (the Phase 0 exit criterion), an overview, and per-task tables of mean +/- standard
// deviation over seeds. If csv is not null it receives one row per run.
std::string build_report(const std::filesystem::path& runs_dir, std::string* csv = nullptr);

// Compares configuration A with configuration B on one metric across seeds, using Welch's
// t-test and the decision rules in docs/phase0/preregistration.md:
//   superiority:     supported if mean(A) - mean(B) >= margin and the one-sided p < alpha.
//   non-inferiority: supported if the lower one-sided (1 - alpha) confidence bound of
//                    mean(A) - mean(B) is above -margin.
struct CompareOptions {
  std::filesystem::path a;
  std::filesystem::path b;
  std::string metric = "test_acc";
  double margin = 0.0;
  bool lower_is_better = false;
  bool noninferiority = false;
  double alpha = 0.05;
};
std::string compare_runs(const CompareOptions& options, bool* supported = nullptr);

}  // namespace abpnn
