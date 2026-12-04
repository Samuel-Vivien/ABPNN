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

// Tuned variants of a configuration are named <name>__<key>=<value> (see "tune" in a config).
// If `path` is not a directory, returns the sibling variant <path>__* with the highest mean of
// select_by over its successful runs (pre-registration rule 3) and describes the choice in note.
// Unstable variants, which diverged or failed in more than 1 of 5 seeds, are never selected
// (rule 6); if every variant is unstable, it throws.
std::filesystem::path select_variant(const std::filesystem::path& path, const std::string& select_by, std::string* note);

// Compares configuration A with configuration B on one metric across seeds, using Welch's
// t-test and the decision rules in docs/phase0/preregistration.md:
//   superiority:     supported if mean(A) - mean(B) >= margin and the one-sided p < alpha.
//   non-inferiority: supported if the lower one-sided (1 - alpha) confidence bound of
//                    mean(A) - mean(B) is above -margin.
// A and B may name tuned configurations; their best variants are selected on select_by.
// metric_b, if set, is the metric read from B (for example, accuracy with and without halting
// from the same runs). With minus_c and minus_d set, the tested quantity is the difference of
// differences (A - B) - (C - D).
struct CompareOptions {
  std::filesystem::path a;
  std::filesystem::path b;
  std::filesystem::path minus_c;
  std::filesystem::path minus_d;
  std::string metric = "test_acc";
  std::string metric_b;
  double margin = 0.0;
  bool lower_is_better = false;
  bool noninferiority = false;
  double alpha = 0.05;
  std::string select_by = "val_acc";
};
std::string compare_runs(const CompareOptions& options, bool* supported = nullptr);

}  // namespace abpnn
