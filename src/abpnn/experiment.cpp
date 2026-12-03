#include "abpnn/experiment.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>

#include <ATen/Parallel.h>
#include <torch/torch.h>

#include "abpnn/common/build_info.hpp"
#include "abpnn/common/config.hpp"
#include "abpnn/common/io.hpp"
#include "abpnn/eval/report.hpp"
#include "abpnn/train/trainers.hpp"

namespace abpnn {
namespace {

std::string sanitize(const std::string& text) {
  std::string out;
  for (char c : text) {
    const bool keep = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' ||
                      c == '_' || c == '-' || c == '=';
    out += keep ? c : '_';
  }
  return out;
}

Config load_config(const std::filesystem::path& path, const RunOptions& options) {
  Config cfg = Config::load(path);
  for (const auto& assignment : options.overrides) cfg.apply_override(assignment);
  return cfg;
}

// Overrides become part of the name, so sweeps never overwrite each other's runs.
std::string resolve_name(Config& cfg, const std::filesystem::path& path, const RunOptions& options) {
  const std::string configured = cfg.get<std::string>("name", path.stem().string());
  if (!options.name.empty()) return options.name;
  std::string name = configured;
  for (const auto& assignment : options.overrides) name += "__" + sanitize(assignment);
  return name;
}

std::vector<uint64_t> resolve_seeds(Config& cfg, const RunOptions& options) {
  const auto configured = cfg.get<std::vector<uint64_t>>("seeds", {0, 1, 2, 3, 4});
  return options.seeds ? *options.seeds : configured;
}

std::filesystem::path run_dir(const RunOptions& options, const std::string& name, uint64_t seed) {
  return options.out_root / name / ("seed" + std::to_string(seed));
}

// Returns a finished run's summary when it may be reused: the run succeeded and used exactly
// this configuration (file contents plus overrides). Editing a configuration therefore makes
// its earlier results stale instead of silently reusing them.
std::optional<nlohmann::json> cached_summary(const std::filesystem::path& dir, bool force,
                                             const nlohmann::json& config_input) {
  const auto path = dir / "summary.json";
  if (force || !std::filesystem::exists(path)) return std::nullopt;
  try {
    nlohmann::json s = read_json(path);
    if (s.value("status", "") == "ok" && s.contains("config_input") && s["config_input"] == config_input) return s;
  } catch (const std::exception&) {
  }
  return std::nullopt;
}

// Expands the configuration's "tune" section, e.g. {"train.lr": [0.0003, 0.001, 0.003]}, into one
// list of extra overrides per combination of values (pre-registration rule 3: every model in a
// comparison gets the same tuning budget). Keys already set with --set are not expanded, which
// is also how a child process runs exactly one variant.
std::vector<std::vector<std::string>> tune_variants(const Config& cfg, const RunOptions& options) {
  std::vector<std::vector<std::string>> variants{{}};
  if (!cfg.user().contains("tune")) return variants;
  const nlohmann::json& tune = cfg.user()["tune"];
  if (!tune.is_object()) throw ConfigError("tune must map config keys to lists of values");
  for (auto it = tune.begin(); it != tune.end(); ++it) {
    const std::string& key = it.key();
    const bool fixed = std::any_of(options.overrides.begin(), options.overrides.end(),
                                   [&](const std::string& o) { return o.rfind(key + "=", 0) == 0; });
    if (fixed) continue;
    if (!it.value().is_array() || it.value().empty()) throw ConfigError("tune." + key + " must be a non-empty list");
    std::vector<std::vector<std::string>> next;
    for (const auto& variant : variants) {
      for (const auto& value : it.value()) {
        auto extended = variant;
        extended.push_back(key + "=" + value.dump());
        next.push_back(std::move(extended));
      }
    }
    variants = std::move(next);
  }
  return variants;
}

nlohmann::json dispatch(RunContext& ctx) {
  const auto type = ctx.cfg.get<std::string>("task.type", "digits");
  if (type == "digits") return train_digits(ctx);
  if (type == "split_digits") return train_continual(ctx);
  if (type == "copy" || type == "recall" || type == "parity") return train_sequence(ctx);
  throw ConfigError("unknown task.type '" + type + "' (expected digits, split_digits, copy, recall or parity)");
}

}  // namespace

RunOutcome run_single(const std::filesystem::path& config_path, uint64_t seed, const RunOptions& options) {
  Config cfg = load_config(config_path, options);
  const nlohmann::json config_input = cfg.user();
  RunOutcome out;
  out.name = resolve_name(cfg, config_path, options);
  out.seed = seed;
  out.dir = run_dir(options, out.name, seed);
  if (auto cached = cached_summary(out.dir, options.force, config_input)) {
    out.summary = std::move(*cached);
    out.cached = true;
    return out;
  }
  const bool replacing = std::filesystem::exists(out.dir / "summary.json");

  std::filesystem::create_directories(out.dir);
  RunLogger log(out.dir, options.verbose);
  if (replacing) {
    log.info(options.force ? "replacing earlier results (--force)"
                           : "replacing earlier results: they failed or used a different configuration");
  }
  // Keys that describe the experiment rather than configure it.
  cfg.get<std::string>("description", "");
  resolve_seeds(cfg, options);
  const nlohmann::json expect = cfg.section("expect");
  cfg.section("notes");
  cfg.section("tune");  // Expanded by run_all; a single run uses the values it was given.

  const int threads = cfg.get("threads", 1);
  at::set_num_threads(threads);
  torch::manual_seed(seed);
  const std::string started = now_iso8601();
  Stopwatch clock;
  log.info("run " + out.name + ", seed " + std::to_string(seed) + " -> " + out.dir.generic_string());

  RunContext ctx{cfg, seed, out.dir, options.data_dir, log};
  nlohmann::json summary;
  try {
    summary = dispatch(ctx);
  } catch (const std::exception& e) {
    summary = {{"status", "failed"}, {"error", e.what()}};
    log.info(std::string("error: ") + e.what());
  }
  summary["name"] = out.name;
  summary["seed"] = seed;
  summary["task"] = cfg.get<std::string>("task.type", "digits");
  summary["model_type"] = cfg.get<std::string>("model.type", "mlp");
  summary["expect"] = expect.is_object() ? expect : nlohmann::json::object();
  summary["config_file"] = config_path.generic_string();
  summary["config_input"] = config_input;
  summary["git_commit"] = git_commit();
  summary["git_dirty"] = git_dirty();

  const auto unused = cfg.unused_keys();
  for (const auto& key : unused) log.info("warning: config key '" + key + "' was not used (typo?)");
  const nlohmann::json meta = {{"build", build_info()},
                               {"seed", seed},
                               {"threads", threads},
                               {"started", started},
                               {"finished", now_iso8601()},
                               {"wall_time_s", clock.seconds()},
                               {"host", hostname()},
                               {"config_file", config_path.generic_string()},
                               {"overrides", options.overrides},
                               {"data_dir", options.data_dir.generic_string()},
                               {"unused_config_keys", unused}};
  write_json(out.dir / "config.json", cfg.resolved());
  write_json(out.dir / "meta.json", meta);
  write_json(out.dir / "summary.json", summary);
  out.summary = std::move(summary);
  return out;
}

std::vector<RunOutcome> run_all(const std::vector<std::filesystem::path>& configs, const RunOptions& options) {
  struct Job {
    std::filesystem::path config;
    std::string name;
    uint64_t seed;
    nlohmann::json config_input;
    std::vector<std::string> overrides;  // --set values plus this variant's tuned values.
  };
  std::vector<Job> jobs;
  for (const auto& path : configs) {
    const Config base = load_config(path, options);
    for (const auto& variant : tune_variants(base, options)) {
      RunOptions variant_options = options;
      variant_options.overrides.insert(variant_options.overrides.end(), variant.begin(), variant.end());
      Config cfg = load_config(path, variant_options);
      const nlohmann::json config_input = cfg.user();
      const std::string name = resolve_name(cfg, path, variant_options);
      for (uint64_t seed : resolve_seeds(cfg, variant_options)) {
        jobs.push_back({path, name, seed, config_input, variant_options.overrides});
      }
    }
  }

  std::vector<RunOutcome> results(jobs.size());
  std::mutex mutex;
  size_t done = 0;
  auto finish = [&](size_t i, RunOutcome outcome) {
    std::lock_guard<std::mutex> lock(mutex);
    results[i] = std::move(outcome);
    ++done;
    if (options.progress) std::cout << "[" << done << "/" << jobs.size() << "] " << one_line(results[i]) << std::endl;
  };

  if (options.jobs <= 1) {
    for (size_t i = 0; i < jobs.size(); ++i) {
      RunOptions job_options = options;
      job_options.overrides = jobs[i].overrides;
      finish(i, run_single(jobs[i].config, jobs[i].seed, job_options));
    }
    return results;
  }

  const std::string exe = executable_path().string();
  std::atomic<size_t> next{0};
  auto worker = [&]() {
    for (size_t i = next++; i < jobs.size(); i = next++) {
      const Job& job = jobs[i];
      RunOutcome outcome;
      outcome.name = job.name;
      outcome.seed = job.seed;
      outcome.dir = run_dir(options, job.name, job.seed);
      if (auto cached = cached_summary(outcome.dir, options.force, job.config_input)) {
        outcome.summary = std::move(*cached);
        outcome.cached = true;
      } else {
        std::vector<std::string> args{exe, "run", job.config.generic_string(), "--seeds", std::to_string(job.seed),
                                      "--out", options.out_root.generic_string(), "--data",
                                      options.data_dir.generic_string(), "--quiet"};
        if (!options.name.empty()) {
          args.push_back("--name");
          args.push_back(options.name);
        }
        for (const auto& assignment : job.overrides) {
          args.push_back("--set");
          args.push_back(assignment);
        }
        if (options.force) args.push_back("--force");
        const int code = run_command(args);
        try {
          outcome.summary = read_json(outcome.dir / "summary.json");
        } catch (const std::exception&) {
          outcome.summary = {{"status", "failed"}, {"error", "child process exited with code " + std::to_string(code)}};
        }
      }
      finish(i, std::move(outcome));
    }
  };
  std::vector<std::thread> pool;
  const size_t n_workers = std::min(static_cast<size_t>(options.jobs), jobs.size());
  for (size_t k = 0; k < n_workers; ++k) pool.emplace_back(worker);
  for (auto& t : pool) t.join();
  return results;
}

std::string one_line(const RunOutcome& outcome) {
  const auto& s = outcome.summary;
  std::ostringstream os;
  os << outcome.name << " seed " << outcome.seed << ": " << s.value("status", "unknown");
  const std::string primary = s.value("primary", "");
  if (s.value("status", "") == "ok" && !primary.empty() && s.contains("metrics") && s["metrics"].contains(primary)) {
    os << ", " << primary << " " << format_metric(primary, s["metrics"][primary].get<double>());
  }
  if (s.contains("metrics") && s["metrics"].contains("train_time_s")) {
    char t[32];
    std::snprintf(t, sizeof t, " (%.1f s)", s["metrics"]["train_time_s"].get<double>());
    os << t;
  }
  if (s.contains("error")) os << " - " << s["error"].get<std::string>();
  if (outcome.cached) os << " [already done]";
  return os.str();
}

}  // namespace abpnn
