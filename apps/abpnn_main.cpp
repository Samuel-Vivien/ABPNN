// Command-line entry point for ABPNN experiments.

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <ATen/Context.h>
#include <ATen/Parallel.h>
#include <torch/torch.h>

#include "abpnn/common/build_info.hpp"
#include "abpnn/common/stats.hpp"
#include "abpnn/eval/report.hpp"
#include "abpnn/experiment.hpp"

namespace {

constexpr const char* kUsage = R"(ABPNN research harness

Usage:
  abpnn run <config.json> [options]      Train one configuration (all of its seeds)
  abpnn suite <config-dir> [options]     Train every *.json in a directory, then write a report
  abpnn report <runs-dir> [--out FILE]   Aggregate finished runs into Markdown and CSV
  abpnn compare <runs-A> <runs-B> [<runs-C> <runs-D>] --metric NAME [--metric-b NAME]
                [--margin X] [--noninferiority] [--lower-is-better] [--alpha A]
                [--select-by METRIC]
                                         Test A against B with the pre-registered rule; with
                                         four directories, test (A - B) - (C - D). --metric-b
                                         is the metric read from B, C and D (default: --metric).
                                         For a tuned configuration, pass its name without the
                                         __setting suffix; the variant with the best mean
                                         --select-by (default val_acc) is used.
  abpnn info                             Show build information

Options for run and suite:
  --seeds LIST     Seeds to run, e.g. 0,1,2 or 0-4 (default: the config's "seeds")
  --out DIR        Output root (run: runs/adhoc; suite: runs/<config-dir name>)
  --data DIR       Dataset root (default: data)
  --set KEY=VALUE  Override a config value, e.g. --set train.lr=0.003 (repeatable)
  --name NAME      Run name (default: the config's "name" plus any overrides)
  --jobs N         Run N seeds in parallel processes (default: 1)
  --force          Re-run seeds that already finished
  --quiet          Do not print training progress
)";

struct Args {
  std::vector<std::string> positional;
  std::map<std::string, std::vector<std::string>> options;
  std::set<std::string> flags;

  bool flag(const std::string& name) const { return flags.count(name) > 0; }
  std::string option(const std::string& name, const std::string& fallback = "") const {
    const auto it = options.find(name);
    return it == options.end() ? fallback : it->second.back();
  }
  std::vector<std::string> all(const std::string& name) const {
    const auto it = options.find(name);
    return it == options.end() ? std::vector<std::string>{} : it->second;
  }
};

Args parse(const std::vector<std::string>& tokens, const std::set<std::string>& flag_names,
           const std::set<std::string>& option_names) {
  Args args;
  for (size_t i = 0; i < tokens.size(); ++i) {
    const std::string& token = tokens[i];
    if (token.rfind("--", 0) != 0) {
      args.positional.push_back(token);
      continue;
    }
    const std::string name = token.substr(2);
    if (flag_names.count(name)) {
      args.flags.insert(name);
    } else if (option_names.count(name)) {
      if (i + 1 >= tokens.size()) throw std::runtime_error("--" + name + " needs a value");
      args.options[name].push_back(tokens[++i]);
    } else {
      throw std::runtime_error("unknown option --" + name);
    }
  }
  return args;
}

std::vector<uint64_t> parse_seeds(const std::string& text) {
  std::vector<uint64_t> seeds;
  std::stringstream ss(text);
  std::string part;
  while (std::getline(ss, part, ',')) {
    const auto dash = part.find('-');
    if (dash != std::string::npos && dash > 0) {
      const uint64_t lo = std::stoull(part.substr(0, dash)), hi = std::stoull(part.substr(dash + 1));
      for (uint64_t s = lo; s <= hi; ++s) seeds.push_back(s);
    } else if (!part.empty()) {
      seeds.push_back(std::stoull(part));
    }
  }
  if (seeds.empty()) throw std::runtime_error("--seeds is empty");
  return seeds;
}

abpnn::RunOptions run_options(const Args& args, const std::filesystem::path& default_out) {
  abpnn::RunOptions o;
  o.out_root = args.option("out", default_out.generic_string());
  o.data_dir = args.option("data", "data");
  o.overrides = args.all("set");
  o.name = args.option("name");
  o.jobs = std::max(1, std::stoi(args.option("jobs", "1")));
  o.force = args.flag("force");
  o.verbose = !args.flag("quiet");
  o.progress = !args.flag("quiet");
  if (args.options.count("seeds")) o.seeds = parse_seeds(args.option("seeds"));
  return o;
}

void write_report(const std::filesystem::path& runs_dir, const std::filesystem::path& out_file) {
  std::string csv;
  const std::string markdown = abpnn::build_report(runs_dir, &csv);
  std::ofstream(out_file) << markdown;
  auto csv_file = out_file;
  csv_file.replace_extension(".csv");
  std::ofstream(csv_file) << csv;
  std::cout << "Report: " << out_file.generic_string() << "\nPer-run CSV: " << csv_file.generic_string() << "\n";
}

void print_seed_summary(const std::vector<abpnn::RunOutcome>& results) {
  std::map<std::string, std::vector<double>> values;
  std::map<std::string, std::string> metric;
  for (const auto& r : results) {
    const auto& s = r.summary;
    const std::string primary = s.value("primary", "");
    if (s.value("status", "") != "ok" || primary.empty()) continue;
    values[r.name].push_back(s["metrics"][primary].get<double>());
    metric[r.name] = primary;
  }
  for (const auto& [name, v] : values) {
    std::cout << name << ": " << metric[name] << " " << abpnn::format_metric(metric[name], abpnn::stats::mean(v))
              << " +/- " << abpnn::format_metric(metric[name], abpnn::stats::stddev(v)) << " over " << v.size()
              << " seed(s)\n";
  }
}

int command_run(const std::vector<std::string>& tokens) {
  const Args args = parse(tokens, {"force", "quiet"}, {"seeds", "out", "data", "set", "name", "jobs"});
  if (args.positional.size() != 1) throw std::runtime_error("usage: abpnn run <config.json> [options]");
  const auto options = run_options(args, "runs/adhoc");
  const auto results = abpnn::run_all({args.positional[0]}, options);
  if (options.progress) print_seed_summary(results);
  for (const auto& r : results) {
    if (r.summary.value("status", "") == "failed") return 1;
  }
  return 0;
}

int command_suite(const std::vector<std::string>& tokens) {
  const Args args = parse(tokens, {"force", "quiet"}, {"seeds", "out", "data", "set", "jobs"});
  if (args.positional.size() != 1) throw std::runtime_error("usage: abpnn suite <config-dir> [options]");
  const std::filesystem::path dir = args.positional[0];
  std::vector<std::filesystem::path> configs;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (entry.is_regular_file() && entry.path().extension() == ".json") configs.push_back(entry.path());
  }
  std::sort(configs.begin(), configs.end());
  if (configs.empty()) throw std::runtime_error("no *.json configurations in " + dir.string());
  auto options = run_options(args, std::filesystem::path("runs") / dir.filename());
  options.verbose = false;  // A suite prints one progress line per run, not training logs.
  options.progress = true;
  std::cout << "Running " << configs.size() << " configurations from " << dir.generic_string() << " into "
            << options.out_root.generic_string() << "\n";
  abpnn::run_all(configs, options);
  write_report(options.out_root, options.out_root / "report.md");
  return 0;
}

int command_report(const std::vector<std::string>& tokens) {
  const Args args = parse(tokens, {}, {"out"});
  if (args.positional.size() != 1) throw std::runtime_error("usage: abpnn report <runs-dir> [--out FILE]");
  const std::filesystem::path dir = args.positional[0];
  write_report(dir, args.option("out", (dir / "report.md").generic_string()));
  return 0;
}

int command_compare(const std::vector<std::string>& tokens) {
  const Args args =
      parse(tokens, {"noninferiority", "lower-is-better"}, {"metric", "metric-b", "margin", "alpha", "select-by"});
  if (args.positional.size() != 2 && args.positional.size() != 4) {
    throw std::runtime_error("usage: abpnn compare <runs-A> <runs-B> [<runs-C> <runs-D>] --metric NAME");
  }
  abpnn::CompareOptions o;
  o.a = args.positional[0];
  o.b = args.positional[1];
  if (args.positional.size() == 4) {
    o.minus_c = args.positional[2];
    o.minus_d = args.positional[3];
  }
  o.metric = args.option("metric", "test_acc");
  o.metric_b = args.option("metric-b");
  o.margin = std::stod(args.option("margin", "0"));
  o.alpha = std::stod(args.option("alpha", "0.05"));
  o.noninferiority = args.flag("noninferiority");
  o.lower_is_better = args.flag("lower-is-better");
  o.select_by = args.option("select-by", "val_acc");
  bool supported = false;
  std::cout << abpnn::compare_runs(o, &supported);
  return 0;
}

int command_info() {
  std::cout << abpnn::build_info().dump(2) << "\n";
  std::cout << "LibTorch threads: " << at::get_num_threads() << "\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::vector<std::string> tokens(argv + 1, argv + argc);
  if (tokens.empty() || tokens[0] == "help" || tokens[0] == "--help" || tokens[0] == "-h") {
    std::cout << kUsage;
    return tokens.empty() ? 2 : 0;
  }
  try {
    // One inter-op thread; each run sets its intra-op threads from its configuration.
    try {
      at::set_num_interop_threads(1);
    } catch (const std::exception&) {
    }
    at::globalContext().setDeterministicAlgorithms(true, false);

    const std::string command = tokens[0];
    const std::vector<std::string> rest(tokens.begin() + 1, tokens.end());
    if (command == "run") return command_run(rest);
    if (command == "suite") return command_suite(rest);
    if (command == "report") return command_report(rest);
    if (command == "compare") return command_compare(rest);
    if (command == "info") return command_info();
    std::cerr << "unknown command '" << command << "'\n\n" << kUsage;
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
