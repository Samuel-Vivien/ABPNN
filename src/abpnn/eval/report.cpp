#include "abpnn/eval/report.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

#include <nlohmann/json.hpp>

#include "abpnn/common/io.hpp"
#include "abpnn/common/stats.hpp"

namespace abpnn {

bool is_percent_metric(const std::string& key) {
  for (const char* part : {"acc", "bwt", "fwt", "forgetting"}) {
    if (key.find(part) != std::string::npos) return true;
  }
  return false;
}

std::string format_metric(const std::string& key, double value) {
  char buf[64];
  if (is_percent_metric(key)) std::snprintf(buf, sizeof buf, "%.2f%%", 100.0 * value);
  else std::snprintf(buf, sizeof buf, "%.4g", value);
  return buf;
}

namespace {

struct Group {
  std::string name, family, task, model, primary;
  nlohmann::json expect = nlohmann::json::object();
  std::vector<nlohmann::json> runs;
  int ok = 0, diverged = 0, failed = 0;
};

std::vector<nlohmann::json> load_summaries(const std::filesystem::path& dir) {
  if (!std::filesystem::is_directory(dir)) throw std::runtime_error("not a directory: " + dir.string());
  std::vector<std::filesystem::path> paths;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(dir)) {
    if (entry.is_regular_file() && entry.path().filename() == "summary.json") paths.push_back(entry.path());
  }
  std::sort(paths.begin(), paths.end());
  std::vector<nlohmann::json> out;
  for (const auto& p : paths) {
    try {
      out.push_back(read_json(p));
    } catch (const std::exception&) {
      // A summary being written by a running job; skip it.
    }
  }
  return out;
}

std::vector<double> metric_values(const std::vector<nlohmann::json>& runs, const std::string& key) {
  std::vector<double> v;
  for (const auto& r : runs) {
    if (r.value("status", "") != "ok" || !r.contains("metrics")) continue;
    const auto& m = r["metrics"];
    if (m.contains(key) && m[key].is_number()) v.push_back(m[key].get<double>());
  }
  return v;
}

std::string mean_sd(const std::string& key, const std::vector<double>& v) {
  if (v.empty()) return "-";
  const double m = stats::mean(v), sd = stats::stddev(v);
  char buf[96];
  if (is_percent_metric(key)) std::snprintf(buf, sizeof buf, "%.2f ± %.2f", 100.0 * m, 100.0 * sd);
  else std::snprintf(buf, sizeof buf, "%.4g ± %.2g", m, sd);
  return buf;
}

std::string format_count(double v) {
  char buf[32];
  if (v >= 1e9) std::snprintf(buf, sizeof buf, "%.3gG", v / 1e9);
  else if (v >= 1e6) std::snprintf(buf, sizeof buf, "%.3gM", v / 1e6);
  else if (v >= 1e4) std::snprintf(buf, sizeof buf, "%.3gk", v / 1e3);
  else std::snprintf(buf, sizeof buf, "%.0f", v);
  return buf;
}

double info_number(const Group& g, const std::string& key) {
  for (const auto& r : g.runs) {
    if (r.contains("info") && r["info"].contains(key) && r["info"][key].is_number()) return r["info"][key].get<double>();
  }
  return 0.0;
}

std::map<std::string, Group> group_runs(const std::vector<nlohmann::json>& summaries) {
  std::map<std::string, Group> groups;
  for (const auto& s : summaries) {
    const std::string name = s.value("name", "unnamed");
    Group& g = groups[name];
    g.name = name;
    const std::string status = s.value("status", "failed");
    if (status == "ok") ++g.ok;
    else if (status == "diverged") ++g.diverged;
    else ++g.failed;
    if (g.family.empty() && s.contains("task_family")) {
      g.family = s.value("task_family", "");
      g.task = s.value("task", "");
      g.primary = s.value("primary", "");
      if (s.contains("info")) g.model = s["info"].value("model", "");
    }
    if (g.expect.empty() && s.contains("expect") && s["expect"].is_object()) g.expect = s["expect"];
    g.runs.push_back(s);
  }
  return groups;
}

// The stability rule of §7.3 (pre-registration rule 6): a configuration that diverges in more
// than 1 of 5 seeds is unstable, whatever its accuracy. Failed runs count against it too.
bool unstable(const std::vector<nlohmann::json>& runs) {
  const auto bad = std::count_if(runs.begin(), runs.end(), [](const nlohmann::json& r) { return r.value("status", "") != "ok"; });
  return bad * 5 > static_cast<std::ptrdiff_t>(runs.size());
}

bool too_many_failures(const Group& g) { return unstable(g.runs); }

void table(std::ostringstream& os, const std::vector<std::string>& header, const std::vector<std::vector<std::string>>& rows) {
  os << "|";
  for (const auto& h : header) os << " " << h << " |";
  os << "\n|";
  for (size_t i = 0; i < header.size(); ++i) os << " --- |";
  os << "\n";
  for (const auto& row : rows) {
    os << "|";
    for (const auto& cell : row) os << " " << cell << " |";
    os << "\n";
  }
  os << "\n";
}

std::vector<std::string> sized_metrics(const Group& g, const std::string& prefix) {
  std::set<std::pair<long long, std::string>> found;
  for (const auto& r : g.runs) {
    if (!r.contains("metrics")) continue;
    for (const auto& [key, value] : r["metrics"].items()) {
      if (key.rfind(prefix, 0) == 0) found.emplace(std::stoll(key.substr(prefix.size())), key);
    }
  }
  std::vector<std::string> out;
  for (const auto& [n, key] : found) out.push_back(key);
  return out;
}

}  // namespace

std::filesystem::path select_variant(const std::filesystem::path& path, const std::string& select_by, std::string* note) {
  if (std::filesystem::is_directory(path)) return path;
  const std::filesystem::path parent = path.has_parent_path() ? path.parent_path() : std::filesystem::path(".");
  const std::string prefix = path.filename().string() + "__";
  std::vector<std::filesystem::path> candidates;
  if (std::filesystem::is_directory(parent)) {
    for (const auto& entry : std::filesystem::directory_iterator(parent)) {
      if (entry.is_directory() && entry.path().filename().string().rfind(prefix, 0) == 0) candidates.push_back(entry.path());
    }
  }
  std::sort(candidates.begin(), candidates.end());
  std::filesystem::path best;
  double best_value = 0.0;
  std::vector<std::string> excluded;  // Unstable variants: never selected, however accurate (rule 6).
  for (const auto& candidate : candidates) {
    const auto runs = load_summaries(candidate);
    if (unstable(runs)) {
      excluded.push_back(candidate.filename().string());
      continue;
    }
    const auto v = metric_values(runs, select_by);
    if (v.empty()) continue;
    const double m = stats::mean(v);
    if (best.empty() || m > best_value) {
      best = candidate;
      best_value = m;
    }
  }
  if (best.empty() && !excluded.empty()) {
    throw std::runtime_error("every tuned variant of " + path.generic_string() +
                             " diverged or failed in more than 1 of 5 seeds, so the configuration is unstable "
                             "(pre-registration rule 6)");
  }
  if (best.empty()) {
    throw std::runtime_error("no runs at " + path.generic_string() + " and no tuned variants " + prefix + "*");
  }
  if (note) {
    *note = "selected " + best.filename().string() + " of " + std::to_string(candidates.size()) + " variants (mean " +
            select_by + " " + format_metric(select_by, best_value) + ")";
    for (size_t i = 0; i < excluded.size(); ++i) *note += (i == 0 ? "; unstable, not eligible: " : ", ") + excluded[i];
  }
  return best;
}

std::string build_report(const std::filesystem::path& runs_dir, std::string* csv) {
  const auto summaries = load_summaries(runs_dir);
  const auto groups = group_runs(summaries);

  int ok = 0, diverged = 0, failed = 0;
  std::set<std::string> commits;
  for (const auto& s : summaries) {
    const std::string status = s.value("status", "failed");
    (status == "ok" ? ok : status == "diverged" ? diverged : failed)++;
    std::string commit = s.value("git_commit", "unknown").substr(0, 12);
    if (s.value("git_dirty", false)) commit += " (uncommitted changes)";
    commits.insert(commit);
  }

  std::ostringstream os;
  os << "# ABPNN experiment report\n\n";
  os << "- Runs directory: `" << runs_dir.generic_string() << "`\n";
  os << "- Generated: " << now_iso8601() << "\n";
  os << "- Runs: " << summaries.size() << " (" << ok << " ok, " << diverged << " diverged, " << failed << " failed)\n";
  os << "- Code versions:";
  for (const auto& c : commits) os << " `" << c << "`";
  os << "\n- Values are mean ± standard deviation over seeds. Accuracies are percentages.\n\n";

  // Expectation checks: the Phase 0 exit criterion "the baselines reach their expected accuracy".
  std::vector<std::vector<std::string>> checks;
  int pass = 0, checked = 0;
  for (const auto& [name, g] : groups) {
    if (g.expect.empty()) continue;
    ++checked;
    bool group_pass = true;
    std::string conditions, means;
    for (const auto& [metric, rule] : g.expect.items()) {
      const auto v = metric_values(g.runs, metric);
      const double m = v.empty() ? 0.0 : stats::mean(v);
      bool ok_rule = !v.empty();
      std::string condition = metric;
      if (rule.contains("min")) {
        condition += " ≥ " + format_metric(metric, rule["min"].get<double>());
        ok_rule = ok_rule && m >= rule["min"].get<double>();
      }
      if (rule.contains("max")) {
        condition += " ≤ " + format_metric(metric, rule["max"].get<double>());
        ok_rule = ok_rule && m <= rule["max"].get<double>();
      }
      group_pass = group_pass && ok_rule;
      conditions += (conditions.empty() ? "" : "; ") + condition;
      means += (means.empty() ? "" : "; ") + (v.empty() ? std::string("-") : format_metric(metric, m));
    }
    std::string result = group_pass ? "PASS" : "FAIL";
    if (too_many_failures(g)) result = "FAIL (unstable: more than 1 in 5 runs diverged or failed)";
    if (result == "PASS") ++pass;
    checks.push_back({name, conditions, means, std::to_string(g.ok) + "/" + std::to_string(g.runs.size()), result});
  }
  if (!checks.empty()) {
    os << "## Expectation checks\n\n";
    table(os, {"Configuration", "Expectation", "Mean", "Runs ok", "Result"}, checks);
    os << "**" << pass << " of " << checked << " configurations meet their expectations.**\n\n";
  }

  // Tuned configurations: variants <base>__<setting>; the one with the best mean validation
  // accuracy is selected (pre-registration rule 3).
  std::map<std::string, std::vector<const Group*>> variants;
  for (const auto& [name, g] : groups) {
    const auto cut = name.find("__");
    if (cut != std::string::npos) variants[name.substr(0, cut)].push_back(&g);
  }
  std::vector<std::vector<std::string>> tuned;
  for (const auto& [base, members] : variants) {
    if (members.size() < 2) continue;
    const Group* best = nullptr;
    double best_value = 0.0;
    int excluded = 0;
    for (const Group* g : members) {
      if (too_many_failures(*g)) {
        ++excluded;
        continue;
      }
      const auto v = metric_values(g->runs, "val_acc");
      if (v.empty()) continue;
      if (!best || stats::mean(v) > best_value) {
        best = g;
        best_value = stats::mean(v);
      }
    }
    const std::string unstable_count = std::to_string(excluded);
    if (!best) {
      if (excluded > 0) tuned.push_back({base, "none: every variant is unstable", "-", "-", std::to_string(members.size()), unstable_count});
      continue;
    }
    tuned.push_back({base, best->name.substr(base.size() + 2), mean_sd("val_acc", metric_values(best->runs, "val_acc")),
                     best->primary.empty() ? "-" : best->primary + " " + mean_sd(best->primary, metric_values(best->runs, best->primary)),
                     std::to_string(members.size()), unstable_count});
  }
  if (!tuned.empty()) {
    os << "## Tuned configurations\n\n";
    os << "Each configuration was run at every value of its `tune` settings. The selected setting has the best "
          "mean validation accuracy among the stable variants; its test results are the ones used in comparisons. "
          "A variant that diverged or failed in more than 1 of 5 seeds is unstable and is never selected "
          "(pre-registration rule 6).\n\n";
    table(os, {"Configuration", "Selected setting", "val_acc", "Test result", "Variants", "Unstable"}, tuned);
  }

  // Overview.
  std::vector<std::vector<std::string>> overview;
  for (const auto& [name, g] : groups) {
    const std::string primary = g.primary.empty() ? "-" : g.primary;
    const double macs = info_number(g, "macs");
    overview.push_back({name, g.task, g.model, format_count(info_number(g, "params")), format_count(macs),
                        primary, g.primary.empty() ? "-" : mean_sd(g.primary, metric_values(g.runs, g.primary)),
                        std::to_string(g.ok) + "/" + std::to_string(g.runs.size()),
                        mean_sd("train_time_s", metric_values(g.runs, "train_time_s"))});
  }
  os << "## Overview\n\n";
  os << "MACs are inference multiply-accumulates per example (digits) or per token at the longest "
        "evaluated length (sequences); only matrix products are counted (§9.3).\n\n";
  table(os, {"Configuration", "Task", "Model", "Params", "MACs", "Primary", "Mean ± SD", "Runs ok", "Train time (s)"},
        overview);

  // Per-family detail tables.
  auto family_table = [&](const std::string& family, const std::string& title, const std::vector<std::string>& columns) {
    std::vector<std::vector<std::string>> rows;
    for (const auto& [name, g] : groups) {
      if (g.family != family) continue;
      std::vector<std::string> row{name};
      for (const auto& c : columns) row.push_back(mean_sd(c, metric_values(g.runs, c)));
      rows.push_back(row);
    }
    if (rows.empty()) return;
    std::vector<std::string> header{"Configuration"};
    header.insert(header.end(), columns.begin(), columns.end());
    os << "## " << title << "\n\n";
    table(os, header, rows);
  };
  family_table("digits", "Digit classification",
               {"test_acc", "val_acc", "test_loss", "best_epoch", "grad_norm_max"});
  family_table("continual", "Continual learning (split digits)",
               {"acc", "bwt", "fwt", "forgetting", "val_acc", "val_bwt"});

  // Sequence tasks: one table per task, with accuracy at each evaluated size.
  std::map<std::string, std::vector<const Group*>> by_task;
  for (const auto& [name, g] : groups) {
    if (g.family == "sequence") by_task[g.task].push_back(&g);
  }
  for (const auto& [task, members] : by_task) {
    std::vector<std::string> sized = sized_metrics(*members.front(), "test_acc@");
    std::vector<std::string> header{"Configuration", "test_acc", "test_seq_acc"};
    for (const auto& key : sized) header.push_back("n = " + key.substr(9));
    std::vector<std::vector<std::string>> rows;
    for (const Group* g : members) {
      std::vector<std::string> row{g->name, mean_sd("test_acc", metric_values(g->runs, "test_acc")),
                                   mean_sd("test_seq_acc", metric_values(g->runs, "test_seq_acc"))};
      for (const auto& key : sized) row.push_back(mean_sd(key, metric_values(g->runs, key)));
      rows.push_back(row);
    }
    os << "## Sequence task: " << task << "\n\n";
    os << "Token accuracy on target positions, by task size n.\n\n";
    table(os, header, rows);
  }

  if (csv) {
    std::set<std::string> keys;
    for (const auto& s : summaries) {
      if (!s.contains("metrics")) continue;
      for (const auto& [key, value] : s["metrics"].items()) {
        if (value.is_number()) keys.insert(key);
      }
    }
    std::ostringstream out;
    out << "name,seed,status,task,model_type";
    for (const auto& k : keys) out << "," << k;
    out << "\n";
    for (const auto& s : summaries) {
      out << s.value("name", "") << "," << s.value("seed", 0) << "," << s.value("status", "") << ","
          << s.value("task", "") << "," << s.value("model_type", "");
      for (const auto& k : keys) {
        out << ",";
        if (s.contains("metrics") && s["metrics"].contains(k) && s["metrics"][k].is_number()) {
          out << s["metrics"][k].get<double>();
        }
      }
      out << "\n";
    }
    *csv = out.str();
  }
  return os.str();
}

std::string compare_runs(const CompareOptions& o, bool* supported) {
  struct Side {
    std::string label;
    std::filesystem::path dir;
    std::string metric;
    double coefficient;
    std::string note;
    std::vector<double> values;
  };
  const bool interaction = !o.minus_c.empty() || !o.minus_d.empty();
  if (interaction && (o.minus_c.empty() || o.minus_d.empty())) {
    throw std::runtime_error("a difference of differences needs both C and D");
  }
  const std::string metric_b = o.metric_b.empty() ? o.metric : o.metric_b;
  std::vector<Side> sides{{"A", o.a, o.metric, 1.0, "", {}}, {"B", o.b, metric_b, -1.0, "", {}}};
  if (interaction) {
    sides.push_back({"C", o.minus_c, metric_b, -1.0, "", {}});
    sides.push_back({"D", o.minus_d, metric_b, 1.0, "", {}});
  }
  const double sign = o.lower_is_better ? -1.0 : 1.0;
  std::vector<std::vector<double>> groups;
  std::vector<double> coefficients;
  for (auto& side : sides) {
    side.dir = select_variant(side.dir, o.select_by, &side.note);
    side.values = metric_values(load_summaries(side.dir), side.metric);
    if (side.values.size() < 2) {
      throw std::runtime_error("need at least 2 successful runs with metric '" + side.metric + "' in " +
                               side.dir.generic_string() + " (found " + std::to_string(side.values.size()) + ")");
    }
    std::vector<double> signed_values = side.values;
    for (auto& v : signed_values) v *= sign;
    groups.push_back(std::move(signed_values));
    coefficients.push_back(side.coefficient);
  }
  const stats::Welch w = stats::contrast(groups, coefficients);

  bool ok = false;
  std::string rule;
  double bound = 0.0;
  if (o.noninferiority) {
    bound = w.diff - stats::t_quantile(1.0 - o.alpha, w.df) * w.se;
    ok = bound > -o.margin;
    char level[32];
    std::snprintf(level, sizeof level, "%g%%", 100.0 * (1.0 - o.alpha));
    rule = std::string("non-inferiority: the lower one-sided ") + level +
           " confidence bound of the difference must exceed -margin";
  } else {
    ok = w.diff >= o.margin && w.p_greater < o.alpha;
    rule = "superiority: difference >= margin and one-sided p < alpha";
  }
  if (supported) *supported = ok;

  std::ostringstream os;
  os << "Metric: " << o.metric;
  if (metric_b != o.metric) os << " (A) vs. " << metric_b << " (B" << (interaction ? ", C, D" : "") << ")";
  os << (o.lower_is_better ? ", lower is better" : ", higher is better") << "\n";
  for (const auto& side : sides) {
    os << side.label << ": " << side.dir.generic_string() << "  " << side.metric << "  n = " << side.values.size()
       << "  mean " << format_metric(side.metric, stats::mean(side.values)) << "  sd "
       << format_metric(side.metric, stats::stddev(side.values)) << "\n";
    if (!side.note.empty()) os << "   " << side.note << "\n";
  }
  char line[256];
  std::snprintf(line, sizeof line, "%s: %s (Welch t = %.3f, df = %.1f, one-sided p = %.4g)\n",
                interaction ? "Difference of differences (A - B) - (C - D)" : "Improvement of A over B",
                format_metric(o.metric, w.diff).c_str(), w.t, w.df, w.p_greater);
  os << line;
  if (o.noninferiority) os << "Lower confidence bound: " << format_metric(o.metric, bound) << "\n";
  os << "Rule: " << rule << " (margin " << format_metric(o.metric, o.margin) << ", alpha " << o.alpha << ")\n";
  os << "Result: " << (ok ? "SUPPORTED" : "NOT SUPPORTED") << "\n";
  return os.str();
}

}  // namespace abpnn
