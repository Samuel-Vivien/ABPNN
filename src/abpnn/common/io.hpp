#pragma once

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace abpnn {

nlohmann::json read_json(const std::filesystem::path& path);
// Writes through a temporary file, so a crash never leaves a half-written summary behind.
void write_json(const std::filesystem::path& path, const nlohmann::json& value);

std::string now_iso8601();  // UTC, e.g. 2026-12-02T14:46:00Z
std::string hostname();
std::filesystem::path executable_path();
// Runs a program with arguments and waits for it. Returns its exit code.
int run_command(const std::vector<std::string>& args);

class Stopwatch {
 public:
  Stopwatch() : start_(std::chrono::steady_clock::now()) {}
  double seconds() const {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
  }

 private:
  std::chrono::steady_clock::time_point start_;
};

// Per-run log (log.txt) and metric stream (metrics.jsonl, one JSON object per line).
class RunLogger {
 public:
  RunLogger(const std::filesystem::path& dir, bool echo);
  void info(const std::string& message);
  void metrics(const nlohmann::json& row);

 private:
  std::ofstream log_;
  std::ofstream metrics_;
  bool echo_;
  Stopwatch clock_;
};

}  // namespace abpnn
