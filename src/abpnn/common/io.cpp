#include "abpnn/common/io.hpp"

#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/wait.h>
#endif

namespace abpnn {

nlohmann::json read_json(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path.string());
  return nlohmann::json::parse(in, nullptr, /*allow_exceptions=*/true, /*ignore_comments=*/true);
}

void write_json(const std::filesystem::path& path, const nlohmann::json& value) {
  auto tmp = path;
  tmp += ".tmp";
  {
    std::ofstream out(tmp);
    if (!out) throw std::runtime_error("cannot write " + tmp.string());
    out << value.dump(2) << '\n';
  }
  std::filesystem::rename(tmp, path);
}

std::string now_iso8601() {
  const std::time_t t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
  std::tm tm{};
#ifdef _WIN32
  gmtime_s(&tm, &t);
#else
  gmtime_r(&t, &tm);
#endif
  std::ostringstream os;
  os << std::put_time(&tm, "%Y-%m-%dT%H:%M:%SZ");
  return os.str();
}

std::string hostname() {
  for (const char* name : {"COMPUTERNAME", "HOSTNAME"}) {
    if (const char* value = std::getenv(name)) return value;
  }
  return "unknown";
}

std::filesystem::path executable_path() {
#ifdef _WIN32
  std::wstring buffer(32768, L'\0');
  const DWORD n = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
  buffer.resize(n);
  return std::filesystem::path(buffer);
#else
  return std::filesystem::read_symlink("/proc/self/exe");
#endif
}

namespace {
std::string quote(const std::string& arg) {
  std::string out = "\"";
  for (char c : arg) {
    if (c == '"') out += '\\';
    out += c;
  }
  return out + "\"";
}
}  // namespace

int run_command(const std::vector<std::string>& args) {
  std::string command;
  for (const auto& arg : args) {
    if (!command.empty()) command += ' ';
    command += quote(arg);
  }
#ifdef _WIN32
  // cmd.exe strips one outer pair of quotes from the command line.
  command = "\"" + command + "\"";
  return std::system(command.c_str());
#else
  const int status = std::system(command.c_str());
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

RunLogger::RunLogger(const std::filesystem::path& dir, bool echo)
    : log_(dir / "log.txt", std::ios::trunc), metrics_(dir / "metrics.jsonl", std::ios::trunc), echo_(echo) {
  if (!log_ || !metrics_) throw std::runtime_error("cannot open log files in " + dir.string());
}

void RunLogger::info(const std::string& message) {
  char stamp[32];
  std::snprintf(stamp, sizeof stamp, "[%8.1fs] ", clock_.seconds());
  log_ << stamp << message << '\n';
  log_.flush();
  if (echo_) std::cout << message << std::endl;
}

void RunLogger::metrics(const nlohmann::json& row) {
  metrics_ << row.dump() << '\n';
  metrics_.flush();
}

}  // namespace abpnn
