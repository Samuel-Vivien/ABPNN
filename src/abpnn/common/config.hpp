#pragma once

#include <filesystem>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace abpnn {

class ConfigError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// A JSON experiment configuration that records which keys are read.
//
// - Missing keys fall back to defaults, and the defaults are written into resolved(), so each
//   run directory stores the complete configuration the run actually used (§12.3).
// - unused_keys() lists keys that were never read. This catches typos that would otherwise be
//   silently ignored.
//
// Keys are dotted paths such as "train.lr". Configuration files may contain // comments.
class Config {
 public:
  Config() = default;
  explicit Config(nlohmann::json user);
  static Config load(const std::filesystem::path& path);

  // Applies "a.b.c=value". The value is parsed as JSON when possible, otherwise kept as a string.
  void apply_override(const std::string& assignment);

  template <class T>
  T get(const std::string& key, const T& fallback) {
    const auto ptr = pointer(key);
    used_.insert(key);
    if (user_.contains(ptr) && !user_.at(ptr).is_null()) {
      const nlohmann::json& node = user_.at(ptr);
      try {
        T value = node.get<T>();
        resolved_[ptr] = node;
        return value;
      } catch (const nlohmann::json::exception& e) {
        throw ConfigError("config key '" + key + "' has the wrong type: " + e.what());
      }
    }
    resolved_[ptr] = fallback;
    return fallback;
  }

  bool has(const std::string& key) const;
  // Returns the subtree at key (null if absent) and marks everything under it as read.
  nlohmann::json section(const std::string& key);

  const nlohmann::json& user() const { return user_; }
  const nlohmann::json& resolved() const { return resolved_; }
  std::vector<std::string> unused_keys() const;

 private:
  static nlohmann::json::json_pointer pointer(const std::string& key);

  nlohmann::json user_ = nlohmann::json::object();
  nlohmann::json resolved_ = nlohmann::json::object();
  std::set<std::string> used_;
};

}  // namespace abpnn
