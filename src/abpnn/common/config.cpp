#include "abpnn/common/config.hpp"

#include <fstream>
#include <functional>

namespace abpnn {

Config::Config(nlohmann::json user) : user_(std::move(user)) {
  if (!user_.is_object()) throw ConfigError("the configuration root must be a JSON object");
}

Config Config::load(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in) throw ConfigError("cannot open config file " + path.string());
  try {
    return Config(nlohmann::json::parse(in, nullptr, /*allow_exceptions=*/true, /*ignore_comments=*/true));
  } catch (const nlohmann::json::parse_error& e) {
    throw ConfigError("cannot parse " + path.string() + ": " + e.what());
  }
}

void Config::apply_override(const std::string& assignment) {
  const auto eq = assignment.find('=');
  if (eq == std::string::npos || eq == 0) {
    throw ConfigError("an override must look like key=value, got '" + assignment + "'");
  }
  const std::string key = assignment.substr(0, eq);
  const std::string text = assignment.substr(eq + 1);
  nlohmann::json value;
  try {
    value = nlohmann::json::parse(text);
  } catch (const nlohmann::json::parse_error&) {
    value = text;  // Plain words such as gru need no JSON quotes.
  }
  user_[pointer(key)] = value;
}

bool Config::has(const std::string& key) const {
  const auto ptr = pointer(key);
  return user_.contains(ptr) && !user_.at(ptr).is_null();
}

nlohmann::json Config::section(const std::string& key) {
  used_.insert(key);
  const auto ptr = pointer(key);
  if (!user_.contains(ptr)) return nullptr;
  resolved_[ptr] = user_.at(ptr);
  return user_.at(ptr);
}

std::vector<std::string> Config::unused_keys() const {
  std::vector<std::string> unused;
  std::function<void(const nlohmann::json&, const std::string&)> visit =
      [&](const nlohmann::json& node, const std::string& path) {
        if (node.is_object() && !node.empty()) {
          for (auto it = node.begin(); it != node.end(); ++it) {
            visit(it.value(), path.empty() ? it.key() : path + "." + it.key());
          }
          return;
        }
        if (path.empty()) return;
        // A leaf counts as read if it, or any section containing it, was read.
        std::string prefix = path;
        for (;;) {
          if (used_.count(prefix)) return;
          const auto dot = prefix.rfind('.');
          if (dot == std::string::npos) break;
          prefix.resize(dot);
        }
        unused.push_back(path);
      };
  visit(user_, "");
  return unused;
}

nlohmann::json::json_pointer Config::pointer(const std::string& key) {
  std::string ptr;
  size_t start = 0;
  for (;;) {
    const size_t dot = key.find('.', start);
    const std::string part = key.substr(start, dot == std::string::npos ? std::string::npos : dot - start);
    if (part.empty()) throw ConfigError("invalid config key '" + key + "'");
    ptr += '/';
    for (char c : part) {  // RFC 6901 escaping.
      if (c == '~') ptr += "~0";
      else if (c == '/') ptr += "~1";
      else ptr += c;
    }
    if (dot == std::string::npos) break;
    start = dot + 1;
  }
  return nlohmann::json::json_pointer(ptr);
}

}  // namespace abpnn
