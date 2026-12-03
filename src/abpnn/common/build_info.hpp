#pragma once

#include <string>

#include <nlohmann/json.hpp>

namespace abpnn {

// Code and toolchain versions recorded in every run's meta.json (§12.3).
nlohmann::json build_info();
std::string git_commit();
bool git_dirty();
std::string torch_version();

}  // namespace abpnn
