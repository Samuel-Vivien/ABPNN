#include "abpnn/common/build_info.hpp"

#include <torch/version.h>

#include "abpnn/build_info_generated.hpp"

namespace abpnn {
namespace {

std::string compiler() {
#if defined(_MSC_VER) && !defined(__clang__)
  return "MSVC " + std::to_string(_MSC_FULL_VER);
#elif defined(__clang__)
  return std::string("Clang ") + __clang_version__;
#elif defined(__GNUC__)
  return std::string("GCC ") + __VERSION__;
#else
  return "unknown";
#endif
}

}  // namespace

std::string git_commit() { return ABPNN_GIT_COMMIT; }

bool git_dirty() { return ABPNN_GIT_DIRTY != 0; }

std::string torch_version() {
  return std::to_string(TORCH_VERSION_MAJOR) + "." + std::to_string(TORCH_VERSION_MINOR) + "." +
         std::to_string(TORCH_VERSION_PATCH);
}

nlohmann::json build_info() {
  return {
      {"git_commit", git_commit()},
      {"git_dirty", git_dirty()},
      {"torch_version", torch_version()},
      {"compiler", compiler()},
#ifdef NDEBUG
      {"build_type", "release"},
#else
      {"build_type", "debug"},
#endif
  };
}

}  // namespace abpnn
