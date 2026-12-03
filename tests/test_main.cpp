// Runs every registered test, or those whose names contain the first argument.

#include <iostream>

#include <ATen/Context.h>
#include <ATen/Parallel.h>
#include <torch/torch.h>

#include "test_framework.hpp"

namespace abpnn::test {
std::vector<Case>& registry() {
  static std::vector<Case> cases;
  return cases;
}
}  // namespace abpnn::test

int main(int argc, char** argv) {
  using namespace abpnn::test;
  at::set_num_threads(1);
  at::globalContext().setDeterministicAlgorithms(true, false);
  const std::string filter = argc > 1 ? argv[1] : "";
  int passed = 0, failed = 0, skipped = 0;
  for (const auto& c : registry()) {
    if (!filter.empty() && c.name.find(filter) == std::string::npos) continue;
    try {
      torch::manual_seed(0);
      c.fn();
      ++passed;
      std::cout << "[PASS] " << c.name << std::endl;
    } catch (const Skipped& s) {
      ++skipped;
      std::cout << "[SKIP] " << c.name << ": " << s.what() << std::endl;
    } catch (const std::exception& e) {
      ++failed;
      std::cout << "[FAIL] " << c.name << ": " << e.what() << std::endl;
    }
  }
  std::cout << "\n" << passed << " passed, " << failed << " failed, " << skipped << " skipped" << std::endl;
  return failed == 0 ? 0 : 1;
}
