#include "abpnn/eval/metrics.hpp"

#include <algorithm>
#include <stdexcept>

namespace abpnn {

ContinualMetrics continual_metrics(const std::vector<std::vector<double>>& R, const std::vector<double>& untrained) {
  const size_t T = R.size();
  if (T == 0 || untrained.size() != T) throw std::invalid_argument("continual_metrics: inconsistent sizes");
  for (const auto& row : R) {
    if (row.size() != T) throw std::invalid_argument("continual_metrics: R must be square");
  }
  ContinualMetrics m;
  for (size_t j = 0; j < T; ++j) m.acc += R[T - 1][j];
  m.acc /= static_cast<double>(T);
  if (T == 1) return m;
  for (size_t j = 0; j + 1 < T; ++j) {
    m.bwt += R[T - 1][j] - R[j][j];
    double peak = R[0][j];
    for (size_t l = 1; l + 1 < T; ++l) peak = std::max(peak, R[l][j]);
    m.forgetting += peak - R[T - 1][j];
  }
  for (size_t j = 1; j < T; ++j) m.fwt += R[j - 1][j] - untrained[j];
  const auto n = static_cast<double>(T - 1);
  m.bwt /= n;
  m.fwt /= n;
  m.forgetting /= n;
  return m;
}

}  // namespace abpnn
