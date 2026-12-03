#pragma once

#include <vector>

namespace abpnn {

// Continual-learning metrics (Lopez-Paz & Ranzato 2017; Chaudhry et al. 2018).
// R[i][j] is the accuracy on task j after training on tasks 0..i, and untrained[j] is the
// accuracy of the untrained model on task j. With T tasks:
//   acc        = mean_j R[T-1][j]                          average final accuracy
//   bwt        = mean_{j<T-1} (R[T-1][j] - R[j][j])        backward transfer (negative = forgetting)
//   fwt        = mean_{j>0} (R[j-1][j] - untrained[j])      forward transfer
//   forgetting = mean_{j<T-1} (max_{l<T-1} R[l][j] - R[T-1][j])
struct ContinualMetrics {
  double acc = 0.0;
  double bwt = 0.0;
  double fwt = 0.0;
  double forgetting = 0.0;
};

ContinualMetrics continual_metrics(const std::vector<std::vector<double>>& R, const std::vector<double>& untrained);

}  // namespace abpnn
