#pragma once

#include <vector>

// Statistics for comparing runs across seeds (§9.1, docs/phase0/preregistration.md).
namespace abpnn::stats {

double mean(const std::vector<double>& v);
double stddev(const std::vector<double>& v);  // Sample standard deviation (n - 1); 0 if n < 2.

double student_t_cdf(double t, double df);
double t_quantile(double p, double df);

// Welch's unequal-variance t-test of mean(a) against mean(b).
struct Welch {
  double diff = 0.0;       // mean(a) - mean(b)
  double se = 0.0;         // standard error of diff
  double t = 0.0;
  double df = 0.0;         // Welch-Satterthwaite degrees of freedom
  double p_greater = 0.5;  // One-sided p-value for H1: mean(a) > mean(b)
};
Welch welch(const std::vector<double>& a, const std::vector<double>& b);

}  // namespace abpnn::stats
