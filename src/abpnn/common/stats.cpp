#include "abpnn/common/stats.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace abpnn::stats {
namespace {

// Continued fraction for the regularized incomplete beta function (Numerical Recipes, 6.4).
double beta_continued_fraction(double a, double b, double x) {
  constexpr int kMaxIterations = 300;
  constexpr double kEps = 1e-15;
  constexpr double kTiny = 1e-300;
  const double qab = a + b, qap = a + 1.0, qam = a - 1.0;
  double c = 1.0;
  double d = 1.0 - qab * x / qap;
  if (std::fabs(d) < kTiny) d = kTiny;
  d = 1.0 / d;
  double h = d;
  for (int m = 1; m <= kMaxIterations; ++m) {
    const int m2 = 2 * m;
    double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
    d = 1.0 + aa * d;
    if (std::fabs(d) < kTiny) d = kTiny;
    c = 1.0 + aa / c;
    if (std::fabs(c) < kTiny) c = kTiny;
    d = 1.0 / d;
    h *= d * c;
    aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
    d = 1.0 + aa * d;
    if (std::fabs(d) < kTiny) d = kTiny;
    c = 1.0 + aa / c;
    if (std::fabs(c) < kTiny) c = kTiny;
    d = 1.0 / d;
    const double delta = d * c;
    h *= delta;
    if (std::fabs(delta - 1.0) < kEps) break;
  }
  return h;
}

double incomplete_beta(double a, double b, double x) {
  if (x <= 0.0) return 0.0;
  if (x >= 1.0) return 1.0;
  const double front = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) +
                                a * std::log(x) + b * std::log(1.0 - x));
  if (x < (a + 1.0) / (a + b + 2.0)) return front * beta_continued_fraction(a, b, x) / a;
  return 1.0 - front * beta_continued_fraction(b, a, 1.0 - x) / b;
}

}  // namespace

double mean(const std::vector<double>& v) {
  if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
  double s = 0.0;
  for (double x : v) s += x;
  return s / static_cast<double>(v.size());
}

double stddev(const std::vector<double>& v) {
  if (v.size() < 2) return 0.0;
  const double m = mean(v);
  double s = 0.0;
  for (double x : v) s += (x - m) * (x - m);
  return std::sqrt(s / static_cast<double>(v.size() - 1));
}

double student_t_cdf(double t, double df) {
  if (!(df > 0.0)) throw std::invalid_argument("student_t_cdf: df must be positive");
  if (std::isinf(t)) return t > 0 ? 1.0 : 0.0;
  const double tail = 0.5 * incomplete_beta(0.5 * df, 0.5, df / (df + t * t));
  return t >= 0.0 ? 1.0 - tail : tail;
}

double t_quantile(double p, double df) {
  if (!(p > 0.0 && p < 1.0)) throw std::invalid_argument("t_quantile: p must be in (0, 1)");
  double lo = -1e4, hi = 1e4;
  for (int i = 0; i < 200; ++i) {
    const double mid = 0.5 * (lo + hi);
    if (student_t_cdf(mid, df) < p) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

Welch welch(const std::vector<double>& a, const std::vector<double>& b) { return contrast({a, b}, {1.0, -1.0}); }

Welch contrast(const std::vector<std::vector<double>>& groups, const std::vector<double>& coefficients) {
  if (groups.size() != coefficients.size() || groups.empty()) {
    throw std::invalid_argument("contrast: one coefficient per group is required");
  }
  Welch w;
  double variance = 0.0, df_denominator = 0.0, total_n = 0.0;
  for (size_t k = 0; k < groups.size(); ++k) {
    const auto& g = groups[k];
    if (g.size() < 2) throw std::invalid_argument("contrast: need at least 2 values per group");
    const double n = static_cast<double>(g.size()), s = stddev(g);
    const double v = coefficients[k] * coefficients[k] * s * s / n;
    w.diff += coefficients[k] * mean(g);
    variance += v;
    df_denominator += v * v / (n - 1.0);
    total_n += n;
  }
  w.se = std::sqrt(variance);
  if (w.se == 0.0) {
    w.df = total_n - static_cast<double>(groups.size());
    w.t = w.diff > 0 ? std::numeric_limits<double>::infinity()
                     : (w.diff < 0 ? -std::numeric_limits<double>::infinity() : 0.0);
    w.p_greater = w.diff > 0 ? 0.0 : (w.diff < 0 ? 1.0 : 0.5);
    return w;
  }
  w.t = w.diff / w.se;
  w.df = variance * variance / df_denominator;
  w.p_greater = 1.0 - student_t_cdf(w.t, w.df);
  return w;
}

}  // namespace abpnn::stats
