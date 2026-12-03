#include <set>

#include "abpnn/common/config.hpp"
#include "abpnn/common/rng.hpp"
#include "abpnn/common/stats.hpp"
#include "abpnn/eval/metrics.hpp"
#include "test_framework.hpp"

using namespace abpnn;
using nlohmann::json;

TEST_CASE(rng_is_reproducible) {
  Rng a(42), b(42), c(43);
  for (int i = 0; i < 100; ++i) EXPECT_EQ(a.next(), b.next());
  EXPECT(Rng(42).next() != c.next());
}

TEST_CASE(rng_below_is_in_range_and_unbiased) {
  Rng rng(1);
  std::vector<int> counts(10, 0);
  for (int i = 0; i < 100000; ++i) {
    const uint64_t v = rng.below(10);
    EXPECT(v < 10);
    ++counts[v];
  }
  for (int c : counts) EXPECT(c > 9500 && c < 10500);
  for (int i = 0; i < 1000; ++i) {
    const double u = rng.uniform();
    EXPECT(u >= 0.0 && u < 1.0);
  }
}

TEST_CASE(rng_sample_returns_distinct_values) {
  Rng rng(7);
  const auto s = rng.sample(100, 30);
  EXPECT_EQ(s.size(), size_t{30});
  const std::set<int64_t> unique(s.begin(), s.end());
  EXPECT_EQ(unique.size(), size_t{30});
  for (int64_t v : s) EXPECT(v >= 0 && v < 100);
  const auto p = rng.permutation(50);
  EXPECT_EQ(std::set<int64_t>(p.begin(), p.end()).size(), size_t{50});
}

TEST_CASE(derive_seed_separates_streams) {
  EXPECT(derive_seed(0, "shuffle") != derive_seed(0, "occlusion"));
  EXPECT(derive_seed(0, "x", 1) != derive_seed(0, "x", 2));
  EXPECT(derive_seed(0, "x") != derive_seed(1, "x"));
  EXPECT_EQ(derive_seed(5, "x", 3), derive_seed(5, "x", 3));
}

TEST_CASE(config_records_defaults) {
  Config cfg(json{{"train", {{"lr", 0.01}}}});
  EXPECT_NEAR(cfg.get("train.lr", 1e-3), 0.01, 0.0);
  EXPECT_EQ(cfg.get<int64_t>("train.epochs", 7), int64_t{7});
  EXPECT_EQ(cfg.resolved()["train"]["epochs"].get<int64_t>(), int64_t{7});
  EXPECT_NEAR(cfg.resolved()["train"]["lr"].get<double>(), 0.01, 0.0);
}

TEST_CASE(config_overrides_parse_json_values) {
  Config cfg(json::object());
  cfg.apply_override("model.hidden=[8,8]");
  cfg.apply_override("model.type=gru");
  cfg.apply_override("train.lr=0.5");
  EXPECT(cfg.get<std::vector<int64_t>>("model.hidden", {}) == (std::vector<int64_t>{8, 8}));
  EXPECT_EQ(cfg.get<std::string>("model.type", ""), std::string("gru"));
  EXPECT_NEAR(cfg.get("train.lr", 0.0), 0.5, 0.0);
}

TEST_CASE(config_reports_unused_keys) {
  Config cfg(json{{"train", {{"lr", 0.01}, {"lrr", 0.1}}}, {"expect", {{"test_acc", {{"min", 0.9}}}}}});
  cfg.get("train.lr", 0.0);
  cfg.section("expect");
  const auto unused = cfg.unused_keys();
  EXPECT_EQ(unused.size(), size_t{1});
  EXPECT_EQ(unused[0], std::string("train.lrr"));
}

TEST_CASE(config_rejects_wrong_types) {
  Config cfg(json{{"train", {{"epochs", "many"}}}});
  bool threw = false;
  try {
    cfg.get<int64_t>("train.epochs", 1);
  } catch (const ConfigError&) {
    threw = true;
  }
  EXPECT(threw);
}

TEST_CASE(stats_mean_and_sample_sd) {
  const std::vector<double> v{1, 2, 3, 4, 5};
  EXPECT_NEAR(stats::mean(v), 3.0, 1e-12);
  EXPECT_NEAR(stats::stddev(v), std::sqrt(2.5), 1e-12);
  EXPECT_NEAR(stats::stddev({4.0}), 0.0, 0.0);
}

TEST_CASE(stats_t_distribution_matches_tables) {
  EXPECT_NEAR(stats::student_t_cdf(0.0, 3.0), 0.5, 1e-12);
  EXPECT_NEAR(stats::student_t_cdf(2.0, 10.0), 0.963306, 1e-5);
  EXPECT_NEAR(stats::student_t_cdf(-2.0, 10.0), 1.0 - 0.963306, 1e-5);
  EXPECT_NEAR(stats::t_quantile(0.975, 4.0), 2.776445, 1e-4);
  EXPECT_NEAR(stats::t_quantile(0.95, 8.0), 1.859548, 1e-4);
}

TEST_CASE(stats_welch_test) {
  const auto w = stats::welch({1, 2, 3, 4, 5}, {2, 3, 4, 5, 6});
  EXPECT_NEAR(w.diff, -1.0, 1e-12);
  EXPECT_NEAR(w.se, 1.0, 1e-12);
  EXPECT_NEAR(w.t, -1.0, 1e-12);
  EXPECT_NEAR(w.df, 8.0, 1e-9);
  // P(T <= 1) for 8 degrees of freedom, from the closed form for even df:
  // 1/2 + (1/6) * (1 + 4/9 + (3/8)(64/81) + (5/16)(512/729)) = 0.8267033.
  EXPECT_NEAR(w.p_greater, 0.8267033, 1e-6);
}

TEST_CASE(continual_metrics_on_known_matrix) {
  const std::vector<std::vector<double>> R{{0.9, 0.5, 0.5}, {0.8, 0.95, 0.5}, {0.7, 0.85, 0.9}};
  const auto m = continual_metrics(R, {0.5, 0.5, 0.4});
  EXPECT_NEAR(m.acc, (0.7 + 0.85 + 0.9) / 3.0, 1e-12);
  EXPECT_NEAR(m.bwt, ((0.7 - 0.9) + (0.85 - 0.95)) / 2.0, 1e-12);
  EXPECT_NEAR(m.fwt, ((0.5 - 0.5) + (0.5 - 0.4)) / 2.0, 1e-12);
  EXPECT_NEAR(m.forgetting, ((0.9 - 0.7) + (0.95 - 0.85)) / 2.0, 1e-12);
}
