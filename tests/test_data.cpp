#include <filesystem>
#include <map>

#include "abpnn/common/rng.hpp"
#include "abpnn/data/digits.hpp"
#include "abpnn/data/sequence_tasks.hpp"
#include "test_framework.hpp"

using namespace abpnn;

namespace {
const std::filesystem::path kDigitsDir = "data/optdigits";

void require_digits() {
  if (!std::filesystem::exists(kDigitsDir / "optdigits.tra")) {
    SKIP("digits not downloaded; run: cmake -P scripts/fetch_data.cmake");
  }
}
}  // namespace

TEST_CASE(digits_load_with_stratified_validation_split) {
  require_digits();
  const DigitsData d = load_digits(kDigitsDir, 0.15, 0);
  EXPECT_EQ(d.train.size() + d.val.size(), int64_t{3823});
  EXPECT_EQ(d.test.size(), int64_t{1797});
  EXPECT(d.train.x.min().item<float>() >= 0.0f && d.train.x.max().item<float>() <= 1.0f);
  EXPECT(d.train.x.sizes() == torch::IntArrayRef({d.train.size(), 64}));
  for (int64_t c = 0; c < 10; ++c) {
    const double in_val = (d.val.y == c).sum().item<double>();
    const double in_train = (d.train.y == c).sum().item<double>();
    const double fraction = in_val / (in_val + in_train);
    EXPECT(fraction > 0.14 && fraction < 0.16);
  }
  // The split is reproducible and depends on the split seed.
  const DigitsData again = load_digits(kDigitsDir, 0.15, 0);
  EXPECT(torch::equal(d.val.x, again.val.x) && torch::equal(d.val.y, again.val.y));
  EXPECT_EQ(d.fingerprint, again.fingerprint);
  const DigitsData other = load_digits(kDigitsDir, 0.15, 1);
  EXPECT(!torch::equal(d.val.x, other.val.x));
}

TEST_CASE(occlusion_overwrites_one_square_patch) {
  const torch::Tensor x = torch::rand({20, 64}) + 2.0;  // No pixel equals the fill value.
  const torch::Tensor before = x.clone();
  Rng rng(3);
  const torch::Tensor y = occlude(x, 3, 0.0f, rng);
  EXPECT(torch::equal(x, before));  // The input is not modified.
  for (int64_t n = 0; n < 20; ++n) {
    const torch::Tensor changed = (y[n] != x[n]).view({8, 8});
    EXPECT_EQ(changed.sum().item<int64_t>(), int64_t{9});
    const torch::Tensor rows = changed.any(1).nonzero().squeeze(1);
    const torch::Tensor cols = changed.any(0).nonzero().squeeze(1);
    EXPECT_EQ(rows.size(0), int64_t{3});
    EXPECT_EQ(cols.size(0), int64_t{3});
    EXPECT_EQ((rows.max() - rows.min()).item<int64_t>(), int64_t{2});
    EXPECT_EQ((cols.max() - cols.min()).item<int64_t>(), int64_t{2});
    EXPECT_EQ((y[n] == 0.0f).sum().item<int64_t>(), int64_t{9});
  }
}

TEST_CASE(filter_classes_keeps_only_requested_labels) {
  Dataset d{torch::rand({10, 64}), torch::tensor({0, 1, 2, 3, 1, 0, 9, 2, 1, 3}, torch::kInt64)};
  const Dataset f = filter_classes(d, {1, 3});
  EXPECT_EQ(f.size(), int64_t{5});
  EXPECT(((f.y == 1).logical_or(f.y == 3)).all().item<bool>());
}

TEST_CASE(copy_task_targets_repeat_the_input) {
  const auto task = make_copy_task(8);
  Rng rng(1);
  const SeqBatch b = task->sample(16, 5, rng);
  EXPECT(b.tokens.sizes() == torch::IntArrayRef({16, 10}));
  EXPECT_EQ(task->vocab_in(), int64_t{10});
  for (int64_t r = 0; r < 16; ++r) {
    EXPECT_EQ(b.tokens[r][5].item<int64_t>(), int64_t{8});  // Delimiter.
    for (int64_t i = 0; i < 5; ++i) {
      EXPECT(!b.mask[r][i].item<bool>());
      EXPECT(b.mask[r][5 + i].item<bool>());
      EXPECT_EQ(b.targets[r][5 + i].item<int64_t>(), b.tokens[r][i].item<int64_t>());
    }
  }
}

TEST_CASE(recall_task_targets_are_the_paired_values) {
  const auto task = make_recall_task(16, 16, 4);
  Rng rng(2);
  const int64_t n = 6;
  const SeqBatch b = task->sample(32, n, rng);
  EXPECT_EQ(b.tokens.size(1), int64_t{2 * n + 4});
  for (int64_t r = 0; r < 32; ++r) {
    std::map<int64_t, int64_t> pairs;
    for (int64_t i = 0; i < n; ++i) {
      const int64_t key = b.tokens[r][2 * i].item<int64_t>();
      EXPECT(key < 16);
      EXPECT(pairs.count(key) == 0);  // Keys are distinct within a sequence.
      pairs[key] = b.tokens[r][2 * i + 1].item<int64_t>() - 16;
    }
    EXPECT_EQ(b.mask[r].sum().item<int64_t>(), int64_t{4});
    for (int64_t j = 0; j < 4; ++j) {
      const int64_t query = b.tokens[r][2 * n + j].item<int64_t>();
      EXPECT(pairs.count(query) == 1);
      EXPECT_EQ(b.targets[r][2 * n + j].item<int64_t>(), pairs[query]);
    }
  }
}

TEST_CASE(parity_task_targets_are_xor) {
  Rng rng(3);
  const auto final_task = make_parity_task(false);
  const SeqBatch f = final_task->sample(64, 9, rng);
  EXPECT(torch::equal(f.mask.sum(1), torch::ones({64}, torch::kInt64)));
  EXPECT(torch::equal(f.targets.select(1, 8), f.tokens.sum(1).remainder(2)));
  const auto running_task = make_parity_task(true);
  const SeqBatch r = running_task->sample(64, 9, rng);
  EXPECT(r.mask.all().item<bool>());
  EXPECT(torch::equal(r.targets, r.tokens.cumsum(1).remainder(2)));
}
