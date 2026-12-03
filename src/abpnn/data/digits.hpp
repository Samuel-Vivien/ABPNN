#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <torch/torch.h>

namespace abpnn {

class Rng;

constexpr int64_t kDigitSide = 8;
constexpr int64_t kDigitPixels = 64;
constexpr int64_t kDigitClasses = 10;

// Labeled examples. x is [N, 64] float32 in [0, 1] (8x8 images, row-major); y is [N] int64.
struct Dataset {
  torch::Tensor x;
  torch::Tensor y;
  int64_t size() const { return y.defined() ? y.size(0) : 0; }
};

struct DigitsData {
  Dataset train;
  Dataset val;
  Dataset test;
  std::string fingerprint;  // Hash of the parsed files, recorded with every run.
  std::string describe() const;
};

// Loads UCI optdigits: optdigits.tra (3,823 images) and optdigits.tes (1,797 images by other
// writers). A validation split stratified by class is drawn from the training file with a seed
// that is independent of the run seed, so every model and seed sees the same split.
DigitsData load_digits(const std::filesystem::path& dir, double val_fraction, uint64_t split_seed);

Dataset subset(const Dataset& data, const std::vector<int64_t>& indices);
Dataset filter_classes(const Dataset& data, const std::vector<int64_t>& classes);

// Returns a copy of x in which one patch x patch square per image, at a uniformly random
// position, is set to fill.
torch::Tensor occlude(const torch::Tensor& x, int64_t patch, float fill, Rng& rng);

}  // namespace abpnn
