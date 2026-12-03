#pragma once

#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

namespace abpnn {

// Every random stream that affects results (validation split, shuffling, occlusion, sequence
// generation, sparse connectivity) gets its own seed, derived from a parent seed and a label.
// The standard library's distributions are implementation-defined, so they are not used:
// the same seed gives the same data on every platform.
uint64_t splitmix64(uint64_t& state);
uint64_t hash_string(std::string_view text);  // FNV-1a
uint64_t derive_seed(uint64_t seed, std::string_view label, uint64_t index = 0);

// xoshiro256** (Blackman & Vigna) with portable sampling helpers.
class Rng {
 public:
  explicit Rng(uint64_t seed);

  uint64_t next();
  uint64_t below(uint64_t n);  // Uniform integer in [0, n). n must be positive.
  double uniform();            // Uniform double in [0, 1).
  std::vector<int64_t> permutation(int64_t n);
  std::vector<int64_t> sample(int64_t n, int64_t k);  // k distinct values from [0, n).

  template <class T>
  void shuffle(std::vector<T>& v) {
    for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[static_cast<size_t>(below(i))]);
  }

 private:
  uint64_t s_[4];
};

}  // namespace abpnn
