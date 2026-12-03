#include "abpnn/data/digits.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "abpnn/common/rng.hpp"

namespace abpnn {
namespace {

struct RawDigits {
  std::vector<float> pixels;
  std::vector<int64_t> labels;
};

[[noreturn]] void bad_line(const std::filesystem::path& file, int64_t line, const std::string& what) {
  throw std::runtime_error(file.string() + ":" + std::to_string(line) + ": " + what);
}

// Each line holds 64 pixel counts in [0, 16] and a label in [0, 9], separated by commas.
RawDigits read_file(const std::filesystem::path& file, uint64_t& hash) {
  std::ifstream in(file);
  if (!in) {
    throw std::runtime_error("digit data not found: " + file.string() +
                             "\nDownload it from the repository root with: cmake -P scripts/fetch_data.cmake");
  }
  RawDigits raw;
  std::string line;
  int64_t line_no = 0;
  int values[kDigitPixels + 1];
  while (std::getline(in, line)) {
    ++line_no;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    const char* p = line.data();
    const char* end = p + line.size();
    int count = 0;
    while (p < end) {
      if (count == kDigitPixels + 1) bad_line(file, line_no, "too many values");
      const auto [next, ec] = std::from_chars(p, end, values[count]);
      if (ec != std::errc()) bad_line(file, line_no, "expected an integer");
      ++count;
      p = next;
      if (p < end) {
        if (*p != ',') bad_line(file, line_no, "expected a comma");
        ++p;
      }
    }
    if (count != kDigitPixels + 1) bad_line(file, line_no, "expected 65 values");
    for (int i = 0; i <= kDigitPixels; ++i) {
      const int v = values[i];
      const bool ok = i < kDigitPixels ? (v >= 0 && v <= 16) : (v >= 0 && v < kDigitClasses);
      if (!ok) bad_line(file, line_no, "value out of range");
      hash = (hash ^ static_cast<uint64_t>(v + 1)) * 0x100000001B3ull;
    }
    for (int i = 0; i < kDigitPixels; ++i) raw.pixels.push_back(static_cast<float>(values[i]) / 16.0f);
    raw.labels.push_back(values[kDigitPixels]);
  }
  if (raw.labels.empty()) throw std::runtime_error(file.string() + " contains no examples");
  return raw;
}

Dataset to_dataset(const RawDigits& raw) {
  const auto n = static_cast<int64_t>(raw.labels.size());
  Dataset d;
  d.x = torch::from_blob(const_cast<float*>(raw.pixels.data()), {n, kDigitPixels}, torch::kFloat32).clone();
  d.y = torch::from_blob(const_cast<int64_t*>(raw.labels.data()), {n}, torch::kInt64).clone();
  return d;
}

}  // namespace

std::string DigitsData::describe() const {
  std::ostringstream os;
  os << "optdigits: " << train.size() << " train, " << val.size() << " validation, " << test.size()
     << " test (" << fingerprint << ")";
  return os.str();
}

DigitsData load_digits(const std::filesystem::path& dir, double val_fraction, uint64_t split_seed) {
  if (!(val_fraction >= 0.0 && val_fraction < 1.0)) {
    throw std::invalid_argument("val_fraction must be in [0, 1)");
  }
  uint64_t hash = 0xCBF29CE484222325ull;
  const RawDigits train_raw = read_file(dir / "optdigits.tra", hash);
  const RawDigits test_raw = read_file(dir / "optdigits.tes", hash);

  std::vector<std::vector<int64_t>> by_class(kDigitClasses);
  for (size_t i = 0; i < train_raw.labels.size(); ++i) {
    by_class[static_cast<size_t>(train_raw.labels[i])].push_back(static_cast<int64_t>(i));
  }
  Rng rng(derive_seed(split_seed, "digits-validation-split"));
  std::vector<int64_t> train_idx, val_idx;
  for (auto& idx : by_class) {
    rng.shuffle(idx);
    const auto n_val = static_cast<std::ptrdiff_t>(std::llround(val_fraction * static_cast<double>(idx.size())));
    val_idx.insert(val_idx.end(), idx.begin(), idx.begin() + n_val);
    train_idx.insert(train_idx.end(), idx.begin() + n_val, idx.end());
  }
  std::sort(train_idx.begin(), train_idx.end());
  std::sort(val_idx.begin(), val_idx.end());

  const Dataset all = to_dataset(train_raw);
  DigitsData out;
  out.train = subset(all, train_idx);
  out.val = subset(all, val_idx);
  out.test = to_dataset(test_raw);
  std::ostringstream fp;
  fp << "optdigits-" << std::hex << hash;
  out.fingerprint = fp.str();
  return out;
}

Dataset subset(const Dataset& data, const std::vector<int64_t>& indices) {
  if (indices.empty()) {
    return Dataset{torch::empty({0, data.x.size(1)}, data.x.options()), torch::empty({0}, data.y.options())};
  }
  const auto idx = torch::from_blob(const_cast<int64_t*>(indices.data()), {static_cast<int64_t>(indices.size())},
                                    torch::kInt64)
                       .clone();
  return Dataset{data.x.index_select(0, idx), data.y.index_select(0, idx)};
}

Dataset filter_classes(const Dataset& data, const std::vector<int64_t>& classes) {
  auto keep = torch::zeros_like(data.y, torch::kBool);
  for (int64_t c : classes) keep = keep.logical_or(data.y == c);
  const auto idx = keep.nonzero().squeeze(1);
  return Dataset{data.x.index_select(0, idx), data.y.index_select(0, idx)};
}

torch::Tensor occlude(const torch::Tensor& x, int64_t patch, float fill, Rng& rng) {
  TORCH_CHECK(x.dim() == 2 && x.size(1) == kDigitPixels, "occlude expects [N, 64] images");
  TORCH_CHECK(patch >= 0 && patch <= kDigitSide, "occlusion patch must be in [0, 8]");
  torch::Tensor out = x.to(torch::kFloat32).contiguous().clone();
  if (patch == 0) return out;
  auto pixels = out.accessor<float, 2>();
  const auto span = static_cast<uint64_t>(kDigitSide - patch + 1);
  for (int64_t n = 0; n < out.size(0); ++n) {
    const auto row0 = static_cast<int64_t>(rng.below(span));
    const auto col0 = static_cast<int64_t>(rng.below(span));
    for (int64_t r = 0; r < patch; ++r) {
      for (int64_t c = 0; c < patch; ++c) pixels[n][(row0 + r) * kDigitSide + col0 + c] = fill;
    }
  }
  return out;
}

}  // namespace abpnn
