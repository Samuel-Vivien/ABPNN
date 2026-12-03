// A minimal test framework: TEST_CASE registers a function; EXPECT macros throw on failure.
#pragma once

#include <cmath>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace abpnn::test {

struct Case {
  std::string name;
  std::function<void()> fn;
};

std::vector<Case>& registry();

struct Registrar {
  Registrar(const char* name, std::function<void()> fn) { registry().push_back({name, std::move(fn)}); }
};

struct Failure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Skipped : std::runtime_error {
  using std::runtime_error::runtime_error;
};

}  // namespace abpnn::test

#define ABPNN_TEST_CONCAT_(a, b) a##b
#define ABPNN_TEST_CONCAT(a, b) ABPNN_TEST_CONCAT_(a, b)

#define TEST_CASE(name)                                                                  \
  static void name();                                                                    \
  static ::abpnn::test::Registrar ABPNN_TEST_CONCAT(registrar_, name)(#name, name);      \
  static void name()

#define ABPNN_TEST_FAIL(message)                                                          \
  do {                                                                                   \
    std::ostringstream os_;                                                              \
    os_ << __FILE__ << ":" << __LINE__ << ": " << message;                               \
    throw ::abpnn::test::Failure(os_.str());                                             \
  } while (0)

#define EXPECT(cond)                                                                       \
  do {                                                                                   \
    if (!(cond)) ABPNN_TEST_FAIL("EXPECT(" #cond ") failed");                             \
  } while (0)

#define EXPECT_EQ(a, b)                                                                    \
  do {                                                                                   \
    const auto va_ = (a);                                                                \
    const auto vb_ = (b);                                                                \
    if (!(va_ == vb_)) ABPNN_TEST_FAIL("EXPECT_EQ(" #a ", " #b ") failed: " << va_ << " vs " << vb_); \
  } while (0)

#define EXPECT_NEAR(a, b, tol)                                                             \
  do {                                                                                   \
    const double va_ = static_cast<double>(a);                                           \
    const double vb_ = static_cast<double>(b);                                           \
    if (!(std::fabs(va_ - vb_) <= (tol)))                                                \
      ABPNN_TEST_FAIL("EXPECT_NEAR(" #a ", " #b ") failed: " << va_ << " vs " << vb_);     \
  } while (0)

#define SKIP(message) throw ::abpnn::test::Skipped(message)
