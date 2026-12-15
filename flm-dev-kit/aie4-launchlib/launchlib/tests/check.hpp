// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// The checks of the host tests: CHECK, error_of, throws, done.
#pragma once

#include <cstdio>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>

inline int errors = 0;

/// Count and print a failure when c is false. The rest is a printf format and its arguments.
#define CHECK(c, ...)                                                                              \
  do {                                                                                             \
    if (!(c)) {                                                                                    \
      ++errors;                                                                                    \
      std::printf("FAIL line %d: ", __LINE__);                                                     \
      std::printf(__VA_ARGS__);                                                                    \
      std::printf("\n");                                                                           \
    }                                                                                              \
  } while (0)

/// The message of the E that f throws; nullopt when f returns.
template <class E = std::exception> std::optional<std::string> error_of(const std::function<void()> &f) {
  try {
    f();
  } catch (const E &e) {
    return std::string(e.what());
  }
  return std::nullopt;
}

/// f throws E with `want` in its message.
template <class E = std::exception>
void throws(const char *what, const std::function<void()> &f, const std::string &want = "") {
  const auto m = error_of<E>(f);
  CHECK(m && m->find(want) != std::string::npos, "%s: %s", what,
        m ? ("message '" + *m + "' has no '" + want + "'").c_str() : "no exception");
}

/// Print NAME PASS or NAME FAIL; the exit code of main.
inline int done(const char *name) {
  std::printf("%s %s\n", name, errors ? "FAIL" : "PASS");
  return errors ? 1 : 0;
}
