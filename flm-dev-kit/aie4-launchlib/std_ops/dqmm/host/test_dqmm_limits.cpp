//===- test_dqmm_limits.cpp - dqmm: a call that no program can run stops on the host with a clear message -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The host must refuse a call that the programs cannot run, with a message, before it starts the NPU (a wrong call must not hang).
// This test calls the host only: `dqmm::plan`, `img_shape`, `job_shape`, the constructors of the metadata. With --package the rows
// that the sequence refuses (L 0, N not a multiple, a number of jobs) also run: npu.build() makes the sequences; nothing is launched.
// Each row: the call, whether it must throw, and a word of the message. It takes and ignores the options of the other tests.
//
//   test_dqmm_limits.exe [--package DIR]
//
//===----------------------------------------------------------------------===//

#include "dqmm_seq.hpp"
#include "npu_utils/aie4/npu_utils.hpp"

#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>

namespace {

int fails = 0, rows = 0;

/// Run `f`. want_word empty: it must not throw. Else it must throw (an exception with a message) and the message must have want_word.
void expect(const char *what, const std::function<void()> &f, const char *want_word = "") {
  ++rows;
  std::string got;
  bool threw = false;
  try {
    f();
  } catch (const std::exception &e) { // npu.build() wraps the message of the sequence: the word is checked in the text
    threw = true, got = e.what();
  }
  const bool want_throw = *want_word != 0;
  const bool ok = threw == want_throw && (!threw || want_word[0] == '*' || got.find(want_word) != std::string::npos); // "*": any message
  std::printf("%s %-60s: %s%s\n", ok ? "PASS" : "FAIL", what, threw ? "throws: " : "no throw", threw ? got.substr(0, 110).c_str() : "");
  fails += !ok;
}

} // namespace

int main(int argc, char **argv) {
  std::string package;
  for (int i = 1; i + 1 < argc; i += 2)
    if (std::string(argv[i]) == "--package") package = argv[i + 1];
  const Bind b0{0, 0}, b1{1, 0}, b2{2, 0};
  const int xk = dqmm::kRtMax;
  std::printf("X_K %d, X_ROWS %d, K_PAD %d, round %d\n", xk, (int)dqmm::X_ROWS, (int)dqmm::K_PAD, dqmm::kRoundCols);

  // calls that work
  expect("plan K X_K L 1 N 2048", [&] { dqmm::plan(xk, 1, 2048); });
  expect("plan K 512 L 100000 N 4096 (no limit on L)", [&] { dqmm::plan(512, 100000, 4096); });
  expect("plan K 2048 L 1 N 64 (stream, one panel)", [&] { dqmm::plan(2048, 1, 64); });
  expect("plan K 2048 L 1 N 320 (stream: N a multiple of 64)", [&] { dqmm::plan(2048, 1, 320); });
  expect("plan K 2048 L 7 N 9216", [&] { dqmm::plan(2048, 7, 9216); });
  expect("plan GLU K 2048 L 7 N 1024", [&] { dqmm::plan(2048, 7, 1024, true); });
  expect("img_shape K X_K 4 tiles", [&] { dqmm::img_shape(xk, 4, false); });
  expect("job_shape K 2048 GLU 64 rows", [&] { dqmm::job_shape(2048, true, 64); });
  expect("job_shape K 512 32 rows", [&] { dqmm::job_shape(512, false, 32); });
  expect("linear_rows K 2048 L 100 N 2048 (padded rows)", [&] { dqmm::linear_rows(2048, 100, 2048); });

  expect("plan K X_K + 512 (dqmm_k)", [&] { dqmm::plan(xk + 512, 1, 2048); });
  expect("plan K 16384 L 4096 N 4096 (dqmm_k)", [&] { dqmm::plan(16384, 4096, 4096); });
  expect("plan K X_K + 256 GLU (dqmm_k: a multiple of 256)", [&] { dqmm::plan(xk + 256, 1, 1024, true); });
  expect("linear_metadata K above X_K (dqmm_k)", [&] { dqmm::linear_metadata(xk + 512, 64, 2048, false, b0, b1, b2); });

  // K
  expect("plan K above X_K, not a multiple of 256", [&] { dqmm::plan(xk + 100, 1, 2048); }, "a multiple of");
  expect("plan K above X_K, N 192 (dqmm_k: N at least 256)", [&] { dqmm::plan(xk + 512, 1, 192); }, "at least");
  expect("k_check K 256 (dqmm_k: one K chunk, works)", [&] { dqmm::k_check(256, 1, 2048); });
  expect("k_check K 128 (dqmm_k: at least 256)", [&] { dqmm::k_check(128, 1, 2048); }, "a multiple of");
  expect("plan K 1000 (not a multiple of 256)", [&] { dqmm::plan(1000, 1, 2048); }, "a multiple of");
  expect("plan K 256 (dqmm_k, works)", [&] { dqmm::plan(256, 1, 2048); });
  expect("plan K 0", [&] { dqmm::plan(0, 1, 2048); }, "a multiple of");
  expect("plan K -512", [&] { dqmm::plan(-512, 1, 2048); }, "a multiple of");
  expect("img_shape K above X_K", [&] { dqmm::img_shape(xk + 512, 2, false); }, "at most");
  expect("img_shape K 100", [&] { dqmm::img_shape(100, 2, false); }, "a multiple of");
  expect("stream_check K above X_K", [&] { dqmm::stream_check(xk + 512, 64, 2048, false); }, "at most");
  expect("stream_check K 1000", [&] { dqmm::stream_check(1000, 64, 2048, false); }, "a multiple of");
  expect("job_shape K above X_K", [&] { dqmm::job_shape(xk + 512, false, 64); }, "at most");

  // L, N
  expect("plan L 0", [&] { dqmm::plan(2048, 0, 2048); }, "must be positive");
  expect("plan L -1", [&] { dqmm::plan(2048, -1, 2048); }, "must be positive");
  expect("plan N 0", [&] { dqmm::plan(2048, 1, 0); }, "must be positive");
  expect("plan N 100 (not a multiple of 64)", [&] { dqmm::plan(2048, 1, 100); }, "not served");
  expect("plan N 63", [&] { dqmm::plan(2048, 1, 63); }, "not served");
  expect("plan N 65", [&] { dqmm::plan(2048, 1, 65); }, "not served");
  expect("plan N 4161 (a multiple of nothing)", [&] { dqmm::plan(2048, 1, 4161); }, "not served");
  expect("stream_check L 0", [&] { dqmm::stream_check(2048, 0, 2048, false); }, "L 0 > 0");
  expect("stream_check N 100", [&] { dqmm::stream_check(2048, 8, 100, false); }, "multiple of");
  expect("linear_metadata L 0", [&] { dqmm::linear_metadata(2048, 0, 2048, false, b0, b1, b2); }, "must be positive");
  expect("linear_metadata N 100", [&] { dqmm::linear_metadata(2048, 8, 100, false, b0, b1, b2); }, "not served");

  // M tiles, GLU, jobs
  expect("img_shape 3 M tiles", [&] { dqmm::img_shape(2048, 3, false); }, "1, 2 or 4");
  expect("img_shape 0 M tiles", [&] { dqmm::img_shape(2048, 0, false); }, "1, 2 or 4");
  expect("img_shape GLU with 4 M tiles", [&] { dqmm::img_shape(2048, 4, true); });
  expect("job_shape 128 rows", [&] { dqmm::job_shape(2048, false, 128); });
  expect("job_shape 128 rows GLU", [&] { dqmm::job_shape(2048, true, 128); });
  expect("job_shape 48 rows", [&] { dqmm::job_shape(2048, false, 48); }, "128, 64 or 32");
  expect("job_shape 256 rows", [&] { dqmm::job_shape(2048, false, 256); }, "128, 64 or 32");
  expect("job_shape 0 rows", [&] { dqmm::job_shape(2048, false, 0); }, "128, 64 or 32");
  expect("job_shape 16 rows", [&] { dqmm::job_shape(2048, false, 16); }, "128, 64 or 32");
  expect("jobs_metadata 48 rows", [&] { dqmm::jobs_metadata(2048, false, 48, 4, 2048, b0, b1, b2); }, "128, 64 or 32");

  // the sequences refuse in npu.build()
  if (!package.empty()) {
    xrt::device device(0);
    auto build_with = [&](const std::function<std::unique_ptr<npu_utils::npu_metadata>()> &make) {
      npu_utils::npu_app_manager npu(device, package);
      xrt::bo x = xrt::ext::bo{device, (size_t)1 << 20}, w = xrt::ext::bo{device, (size_t)1 << 20}, y = xrt::ext::bo{device, (size_t)1 << 20};
      npu.runlist("r").add(npu.create_app(make()), {x, w, y});
      npu.build();
    };
    expect("build image L 64 N 2048 (works)", [&] { build_with([&] { return std::make_unique<dqmm::metadata>(dqmm::img_shape(2048, 2, false), 64, 2048, b0, b1, b2); }); });
    expect("build image L 0", [&] { build_with([&] { return std::make_unique<dqmm::metadata>(dqmm::img_shape(2048, 2, false), 0, 2048, b0, b1, b2); }); }, "L 0");
    expect("build image N 2^24 (y row stride of 22 bits: any message)", [&] { build_with([&] { return std::make_unique<dqmm::metadata>(dqmm::img_shape(2048, 2, false), 64, 1 << 24, b0, b1, b2); }); }, "*");
    expect("build image N 100", [&] { build_with([&] { return std::make_unique<dqmm::metadata>(dqmm::img_shape(2048, 2, false), 64, 100, b0, b1, b2); }); }, "multiple of");
    expect("build image N 256 (one round: the image needs 2)", [&] { build_with([&] { return std::make_unique<dqmm::metadata>(dqmm::img_shape(2048, 2, false), 64, 256, b0, b1, b2); }); }, "at least");
    expect("build image N 320 (not a multiple of 256)", [&] { build_with([&] { return std::make_unique<dqmm::metadata>(dqmm::img_shape(2048, 2, false), 64, 320, b0, b1, b2); }); }, "multiple of");
    expect("build image with 1 M tile (jobs only)", [&] { build_with([&] { return std::make_unique<dqmm::metadata>(dqmm::img_shape(2048, 1, false), 64, 2048, b0, b1, b2); }); }, "64 or 128");
    expect("build jobs 4 x 64 rows (works)", [&] { build_with([&] { return std::make_unique<dqmm::jobs_metadata>(2048, false, 64, 4, 2048, b0, b1, b2); }); });
    expect("build jobs 64 x 32 rows (works)", [&] { build_with([&] { return std::make_unique<dqmm::jobs_metadata>(512, false, 32, 64, 2048, b0, b1, b2); }); });
    expect("build jobs 0 jobs", [&] { build_with([&] { return std::make_unique<dqmm::jobs_metadata>(2048, false, 64, 0, 2048, b0, b1, b2); }); }, "n_jobs");
    expect("build jobs -3 jobs", [&] { build_with([&] { return std::make_unique<dqmm::jobs_metadata>(2048, false, 64, -3, 2048, b0, b1, b2); }); }, "n_jobs");
    // 65 jobs: no host limit (the engine takes at most 64; a larger count is not tested on the NPU: see the sweep logs of 2026-11-14)
    expect("build jobs 65 jobs (no host limit)", [&] { build_with([&] { return std::make_unique<dqmm::jobs_metadata>(2048, false, 64, 65, 2048, b0, b1, b2); }); });
    expect("build jobs N 100", [&] { build_with([&] { return std::make_unique<dqmm::jobs_metadata>(2048, false, 64, 4, 100, b0, b1, b2); }); }, "multiple of");
    expect("build stream L 64 N 2048 (works)", [&] { build_with([&] { return std::make_unique<dqmm::stream_metadata>(2048, 64, 2048, b0, b1, b2); }); });
    expect("build stream L 0", [&] { build_with([&] { return std::make_unique<dqmm::stream_metadata>(2048, 0, 2048, b0, b1, b2); }); }, "L 0");
    expect("build stream N 100", [&] { build_with([&] { return std::make_unique<dqmm::stream_metadata>(2048, 8, 100, b0, b1, b2); }); }, "multiple of");
    expect("build dqmm_k K 8192 L 300 N 320 GLU (works)", [&] { build_with([&] { return std::make_unique<dqmm::k_metadata>(8192, 300, 320, b0, b1, b2, true); }); });
    expect("build dqmm_k N 100", [&] { build_with([&] { return std::make_unique<dqmm::k_metadata>(8192, 8, 100, b0, b1, b2); }); }, "multiple of");
    expect("build stream K 4608", [&] { build_with([&] { return std::make_unique<dqmm::stream_metadata>(xk + 512, 8, 2048, b0, b1, b2); }); }, "at most");
  }

  std::printf("%d of %d rows PASS%s\n", rows - fails, rows, fails ? "  FAIL" : "");
  return fails ? 1 : 0;
}
