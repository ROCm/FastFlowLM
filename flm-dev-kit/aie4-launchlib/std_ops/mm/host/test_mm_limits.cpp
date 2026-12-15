//===- test_mm_limits.cpp - mm: a call that no image can run stops on the host with a clear message (no NPU) -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The host must refuse a call that the images cannot run, with a message, before it starts the NPU (a wrong call must not hang).
// This test calls the host only: `mm::plan`, the constructor of `mm::metadata`, `mm::emit` (the strides), the packs. It takes and
// ignores the options of the other tests. Each row: the call, whether it must throw, and a word of the message.
//
//   test_mm_limits.exe [--package DIR]     with --package the stride rows run too (npu.build() makes the sequence; no launch)
//
//===----------------------------------------------------------------------===//

#include "mm_seq.hpp"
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
  } catch (const std::exception &e) { // npu.build() wraps the message of the sequence in its own exception: the word is checked in the text
    threw = true, got = e.what();
  }
  const bool want_throw = *want_word != 0;
  const bool ok = threw == want_throw && (!threw || got.find(want_word) != std::string::npos);
  std::printf("%s %-58s: %s%s\n", ok ? "PASS" : "FAIL", what, threw ? "throws: " : "no throw", threw ? got.substr(0, 110).c_str() : "");
  fails += !ok;
}

} // namespace

int main(int argc, char **argv) {
  using mm::Act;
  std::string package; // with --package: the stride rows also run (the sequence is made in npu.build(), no launch)
  for (int i = 1; i + 1 < argc; i += 2)
    if (std::string(argv[i]) == "--package") package = argv[i + 1];
  const Bind b0{0, 0}, b1{1, 0}, b2{2, 0};
  int largest = 0;
  for (const mm::Image &q : mm::kImages) largest = std::max(largest, q.k_cap);
  std::printf("X_K %d, largest K of an image %d (padded), K_PAD %d, N_PAD %d\n", mm_t8::X_K, largest, mm::K_PAD, mm::N_PAD);

  // the ranges that work
  expect("plan K 4608 (X_K) L 1 N 576", [&] { mm::plan(mm_t8::X_K, 1, 576); });
  expect("plan K 4608 bias L 1 N 576", [&] { mm::plan(mm_t8::X_K, 1, 576, Act::gelu, true); });
  expect("plan K 96 L 1 N 256 (K padded to 128)", [&] { mm::plan(96, 1, 256); });
  expect("plan K 130 L 7 N 320", [&] { mm::plan(130, 7, 320); });
  expect("plan K 2 L 1 N 256", [&] { mm::plan(2, 1, 256); });
  expect("plan N 300 (rounded up to 320)", [&] { mm::plan(2048, 8, 300); });
  expect("plan L 100000 (no limit on L)", [&] { mm::plan(2048, 100000, 4096); });
  expect("plan L 2^20 + 1", [&] { mm::plan(2048, (1 << 20) + 1, 4096); });
  expect("plan GLU N 256 silu", [&] { mm::plan(2048, 8, 256, Act::silu, false, -1, 0, 0, true); });
  expect("plan GLU gelu", [&] { mm::plan(2048, 8, 1024, Act::gelu, false, -1, 0, 0, true); });
  expect("metadata K 4608 builds", [&] { mm::metadata(mm_t8::X_K, 1, 576, Act::none, b0, b1, b2); });
  expect("metadata with strides builds", [&] { mm::metadata(1152, 33, 3456, Act::none, b0, b1, b2, 1280, 3584, true); });
  // a K above X_K goes to the streamed-K image (mm_k, mm_glu_k)
  expect("plan K 4610 (above X_K: mm_k)", [&] { if (!mm::plan(4610, 1, 576).streamed) throw std::runtime_error("not streamed"); });
  expect("plan K 4608 is not streamed", [&] { if (mm::plan(mm_t8::X_K, 1, 576).streamed) throw std::runtime_error("streamed"); });
  expect("plan K 4736 (above X_K: mm_k)", [&] { mm::plan(4736, 1, 576); });
  expect("plan K 100000 (mm_k)", [&] { mm::plan(100000, 1, 576); });
  expect("plan GLU with a K above X_K (mm_glu_k)", [&] { if (std::string(mm::plan(4610, 1, 1024, Act::silu, false, -1, 0, 0, true).name()) != "mm_glu_k") throw std::runtime_error("not mm_glu_k"); });
  expect("metadata K 4610 (mm_k)", [&] { mm::metadata(4610, 1, 576, Act::none, b0, b1, b2); });
  expect("glu_metadata K 4610 (mm_glu_k)", [&] { mm::glu_metadata(4610, 1, 1024, b0, b1, b2); });

  // the calls that must stop (a forced resident image above X_K, odd K, L 0, N 0, bad forces); standalone silu works
  expect("plan K 4610 forced on mm", [&] { mm::plan(4610, 1, 576, Act::none, false, 2); }, "no image for K");
  expect("plan K 4736 N 192 (mm_k skinny N)", [&] { mm::plan(4736, 1, 192); });
  expect("plan K 4736 N 64 (mm_k skinny N)", [&] { mm::plan(4736, 1, 64); });
  expect("plan K 4608 on mm split s (the mem tile does not hold it)", [&] { mm::plan(4608, 1, 576, Act::none, false, 2, 0, 0, false, 0); }, "no image for K");
  expect("plan force_split 3 (no such split)", [&] { mm::plan(2048, 1, 576, Act::none, false, 2, 0, 0, false, 3); }, "no image for K");
  expect("plan force_ybufs 3", [&] { mm::plan(2048, 1, 576, Act::none, false, -1, 0, 0, false, -1, 3); }, "y buffers");
  expect("plan K 4609 (odd)", [&] { mm::plan(4609, 1, 576); }, "must be even");
  expect("plan K 1001 (odd)", [&] { mm::plan(1001, 1, 576); }, "must be even");
  expect("plan K 0", [&] { mm::plan(0, 1, 576); }, "must be even and positive");
  expect("plan K -2", [&] { mm::plan(-2, 1, 576); }, "must be even and positive");
  expect("plan L 0", [&] { mm::plan(2048, 0, 576); }, "must be positive");
  expect("plan L -1", [&] { mm::plan(2048, -1, 576); }, "must be positive");
  expect("plan N 0", [&] { mm::plan(2048, 1, 0); }, "must be positive");
  expect("plan N -64", [&] { mm::plan(2048, 1, -64); }, "must be positive");
  expect("plan N 64 (skinny 1-panel, split b)", [&] { mm::plan(2048, 1, 64); });
  expect("plan N 64 L 1024 (M-parallel 3 cols)", [&] { mm::plan(2048, 1024, 64); });
  expect("plan N 100 (skinny 2-panel)", [&] { mm::plan(2048, 1, 100); });
  expect("plan N 255 (4 panels after the round up: ok)", [&] { mm::plan(2048, 1, 255); });
  expect("plan N 192 (skinny 3-panel, 3 cols)", [&] { mm::plan(2048, 1, 192); });
  expect("plan silu without GLU (standalone act, works)", [&] { mm::plan(2048, 1, 576, Act::silu); });
  expect("plan force_wbufs 4", [&] { mm::plan(2048, 1, 576, Act::none, false, -1, 0, 4); }, "W buffers");
  expect("plan 3 W buffers at K 4608 on mm (split b: 2 fit)", [&] { mm::plan(4608, 1, 576, Act::none, false, 2, 0, 3); }, "do not fit");
  expect("metadata L 0", [&] { mm::metadata(2048, 0, 576, Act::none, b0, b1, b2); }, "must be positive");
  expect("metadata odd K", [&] { mm::metadata(2047, 1, 576, Act::none, b0, b1, b2); }, "must be even");
  expect("metadata N 64 (skinny 1-panel)", [&] { mm::metadata(2048, 1, 64, Act::none, b0, b1, b2); });
  expect("metadata silu on plain metadata (standalone act, works)", [&] { mm::metadata(2048, 1, 1024, Act::silu, b0, b1, b2); });

  // the strides are checked in emit (the sequence of a call), which npu.build() runs: the host only, nothing is launched
  if (!package.empty()) {
    xrt::device device(0);
    auto build_with = [&](int k, int L, int N, int xs, int ys) {
      npu_utils::npu_app_manager npu(device, package);
      xrt::bo x = xrt::ext::bo{device, (size_t)64 * 4608 * 2}, w = xrt::ext::bo{device, (size_t)64 * 4608 * 2}, y = xrt::ext::bo{device, (size_t)64 * 4608 * 2};
      npu.runlist("r").add(npu.create_app(std::make_unique<mm::metadata>(k, L, N, Act::none, b0, b1, b2, xs, ys)), {x, w, y});
      npu.build();
    };
    expect("build strides 0, 0", [&] { build_with(2048, 8, 576, 0, 0); });
    expect("build x_stride 2048 + 64, y_stride 576 + 128", [&] { build_with(2048, 8, 576, 2112, 704); });
    expect("build x_stride odd", [&] { build_with(2048, 8, 576, 2049, 0); }, "x_stride");
    expect("build x_stride below K", [&] { build_with(2048, 8, 576, 2000, 0); }, "at least K");
    expect("build y_stride below the y width", [&] { build_with(2048, 8, 576, 0, 512); }, "y width");
    expect("build y_stride odd", [&] { build_with(2048, 8, 576, 0, 577); }, "y_stride");
    expect("build x_stride 2^23", [&] { build_with(2048, 8, 576, 1 << 23, 0); }, "22 bits");
  }

  // the packs
  expect("pack_glu_rows n_half 48 (not a multiple of 32)", [&] { mm::pack_glu_rows(2048, nullptr, nullptr, nullptr, nullptr, nullptr, 48); }, "multiple of");

  std::printf("%d of %d rows PASS%s\n", rows - fails, rows, fails ? "  FAIL" : "");
  return fails ? 1 : 0;
}
