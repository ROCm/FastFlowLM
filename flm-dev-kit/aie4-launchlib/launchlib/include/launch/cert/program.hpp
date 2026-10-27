//===- program.hpp - jobs, pages and programs -------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// The data model of a kernel: Bundle, Job, Program, ProgramSet, and the page
// split (append, cut).
//
// A Program is a list of jobs. A job is a list of bundles. A bundle is a list
// of ops. A DesSync holds its BDs and their words, so there are no labels in
// the model. The printer (elf.hpp) gives the labels <name>_chn<N> and
// <name>_blk<N>, in job order. They are unique in one ELF.
//
// PAGE LAYOUT  (aiebu)
//   +--------+--------------------+-----+------+------------+---------+
//   | header | START_JOB          | EOF | fill | BD records | blocks  |
//   | 16 B   |   ops  END_JOB     | 4 B | 0xA5 | 16 B each  | 4 B/word|
//   +--------+--------------------+-----+------+------------+---------+
//            '------ text -------------------'  '-------- data -------'
//   If the page has data, the fill puts the data on a 16-byte boundary.
//
// PAGE SPLIT
//   One job is one page. elf.hpp writes .eop after each END_JOB.
//   The uC runs the pages one after the other.
//   aiebu does not split a page. It stops with an error if a page is larger
//   than 8192 B. (MEASURED: 700 WRITE_32 in one job give
//   "size 8432 > pagesize(8192)".) Therefore the Writer splits the jobs.
//     * Each call makes one Bundle (its ops, and the size of its data) and
//       gives it to append().
//     * If the bundle does not fit in the last job, append() starts a new
//       job. cut() ends the last job.
//     * A bundle is never split.
//     * A bundle larger than job_budget() throws std::length_error.
//   job_budget() = 8192 - 16 (header) - 8 (START_JOB) - 4 (END_JOB) - 4 (EOF)
//                  - 16 (fill) = 8144 B.
//
// RELATION TO aiecc  (mlir-aie AIENpuToCert.cpp)
//   The sizes are the same: START_JOB 8 B, END_JOB 4 B, BD 16 B, word 4 B.
//   aiecc builds a full page and cuts it at an op. The Writer cuts only between
//   calls. aiecc keeps a patch and all later copies of its block in one page.
//   Writer::ucdma does the same. aiecc also keeps the ops of a local barrier,
//   and the jobs that use the local registers r0..r7, in one page. This
//   library uses neither.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/cert/ops.hpp"

#include <array>
#include <cstddef>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace cert {

/// Maximum size of a page, in bytes.
inline constexpr size_t kPageSize = 0x2000;
/// Size of the page header, in bytes.
inline constexpr size_t kPageHeaderSize = 0x10;
/// Alignment of a job, a chain and a block in a page, in bytes. elf.hpp writes
/// `.align kAlign` before each one. The fill before the data is less than
/// kAlign.
inline constexpr size_t kAlign = 16;

/// Bytes of text and data that one job can hold: the page size less the header,
/// START_JOB, END_JOB, EOF and the fill (at most kAlign).
inline size_t job_budget() {
  return kPageSize - kPageHeaderSize - op_size(Opcode::start_job) -
         op_size(Opcode::end_job) - op_size(Opcode::eof) - kAlign;
}

/// The ops of one Writer call. A bundle is never split: all its ops are in one
/// job.
struct Bundle {
  std::vector<Op> ops;

  /// Bytes of the bundle in a page: its text and its data.
  size_t bytes() const {
    size_t n = 0;
    for (const Op &op : ops)
      n += cert::bytes(op);
    return n;
  }
};

/// The bundles of one job (one page), without START_JOB and END_JOB.
struct Job {
  std::vector<Bundle> bundles;

  size_t bytes() const {
    size_t n = 0;
    for (const Bundle &b : bundles)
      n += b.bytes();
    return n;
  }
};

/// Add `b` to the last job of `jobs`. If it does not fit in `budget`, start a
/// new job. An empty bundle adds nothing. Throws std::length_error if the
/// bundle is larger than `budget`.
inline void append(std::vector<Job> &jobs, Bundle b, size_t budget = job_budget()) {
  const size_t n = b.bytes();
  if (n > budget)
    throw std::length_error(std::format("cert: one call needs {} bytes, a job holds {}", n, budget));
  if (b.ops.empty())
    return;
  if (jobs.empty() || (!jobs.back().bundles.empty() && jobs.back().bytes() + n > budget))
    jobs.emplace_back();
  jobs.back().bundles.push_back(std::move(b));
}

/// End the last job: the next append() starts a new job. Does nothing if there
/// is no job or the last job is empty (no empty jobs).
inline void cut(std::vector<Job> &jobs) {
  if (!jobs.empty() && !jobs.back().bundles.empty())
    jobs.emplace_back();
}

/// The control program of one uC of a kernel. `name` is the prefix of its labels.
struct Program {
  std::string name;
  std::vector<Job> jobs;
};

/// The number of uCs (groups) of the partition: group G = 2 * column + half.
inline constexpr unsigned kUcCount = 6;

/// The programs of one kernel, one per uC. elf.hpp prints only the programs
/// that have a job (V7).
struct ProgramSet {
  std::array<Program, kUcCount> uc;
};

} // namespace cert
