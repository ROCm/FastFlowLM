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
// split (append).
//
// A Program is a list of jobs. A job is a list of bundles. A bundle is a list
// of ops. A DesSync holds its BDs and their words, so there are no labels in
// the model. The printer (elf.hpp) gives the labels <name>_chn<N> and
// <name>_blk<N>, in job order. They are unique in one ELF.
//
// PAGE LAYOUT  (as aiebu; elf.hpp writes it)
//   +--------+--------------------+-----+------+------------+---------+
//   | header | START_JOB          | EOF | fill | BD records | blocks  |
//   | 16 B   |   ops  END_JOB     | 4 B | 0xA5 | 16 B each  | 4 B/word|
//   +--------+--------------------+-----+------+------------+---------+
//            '------ text -------------------'  '-------- data -------'
//   If the page has data, the fill puts the data on a 16-byte boundary.
//
// PAGE SPLIT
//   One job is one page. The uC runs the pages one after the other.
//   elf.hpp (as aiebu) does not split a page. It stops with an error if a page is larger
//   than 8192 B. (MEASURED: 700 WRITE_32 in one job give
//   "size 8432 > pagesize(8192)".) Therefore the Writer splits the jobs.
//     * Each call makes one Bundle (its ops, and the size of its data) and
//       gives it to append().
//     * If the bundle does not fit in the last job, append() starts a new
//       job.
//     * A bundle is never split. To keep ops in one job, put them in one
//       bundle (Writers::bundle).
//     * A bundle larger than job_budget() throws std::length_error.
//   job_budget() = 8192 - 16 (header) - 8 (START_JOB) - 4 (END_JOB) - 4 (EOF)
//                  - 16 (fill) = 8144 B.
//
// RELATION TO aiecc  (mlir-aie AIENpuToCert.cpp)
//   The sizes are the same: START_JOB 8 B, END_JOB 4 B, BD 16 B, word 4 B.
//   aiecc builds a full page and cuts it at an op. The Writer cuts only between
//   calls. aiecc keeps a patch and all later copies of its block in one page.
//   Writer::spread does the same. aiecc also keeps the ops of a local barrier,
//   and the jobs that use the local registers r0..r7, in one page. This
//   library uses neither.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/cert/ops.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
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
/// bytes() keeps the sum of the bundles it has counted, and adds only the new
/// ones: append() asks after every bundle, and a page holds hundreds. So a
/// bundle that is in a job must not change (nothing does that); after a bundle
/// is taken out, the sum starts again.
struct Job {
  std::vector<Bundle> bundles;
  mutable size_t counted = 0, counted_bytes = 0; ///< bundles 0 .. counted - 1 are counted_bytes long

  size_t bytes() const {
    if (counted > bundles.size())
      counted = 0, counted_bytes = 0;
    for (; counted < bundles.size(); ++counted)
      counted_bytes += bundles[counted].bytes();
    return counted_bytes;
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

  /// The uCs that have a job, one bit per uC.
  [[nodiscard]] uint32_t used_ucs() const {
    uint32_t mask = 0;
    for (unsigned g = 0; g < kUcCount; ++g)
      if (!uc[g].jobs.empty())
        mask |= 1u << g;
    return mask;
  }

};

/// One instance of the kernel: its name (the host launches `main:<name>`) and
/// its programs (one per uC).
struct NamedProgram {
  std::string name;
  ProgramSet prog;
};

/// Give every kernel of the ELF a job on every uC that any kernel of the ELF
/// uses. The job is one NOP. A kernel with no job at all stays empty, so verify
/// (V7) still reports it. write_elf does not call this.
///
/// WHY (STEP 7e). MEASURED: a uC with no work in one kernel of a runlist and
/// work in a later kernel hung the runlist (ERT_CMD_STATE_TIMEOUT). A NOP job on
/// every such uC removed the hang (rms_add, 39-kernel list: 0 faults in 30 runs;
/// before: 7 in 10). The mechanism is a GUESS from the cert firmware source
/// (hsa/work.c, dpu/cache.c): a worker uC reads its work descriptor through a
/// one-line cache. It refreshes the line only when it has work. A uC with no
/// work keeps an old line and runs old control code at its next call.
inline void fill_idle(std::vector<NamedProgram> &instances) {
  for (unsigned g = 0; g < kUcCount; ++g) {
    bool used = false; // does any kernel give work to uC g?
    for (const NamedProgram &np : instances)
      used = used || !np.prog.uc[g].jobs.empty();
    if (!used)
      continue;
    for (NamedProgram &np : instances)
      if (np.prog.uc[g].jobs.empty() && np.prog.used_ucs() != 0)
        append(np.prog.uc[g].jobs, Bundle{{Op{Nop{}}}});
  }
}

} // namespace cert
