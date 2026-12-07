//===- test_concat.cpp - host tests of cert::concat -------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//

#include "check.hpp"
#include "launch/cert/cert.hpp"
#include "launch/cert/elf.hpp"
#include "launch/cert/verify.hpp"
#include "launch/fuse.hpp"
#include "launch/hw/tile.hpp"

#include <cstdint>
#include <vector>

using namespace cert;

namespace {

ProgramSet make_multi_uc_step(const std::string &name, uint32_t data_arg, uint32_t pkt_arg = 0) {
  Writers w(name);
  // Multi-uC mask writes on per_column (uCs 0, 2, 4), plus a packet BD and a data BD.
  w.spread(UcSplit::per_column, {MaskWrite32{launch::ShimTile(0).chan(launch::DmaDir::trace_s2mm, 0).ctrl, 0xff, 1},
                                 MaskWrite32{launch::ShimTile(1).chan(launch::DmaDir::trace_s2mm, 0).ctrl, 0xff, 2},
                                 MaskWrite32{launch::ShimTile(2).chan(launch::DmaDir::trace_s2mm, 0).ctrl, 0xff, 3}});
  w.barrier(Barrier::rb0, UcSplit::per_column);
  w.spread(UcSplit::uc_0, {DmaSyncCopy{launch::ShimTile(0).bd_addr(launch::DmaDir::mm2s, 0, 0),
                                       std::vector<uint32_t>(9, 0x11), pkt_arg},
                           DmaSyncCopy{launch::ShimTile(0).bd_addr(launch::DmaDir::mm2s, 0, 1),
                                       std::vector<uint32_t>(9, 0x22), data_arg}});
  return w.finish();
}

ProgramSet make_uc0_step(const std::string &name, uint32_t data_arg) {
  Writers w(name);
  w.spread(UcSplit::uc_0, {DmaSyncCopy{launch::ShimTile(0).bd_addr(launch::DmaDir::mm2s, 0, 2),
                                       std::vector<uint32_t>(9, 0x33), data_arg}});
  return w.finish();
}

std::vector<uint32_t> collect_patch_args(const ProgramSet &ps) {
  std::vector<uint32_t> out;
  for (const Program &p : ps.uc)
    for (const Job &j : p.jobs)
      for (const Bundle &b : j.bundles)
        for (const Op &op : b.ops)
          if (const auto *d = std::get_if<DesSync>(&op))
            for (const UcDmaBd &bd : d->bds)
              if (bd.patch_arg)
                out.push_back(*bd.patch_arg);
  return out;
}

std::vector<std::pair<uint32_t, uint32_t>> collect_barriers(const Program &p) {
  std::vector<std::pair<uint32_t, uint32_t>> out;
  for (const Job &j : p.jobs)
    for (const Bundle &b : j.bundles)
      for (const Op &op : b.ops)
        if (const auto *rb = std::get_if<RemoteBarrier>(&op))
          out.emplace_back(rb->id, rb->mask);
  return out;
}

} // namespace

int main() {
  // 1. Multi-uC steps: rb4 inserted between steps, patch_arg remapped, verify + ELF pass.
  {
    const ProgramSet s0 = make_multi_uc_step("s0", 1);
    const ProgramSet s1 = make_multi_uc_step("s1", 1);
    const std::vector<ConcatStep> steps = {
        {&s0, {0, 2}},
        {&s1, {0, 5}},
    };
    const ProgramSet fused = concat("fused_2", steps);
    verify(fused);
    CHECK(fused.uc[0].name == "fused_2" && fused.uc[2].name == "g2_fused_2", "program names");
    CHECK(collect_patch_args(fused) == (std::vector<uint32_t>{0, 2, 0, 5}), "remapped patch_args");
    const uint32_t m = uc_mask(UcSplit::per_column);
    const std::vector<std::pair<uint32_t, uint32_t>> want = {{0, m}, {4, m}, {0, m}};
    for (unsigned g : {0u, 2u, 4u})
      CHECK(collect_barriers(fused.uc[g]) == want, "uC %u barrier sequence", g);
    const std::vector<char> elf = write_elf({{"fused_2", fused}}, 6);
    CHECK(!elf.empty(), "write_elf produced bytes");
  }

  // 2. Single-uC steps (uC 0 only): no rb4 inserted between them.
  {
    const ProgramSet a = make_uc0_step("a", 1);
    const ProgramSet b = make_uc0_step("b", 1);
    const std::vector<ConcatStep> steps = {{&a, {0, 3}}, {&b, {0, 4}}};
    const ProgramSet fused = concat("uc0_pair", steps);
    verify(fused);
    CHECK(fused.used_ucs() == 1u, "only uC 0 used");
    CHECK(collect_barriers(fused.uc[0]).empty(), "no barrier between uC-0-only steps");
    CHECK(collect_patch_args(fused) == (std::vector<uint32_t>{3, 4}), "uC-0 remapped args");
  }

  // 3. Mixed: multi-uC -> uC-0-only -> multi-uC inserts rb4 across union mask.
  {
    const ProgramSet m0 = make_multi_uc_step("m0", 1);
    const ProgramSet u1 = make_uc0_step("u1", 1);
    const ProgramSet m2 = make_multi_uc_step("m2", 1);
    const std::vector<ConcatStep> steps = {{&m0, {}}, {&u1, {}}, {&m2, {}}};
    const ProgramSet fused = concat("mixed", steps);
    verify(fused);
    const uint32_t mask = uc_mask(UcSplit::per_column);
    const std::vector<std::pair<uint32_t, uint32_t>> want = {{0, mask}, {4, mask}, {4, mask}, {0, mask}};
    for (unsigned g : {0u, 2u, 4u})
      CHECK(collect_barriers(fused.uc[g]) == want, "mixed uC %u barriers", g);
  }

  // 4. Error checks: empty name, empty steps, null step, patch_arg out of range.
  {
    const ProgramSet s0 = make_uc0_step("s0", 2);
    const std::vector<ConcatStep> ok = {{&s0, {}}};
    throws<std::invalid_argument>("empty name", [&] { (void)concat("", ok); }, "empty kernel name");
    throws<std::invalid_argument>("empty steps", [&] { (void)concat("x", {}); }, "empty step list");
    const std::vector<ConcatStep> null_step = {{nullptr, {}}};
    throws<std::invalid_argument>("null program", [&] { (void)concat("x", null_step); }, "null program");
    const std::vector<ConcatStep> oob = {{&s0, {0, 1}}};
    throws<std::out_of_range>("patch_arg out of range", [&] { (void)concat("x", oob); }, "past arg_map size");
  }

  // 5. launch::fuse + launch::finish end-to-end on BuiltPrograms.
  {
    launch::BuiltPrograms bp;
    bp.instances.push_back({"k0", make_multi_uc_step("k0", 1)});
    bp.args.push_back({1});
    bp.instances.push_back({"k1", make_multi_uc_step("k1", 1)});
    bp.args.push_back({1});
    bp.packet_arg = 0;
    bp.packets = {'p', 'k', 't'};

    const std::vector<launch::FuseGroup> groups = {
        {"pair", {{0, {0, 2}}, {1, {0, 4}}}},
    };
    const launch::BuiltPrograms fused = launch::fuse(bp, groups);
    CHECK(fused.instances.size() == 1 && fused.instances[0].name == "pair", "fuse: instance name");
    CHECK(fused.args[0] == (std::set<unsigned>{2, 4}), "fuse: remapped args");
    const launch::Result res = launch::finish(fused, true);
    CHECK(res.kernel_names == (std::vector<std::string>{"main:pair"}), "finish: kernel_names");
    CHECK(res.arg_count == 5, "finish: arg_count %u", res.arg_count);
    CHECK(!res.elf.empty() && res.packets == bp.packets && res.packet_arg == 0, "finish: elf & packets");

    throws<std::invalid_argument>("fuse: remap onto packet_arg", [&] {
      const std::vector<launch::FuseGroup> bad = {{"bad", {{0, {0, 0}}}}};
      (void)launch::fuse(bp, bad);
    }, "packet_arg");
    throws<std::invalid_argument>("fuse: empty groups", [&] { (void)launch::fuse(bp, {}); }, "empty group list");
  }

  return done("TEST_CONCAT");
}
