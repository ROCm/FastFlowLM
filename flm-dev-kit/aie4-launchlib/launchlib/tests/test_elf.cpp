// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Test of elf.hpp (the programs -> assembly text -> aiebu -> ELF). It needs no device.
//
//   test_elf OUTDIR
//
// Writes OUTDIR/mine.elf and OUTDIR/expect.txt (the instructions of every page of every
// instance), and checks the error messages. tests/test_elf.py reads the ELF back: it finds the
// instances and decodes the instructions of every page. The text of the programs goes through
// aiebu, so the test proves that aiebu takes our syntax and that its pages carry our operands.

#include "launch/cert/asm.hpp"
#include "launch/cert/elf.hpp"
#include "check.hpp"

#include <fstream>

using namespace cert;

// A shim BD block of 9 words.
static std::vector<uint32_t> bd(uint32_t words) { return {0, 0, words, 0x03000000, 0, 0, 0, 0, 0}; }

// A set with only uC 0.
static ProgramSet only_uc0(Writer &w) {
  ProgramSet s;
  s.uc[0] = w.finish();
  return s;
}

static ProgramSet prog_a(const std::string &pre) {
  Writer w(pre);
  w.spread({Write32{0x00008000, 0}});
  w.spread({MaskWrite32{0x006a3000, 1, 1}});
  w.spread({DmaSyncCopy{0x00600c00, {1, 2, 3, 4, 5}}});
  w.spread({DmaSyncCopy{0x00018000, bd(0x400), 0}});
  w.spread({Write32{0x00018004, 0x80000002}});
  w.spread({WaitTcts{0, 0, 1}});
  return only_uc0(w);
}

// Many writes: more than one page; two patched BDs of the same argument.
static ProgramSet prog_b(const std::string &pre) {
  Writer w(pre);
  for (uint32_t i = 0; i < 1500; ++i)
    w.spread({Write32{0x00120000 + 4 * i, i}});
  w.spread({DmaSyncCopy{0x00680000, std::vector<uint32_t>(300, 0x1234)}});
  w.spread({DmaSyncCopy{0x00018000, bd(16), 3}});
  w.spread({DmaSyncCopy{0x00018030, bd(32), 3}});
  w.spread({DmaSyncCopy{0x00018060, bd(64), 1}});
  w.spread({WaitTcts{0, 16, 1}});
  return only_uc0(w);
}

// A chain of several descriptors; no patched buffer.
static ProgramSet prog_c(const std::string &pre) {
  Writer w(pre);
  w.spread({Write32{0x00008000, 7}});
  w.spread({Write32{0x00008004, 8}});
  w.spread({DmaSyncCopy{0x00700000, {1, 2, 3}}, DmaSyncCopy{0x00700100, {4, 5}}});
  // READ_32 / WRITE_32_D in one Bundle: a shim BD address to a core word.
  w.bundle({Read32{0, 0x00018004}, Read32{1, 0x00018000}, Write32D{0x00280000, 0}, Write32D{0x00280004, 1}});
  // MASK_POLL_32: acquire core lock 4 (Lock_Request, acquire, change -1) until bit 0 is 1.
  w.spread({MaskPoll32{0x002b13fc, 1, 1}});
  return only_uc0(w);
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: test_elf OUTDIR\n");
    return 2;
  }
  const std::string dir = argv[1];

  // Not in name order: aiebu must sort.
  std::vector<NamedProgram> inst;
  inst.push_back({"zz_last", prog_a("zz_last")});
  inst.push_back({"cold_x", prog_b("cold_x")});
  inst.push_back({"mid_k", prog_c("mid_k")});
  inst.push_back({"aa_first", prog_a("aa_first")});
  // uC 1 and 2 get a job of one NOP: the pages of the NOPs are decoded too.
  ProgramSet filled = prog_c("fill");
  for (unsigned g : {1u, 2u})
    append(filled.uc[g].jobs, Bundle{{Op{Nop{}}}});
  inst.push_back({"fill", filled});

  std::ofstream ex(dir + "/expect.txt");
  for (const NamedProgram &n : inst) {
    unsigned job = 0; // the START_JOB numbers run across the uCs
    for (unsigned g = 0; g < kUcCount; ++g)
      for (size_t p = 0; p < n.prog.uc[g].jobs.size(); ++p) {
        const auto line = [&](Opcode c, uint32_t a, uint32_t b, uint32_t d) {
          ex << n.name << ' ' << g << ' ' << p << ' ' << (unsigned)c << ' ' << a << ' ' << b << ' ' << d << '\n';
        };
        line(Opcode::start_job, ++job, 0, 0);
        for (const Bundle &b : n.prog.uc[g].jobs[p].bundles)
          for (const Op &op : b.ops)
            std::visit(Overload{
                           [&](const Write32 &o) { line(o.kCode, o.addr, o.value, 0); },
                           [&](const MaskWrite32 &o) { line(o.kCode, o.addr, o.mask, o.value); },
                           [&](const WaitTcts &o) { line(o.kCode, o.tile, o.actor, o.count); },
                           // one APPLY_OFFSET_57 for each patched BD; the page carries the
                           // argument as a word index
                           [&](const DesSync &o) {
                             for (const UcDmaBd &bd : o.bds)
                               if (bd.patch_arg)
                                 line(Opcode::apply_offset_57, 1, 2 * *bd.patch_arg, 0);
                           },
                           [&](const RemoteBarrier &o) { line(o.kCode, o.id, o.mask, 0); },
                           [&](const Read32 &o) { line(o.kCode, o.reg, o.addr, 0); },
                           [&](const Write32D &o) { line(o.kCode, 2, o.addr, o.reg); }, // flags 2: value is a register (device-measured)
                           [&](const MaskPoll32 &o) { line(o.kCode, o.addr, o.mask, o.value); },
                           [&](const Nop &o) { line(o.kCode, 0, 0, 0); },
                       },
                       op);
        line(Opcode::end_job, 0, 0, 0);
      }
  }

  const unsigned nargs = 4;
  const std::vector<char> elf = write_elf(inst, nargs);
  std::ofstream(dir + "/mine.elf", std::ios::binary).write(elf.data(), (std::streamsize)elf.size());
  std::printf("wrote %zu bytes, %zu instances\n", elf.size(), inst.size());

  // The text: the 1500 writes of prog_b are more than one page of the text.
  CHECK(inst[1].prog.uc[0].jobs.size() > 1, "prog_b should have more than one job");
  CHECK(asm_text(inst[3].prog).find("APPLY_OFFSET_57") != std::string::npos, "no APPLY_OFFSET_57 in the text");

  // NOP jobs: the text has them (the ELF above has them, and test_elf.py decodes them).
  CHECK(filled.used_ucs() == 0b111, "filled: uCs %x", filled.used_ucs());
  CHECK(asm_text(filled).find("  NOP\n") != std::string::npos, "no NOP in the text");

  // Errors.
  throws("no instances", [&] { write_elf({}, nargs); }, "no instances");
  throws("duplicate", [&] { write_elf({{"a", prog_c("a")}, {"a", prog_c("a")}}, nargs); },
         "duplicate instance name a");
  throws("empty name", [&] { write_elf({{"", prog_c("x")}}, nargs); }, "instance name ''");
  throws("bad char", [&] { write_elf({{"a\"b", prog_c("x")}}, nargs); }, "is not [A-Za-z0-9_.-]+");
  throws("bad kernel", [&] { write_elf({{"a", prog_c("a")}}, nargs, "m ain"); }, "kernel name");

  return done("TEST_ELF");
}
