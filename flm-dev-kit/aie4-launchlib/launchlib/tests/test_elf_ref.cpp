// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Reference test of elf.hpp: write_elf must give the same bytes as the aiebu
// library of XRT (libaiebu.a, `aiebu-asm -t aie4_config`, option disabledump)
// for the assembly text of asm.hpp. Random programs with all ops, patches,
// barriers, pages of more than one job, 0 arguments, and many instances.
//
//   test_elf_ref [COUNT] [SEED]
//
// The Makefile builds it only when $(XILINX_XRT)/lib/libaiebu.a is there. On a
// difference it writes /tmp/test_elf_ref_{aiebu,mine}.elf and stops. At the end
// it times both writers on one large ELF.

#include "launch/cert/asm.hpp"
#include "launch/cert/elf.hpp"
#include "check.hpp"

#include <aiebu/aiebu_assembler.h>

#include <chrono>
#include <fstream>
#include <random>

using namespace cert;

// The old path: the text of asm.hpp through the aiebu library.
static std::vector<char> aiebu_elf(const std::vector<NamedProgram> &inst, unsigned nargs, const std::string &kernel) {
  aiebu::file_artifact art;
  std::string cfg = "{\"xrt-kernels\": [{\"arguments\": [";
  for (unsigned i = 0; i < nargs; ++i)
    cfg += std::format(R"({}{{"name": {}, "offset": "{:#x}", "type": "char *"}})", i ? "," : "", i, i * 8);
  cfg += "], \"instance\": [";
  for (size_t i = 0; i < inst.size(); ++i) {
    const std::string text = asm_text(inst[i].prog);
    art.add_vfile(inst[i].name + ".asm", std::vector<char>(text.begin(), text.end()));
    cfg += std::format("{}{{\"ctrl_code_file\": \"{}.asm\", \"id\": \"{}\"}}", i ? "," : "", inst[i].name,
                       inst[i].name);
  }
  cfg += "], \"name\": \"" + kernel + "\"}]}";
  const aiebu::aiebu_assembler as(aiebu::aiebu_assembler::buffer_type::aie4_config,
                                  std::vector<char>(cfg.begin(), cfg.end()), art, {"disabledump"});
  return as.get_elf();
}

// One random instance. `big` gives long programs (many pages).
static ProgramSet random_set(std::mt19937 &rng, unsigned nargs, bool big) {
  const auto r = [&](uint32_t n) { return static_cast<uint32_t>(rng() % n); };
  ProgramSet s;
  uint32_t used = 0;
  while (!used)
    used = r(64);
  std::vector<uint32_t> barriers(r(4)); // one id sequence over all used uCs (V5)
  for (uint32_t &id : barriers)
    id = r(7);
  for (unsigned g = 0; g < kUcCount; ++g) {
    if (!(used >> g & 1))
      continue;
    std::vector<Bundle> bundles(1 + r(big ? 400 : 12));
    for (Bundle &b : bundles) {
      const unsigned nops = 1 + r(4);
      for (unsigned k = 0; k < nops; ++k) {
        const uint32_t addr = 0x00100000 + 0x10000 * g + 4 * r(64); // per uC (V6)
        switch (r(r(10) ? 9 : 10)) {
        case 0: b.ops.push_back(Write32{addr, uint32_t(rng())}); break;
        case 1: b.ops.push_back(MaskWrite32{addr, uint32_t(rng()), uint32_t(rng())}); break;
        case 2: b.ops.push_back(WaitTcts{r(0x10000), r(256), r(256)}); break;
        case 3: b.ops.push_back(MaskPoll32{addr, uint32_t(rng()), uint32_t(rng())}); break;
        case 4: b.ops.push_back(Nop{}); break;
        case 5: {
          const uint32_t reg = r(8);
          b.ops.push_back(Read32{reg, addr});
          b.ops.push_back(Write32D{addr + 4, reg});
          break;
        }
        case 9: // a large write block: fills a page fast
          for (unsigned i = 0, n = 50 + r(400); i < n; ++i)
            b.ops.push_back(Write32{addr, i});
          break;
        default: {
          DesSync ds;
          ds.bds.resize(r(20) ? 1 + r(5) : 1 + r(64));
          for (UcDmaBd &bd : ds.bds) {
            bd.dst = uint32_t(rng());
            bd.words.resize(r(10) ? 1 + r(40) : 1 + r(1200));
            for (uint32_t &w : bd.words)
              w = uint32_t(rng());
            if (nargs && r(3) == 0)
              bd.patch_arg = r(nargs);
          }
          size_t n = 0;
          for (const Op &op : b.ops)
            n += bytes(op);
          if (n + ds.bytes() <= job_budget())
            b.ops.push_back(std::move(ds));
        }
        }
      }
      while (b.bytes() > job_budget()) // keep the bundle in one job
        b.ops.pop_back();
    }
    std::vector<uint32_t> at(barriers.size()); // same id order on each uC, at random places
    for (uint32_t &p : at)
      p = r(static_cast<uint32_t>(bundles.size() + 1));
    std::sort(at.begin(), at.end());
    for (size_t i = 0; i < at.size(); ++i)
      bundles.insert(bundles.begin() + at[i] + i, Bundle{{RemoteBarrier{barriers[i], used}}});
    for (Bundle &b : bundles)
      append(s.uc[g].jobs, std::move(b));
  }
  return s;
}

int main(int argc, char **argv) {
  const unsigned count = argc > 1 ? std::stoul(argv[1]) : 300;
  const unsigned seed0 = argc > 2 ? std::stoul(argv[2]) : 1;
  static const char *names[] = {"main", "k", "main_2", "dpu-x.1"};
  static const char *chars = "abcXYZ019_-.";
  unsigned same = 0;
  for (unsigned t = 0; t < count; ++t) {
    std::mt19937 rng(seed0 + t);
    const unsigned nargs = rng() % 4 ? rng() % 9 : 0;
    const std::string kernel = names[rng() % 4];
    std::vector<NamedProgram> inst;
    for (unsigned i = 0, n = 1 + rng() % 7; i < n; ++i) {
      std::string name;
      do {
        name.clear();
        for (unsigned c = 0, len = 1 + rng() % 8; c < len; ++c)
          name += chars[rng() % 12];
      } while (std::any_of(inst.begin(), inst.end(), [&](const NamedProgram &x) { return x.name == name; }));
      inst.push_back({name, random_set(rng, (i == 0 && rng() % 2) ? 0 : nargs, rng() % 5 == 0)});
    }
    if (rng() % 3 == 0)
      fill_idle(inst);
    std::vector<char> ref, mine;
    try {
      ref = aiebu_elf(inst, nargs, kernel);
    } catch (const std::exception &e) {
      std::printf("seed %u: aiebu failed: %s\n", seed0 + t, e.what());
      return 1;
    }
    mine = write_elf(inst, nargs, kernel);
    if (ref != mine) {
      std::ofstream("/tmp/test_elf_ref_aiebu.elf", std::ios::binary).write(ref.data(), (std::streamsize)ref.size());
      std::ofstream("/tmp/test_elf_ref_mine.elf", std::ios::binary).write(mine.data(), (std::streamsize)mine.size());
      CHECK(false, "seed %u: ELF differs (%zu vs %zu B); see /tmp/test_elf_ref_*.elf", seed0 + t, ref.size(),
            mine.size());
      return done("TEST_ELF_REF");
    }
    ++same;
  }
  std::printf("%u random ELFs: byte-identical to aiebu\n", same);

  // Time both writers on one large ELF (40 instances, long programs).
  std::mt19937 rng(12345);
  std::vector<NamedProgram> inst;
  for (unsigned i = 0; i < 40; ++i)
    inst.push_back({std::format("k{:02}", i), random_set(rng, 4, true)});
  fill_idle(inst);
  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();
  const std::vector<char> ref = aiebu_elf(inst, 4, "main");
  const auto t1 = clk::now();
  const std::vector<char> mine = write_elf(inst, 4, "main");
  const auto t2 = clk::now();
  CHECK(ref == mine, "large ELF differs");
  const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
  std::printf("large ELF %zu B: aiebu %.1f ms, write_elf %.1f ms\n", mine.size(), ms(t1 - t0), ms(t2 - t1));
  return done("TEST_ELF_REF");
}
