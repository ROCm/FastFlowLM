// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Test of cert.hpp and verify.hpp: the page split (append),
// the checks V1, V2, V5..V7 and the multi-group text (Writers, ProgramSet), used_ucs and fill_idle.

#include "launch/cert/asm.hpp"
#include "launch/cert/cert.hpp"
#include "launch/cert/elf.hpp"
#include "launch/cert/verify.hpp"
#include "launch/hw/tile.hpp"
#include "check.hpp"

using namespace cert;

// n WRITE_32 in one bundle: 12 n bytes.
static Bundle writes(size_t n) {
  Bundle b;
  for (size_t i = 0; i < n; ++i)
    b.ops.push_back(Write32{(uint32_t)(4 * i), 0});
  return b;
}

static void test_append() {
  const size_t budget = 36; // 3 WRITE_32

  // Exact fit: 2 + 1 writes fill one job.
  {
    std::vector<Job> jobs;
    append(jobs, writes(2), budget);
    append(jobs, writes(1), budget);
    CHECK(jobs.size() == 1 && jobs[0].bytes() == 36, "exact fit: %zu jobs", jobs.size());
  }
  // 1 byte over: the next bundle starts a new job.
  {
    std::vector<Job> jobs;
    append(jobs, writes(2), budget);
    append(jobs, writes(1), budget - 1);
    CHECK(jobs.size() == 2 && jobs[0].bytes() == 24 && jobs[1].bytes() == 12, "1 byte over: %zu jobs",
          jobs.size());
  }
  // A bundle larger than the budget throws; one of exactly the budget does not.
  {
    std::vector<Job> jobs;
    throws<std::length_error>("bundle > budget", [&] { append(jobs, writes(4), budget); });
    CHECK(jobs.empty(), "bundle > budget changed the jobs");
    append(jobs, writes(3), budget);
  }
  // An empty bundle adds nothing.
  {
    std::vector<Job> jobs;
    append(jobs, Bundle{}, budget);
    CHECK(jobs.empty(), "empty bundle made a job");
  }
  // The Writer: no empty job at the end, and one call is never split.
  {
    Writer w("t");
    for (int i = 0; i < 678; ++i) // 678 * 12 = 8136 <= 8144
      w.spread({Write32{0, 0}});
    w.spread({DmaSyncCopy{0, {1}}}); // 4 + 16 + 4 = 24 B: does not fit, new job
    const Program p = w.finish();
    CHECK(p.jobs.size() == 2 && p.jobs[0].bundles.size() == 678 && p.jobs[1].bytes() == 24, "writer: %zu jobs",
          p.jobs.size());
  }
}

// True when f throws std::runtime_error with "V<rule>:" in the message.
static bool fails(int rule, const std::function<void()> &f) {
  const auto m = error_of<std::runtime_error>(f);
  return m && m->find("V" + std::to_string(rule) + ":") != std::string::npos;
}

static void test_verify() {
  // A good program passes all the checks.
  Writer w("t");
  w.spread({Write32{0, 1}});
  w.spread({DmaSyncCopy{0x100, {1, 2, 3, 4, 5, 6, 7, 8, 9}, 3}});
  w.spread({DmaSyncCopy{0x200, {1}}, DmaSyncCopy{0x300, {2, 3}}});
  const Program good = w.finish();
  CHECK(!fails(1, [&] { verify(good); }) && !fails(2, [&] { verify(good); }), "good program failed");
  {
    // Each spread call has its own chains: the copies of two calls are never one chain (no order in a chain).
    std::vector<size_t> sizes;
    for (const Job &j : good.jobs)
      for (const Bundle &b : j.bundles)
        for (const Op &op : b.ops)
          if (const auto *d = std::get_if<DesSync>(&op))
            sizes.push_back(d->bds.size());
    CHECK((sizes == std::vector<size_t>{1, 2}), "spread: one chain per call (got %zu chains)", sizes.size());
  }

  // V1: an empty job; a job over the budget.
  {
    Program p = good;
    p.jobs.push_back({});
    CHECK(fails(1, [&] { verify(p); }), "V1: empty job passed");
    Program q{"t", {Job{}}};
    for (int i = 0; i < 679; ++i)
      q.jobs[0].bundles.push_back(writes(1));
    CHECK(fails(1, [&] { verify(q); }), "V1: job of %zu bytes passed", q.jobs[0].bytes());
  }
  // V2: 0 BDs, kUcdmaChainMax + 1 BDs, a BD of 0 words; a full page of words passes.
  {
    const auto one = [](DesSync d) { return Program{"t", {Job{{Bundle{{std::move(d)}}}}}}; };
    CHECK(fails(2, [&] { verify(one(DesSync{})); }), "V2: 0 BDs passed");
    DesSync many;
    for (size_t i = 0; i < kUcdmaChainMax + 1; ++i)
      many.bds.push_back(UcDmaBd{0, {1}, {}});
    CHECK(fails(2, [&] { verify(one(many)); }), "V2: kUcdmaChainMax + 1 BDs passed");
    many.bds.pop_back();
    CHECK(!fails(2, [&] { verify(one(many)); }), "V2: kUcdmaChainMax BDs failed");
    CHECK(fails(2, [&] { verify(one(DesSync{{UcDmaBd{0, {}, {}}}})); }), "V2: 0 words passed");
    CHECK(!fails(2, [&] { verify(one(DesSync{{UcDmaBd{0, std::vector<uint32_t>(2031, 0), {}}}})); }),
          "V2: 2031 words failed");
  }
  // V8: WRITE_32_D needs a READ_32 of its register before it, in its Bundle; registers 0..7.
  {
    const auto one = [](std::vector<Action> ops) {
      Writer v("t");
      v.bundle(ops);
      return v.finish();
    };
    CHECK(!fails(8, [&] { verify(one({Read32{0, 0x10}, Read32{7, 0x14}, Write32D{0x20, 7}, Write32D{0x24, 0}})); }),
          "V8: good bundle failed");
    CHECK(fails(8, [&] { verify(one({Write32D{0x20, 0}})); }), "V8: no READ_32 passed");
    CHECK(fails(8, [&] { verify(one({Write32D{0x20, 0}, Read32{0, 0x10}})); }), "V8: READ_32 after passed");
    CHECK(fails(8, [&] { verify(one({Read32{8, 0x10}, Write32D{0x20, 8}})); }), "V8: $r8 passed");
    Writer v("t");
    v.spread({Read32{0, 0x10}});
    v.spread({Write32D{0x20, 0}});
    CHECK(fails(8, [&] { verify(v.finish()); }), "V8: READ_32 in another Bundle passed");
  }
}

// Writers, ProgramSet, the multi-group text, V5..V7.
static void test_multi_uc() {
  // Three uCs with one barrier: one group each, the jobs numbered across them.
  {
    Writers w("m");
    w.spread(UcSplit::per_column, {Write32{launch::Tile(0, 2).base() + 0x10, 1}});
    w.barrier(Barrier::rb0, UcSplit::per_column);
    w.spread(UcSplit::per_column, {Write32{launch::Tile(1, 2).base() + 0x20, 2}});
    const ProgramSet s = w.finish();
    CHECK(s.uc[1].name == "g1_m" && s.uc[1].jobs.empty() && s.uc[3].jobs.empty() && !s.uc[2].jobs.empty(),
          "writers: names or empty uCs");
    CHECK(!fails(5, [&] { verify(s); }) && !fails(6, [&] { verify(s); }), "good set failed");
    const std::string t = asm_text(s);
    CHECK(t.find(".partition 3column\n.attach_to_group 0\n") != std::string::npos, "group 0 head");
    CHECK(t.find(";\n; Code\n;\n\n.attach_to_group 2\n") != std::string::npos, "group 2 head");
    CHECK(t.find(".partition") == t.rfind(".partition"), "two .partition lines");
    CHECK(t.find(".attach_to_group 1") == std::string::npos && t.find(".attach_to_group 3") == std::string::npos,
          "empty uC 1 or 3 printed");
    CHECK(t.find("START_JOB 2\n") > t.find(".attach_to_group 2"), "jobs not numbered across groups");
    CHECK(t.find("  REMOTE_BARRIER         $rb0, 21\n") != std::string::npos, "no barrier line");
    CHECK(t.find("EOF") != t.rfind("EOF"), "one EOF for two groups");
    CHECK(!write_elf({{"m", s}}, 3).empty(), "aiebu made no ELF");
  }
  // Writers::barrier: uc_<g> writes nothing; per_column uCs 0, 2, 4; all uCs 0..5.
  {
    Writers w("m");
    w.barrier(Barrier::rb0, UcSplit::uc_0);
    w.barrier(Barrier::rb0, UcSplit::uc_3);
    const ProgramSet s1 = w.finish();
    CHECK(s1.uc[0].jobs.empty() && s1.uc[3].jobs.empty(), "barrier: uc_<g> wrote a barrier");
    Writers p("m");
    p.barrier(Barrier::rb0, UcSplit::per_column);
    const ProgramSet s = p.finish();
    CHECK(s.uc[1].jobs.empty() && s.uc[3].jobs.empty() && s.uc[5].jobs.empty(), "barrier: per_column on a minor uC");
    CHECK(std::get<RemoteBarrier>(s.uc[4].jobs[0].bundles[0].ops[0]).mask == 0b010101, "barrier: per_column mask");
    Writers a("m");
    a.barrier(Barrier::rb1, UcSplit::all);
    const ProgramSet sa = a.finish();
    CHECK(std::get<RemoteBarrier>(sa.uc[5].jobs[0].bundles[0].ops[0]).mask == 0b111111, "barrier: all mask");
    Writers m("m");
    m.barrier(Barrier::rb2, UcSplit::per_column_minor);
    const ProgramSet sm = m.finish();
    CHECK(sm.uc[0].jobs.empty() && sm.uc[2].jobs.empty(), "barrier: per_column_minor on a major uC");
    CHECK(std::get<RemoteBarrier>(sm.uc[3].jobs[0].bundles[0].ops[0]).mask == 0b101010,
          "barrier: per_column_minor mask");
  }
  const auto barrier_set = [](unsigned g, uint32_t id, uint32_t mask) {
    ProgramSet s;
    s.uc[g] = Program{"m", {Job{{Bundle{{RemoteBarrier{id, mask}}}}}}};
    return s;
  };
  // V5: id 7; the uC not in its mask; the ids differ between uCs.
  {
    CHECK(fails(5, [&] { verify(barrier_set(0, 7, 1)); }), "V5: id 7 passed");
    CHECK(fails(5, [&] { verify(barrier_set(0, 0, 0b10)); }), "V5: own uC not in mask passed");
    CHECK(fails(5, [&] { verify(barrier_set(0, 0, 0b11)); }), "V5: uC 1 has no barrier, passed");
    Writers w("m");
    w.barrier(Barrier::rb0, UcSplit::per_column);
    w.barrier(Barrier::rb1, UcSplit::per_column);
    ProgramSet s = w.finish();
    CHECK(!fails(5, [&] { verify(s); }), "V5: good sequence failed");
    std::get<RemoteBarrier>(s.uc[2].jobs[0].bundles[1].ops[0]).id = 2;
    CHECK(fails(5, [&] { verify(s); }), "V5: other id sequence passed");
  }
  // V6: two uCs MASK_WRITE_32 one address with no barrier between; not when a
  // barrier of the two is between. Address 0x40 (shim of column 0): uC 0 under
  // uc_0, uC 1 under per_column_minor.
  {
    Writers w("m");
    w.spread(UcSplit::uc_0, {MaskWrite32{0x40, 1, 1}});
    w.spread(UcSplit::per_column_minor, {MaskWrite32{0x40, 2, 2}});
    CHECK(fails(6, [&] { verify(w.finish()); }), "V6: conflict passed");
    Writers v("m");
    v.spread(UcSplit::uc_0, {MaskWrite32{0x40, 1, 1}});
    v.barrier(Barrier::rb0, UcSplit::all);
    v.spread(UcSplit::per_column_minor, {MaskWrite32{0x40, 2, 2}});
    CHECK(!fails(6, [&] { verify(v.finish()); }), "V6: barrier between failed");
  }
  // V7: no uC has a job.
  CHECK(fails(7, [&] { verify(ProgramSet{}); }), "V7: empty set passed");
  // Writers::spread (copies): each copy on the uC of its tile; one chain per uC,
  // in order; empty copies skipped; a copy over two uCs throws.
  {
    const auto base = [](int col, int row) { return launch::Tile(col, row).base(); };
    const uint32_t core10 = base(1, 2), mem1 = base(1, 1), core0 = base(0, 2), core2 = base(2, 3);
    const auto ucs_of = [&](UcSplit sp, uint32_t a) {
      Writers v("m");
      v.spread(sp, {DmaSyncCopy{a, {1}}});
      const ProgramSet ps = v.finish();
      for (unsigned g = 0; g < kUcCount; ++g)
        if (!ps.uc[g].jobs.empty())
          return g;
      return unsigned(kUcCount);
    };
    CHECK(ucs_of(UcSplit::uc_0, core2) == 0 && ucs_of(UcSplit::uc_3, core0) == 3, "spread: uc_<g>");
    CHECK(ucs_of(UcSplit::per_column, core2) == 4 && ucs_of(UcSplit::per_column, mem1) == 2 &&
              ucs_of(UcSplit::per_column, core0) == 0,
          "spread: per_column");
    CHECK(ucs_of(UcSplit::all, core10) == 2 && ucs_of(UcSplit::all, mem1) == 3 && ucs_of(UcSplit::all, base(2, 0)) == 5,
          "spread: all");
    CHECK(ucs_of(UcSplit::per_column_minor, core0) == 1 && ucs_of(UcSplit::per_column_minor, mem1) == 3 &&
              ucs_of(UcSplit::per_column_minor, core2) == 5,
          "spread: per_column_minor");
    {
      Writers v("m");
      v.barrier(Barrier::rb2, UcSplit::per_column_minor, {true});
      const ProgramSet ps = v.finish();
      CHECK(ps.uc[2].jobs.empty(), "barrier: extra on a uC not in the set");
      CHECK(std::get<RemoteBarrier>(ps.uc[0].jobs[0].bundles[0].ops[0]).mask == 0b101011 &&
                std::get<RemoteBarrier>(ps.uc[5].jobs[0].bundles[0].ops[0]).mask == 0b101011,
            "barrier: extra mask");
    }
    Writers w("m");
    w.spread(UcSplit::all, {DmaSyncCopy{core0 + 0x10, {1}}, DmaSyncCopy{core10, {2, 3}}, DmaSyncCopy{core0 + 0x20, {4}},
                            DmaSyncCopy{mem1, {}}});
    const ProgramSet s = w.finish();
    const auto bds = [&](unsigned g) {
      return std::get<DesSync>(s.uc[g].jobs.at(0).bundles.at(0).ops.at(0)).bds;
    };
    CHECK(s.uc[0].jobs[0].bundles.size() == 1 && bds(0).size() == 2 && bds(0)[1].dst == core0 + 0x20,
          "spread: uC 0 not one chain of 2 in order");
    CHECK(bds(2).size() == 1 && bds(2)[0].words.size() == 2, "spread: uC 2 wrong");
    CHECK(s.uc[1].jobs.empty() && s.uc[3].jobs.empty(), "spread: empty copy or unused uC has a job");
  }
  // Writers::spread (inline ops): a write by its address, a wait by its tile, in order;
  // a tile with no uC throws.
  {
    Writers w("m");
    const uint32_t mem1 = launch::Tile(1, 1).base();
    w.spread(UcSplit::all, {Write32{mem1, 1}, WaitTcts{(1u << 5) | 2u, 5, 1}, MaskWrite32{mem1 + 4, 3, 2}});
    const ProgramSet s = w.finish();
    const auto &b3 = s.uc[3].jobs.at(0).bundles;
    CHECK(b3.size() == 2 && std::get<Write32>(b3[0].ops[0]).addr == mem1 &&
              std::get<MaskWrite32>(b3[1].ops[0]).addr == mem1 + 4,
          "core: uC 3 writes wrong");
    CHECK(std::get<WaitTcts>(s.uc[2].jobs.at(0).bundles.at(0).ops.at(0)).actor == 5, "core: wait not on uC 2");
    Writers e("m"); // column 3: no uC under per_column
    throws<std::invalid_argument>("core: column with no uC",
                                  [&] { e.spread(UcSplit::per_column, {WaitTcts{(3u << 5) | 2u, 5, 1}}); });
  }
  // Writers::bundle: all ops in one Bundle of one uC, even across a page cut;
  // the uC given by the caller takes all of them.
  {
    Writers w("b");
    const uint32_t core0 = launch::Tile(0, 2).base(), shim = 0x00018000;
    for (int i = 0; i < 670; ++i) // near the end of the first page
      w.spread(UcSplit::uc_0, {Write32{core0, (uint32_t)i}});
    w.bundle(UcSplit::uc_0, {Read32{0, shim + 4}, Read32{1, shim}, Write32D{core0, 0}, Write32D{core0 + 4, 1}});
    const ProgramSet s = w.finish();
    size_t found = 0;
    for (const Job &j : s.uc[0].jobs)
      for (const Bundle &b : j.bundles)
        if (std::holds_alternative<Read32>(b.ops[0]))
          found = b.ops.size();
    CHECK(found == 4, "bundle: not one Bundle of 4 ops (%zu)", found);
    CHECK(!fails(8, [&] { verify(s.uc[0]); }), "bundle: V8 failed");
    Writers e("b");
    e.bundle(UcSplit::uc_2, {Read32{0, launch::Tile(0, 2).base()}, Write32D{launch::Tile(1, 2).base(), 0}});
    const ProgramSet se = e.finish();
    CHECK(se.uc[2].jobs.size() == 1 && se.uc[2].jobs[0].bundles.size() == 1 &&
              se.uc[2].jobs[0].bundles[0].ops.size() == 2 && se.uc[0].jobs.empty(),
          "bundle: not all on the given uC");
    throws<std::invalid_argument>("bundle: per_column", [&] { e.bundle(UcSplit::per_column, {Read32{0, 0}}); });
    throws<std::invalid_argument>("bundle: all", [&] { e.bundle(UcSplit::all, {Read32{0, 0}}); });
  }
  // Mixed actions. spread: an inline op is its own Bundle, consecutive copies
  // one chain. bundle: consecutive copies one DES_SYNC in the same Bundle.
  {
    Writers w("x");
    w.spread(UcSplit::uc_0, {Write32{0x10, 1}, DmaSyncCopy{0x100, {1}}, DmaSyncCopy{0x200, {2, 3}}, Write32{0x14, 2}});
    const ProgramSet s = w.finish();
    const auto &b = s.uc[0].jobs.at(0).bundles;
    CHECK(b.size() == 3 && std::holds_alternative<Write32>(b[0].ops[0]) &&
              std::get<DesSync>(b[1].ops.at(0)).bds.size() == 2 && std::holds_alternative<Write32>(b[2].ops[0]),
          "mixed spread: wrong bundles");
    Writers v("x");
    v.bundle(UcSplit::uc_0, {Read32{0, 0x10}, DmaSyncCopy{0x100, {1}}, DmaSyncCopy{0x200, {2}}, Write32D{0x20, 0}});
    const ProgramSet sv = v.finish();
    const auto &ops = sv.uc[0].jobs.at(0).bundles.at(0).ops;
    CHECK(sv.uc[0].jobs[0].bundles.size() == 1 && ops.size() == 3 && std::get<DesSync>(ops[1]).bds.size() == 2,
          "mixed bundle: wrong ops");
    CHECK(!fails(8, [&] { verify(sv.uc[0]); }), "mixed bundle: V8 failed");
    Writers t("x");
    std::vector<Action> many;
    for (size_t i = 0; i < kUcdmaChainMax + 1; ++i)
      many.push_back(DmaSyncCopy{0x100, {1}});
    throws<std::length_error>("bundle: kUcdmaChainMax + 1 copies", [&] { t.bundle(UcSplit::uc_0, many); });
  }
  // spread page fill (the example of Writer::chain): copies of 9 (patched),
  // 4000 and 20 words give [9, 2016] in job 1 and [1984, 20] in job 2.
  {
    const auto shape = [](const ProgramSet &s) {
      std::vector<std::vector<size_t>> out; // one entry per DES_SYNC: its BD sizes
      for (const Job &j : s.uc[0].jobs)
        for (const Bundle &b : j.bundles)
          for (const Op &op : b.ops)
            if (const auto *d = std::get_if<DesSync>(&op)) {
              out.emplace_back();
              for (const UcDmaBd &bd : d->bds)
                out.back().push_back(bd.words.size());
            }
      return out;
    };
    Writers w("f");
    w.spread(UcSplit::uc_0, {DmaSyncCopy{0x100, std::vector<uint32_t>(9, 1), 3},
                             DmaSyncCopy{0x1000, std::vector<uint32_t>(4000, 2)},
                             DmaSyncCopy{0x9000, std::vector<uint32_t>(20, 3)}});
    const ProgramSet s = w.finish();
    CHECK(s.uc[0].jobs.size() == 2 && s.uc[0].jobs[0].bytes() == job_budget() && s.uc[0].jobs[1].bytes() == 8052,
          "fill: jobs wrong");
    CHECK((shape(s) == std::vector<std::vector<size_t>>{{9, 2016}, {1984, 20}}), "fill: chains wrong");
    const auto &d1 = std::get<DesSync>(s.uc[0].jobs[1].bundles[0].ops[0]).bds;
    CHECK(d1[0].dst == 0x1000 + 4 * 2016 && d1[0].words[0] == 2, "fill: split piece dst wrong");
    CHECK(!error_of<std::runtime_error>([&] { verify(s); }), "fill: verify failed");
    // After WRITE_32s: less than kUcdmaMinFillWords of room starts a new job;
    // more room is filled.
    Writers t("f");
    for (int i = 0; i < 676; ++i) // 676 * 12 = 8112 B: 32 B left
      t.spread(UcSplit::uc_0, {Write32{0x10, (uint32_t)i}});
    t.spread(UcSplit::uc_0, {DmaSyncCopy{0x1000, std::vector<uint32_t>(100, 0)}});
    const ProgramSet st = t.finish();
    CHECK(st.uc[0].jobs.size() == 2 && shape(st) == std::vector<std::vector<size_t>>{{100}}, "fill: small room used");
    Writers u("f");
    for (int i = 0; i < 600; ++i) // 7200 B: 944 B left = 231 words after DES_SYNC and BD
      u.spread(UcSplit::uc_0, {Write32{0x10, (uint32_t)i}});
    u.spread(UcSplit::uc_0, {DmaSyncCopy{0x1000, std::vector<uint32_t>(1000, 0)}});
    const ProgramSet su = u.finish();
    CHECK(su.uc[0].jobs.size() == 2 && (shape(su) == std::vector<std::vector<size_t>>{{231}, {769}}),
          "fill: room not filled");
  }
}

// used_ucs: one bit for each uC that has a job.
static void test_used_ucs() {
  Writers w("k");
  w.spread(UcSplit::uc_0, {Write32{0x10, 1}});
  w.spread(UcSplit::uc_4, {Write32{0x20, 2}});
  const ProgramSet s = w.finish();
  CHECK(s.used_ucs() == 0b010001, "used_ucs %x", s.used_ucs());
  CHECK(ProgramSet{}.used_ucs() == 0, "used_ucs of an empty set");
}

// A kernel with one WRITE_32 on each uC of `mask`.
static NamedProgram kernel(const char *name, uint32_t mask) {
  NamedProgram np{name, {}};
  for (unsigned g = 0; g < kUcCount; ++g)
    if (mask >> g & 1u)
      append(np.prog.uc[g].jobs, writes(1));
  return np;
}

// The text of the programs of all kernels.
static std::string texts(const std::vector<NamedProgram> &k) {
  std::string t;
  for (const NamedProgram &np : k)
    t += asm_text(np.prog);
  return t;
}

// fill_idle: every kernel gets the uCs of all kernels.
static void test_fill_idle() {
  // Kernels on uC 2, on uC 4 and on uC 1 + 2: all get 1, 2, 4. uC 0, 3 and 5 stay empty.
  std::vector<NamedProgram> k = {kernel("a", 0b000100), kernel("b", 0b010000), kernel("c", 0b000110)};
  fill_idle(k);
  for (const NamedProgram &np : k) {
    CHECK(np.prog.used_ucs() == 0b010110, "fill_idle: kernel %s has uCs %x", np.name.c_str(), np.prog.used_ucs());
    CHECK(np.prog.uc[0].jobs.empty() && np.prog.uc[3].jobs.empty() && np.prog.uc[5].jobs.empty(),
          "fill_idle: kernel %s: unused uC", np.name.c_str());
    verify(np.prog);
  }
  CHECK(std::holds_alternative<Nop>(k[0].prog.uc[4].jobs[0].bundles[0].ops[0]), "fill_idle: no NOP on uC 4 of a");
  CHECK(std::holds_alternative<Write32>(k[1].prog.uc[4].jobs[0].bundles[0].ops[0]), "fill_idle: uC 4 of b changed");

  // Twice: nothing changes.
  const std::string once = texts(k);
  fill_idle(k);
  CHECK(texts(k) == once, "fill_idle twice changed the text");

  // Kernels with the same uCs: nothing changes, byte for byte.
  std::vector<NamedProgram> same = {kernel("a", 0b010101), kernel("b", 0b010101)};
  const std::string before = texts(same);
  fill_idle(same);
  CHECK(texts(same) == before, "fill_idle changed kernels with equal uCs");

  // A kernel with no job stays empty, and verify (V7) reports it.
  std::vector<NamedProgram> e = {kernel("a", 0b000100), kernel("empty", 0)};
  fill_idle(e);
  CHECK(e[0].prog.used_ucs() == 0b000100, "fill_idle: kernel a has uCs %x", e[0].prog.used_ucs());
  CHECK(e[1].prog.used_ucs() == 0, "fill_idle: the empty kernel got work");
  CHECK(fails(7, [&] { verify(e[1].prog); }), "V7: the empty kernel passed");

  // No list: nothing to do.
  std::vector<NamedProgram> none;
  fill_idle(none);

  // Kernels on per_column uCs only: fill_idle adds no minor uC (kMajorUcsOnly).
  std::vector<NamedProgram> major = {kernel("a", 0b000100), kernel("b", 0b010000)};
  fill_idle(major);
  for (const NamedProgram &np : major)
    CHECK((np.prog.used_ucs() & ~uc_mask(UcSplit::per_column)) == 0, "fill_idle: kernel %s: minor uC %x",
          np.name.c_str(), np.prog.used_ucs());
}

int main() {
  test_append();
  test_verify();
  test_multi_uc();
  test_used_ucs();
  test_fill_idle();
  return done("TEST_CERT");
}
