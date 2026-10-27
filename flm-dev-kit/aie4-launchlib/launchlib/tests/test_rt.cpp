// Test of Rt (rt.hpp), of the manifest and of the package that it reads.
//   parse_manifest reads the facts of a device into tile types, and rejects a tile that does
//   not exist, a buffer or lock of a shim tile and a name that is there twice. A `route` line
//   is one packet route of the design (from the `aie.packet_flow` ops); a bad bundle, channel,
//   id or tile is rejected.
//   assemble_package puts each fact and each init write on its tile; Package::route_from and
//   route_to find a route by one of its ends.
//   npu_dma_memcpy_nd takes the element size (bytes) from `Arg` and the shim channel from
//   `ShimChannel`, not from the manifest. `Arg` has no default size (tests/test_no_compile.py).
//   A buffer name that is not in the package stops the call.

#include "launch/rt/packets.hpp"
#include "launch/rt/rt.hpp"
#include "check.hpp"

#include <array>

using namespace launch;

// The facts of a device. There is no fact of a runtime sequence.
static const char *kManifest = "design t\n"
                               "core 0 2\n"
                               "route 27 0 0 DMAControl 0 0 2 TileControl 0\n"
                               "route 1 0 2 Control32 0 0 0 DMATrace 0\n"
                               "route 9 0 0 Control32 0 0 0 Controller32 0\n"
                               "buffer rtp 0 2 1024 64\n"
                               "lock lk 0 2 3 1\n"
                               "lock lm 1 1 40 2\n"
                               "trace 0\n";

/// The WRITE_32 and WAIT_TCTS ops that a runtime sequence makes, in order.
using Writes = std::vector<std::pair<uint32_t, uint32_t>>; ///< address, value
using Waits = std::vector<std::array<uint32_t, 3>>;         ///< tile, actor, count
static Writes wr(uint32_t address, uint32_t value) { return {{address, value}}; } // one op, for CHECK (no commas in a template)
static Waits wt(uint32_t tile, uint32_t actor, uint32_t count) { return {{tile, actor, count}}; }
struct Seen {
  Writes writes, masks; ///< masks: the MASK_WRITE_32 ops (address, value)
  Waits waits;
};
static Seen run(const Package &m, const std::function<void(Rt &)> &f) {
  cert::Writers w("t");
  Rt rt(w, m);
  f(rt);
  Seen s;
  const cert::ProgramSet set = w.finish();
  for (const cert::Job &j : set.uc[0].jobs)
    for (const cert::Bundle &b : j.bundles)
      for (const cert::Op &op : b.ops) {
        if (const auto *w32 = std::get_if<cert::Write32>(&op))
          s.writes.push_back({w32->addr, w32->value});
        if (const auto *m = std::get_if<cert::MaskWrite32>(&op))
          s.masks.push_back({m->addr, m->value});
        if (const auto *wt = std::get_if<cert::WaitTcts>(&op))
          s.waits.push_back({wt->tile, wt->actor, wt->count});
      }
  return s;
}

/// The words of the shim BD that npu_dma_memcpy_nd wrote: the first block of the program.
// The shim channels of the runtime sequence (the names of `aie.shim_dma_allocation`).
constexpr ShimChannel A_0{0, DmaDir::mm2s, 0}, C_0{0, DmaDir::s2mm, 0}, CTRL_0{0, DmaDir::control_mm2s, 0};

static std::vector<uint32_t> bd_of(const Package &m, Arg mem, uint32_t elements) {
  cert::Writers w("t");
  Rt rt(w, m);
  rt.npu_dma_memcpy_nd(
      {.metadata = A_0, .bd_id = 0, .mem = mem, .sizes = {1, 1, 1, elements}, .strides = {0, 0, 0, 1}});
  const cert::Program p = w.finish().uc[0];
  for (const cert::Job &j : p.jobs)
    for (const cert::Bundle &b : j.bundles)
      for (const cert::Op &op : b.ops)
        if (const auto *d = std::get_if<cert::DesSync>(&op))
          return d->bds.at(0).words;
  throw std::runtime_error("bd_of: no copy");
}

static std::vector<uint32_t> expect(uint32_t elements, uint32_t element_bytes) {
  ShimTransfer t;
  t.sizes = {1, 1, 1, elements};
  t.strides = {0, 0, 0, 1};
  t.element_bits = 8 * element_bytes;
  const ShimBdWords w = build_shim_bd(t);
  return std::vector<uint32_t>(w.begin(), w.end());
}

/// A package of the manifest `text`, with empty images for each core line.
static Package package(const std::string &text, std::vector<CdoWrite> writes = {}) {
  const Manifest m = parse_manifest(text, "t");
  std::map<CoreTile, std::array<std::vector<Image>, 2>> images;
  for (const CoreTile &t : m.cores)
    images[t];
  return assemble_package("t", std::move(writes), m, std::move(images));
}

static CdoWrite write(uint32_t addr, uint32_t value) { return {CdoWrite::write, addr, 0xffffffffu, {value}}; }

int main() {
  // The manifest.
  const Manifest mf = parse_manifest(kManifest, "t");
  CHECK(mf.cores.size() == 1 && mf.routes.size() == 3, "design, core, routes");
  CHECK(mf.cores[0] == CoreTile(0, 2), "the core tile");
  CHECK((mf.routes[0] == Route{{ShimTile(0), Bundle::dma_control, 0}, {CoreTile(0, 2), Bundle::tile_control, 0}, 27}),
        "the fields of a route line, in order: id, source tile, bundle, channel, dest tile, bundle, channel");
  CHECK((mf.routes[2] == Route{{ShimTile(0), Bundle::control32, 0}, {ShimTile(0), Bundle::controller32, 0}, 9}),
        "the token route");
  CHECK(mf.buffers.size() == 1 && mf.buffers[0].name == "rtp" && mf.buffers[0].buffer.bytes == 64 &&
            mf.buffers[0].buffer.address == 1024 && mf.buffers[0].tile == Tile(CoreTile(0, 2)),
        "buffer");
  CHECK(mf.locks.size() == 2 && mf.locks[0].name == "lk" && mf.locks[0].tile == Tile(CoreTile(0, 2)) &&
            mf.locks[0].lock.id == 3 && mf.locks[0].lock.init == 1 && !mf.trace,
        "lock, trace");
  const auto bad_line = [](const char *what, const std::string &text, const char *want) {
    throws<std::runtime_error>(what, [&] { parse_manifest("design t\n" + text, "t"); }, want);
  };
  bad_line("core row 1", "core 0 1\n", "logical row 1");
  bad_line("core column 200", "core 200 2\n", "column 200");
  // The `route` line: a known bundle on a tile that has it, channel 0 or 1, a packet id of 5 bits.
  for (const char *good : {"route 26 0 0 DMAControl 1 0 1 TileControl 0\n", "route 0 2 5 Control32 1 0 0 DMATrace 0\n",
                           "route 31 1 0 Control32 0 0 0 Controller32 0\n", "route 20 0 2 DMA 0 0 0 TileControl 0\n",
                           "route 21 0 2 DMA 0 0 0 DMA 0\n", "route 3 0 1 South 3 0 2 Core 0\n"})
    CHECK(parse_manifest(std::string("design t\n") + good, "t").routes.size() == 1, "a route line: %s", good);
  CHECK(parse_manifest("design t\nroute 5 0 2 Control32 0 0 0 DMATrace 0\nroute 5 0 2 Control32 0 1 0 DMATrace 0\n",
                       "t").routes.size() == 2,
        "two dests of one flow: two route lines");
  bad_line("unknown bundle", "route 1 0 0 Bogus 0 0 2 TileControl 0\n", "bundle 'Bogus' is not one that");
  bad_line("DMAControl of a core tile", "route 1 0 2 DMAControl 0 0 2 TileControl 0\n", "is a port of a shim tile");
  bad_line("DMATrace of a mem tile", "route 1 0 2 Control32 0 0 1 DMATrace 0\n", "is a port of a shim tile");
  bad_line("channel 2", "route 1 0 0 DMAControl 2 0 2 TileControl 0\n", "channel 2 does not exist");
  bad_line("channel -1", "route 1 0 0 DMAControl 0 0 2 TileControl -1\n", "channel -1");
  bad_line("id 32", "route 32 0 0 DMAControl 0 0 2 TileControl 0\n", "packet id 32");
  bad_line("id -1", "route -1 0 0 DMAControl 0 0 2 TileControl 0\n", "packet id -1");
  bad_line("route of a tile that does not exist", "route 1 0 0 DMAControl 0 0 28 TileControl 0\n", "outside the array");
  bad_line("route column 200", "route 1 200 0 DMAControl 0 0 2 TileControl 0\n", "column 200");
  bad_line("cut route line", "route 1 0 0 DMAControl 0 0 2 TileControl\n", "bad line");
  bad_line("the same route twice",
           "route 1 0 0 DMAControl 0 0 2 TileControl 0\nroute 1 0 0 DMAControl 0 0 2 TileControl 0\n",
           "the same route twice");
  bad_line("buffer row -3", "buffer b 0 -3 0 4\n", "logical row -3");
  bad_line("lock row -1", "lock l 0 -1 0 0\n", "logical row -1");
  bad_line("lock without a name", "lock 0 2 3 1\n", "bad line");
  bad_line("buffer of a shim tile", "buffer b 0 0 0 4\n", "a buffer of a shim tile");
  bad_line("lock of a shim tile", "lock l 0 0 0 0\n", "a lock of a shim tile");
  bad_line("two buffers of one name", "buffer b 0 2 0 4\nbuffer b 0 3 0 4\n", "a second buffer 'b'");
  bad_line("two locks of one name", "lock l 0 2 0 0\nlock l 0 1 0 0\n", "a second lock 'l'");

  // The package: each fact on its tile, and a state for each tile that has one.
  {
    const CoreTile c02(0, 2), c03(0, 3), c12(1, 2);
    const MemTile m0(0);
    const Package p = package("design t\ncore 0 2\ncore 1 2\nroute 27 1 0 DMAControl 0 1 2 TileControl 0\n"
                              "route 26 0 0 DMAControl 1 0 1 TileControl 0\nroute 26 1 0 DMAControl 1 0 1 TileControl 0\n"
                              "route 3 1 2 Control32 0 1 0 DMATrace 0\nroute 4 1 2 Control32 0 1 0 DMATrace 0\n"
                              "buffer rtp 1 2 1024 64\nbuffer mb 0 1 4096 128\nlock lc 0 2 3 1\nlock lm 0 1 40 2\n",
                              {write(c02.lock_addr(3), 1), write(m0.lock_addr(40), 2),
                               write(c03.addr(hw::kSw_core[0]), 0x80000000u),
                               write(ShimTile(0).addr(hw::kSw_shim[0]), 5)});
    CHECK(p.name == "t" && p.cores.size() == 3 && p.mems.size() == 1 && p.shims.size() == 1, "the states");
    CHECK(p.cores.at(c02).program && p.cores.at(c12).program && !p.cores.at(c03).program,
          "a core line makes a program; a core tile with only a switch write has none");
    CHECK((p.routes.size() == 5 && p.route_to({c12, Bundle::tile_control, 0}).id == 27 &&
           p.route_to({c12, Bundle::tile_control, 0}).src == Port{ShimTile(1), Bundle::dma_control, 0} &&
           p.route_from({ShimTile(0), Bundle::dma_control, 1}).id == 26),
          "route_from, route_to");
    CHECK((p.route_to({m0, Bundle::tile_control, 0}).id == 26), "two routes of one id to a port: one answer");
    throws<std::runtime_error>("no route", [&] { p.route_to({c02, Bundle::tile_control, 0}); },
                               "design t: no route to the core tile (column 0, row 2) TileControl:0");
    throws<std::runtime_error>("two ids", [&] { p.route_from({c12, Bundle::control32, 0}); },
                               "two routes from the");
    CHECK(p.cores.at(c12).buffers.count("rtp") && p.mems.at(m0).buffers.count("mb") &&
              p.cores.at(c02).locks.count("lc") && p.mems.at(m0).locks.count("lm"),
          "the names of each tile");
    const auto rtp = p.buffer("rtp"), mb = p.buffer("mb");
    CHECK(rtp && rtp->first == Tile(c12) && rtp->second.address == 1024 && mb && mb->first == Tile(m0) &&
              !p.buffer("nope"),
          "Package::buffer");
    const auto lc = p.lock("lc"), lm = p.lock("lm");
    CHECK(lc && lc->first == Tile(c02) && lc->second.id == 3 && lm && lm->first == Tile(m0) && lm->second.id == 40 &&
              !p.lock("nope") && !p.lock("rtp"),
          "Package::lock");
    CHECK(p.cores.at(c02).init.lock.size() == 1 && p.mems.at(m0).init.lock.size() == 1 &&
              p.cores.at(c03).init.sw.size() == 1 && p.shims.at(ShimTile(0)).init.sw.size() == 1 &&
              p.cores.at(c12).init.lock.empty(),
          "each init write on its tile");
    std::vector<const TileInit *> order;
    for_each_init(p, [&](const TileInit &i) { order.push_back(&i); });
    CHECK(order.size() == 5 && order[0] == &p.cores.at(c02).init && order[1] == &p.cores.at(c03).init &&
              order[2] == &p.cores.at(c12).init && order[3] == &p.mems.at(m0).init &&
              order[4] == &p.shims.at(ShimTile(0)).init,
          "for_each_init: cores, mem tiles, shims, each by (column, row)");
  }
  const auto bad_package = throws<std::runtime_error>;
  bad_package("no core line", [] { package("design t\nroute 26 0 0 DMAControl 0 0 1 TileControl 0\n"); },
              "no core line");
  bad_package("two core lines", [] { package("design t\ncore 0 2\ncore 0 2\n"); }, "a second core line");
  bad_package("no images", [] { assemble_package("t", {}, parse_manifest("design t\ncore 0 2\n", "t"), {}); },
              "no images of the");
  bad_package("a lock with a mask",
              [] { package("design t\ncore 0 2\n", {{CdoWrite::mask_write, CoreTile(0, 2).lock_addr(0), 1, {1}}}); },
              "lock written with a block or mask");
  bad_line("cut line", "core 0\n", "bad line");

  // The element size (bytes) is in the call.
  const Package m = package(kManifest);
  const std::vector<uint32_t> w32 = bd_of(m, Arg{0, sizeof(float)}, 1024), w16 = bd_of(m, Arg{0, 2}, 1024);
  static_assert(sizeof(float) == 4);
  CHECK(w32 == expect(1024, 4), "Arg{0, sizeof(float)} is 4 bytes");
  CHECK(w16 == expect(1024, 2), "Arg{0, 2} is 2 bytes");
  CHECK(w32[2] == 1024 && w16[2] == 512, "length in words: 4 byte %u, 2 byte %u (want 1024, 512)", w32[2], w16[2]);
  CHECK(bd_of(m, Arg{3, 4}, 1024) == w32, "the index does not change the BD words");
  CHECK(bd_of(m, Arg{0, 1}, 1024)[2] == 256, "1 byte elements: 1024 elements are 256 words");
  throws<std::invalid_argument>("0 byte elements", [&] { bd_of(m, Arg{0, 0}, 1024); }, "not a size in bytes");
  throws<std::invalid_argument>("huge elements", [&] { bd_of(m, Arg{0, 0x40000000u}, 1024); }, "not a size in bytes");
  throws<std::invalid_argument>("odd 2 byte count", [&] { bd_of(m, Arg{0, 2}, 1023); }, "32-bit words");

  // The tile of each call: the old code computed the address by hand in each of them.
  const auto at = [&](const std::function<void(Rt &)> &f) { return run(m, f); };
  CHECK(at([](Rt &rt) { rt.npu_write32(0, 2, 0x1000, 7); }).writes ==
            wr(0x00601000u, 7),
        "npu_write32 on core tile (0, 2)");
  CHECK(at([](Rt &rt) { rt.npu_write32(1, 1, 0x4FFFFC, 1); }).writes ==
            wr(0x02100000u + 0x4FFFFCu, 1),
        "npu_write32 at the last word of the mem tile of column 1");
  CHECK(at([](Rt &rt) { rt.set_lock_value("lk", 1); }).writes ==
            wr(0x006AE030u, 1),
        "lock 3 of core tile (0, 2)");
  CHECK(at([](Rt &rt) { rt.set_lock_value("lm", 5); }).writes ==
            wr(0x02150080u, 5),
        "lock 40 of the mem tile of column 1 (second half of the table)");
  CHECK(at([](Rt &rt) { rt.npu_rtp_write("rtp", 3, 9); }).writes ==
            wr(0x0060040Cu, 9),
        "RTP word 3 of the buffer at 1024 of core tile (0, 2)");
  throws<std::invalid_argument>("write on row -1", [&] { at([](Rt &rt) { rt.npu_write32(0, -1, 0, 0); }); }, "logical row");
  throws<std::out_of_range>("write past the tile", [&] { at([](Rt &rt) { rt.npu_write32(0, 2, 1u << 20, 0); }); }, "outside");
  throws<std::out_of_range>("core lock 16", [&] { run(package("design t\ncore 0 2\nlock l16 0 2 16 0\n"),
                                                        [](Rt &rt) { rt.set_lock_value("l16", 1); }); }, "lock 16");

  // The wait: the tile and the actor of the shim channel.
  CHECK(at([](Rt &rt) { rt.npu_dma_wait(C_0); }).waits == wt(0, 0, 1), "wait on S2MM 0");
  CHECK(at([](Rt &rt) { rt.npu_dma_wait(A_0); }).waits == wt(0, 6, 1), "wait on MM2S 0");
  // The token: its packet id is the one of the route Control32:0 of the shim -> Controller32 (9), in bits
  // 12:8 of the channel control.
  const auto token = [](Rt &rt) { rt.npu_dma_memcpy_nd({.metadata = C_0, .mem = Arg{0, 4}, .sizes = {1, 1, 1, 4},
                                                         .strides = {0, 0, 0, 1}, .issue_token = true}); };
  CHECK(at(token).masks == wr(ShimTile(0).chan(DmaDir::s2mm, 0).ctrl, 9u << 8), "the token id of the manifest");
  throws<std::runtime_error>("token on a shim without a token route",
                             [&] { run(package("design t\ncore 0 2\n"), token); },
                             "no route from the shim tile (column 0, row 0) Control32:0");
  throws<std::runtime_error>("wait on a control channel", [&] { at([](Rt &rt) { rt.npu_dma_wait(CTRL_0); }); }, "issues no token");
  throws<std::runtime_error>("copy on a control channel",
                             [&] { at([](Rt &rt) { rt.npu_dma_memcpy_nd({.metadata = CTRL_0, .mem = Arg{0, 4}}); }); },
                             "is a ControlMM2S channel");
  throws<std::invalid_argument>(
      "copy on column 200",
      [&] { at([](Rt &rt) { rt.npu_dma_memcpy_nd({.metadata = {200, DmaDir::mm2s, 0}, .mem = Arg{0, 4}}); }); },
      "column 200");

  // .push = false: the BD, no push. npu_rtp_write_bd_address: READ_32 of BD words 1 and 0 to
  // r0, r1, then WRITE_32_D to RTP words 1, 2, all in one Bundle.
  CHECK(at([](Rt &rt) { rt.npu_dma_memcpy_nd({.metadata = A_0, .bd_id = 3, .mem = Arg{0, 4}, .push = false}); })
            .writes.empty(),
        ".push = false pushes nothing");
  throws<std::invalid_argument>(
      "issue_token without push",
      [&] {
        at([](Rt &rt) {
          rt.npu_dma_memcpy_nd({.metadata = A_0, .mem = Arg{0, 4}, .issue_token = true, .push = false});
        });
      },
      "issue_token needs push");
  {
    cert::Writers w("t");
    Rt rt(w, m);
    rt.npu_rtp_write_bd_address("rtp", 1, A_0, 3);
    const cert::ProgramSet set = w.finish();
    const uint32_t bd = ShimTile(0).bd_addr(DmaDir::mm2s, 0, 3);
    // (opcode, register, address) of each op.
    using Key = std::array<uint32_t, 3>;
    const std::vector<Key> want = {{0x0c, 0, bd + 4}, {0x0c, 1, bd}, {0x0b, 0, 0x00600404u}, {0x0b, 1, 0x00600408u}};
    std::vector<Key> got;
    const auto &jobs = set.uc[0].jobs;
    for (const cert::Job &j : jobs)
      for (const cert::Bundle &b : j.bundles)
        for (const cert::Op &op : b.ops) {
          if (const auto *r = std::get_if<cert::Read32>(&op))
            got.push_back({uint32_t(r->kCode), uint32_t(r->reg), r->addr});
          if (const auto *d = std::get_if<cert::Write32D>(&op))
            got.push_back({uint32_t(d->kCode), uint32_t(d->reg), d->addr});
        }
    CHECK(bd == 0x00018090u, "BD 3 of shim MM2S 0 at 0x18090 (got %#x)", bd);
    CHECK(jobs.size() == 1 && jobs[0].bundles.size() == 1, "one Bundle");
    CHECK(got == want, "READ_32 BD w1 -> r0, BD w0 -> r1; WRITE_32_D r0 -> rtp[1], r1 -> rtp[2]");
    throws<std::runtime_error>("bd address to unknown buffer",
                               [&] { at([](Rt &rt) { rt.npu_rtp_write_bd_address("nope", 0, A_0, 3); }); },
                               "has no buffer 'nope'");
  }

  // Names.
  throws<std::runtime_error>(
      "unknown buffer",
      [&] {
        cert::Writers w("t");
        Rt rt(w, m);
        rt.npu_rtp_write("nope", 0, 1);
      },
      "has no buffer 'nope'");
  throws<std::runtime_error>("unknown lock", [&] { at([](Rt &rt) { rt.set_lock_value("nope", 1); }); },
                             "has no lock 'nope'");

  return done("TEST_RT");
}
