// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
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

#include "launch/rt/actions.hpp"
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
  std::vector<std::array<uint32_t, 3>> polls; ///< MASK_POLL_32: address, mask, value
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
        if (const auto *p = std::get_if<cert::MaskPoll32>(&op))
          s.polls.push_back({p->addr, p->mask, p->value});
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
      {.metadata = A_0, .bd_id = 0, .mem = mem, .sizes = {1, 1, 1, 1, elements}, .strides = {0, 0, 0, 0, 1}});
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
  t.sizes = {1, 1, 1, 1, elements};
  t.strides = {0, 0, 0, 0, 1};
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
  // The helpers of Rt (rt/detail.hpp): pure, so tested alone.
  {
    const CoreTile c(0, 2);
    CHECK(detail::lock_request_addr(c, 4, true, -1) == c.base() + 0xB0000 + (4u << 10) + (1u << 9) + (0x7fu << 2),
          "lock request: core lock 4, acquire 1 (Table 3-20, p.107)");
    CHECK(detail::lock_request_addr(c, 5, false, 1) == c.base() + 0xB0000 + (5u << 10) + (1u << 2),
          "lock request: core lock 5, release 1");
    bool threw = false;
    try { detail::lock_request_addr(c, 4, true, 64); } catch (const std::out_of_range &) { threw = true; }
    CHECK(threw, "lock request: change 64 does not fit 7 bits");
    threw = false;
    try { detail::check_data_channel({0, DmaDir::mm2s, 0}, "t"); } catch (const std::exception &) { threw = true; }
    CHECK(!threw, "mm2s is a data channel");

    // memcpy_bd_words: offset = sum(offsets[d] * strides[d]); stride 0 on dim 4 (D0) counts as 1.
    Memcpy m{.metadata = {0, DmaDir::mm2s, 0}, .mem = {0, 2}};
    m.offsets = {0, 2, 2, 3, 6}; // bf16: the byte offset must be a whole word
    m.sizes = {1, 4, 3, 2, 2};
    m.strides = {0, 2, 8, 64, 0};
    ShimTransfer t;
    t.sizes = m.sizes;
    t.strides = m.strides;
    t.element_bits = 16;
    t.offset_elements = 2 * 2 + 2 * 8 + 3 * 64 + 6;
    CHECK(detail::memcpy_bd_words(m) == build_shim_bd(t), "memcpy BD: offset, stride 0 on D0");
    m.strides[4] = 512;
    t.strides = m.strides;
    t.offset_elements = 2 * 2 + 2 * 8 + 3 * 64 + 6 * 512;
    CHECK(detail::memcpy_bd_words(m) == build_shim_bd(t), "memcpy BD: offset, stride on D0");
    m.offsets[0] = 3;
    m.strides[0] = 4096;
    t.strides = m.strides;
    t.offset_elements += 3 * 4096;
    CHECK(detail::memcpy_bd_words(m) == build_shim_bd(t), "memcpy BD: offset on the iteration");
    threw = false;
    m.mem = {0, 0};
    try { detail::memcpy_bd_words(m); } catch (const std::invalid_argument &) { threw = true; }
    CHECK(threw, "memcpy BD: element size 0");

    // A strided bf16 BD has the same words as the fp32 BD of the same bytes:
    // the BD counts 32-bit words (getHardwareStridesWraps of mlir-aie).
    ShimTransfer h, f;
    h.element_bits = 16;
    h.sizes = {1, 1, 3, 2, 128}; // 3 rows of 2 copies of 128 bf16, rows 1024 bf16 apart
    h.strides = {0, 0, 1024, 0, 1};
    f.sizes = {1, 1, 3, 2, 64};
    f.strides = {0, 0, 512, 0, 1};
    CHECK(build_shim_bd(h) == build_shim_bd(f), "bf16 BD: D0 wrap and steps in words");
    CHECK(build_shim_bd(h)[4] == 64u << 19, "bf16 BD: D0 wrap of 128 bf16 is 64 words");
    threw = false;
    h.sizes[4] = 127;
    try { build_shim_bd(h); } catch (const std::invalid_argument &) { threw = true; }
    CHECK(threw, "bf16 BD: an odd D0 size is not whole words");

    // The iteration (index 0): with a stride, word 7 has Iteration_Wrap = n - 1 [27:22] and
    // Iteration_Stepsize in words [21:0]. The buffer length counts one run.
    ShimTransfer it;
    it.sizes = {4, 1, 1, 2, 64};
    it.strides = {1024, 0, 0, 256, 1};
    ShimTransfer one = it;
    one.sizes[0] = 1;
    one.strides[0] = 0;
    const ShimBdWords wi = build_shim_bd(it), wo = build_shim_bd(one);
    CHECK(wi[7] == (3u << 22 | 1024u), "iteration: word 7 = wrap 3, step 1024 words (got %#x)", wi[7]);
    CHECK(wi[2] == wo[2] && wo[7] == 0, "iteration: same buffer length as one run, word 7 is 0 for one run");
    it.strides[0] = 0;
    CHECK(build_shim_bd(it)[7] == 3u << 22, "iteration stride 0: word 7 = wrap 3, step 0");
    it.sizes[0] = 64;
    it.strides[0] = 1024;
    CHECK(build_shim_bd(it)[7] == (63u << 22 | 1024u), "iteration 64 fits Iteration_Wrap");
    threw = false;
    it.sizes[0] = 65;
    try { build_shim_bd(it); } catch (const std::invalid_argument &) { threw = true; }
    CHECK(threw, "iteration 65 does not fit Iteration_Wrap");
    threw = false;
    it.sizes = {1, 1, 1, 2, 0};
    try { build_shim_bd(it); } catch (const std::invalid_argument &) { threw = true; }
    CHECK(threw, "innermost size 0 (a 4-entry init) is rejected");

    // AxiAttr (rt/axi.hpp): Data_Reuse word 6 [23:22], AxCache word 7 [31:28], IO_Coherence word 8 [9].
    // Each field changes only its own bits; the default is the reset value (0), so a BD is as before.
    ShimTransfer ax;
    ax.sizes = {4, 1, 3, 2, 64}; // every other field of words 6..8 is in use
    ax.strides = {1024, 0, 512, 256, 1};
    ax.packet_id = 5;
    const ShimBdWords base = build_shim_bd(ax);
    // Golden words, worked out by hand from the word layout (not from build_shim_bd): the default
    // AxiAttr must give the BD of before this feature existed.
    //   w2 = 3*2*64 words; w3 = burst 512 (3<<24) | D1 wrap 2 <<12 | D2 wrap 3; w4 = D0 wrap 64 <<19;
    //   w5 = packet (1<<31) | D1 step 256; w6 = D2 step 512; w7 = iteration wrap 3 <<22 | step 1024;
    //   w8 = packet id 5.
    CHECK((base == ShimBdWords{0, 0, 384, 0x03002003, 0x02000000, 0x80000100, 0x200, 0x00C00400, 5}),
          "golden BD of the default AxiAttr (strided, iteration, packet)");
    {
      ShimTransfer lin; // one linear transfer of 64 fp32: only the length and the burst
      lin.sizes = {1, 1, 1, 1, 64};
      lin.strides = {0, 0, 0, 0, 1};
      CHECK((build_shim_bd(lin) == ShimBdWords{0, 0, 64, 0x03000000, 0, 0, 0, 0, 0}),
            "golden BD of the default AxiAttr (linear)");
      lin.axi = {.cache = AxCache::normal_non_cacheable, .reuse = DataReuse::last_use,
                 .coherence = IoCoherence::non_coherent};
      CHECK((build_shim_bd(lin) == ShimBdWords{0, 0, 64, 0x03000000, 0, 0, 3u << 22, 2u << 28, 1u << 9}),
            "golden BD of a linear transfer with all three flags");
    }
    {
      // The neighbours of the flags at their maximum: the flags must not touch them, and they not the flags.
      ShimTransfer mx;
      mx.sizes = {64, 2, 2, 2, 64};
      mx.strides = {0x3fffff, 0x3fffff, 0x3fffff, 0x3fffff, 1};
      mx.axi = {.cache = static_cast<AxCache>(0xf), .reuse = DataReuse::last_use,
                .coherence = IoCoherence::non_coherent};
      const ShimBdWords w = build_shim_bd(mx);
      CHECK(w[6] == (0x3fffffu | 3u << 22) && w[7] == (63u << 22 | 0x3fffffu | 0xfu << 28) &&
                w[8] == (0x3fffffu << 10 | 1u << 9),
            "flags next to the largest steps: %#x %#x %#x", w[6], w[7], w[8]);
    }
    CHECK(AxiAttr{}.cache == AxCache::device && AxiAttr{}.reuse == DataReuse::regular &&
              AxiAttr{}.coherence == IoCoherence::coherent,
          "AxiAttr default is the reset value of the three fields");
    CHECK((base[6] >> 22 & 3) == 0 && (base[7] >> 28) == 0 && (base[8] >> 9 & 1) == 0,
          "default AxiAttr: the flag bits are 0");
    for (DataReuse r : {DataReuse::non_temporal, DataReuse::high_temporal, DataReuse::last_use}) {
      ShimTransfer x = ax;
      x.axi.reuse = r;
      const ShimBdWords w = build_shim_bd(x);
      CHECK(w[6] == (base[6] | (uint32_t)r << 22), "Data_Reuse %u: word 6 [23:22]", (unsigned)r);
      CHECK(w[0] == base[0] && w[1] == base[1] && w[2] == base[2] && w[3] == base[3] && w[4] == base[4] &&
                w[5] == base[5] && w[7] == base[7] && w[8] == base[8],
            "Data_Reuse %u: the other words do not change", (unsigned)r);
    }
    for (uint32_t c : {0x0u, 0x1u, 0x2u, 0x3u, 0x6u, 0x7u, 0xau, 0xbu, 0xeu, 0xfu}) {
      ShimTransfer x = ax;
      x.axi.cache = static_cast<AxCache>(c);
      const ShimBdWords w = build_shim_bd(x);
      CHECK(w[7] == (base[7] | c << 28), "AxCache %#x: word 7 [31:28] (iteration fields stay)", c);
      CHECK(w[6] == base[6] && w[8] == base[8] && w[3] == base[3], "AxCache %#x: the other words do not change", c);
    }
    {
      ShimTransfer x = ax;
      x.axi.coherence = IoCoherence::non_coherent;
      const ShimBdWords w = build_shim_bd(x);
      CHECK(w[8] == (base[8] | 1u << 9), "IO_Coherence non_coherent: word 8 bit 9 (D3 step, packet id stay)");
      CHECK(w[6] == base[6] && w[7] == base[7], "IO_Coherence: the other words do not change");
    }
    {
      ShimTransfer x = ax;
      x.axi = {.cache = AxCache::normal_non_cacheable, .reuse = DataReuse::last_use,
               .coherence = IoCoherence::non_coherent};
      const ShimBdWords w = build_shim_bd(x);
      CHECK(w[6] == (base[6] | 3u << 22) && w[7] == (base[7] | 2u << 28) && w[8] == (base[8] | 1u << 9),
            "all three flags together");
    }
    for (uint32_t bad : {0x10u, 0x4u, 0x8u, 0xcu, 0xdu, 0x5u}) { // > 4 bits, or allocate without modifiable
      ShimTransfer x = ax;
      x.axi.cache = static_cast<AxCache>(bad);
      threw = false;
      try { build_shim_bd(x); } catch (const std::invalid_argument &) { threw = true; }
      CHECK(threw, "AxCache %#x is rejected", bad);
    }
    throws<std::invalid_argument>("AxCache 0x10", [] { check_axi({.cache = static_cast<AxCache>(0x10)}); }, "4 bits");
    throws<std::invalid_argument>("AxCache 0x4", [] { check_axi({.cache = static_cast<AxCache>(0x4)}); },
                                  "need the modifiable bit");
    throws<std::invalid_argument>("Data_Reuse 4", [] { check_axi({.reuse = static_cast<DataReuse>(4)}); }, "Data_Reuse");
    throws<std::invalid_argument>("IO_Coherence 2", [] { check_axi({.coherence = static_cast<IoCoherence>(2)}); },
                                  "IO_Coherence");
    {
      ShimTransfer x = ax;
      x.axi.reuse = static_cast<DataReuse>(4);
      threw = false;
      try { build_shim_bd(x); } catch (const std::invalid_argument &) { threw = true; }
      CHECK(threw, "Data_Reuse 4 is rejected");
      x = ax;
      x.axi.coherence = static_cast<IoCoherence>(2);
      threw = false;
      try { build_shim_bd(x); } catch (const std::invalid_argument &) { threw = true; }
      CHECK(threw, "IO_Coherence 2 is rejected");
    }
    {
      // Memcpy carries the flags to the BD: memcpy_bd_words = build_shim_bd with the same axi.
      Memcpy m{.metadata = {0, DmaDir::mm2s, 0}, .mem = {0, 4}};
      m.sizes = {1, 1, 1, 1, 64};
      m.strides = {0, 0, 0, 0, 1};
      const ShimBdWords plain = detail::memcpy_bd_words(m);
      m.axi = {.cache = AxCache::normal_non_cacheable, .reuse = DataReuse::non_temporal,
               .coherence = IoCoherence::non_coherent};
      ShimTransfer t;
      t.sizes = m.sizes;
      t.strides = m.strides;
      t.axi = m.axi;
      CHECK(detail::memcpy_bd_words(m) == build_shim_bd(t), "memcpy BD: axi reaches the BD words");
      CHECK(detail::memcpy_bd_words(m) != plain, "memcpy BD: axi changes the words");
      CHECK(plain == build_shim_bd(ShimTransfer{.sizes = m.sizes, .strides = m.strides}),
            "memcpy BD: the default axi leaves the words as before");
    }
    {
      // Memcpy::burst_bytes reaches word 3 [25:24]: 64 -> 0, 128 -> 1, 256 -> 2, 512 -> 3 (the default).
      Memcpy m{.metadata = {0, DmaDir::mm2s, 0}, .mem = {0, 4}};
      m.sizes = {1, 1, 1, 1, 64};
      m.strides = {0, 0, 0, 0, 1};
      const ShimBdWords def = detail::memcpy_bd_words(m);
      CHECK((def[3] >> 24 & 3) == 3, "memcpy BD: the default burst is 512 B (encoding 3)");
      uint32_t enc = 0;
      for (uint32_t b : {64u, 128u, 256u, 512u}) {
        m.burst_bytes = b;
        const ShimBdWords w = detail::memcpy_bd_words(m);
        CHECK((w[3] >> 24 & 3) == enc, "memcpy BD: burst %u B -> encoding %u", b, enc);
        for (int i : {0, 1, 2, 4, 5, 6, 7, 8})
          CHECK(w[i] == def[i], "memcpy BD: burst %u B leaves word %d unchanged", b, i);
        CHECK((w[3] & ~(3u << 24)) == (def[3] & ~(3u << 24)), "memcpy BD: burst %u B changes only word 3 [25:24]", b);
        ++enc;
      }
      for (uint32_t bad : {0u, 32u, 100u, 192u, 1024u}) {
        m.burst_bytes = bad;
        throws<std::invalid_argument>("memcpy BD: a burst that is not 64, 128, 256 or 512", [&] { detail::memcpy_bd_words(m); },
                                      "burst");
      }
      // The member order keeps older calls: a call with .axi last, with and without .burst_bytes, compiles.
      const Memcpy o1{.metadata = {0, DmaDir::mm2s, 0}, .mem = {0, 4}, .packet_id = 1, .axi = {.reuse = DataReuse::last_use}};
      const Memcpy o2{.metadata = {0, DmaDir::mm2s, 0}, .mem = {0, 4}, .packet_id = 1, .burst_bytes = 64, .axi = {}};
      CHECK(o1.burst_bytes == 512 && o2.burst_bytes == 64, "Memcpy: burst_bytes defaults to 512");
    }
    {
      // An offset of 4 GiB or more does not fit BD word 1: rejected, not wrapped.
      Memcpy m{.metadata = {0, DmaDir::mm2s, 0}, .mem = {0, 4}};
      m.sizes = {1, 1, 1, 1, 64};
      m.strides = {0, 0, 0, 0, 1};
      m.offsets = {0, 0, 0, 0, 0xffffffffu};
      throws<std::invalid_argument>("memcpy BD: offset of 4 GiB - 4 B in elements is 16 GiB", [&] { detail::memcpy_bd_words(m); });
      m.offsets = {0, 0, 0, 0, (1u << 30) - 1};
      CHECK(detail::memcpy_bd_words(m)[1] == 0xfffffffcu, "memcpy BD: the largest offset that fits is kept (word 1)");
    }
  }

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

  // npu_write32_chain: the runs of kChainMinRun or more consecutive words are one DES_SYNC; a
  // shorter run is plain WRITE_32; two calls are two DES_SYNCs; an empty list writes nothing.
  {
    struct Out {
      std::vector<std::vector<cert::UcDmaBd>> chains;
      std::vector<cert::Write32> plain;
    };
    const auto chains = [&](const std::function<void(Rt &)> &f) {
      cert::Writers w("t");
      Rt rt(w, m);
      f(rt);
      Out out;
      const cert::ProgramSet set = w.finish();
      for (const cert::Job &j : set.uc[0].jobs)
        for (const cert::Bundle &b : j.bundles)
          for (const cert::Op &op : b.ops)
            if (const auto *d = std::get_if<cert::DesSync>(&op))
              out.chains.push_back(d->bds);
            else if (const auto *p = std::get_if<cert::Write32>(&op))
              out.plain.push_back(*p);
      return out;
    };
    const auto run_of = [](uint32_t a, size_t n) {
      std::vector<cert::Write32> v;
      for (size_t i = 0; i < n; ++i)
        v.push_back({a + 4 * (uint32_t)i, (uint32_t)i});
      return v;
    };
    constexpr size_t L = Rt::kChainMinRun;
    const auto one = chains([&](Rt &rt) {
      std::vector<cert::Write32> v = run_of(0x02100100u, L);
      v.push_back({rt.buffer_addr("rtp", 3), 9});
      for (const cert::Write32 &w : run_of(0x02100200u, L))
        v.push_back(w);
      rt.npu_write32_chain(v);
    });
    CHECK(one.chains.size() == 1 && one.chains[0].size() == 2, "chain: one DES_SYNC of 2 copies (got %zu)",
          one.chains.size());
    CHECK(one.chains[0][0].dst == 0x02100100u && one.chains[0][0].words.size() == L, "chain: words join");
    CHECK(one.chains[0][1].dst == 0x02100200u && !one.chains[0][1].patch_arg, "chain: a gap starts a new copy");
    CHECK(one.plain.size() == 1 && one.plain[0].addr == 0x0060040Cu && one.plain[0].value == 9,
          "chain: a single RTP word is a plain WRITE_32");
    const auto shrt = chains([&](Rt &rt) { rt.npu_write32_chain(run_of(0x02100100u, L - 1)); });
    CHECK(shrt.chains.empty() && shrt.plain.size() == L - 1, "chain: a short run is plain WRITE_32");
    const auto two = chains([&](Rt &rt) {
      rt.npu_write32_chain(run_of(0x02100100u, L));
      rt.npu_write32_chain(run_of(0x02100200u, L));
    });
    CHECK(two.chains.size() == 2, "chain: two calls are two DES_SYNCs (got %zu)", two.chains.size());
    const auto none = chains([](Rt &rt) { rt.npu_write32_chain({}); });
    CHECK(none.chains.empty() && none.plain.empty(), "chain: an empty list writes nothing");
  }
  throws<std::invalid_argument>("write on row -1", [&] { at([](Rt &rt) { rt.npu_write32(0, -1, 0, 0); }); }, "logical row");
  throws<std::out_of_range>("write past the tile", [&] { at([](Rt &rt) { rt.npu_write32(0, 2, 1u << 20, 0); }); }, "outside");
  throws<std::out_of_range>("core lock 16", [&] { run(package("design t\ncore 0 2\nlock l16 0 2 16 0\n"),
                                                        [](Rt &rt) { rt.set_lock_value("l16", 1); }); }, "lock 16");

  // The wait: the tile and the actor of the shim channel.
  CHECK(at([](Rt &rt) { rt.npu_dma_wait(C_0); }).waits == wt(0, 0, 1), "wait on S2MM 0");
  CHECK(at([](Rt &rt) { rt.npu_dma_wait(A_0); }).waits == wt(0, 6, 1), "wait on MM2S 0");
  // The token: its packet id is the one of the route Control32:0 of the shim -> Controller32 (9), in bits
  // 12:8 of the channel control.
  const auto token = [](Rt &rt) { rt.npu_dma_memcpy_nd({.metadata = C_0, .mem = Arg{0, 4}, .sizes = {1, 1, 1, 1, 4},
                                                         .strides = {0, 0, 0, 0, 1}, .issue_token = true}); };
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

  // .push = false: the BD, no push.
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
      "need push");
  {
    const uint32_t bd = ShimTile(0).bd_addr(DmaDir::mm2s, 0, 3);
    CHECK(bd == 0x00018090u, "BD 3 of shim MM2S 0 at 0x18090 (got %#x)", bd);
    throws<std::runtime_error>("address of unknown buffer", [&] { at([](Rt &rt) { rt.buffer_addr("nope", 0); }); },
                               "has no buffer 'nope'");
  }

  // Lock requests (spec §3.4.4.4 p.106-107): block + id * 0x400, acquire bit 9,
  // change (7-bit signed) at bit 2. Core block at 0xB0000, mem lock 40 in the
  // second block (0x58000, id 8).
  const auto poll = [](uint32_t a) { return std::vector<std::array<uint32_t, 3>>{{a, 1, 1}}; };
  CHECK(at([](Rt &rt) { rt.lock_acquire("lk", 1); }).polls == poll(0x006B0FFCu),
        "acquire lock 3 of core (0, 2), change -1");
  CHECK(at([](Rt &rt) { rt.lock_release("lk", 1); }).polls == poll(0x006B0C04u),
        "release lock 3 of core (0, 2), change +1");
  CHECK(at([](Rt &rt) { rt.lock_acquire("lm", 2); }).polls == poll(0x0215A3F8u),
        "acquire lock 40 of mem tile column 1, change -2");
  throws<std::invalid_argument>("acquire 0", [&] { at([](Rt &rt) { rt.lock_acquire("lk", 0); }); },
                                "not 1 or more");
  throws<std::out_of_range>("acquire 65", [&] { at([](Rt &rt) { rt.lock_acquire("lk", 65); }); }, "");
  throws<std::runtime_error>("acquire unknown lock", [&] { at([](Rt &rt) { rt.lock_acquire("nope", 1); }); },
                             "has no lock 'nope'");

  // actions::npu_addr_to_addr: buffer words to a shim BD (READ_32 x n + WRITE_32_D x n, one Bundle).
  {
    using Key = std::array<uint32_t, 3>;
    const auto copy_ops = [](const cert::ProgramSet &set, size_t &bundles) {
      std::vector<Key> got;
      bundles = 0;
      for (const cert::Job &j : set.uc[0].jobs)
        for (const cert::Bundle &b : j.bundles) {
          ++bundles;
          for (const cert::Op &op : b.ops) {
            if (const auto *r = std::get_if<cert::Read32>(&op))
              got.push_back({uint32_t(r->kCode), uint32_t(r->reg), r->addr});
            if (const auto *d = std::get_if<cert::Write32D>(&op))
              got.push_back({uint32_t(d->kCode), uint32_t(d->reg), d->addr});
          }
        }
      return got;
    };
    const uint32_t bd = ShimTile(0).bd_addr(DmaDir::mm2s, 0, 3);
    {
      cert::Writers w("t");
      Rt rt(w, m);
      CHECK(rt.buffer_addr("rtp", 2, 3) == 0x00600408u && Rt::shim_bd_addr(A_0, 3, 2) == bd + 8, "address helpers");
      actions::npu_addr_to_addr(rt, rt.buffer_addr("rtp", 2, 3), Rt::shim_bd_addr(A_0, 3), 3);
      size_t bundles = 0;
      const std::vector<Key> got = copy_ops(w.finish(), bundles);
      const std::vector<Key> want = {{0x0c, 0, 0x00600408u}, {0x0c, 1, 0x0060040Cu}, {0x0c, 2, 0x00600410u},
                                     {0x0b, 0, bd},          {0x0b, 1, bd + 4},      {0x0b, 2, bd + 8}};
      CHECK(bundles == 1, "addr_to_addr: one Bundle");
      CHECK(got == want, "addr_to_addr: rtp[2..4] -> r0..r2 -> BD words 0..2");
    }
    {
      cert::Writers w("t");
      Rt rt(w, m);
      actions::npu_addr_to_addr(rt, 0x00600400u, 0x00600800u, 9);
      size_t bundles = 0;
      const std::vector<Key> got = copy_ops(w.finish(), bundles);
      CHECK(bundles == 2 && got.size() == 18, "addr_to_addr: 9 words = Bundles of 8 + 1");
      const Key r8 = {0x0c, 0, 0x00600420u}, w8 = {0x0b, 0, 0x00600820u};
      CHECK(got[16] == r8 && got[17] == w8, "addr_to_addr: word 8 in $r0");
    }
    throws<std::invalid_argument>("uc_dma", [&] { at([](Rt &rt) { actions::npu_addr_to_addr(rt, 0, 4, 1, actions::CopyBy::uc_dma); }); },
                                  "no uC-DMA read op");
    throws<std::invalid_argument>("0 words", [&] { at([](Rt &rt) { actions::npu_addr_to_addr(rt, 0, 4, 0); }); }, "0 words");
    throws<std::invalid_argument>("unaligned", [&] { at([](Rt &rt) { actions::npu_addr_to_addr(rt, 2, 4, 1); }); },
                                  "not word aligned");
    throws<std::out_of_range>("past the buffer", [&] { at([](Rt &rt) { rt.buffer_addr("rtp", 14, 3); }); }, "");
    throws<std::out_of_range>("BD word 9", [&] { Rt::shim_bd_addr(A_0, 3, 9); }, "is not 0..8");
  }
  CHECK(at([](Rt &rt) { rt.npu_push_bd(A_0, 3); }).writes == wr(ShimTile(0).chan(DmaDir::mm2s, 0).queue, 3),
        "npu_push_bd writes the BD id to the queue");
  CHECK(at([](Rt &rt) { rt.npu_push_bd(A_0, 3, false, 7); }).writes ==
            wr(ShimTile(0).chan(DmaDir::mm2s, 0).queue, 3 | 7u << 16),
        "npu_push_bd: repeat_count in bits 27:16 of the queue word");
  CHECK(at([](Rt &rt) {
          rt.npu_dma_memcpy_nd({.metadata = A_0, .bd_id = 3, .mem = Arg{0, 4}, .sizes = {5, 1, 1, 1, 8},
                                .strides = {64, 0, 0, 0, 1}});
        }).writes == wr(ShimTile(0).chan(DmaDir::mm2s, 0).queue, 3),
        "npu_dma_memcpy_nd: the iteration size does not change the repeat count");
  CHECK(at([](Rt &rt) {
          rt.npu_dma_memcpy_nd({.metadata = A_0, .bd_id = 3, .mem = Arg{0, 4}, .sizes = {1, 1, 1, 1, 8},
                                .strides = {0, 0, 0, 0, 1}, .repeat_count = 4});
        }).writes == wr(ShimTile(0).chan(DmaDir::mm2s, 0).queue, 3 | 4u << 16),
        "npu_dma_memcpy_nd: repeat_count 4 in the queue word");
  throws<std::invalid_argument>("repeat_count without push", [&] {
    at([](Rt &rt) { rt.npu_dma_memcpy_nd({.metadata = A_0, .bd_id = 3, .mem = Arg{0, 4}, .repeat_count = 1, .push = false}); });
  }, "need push");
  throws<std::invalid_argument>("repeat_count 4096", [&] { at([](Rt &rt) { rt.npu_push_bd(A_0, 3, false, 4096); }); },
                                "more than 4095");
  // npu_uc_bundle: the ops in one Bundle, in order.
  {
    cert::Writers w("t");
    Rt rt(w, m);
    const uint32_t queue = ShimTile(0).chan(DmaDir::mm2s, 0).queue;
    rt.npu_uc_bundle({cert::Read32{0, 0x00600404u}, cert::MaskWrite32{0x00600800u, 0xffu, 1},
                      cert::Write32D{0x00600808u, 0}, cert::Write32{queue, 3}});
    const cert::ProgramSet set = w.finish();
    const auto &jobs = set.uc[0].jobs;
    CHECK(jobs.size() == 1 && jobs[0].bundles.size() == 1 && jobs[0].bundles[0].ops.size() == 4,
          "uc_bundle: one Bundle of 4 ops");
    const auto &ops = jobs[0].bundles[0].ops;
    const auto *r = std::get_if<cert::Read32>(&ops[0]);
    const auto *mw = std::get_if<cert::MaskWrite32>(&ops[1]);
    const auto *d = std::get_if<cert::Write32D>(&ops[2]);
    const auto *p = std::get_if<cert::Write32>(&ops[3]);
    CHECK(r && r->reg == 0 && r->addr == 0x00600404u, "uc_bundle: READ_32 $r0 first");
    CHECK(mw && mw->addr == 0x00600800u && mw->mask == 0xffu && mw->value == 1, "uc_bundle: MASK_WRITE_32 second");
    CHECK(d && d->reg == 0 && d->addr == 0x00600808u, "uc_bundle: WRITE_32_D $r0 third");
    CHECK(p && p->addr == queue && p->value == 3, "uc_bundle: WRITE_32 last");
  }
  // actions::rtp_write_bd_address: BD word 1 -> rtp[index], BD word 0 -> rtp[index + 1], one Bundle.
  {
    cert::Writers w("t");
    Rt rt(w, m);
    const uint32_t bd = ShimTile(0).bd_addr(DmaDir::mm2s, 0, 3);
    actions::rtp_write_bd_address(rt, "rtp", 1, A_0, 3);
    const cert::ProgramSet set = w.finish();
    const auto &jobs = set.uc[0].jobs;
    CHECK(jobs.size() == 1 && jobs[0].bundles.size() == 1 && jobs[0].bundles[0].ops.size() == 4,
          "rtp_write_bd_address: one Bundle of 4 ops");
    const auto &ops = jobs[0].bundles[0].ops;
    const auto *r0 = std::get_if<cert::Read32>(&ops[0]);
    const auto *r1 = std::get_if<cert::Read32>(&ops[1]);
    const auto *d0 = std::get_if<cert::Write32D>(&ops[2]);
    const auto *d1 = std::get_if<cert::Write32D>(&ops[3]);
    CHECK(r0 && r0->reg == 0 && r0->addr == bd + 4 && r1 && r1->reg == 1 && r1->addr == bd,
          "rtp_write_bd_address: $r0 = BD word 1 (low), $r1 = BD word 0 (high)");
    CHECK(d0 && d0->reg == 0 && d0->addr == 0x00600404u && d1 && d1->reg == 1 && d1->addr == 0x00600408u,
          "rtp_write_bd_address: rtp[1] = low, rtp[2] = high");
    throws<std::out_of_range>("rtp_write_bd_address past the buffer",
                              [&] { at([](Rt &rt) { actions::rtp_write_bd_address(rt, "rtp", 15, A_0, 3); }); }, "");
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
