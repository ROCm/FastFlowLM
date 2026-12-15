// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Test of tile.hpp (the tiles of the array and their address space).
//
// The numbers of npu9 are written here again (not taken from the table), so that a wrong number
// in the table does not hide behind the same number in the test.
//
//   1. addresses    the address of each tile and its round trip through locate
//   2. aspects      locks, core registers, PM, shim channels, BDs and token actors
//   3. order        Tile sorts by (column, logical row); CoreTile as a map key
//   4. errors       a tile, offset, lock, channel or BD that does not exist stops
//   5. views        a view converts to Tile and back without loss (as_shim, as_mem, as_core)
//   6. the array    the counts of the array; locate().cls against hw::kRanges

#include "launch/hw/regs.hpp"
#include "launch/hw/tile.hpp"
#include "check.hpp"

#include <algorithm>
#include <map>

using namespace launch;

constexpr int kCols = 3, kLastRow = 5;
// An address: column in bits 31:25, address row in bits 24:20. Core logical row r is address row r + 4;
// the mem tile (logical row 1) has address rows 1 to 5.
static uint32_t at(int col, int arow, uint32_t off) { return (uint32_t)col << 25 | (uint32_t)arow << 20 | off; }
static int arow_of(int row) { return row <= 1 ? row : row + 4; }

static const uint32_t kOffsets[] = {0, 4, 0x3000, 0x7fffc, 0x80000, 0x95540, 0xAE0F0, 0xFFFFC};

int main() {
  // 1. Addresses: base, addr and locate for every tile; locate of every address row.
  for (int col = 0; col < kCols; ++col)
    for (int row = 0; row <= kLastRow; ++row) {
      const Tile t(col, row);
      CHECK(t.col() == col && t.row() == row, "Tile(%d, %d) keeps its coordinates", col, row);
      CHECK(t.kind() == (row == 0 ? Kind::shim : row == 1 ? Kind::mem : Kind::core), "kind of (%d, %d)", col, row);
      CHECK(t.base() == at(col, arow_of(row), 0), "base of (%d, %d)", col, row);
      CHECK(t.window_bytes() == (row == 1 ? 5u << 20 : 1u << 20), "window of (%d, %d)", col, row);
      for (uint32_t off : kOffsets) {
        const uint32_t a = t.addr(off);
        const Located l = locate(a);
        CHECK(a == t.base() + off && l.col == col && l.row == row && l.kind == t.kind() && l.offset == off &&
                  t.offset_of(a) == off,
              "round trip of (%d, %d) offset %x", col, row, off);
      }
    }
  for (int arow = 0; arow <= 9; ++arow) {
    const Located l = locate(at(1, arow, 0x40));
    CHECK(l.col == 1 && l.row == (arow <= 5 ? std::min(arow, 1) : arow - 4) &&
              l.offset == (arow >= 1 && arow <= 5 ? (uint32_t)(arow - 1) << 20 : 0) + 0x40,
          "locate of address row %d", arow);
  }
  CHECK(MemTile(2).addr(0x4FFFFC) == at(2, 5, 0xFFFFC), "mem tile, last word");

  // 2. Aspects.
  for (int col = 0; col < kCols; ++col) {
    const MemTile mem(col);
    CHECK(mem.lock_addr(0) == at(col, 1, 0x10000) && mem.lock_addr(31) == at(col, 1, 0x101F0) &&
              mem.lock_addr(32) == at(col, 1, 0x50000) && mem.lock_addr(63) == at(col, 1, 0x501F0),
          "mem locks of column %d", col);
    for (int row = 2; row <= kLastRow; ++row) {
      const CoreTile core(col, row);
      const int ar = row + 4;
      CHECK(core.lock_addr(0) == at(col, ar, 0xAE000) && core.lock_addr(15) == at(col, ar, 0xAE0F0), "core locks");
      CHECK(core.core_control() == at(col, ar, 0xA3000) && core.core_pc() == at(col, ar, 0x95540) &&
                core.core_processor_bus() == at(col, ar, 0xA3060),
            "core registers of (%d, %d)", col, row);
      CHECK(core.pm_addr(0x40) == at(col, ar, 0x80040), "PM address");
    }
    for (int row = 0; row <= kLastRow; ++row) {
      const Tile t(col, row);
      const hw::KindInfo &ki = hw::info(t.kind());
      CHECK(std::ranges::distance(t.switch_regs()) == (long)ki.sw.size() &&
                std::ranges::distance(t.dma_ctrl_regs()) == (long)ki.dma_ctrl.size() &&
                *t.switch_regs().begin() == t.base() + ki.sw[0] &&
                *t.dma_ctrl_regs().begin() == t.base() + ki.dma_ctrl[0],
            "switch and DMA control registers of (%d, %d)", col, row);
    }

    const ShimTile shim(col);
    const uint32_t sb = at(col, 0, 0);
    CHECK(shim.wait_tile() == (uint32_t)col << 5, "WAIT_TCTS tile of column %d", col);
    const auto chan = [&](DmaDir d, int ch, uint32_t ctrl) {
      return shim.chan(d, ch).ctrl == sb + ctrl && shim.chan(d, ch).queue == sb + ctrl + 4;
    };
    CHECK(chan(DmaDir::s2mm, 0, 0x18540) && chan(DmaDir::s2mm, 1, 0x58540) && chan(DmaDir::mm2s, 0, 0x18550) &&
              chan(DmaDir::mm2s, 1, 0x18558) && chan(DmaDir::mm2s, 2, 0x58550) && chan(DmaDir::mm2s, 3, 0x58558) &&
              chan(DmaDir::trace_s2mm, 0, 0x18548),
          "shim channels");
    CHECK(shim.chan(DmaDir::control_mm2s, 0).queue == sb + 0x18564 &&
              shim.chan(DmaDir::control_mm2s, 1).queue == sb + 0x58564,
          "control queues");
    CHECK(shim.bd_addr(DmaDir::mm2s, 0, 0) == sb + 0x18000 && shim.bd_addr(DmaDir::s2mm, 1, 15) == sb + 0x182D0 &&
              shim.bd_addr(DmaDir::mm2s, 0, 16) == sb + 0x58000 && shim.bd_addr(DmaDir::mm2s, 0, 31) == sb + 0x582D0,
          "shim BDs");
    CHECK(shim.bd_addr(DmaDir::control_mm2s, 0, 7) == sb + 0x18300 + 7 * 0x30 &&
              shim.bd_addr(DmaDir::control_mm2s, 1, 0) == sb + 0x58300,
          "control BDs");
    // The trace channel has 4 BDs (registers.tsv: DMA_Trace_S2MM_BD0..3).
    CHECK(shim.bd_addr(DmaDir::trace_s2mm, 0, 3) == sb + 0x18480 + 3 * 0x30, "trace BD 3");
  }
  // Token actors: S2MM 0, 2; MM2S 6..9; trace 1 (the barrier of the launch); control 16, 17 (SPEC Table 3-23).
  CHECK(ShimTile::actor(DmaDir::s2mm, 0) == 0 && ShimTile::actor(DmaDir::s2mm, 1) == 2 &&
            ShimTile::actor(DmaDir::mm2s, 0) == 6 && ShimTile::actor(DmaDir::mm2s, 3) == 9 &&
            ShimTile::actor(DmaDir::trace_s2mm, 0) == 1 && ShimTile::actor(DmaDir::control_mm2s, 0) == 16 &&
            ShimTile::actor(DmaDir::control_mm2s, 1) == 17,
        "token actors");
  // The token packet id (from the manifest) goes to bits 12:8; ids 0 to 31 fit the mask.
  CHECK(ShimTile::token_field(5) == 5u << 8 && (ShimTile::token_field(31) & ~ShimTile::kTokenMask) == 0 &&
            (ShimTile::token_field(32) & ~ShimTile::kTokenMask) != 0,
        "token field");

  // 3. Order and keys: by (column, logical row).
  std::vector<Tile> tiles;
  for (int col : {2, 0, 1})
    for (int row : {5, 0, 3, 1, 2, 4})
      tiles.push_back(Tile(col, row));
  std::sort(tiles.begin(), tiles.end());
  CHECK(std::is_sorted(tiles.begin(), tiles.end(),
                       [](const Tile &a, const Tile &b) { return std::pair(a.col(), a.row()) < std::pair(b.col(), b.row()); }) &&
            tiles.front() == Tile(0, 0) && tiles.back() == Tile(2, 5),
        "Tile sorts like (column, logical row)");
  CHECK(CoreTile(0, 5) < CoreTile(1, 2) && CoreTile(1, 2) != CoreTile(1, 3), "CoreTile compares");
  std::map<CoreTile, int> by_tile;
  by_tile[CoreTile(0, 3)] = 3, by_tile[CoreTile(0, 2)] = 2, by_tile[CoreTile(0, 3)] = 33;
  CHECK(by_tile.size() == 2 && by_tile.begin()->first.row() == 2 && by_tile.at(CoreTile(0, 3)) == 33, "CoreTile as a map key");

  // 4. Errors.
  throws<std::invalid_argument>("column 3", [] { ShimTile(3); }, "column 3 is not in 0..2");
  throws<std::invalid_argument>("column -1", [] { MemTile(-1); }, "column -1");
  throws<std::invalid_argument>("Tile column 128", [] { Tile(128, 2); }, "column 128");
  throws<std::invalid_argument>("core row 1", [] { CoreTile(0, 1); }, "logical row 1");
  throws<std::invalid_argument>("core row 6", [] { CoreTile(0, 6); }, "outside the array");
  throws<std::invalid_argument>("Tile row -1", [] { Tile(0, -1); }, "logical row -1");
  throws<std::invalid_argument>("Tile row 6", [] { Tile(0, 6); }, "logical row 6");
  throws<std::out_of_range>("shim offset past its space", [] { ShimTile(0).addr(1u << 20); }, "outside its address space");
  throws<std::out_of_range>("mem offset past 5 MiB", [] { MemTile(0).addr(5u << 20); }, "outside");
  throws<std::out_of_range>("PM past the tile", [] { CoreTile(0, 2).pm_addr(1u << 20); }, "outside");
  throws<std::out_of_range>("mem lock 64", [] { MemTile(0).lock_addr(64); }, "lock 64 does not exist");
  throws<std::out_of_range>("core lock 16", [] { CoreTile(0, 2).lock_addr(16); }, "lock 16 does not exist");
  throws<std::out_of_range>("address of another tile", [] { CoreTile(0, 2).offset_of(CoreTile(0, 3).base()); },
                            "address 0x700000 is not in the core tile");
  throws<std::out_of_range>("address of another column", [] { MemTile(0).offset_of(MemTile(1).base()); }, "not in the mem tile");
  throws<std::runtime_error>("MM2S 4", [] { ShimTile(0).chan(DmaDir::mm2s, 4); }, "does not exist");
  throws<std::runtime_error>("S2MM 2", [] { ShimTile(0).chan(DmaDir::s2mm, 2); }, "does not exist");
  throws<std::runtime_error>("control channel 2", [] { ShimTile(0).chan(DmaDir::control_mm2s, 2); }, "ControlMM2S 2 does not exist");
  throws<std::runtime_error>("trace channel 1", [] { ShimTile(0).chan(DmaDir::trace_s2mm, 1); }, "TraceS2MM 1 does not exist");
  throws<std::out_of_range>("control BD 8", [] { ShimTile(0).bd_addr(DmaDir::control_mm2s, 0, 8); }, "ControlMM2S 0 BD 8 does not exist (0..7)");
  throws<std::out_of_range>("trace BD 4", [] { ShimTile(0).bd_addr(DmaDir::trace_s2mm, 0, 4); }, "does not exist (0..3)");
  throws<std::out_of_range>("data BD 32", [] { ShimTile(0).bd_addr(DmaDir::mm2s, 0, 32); }, "does not exist (0..31)");
  throws<std::runtime_error>("actor MM2S 4", [] { ShimTile::actor(DmaDir::mm2s, 4); }, "MM2S 4 does not exist");
  CHECK(Tile(2, 5).describe() == "core tile (column 2, row 5)" && Tile(0, 1).describe() == "mem tile (column 0, row 1)",
        "describe");

  // 5. The views.
  {
    const Tile shim = ShimTile(2), mem = MemTile(2), core = CoreTile(2, 4);
    CHECK(shim.as_shim() && !shim.as_mem() && !shim.as_core(), "a shim tile is only a shim tile");
    CHECK(!mem.as_shim() && mem.as_mem() && !mem.as_core(), "a mem tile is only a mem tile");
    CHECK(!core.as_shim() && !core.as_mem() && core.as_core(), "a core tile is only a core tile");
    CHECK(*shim.as_shim() == ShimTile(2) && *mem.as_mem() == MemTile(2) && *core.as_core() == CoreTile(2, 4),
          "as_* gives back the tile that was put in");
    CHECK(core == CoreTile(2, 4) && core != CoreTile(2, 5) && Tile(MemTile(0)) != Tile(ShimTile(0)), "a Tile equals its view");
  }

  // 6. The array.
  CHECK(hw::kCols == kCols && Tile::kLastRow == kLastRow && hw::kMemRows == 1 && hw::kCoreRows == 4 &&
            hw::kMemAddressRows == 5 && hw::kColShift == 25 && hw::kAddressRowShift == 20,
        "the counts of the array");
  CHECK(sizeof(Tile) == 8, "a Tile is two ints");
  // locate().cls: for the ends of every range of the table, on one tile of its kind, and for offsets that
  // step through the window, the class is the one of the first range that has the kind and the offset.
  for (const Tile &t : {Tile(ShimTile(1)), Tile(MemTile(1)), Tile(CoreTile(1, 2)), Tile(CoreTile(2, kLastRow))}) {
    for (const hw::Range &r : hw::kRanges)
      if (r.kind == t.kind())
        CHECK(locate(t.addr(r.lo)).cls == r.cls && locate(t.addr(r.hi)).cls == r.cls,
              "locate().cls at the ends of a range of the %s, offsets %x to %x", kind_name(t.kind()), r.lo, r.hi);
    for (uint32_t off = 0; off < t.window_bytes(); off += 0x3004) {
      std::optional<hw::Cls> want;
      for (const hw::Range &r : hw::kRanges)
        if (r.kind == t.kind() && off >= r.lo && off <= r.hi) {
          want = r.cls;
          break;
        }
      CHECK(locate(t.addr(off)).cls == want, "locate().cls of offset %x of a %s", off, kind_name(t.kind()));
    }
  }

  return done("TEST_TILE");
}
