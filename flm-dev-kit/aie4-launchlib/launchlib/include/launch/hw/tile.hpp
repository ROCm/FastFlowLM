//===- tile.hpp - the tiles of the AIE array --------------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// PURPOSE
//   The tiles of the array: where a tile is in the design (its logical
//   position), which part of the address space it owns, and the array address
//   of the registers that only one kind of tile has (the DMA channels of a shim
//   tile, the PM of a core tile, ...). This is the one file that converts rows
//   and addresses. The numbers are in hw_gen.hpp (made by tools/gen_hw.py); the
//   lookups by offset are in regs.hpp.
//
// GLOSSARY
//   logical position  (col, row) of a tile in the design (MLIR, Python). The
//                     column is the same in a design and in an address.
//   logical row       Row 0 is the shim tile, row 1 the mem tile, row 2 and up
//                     are core tiles.
//   array address     32 bits: the column field, the address row field, and the
//                     offset.
//   address row       The value of the address row field of an array address.
//   window            The address rows that one tile owns, with the same column.
//                     A mem tile owns several address rows (5 for npu9: 5 MiB,
//                     its data memory is at offset 0x100000). Every other tile
//                     owns 1 (1 MiB).
//   offset            Byte offset from the first byte of the window of a tile.
//   kind              shim, mem or core.
//
// DESIGN
//   Tile            A logical position: two integers (8 bytes). A value: it is
//                   copied, compared, sorted and used as a map key. It does all
//                   the arithmetic on rows and addresses, and the same code does
//                   it for every kind.
//   ShimTile, MemTile, CoreTile
//                   A Tile of one kind: the functions that no other kind has.
//                   They add no data. A call that does not fit a kind (the PM of
//                   a mem tile) is not declared, so it does not compile.
//   locate          (regs.hpp) The one function that goes from an address to a
//                   place. It gives a kind, a row, an offset and the register
//                   class, and makes no Tile, for the callers that have only an
//                   address. Tile uses it for offset_of().
//
//   The rows of a column, as aiecc (AIE4TargetModel). M is hw::kMemRows, N is
//   hw::kMemAddressRows (1 and 5 for npu9):
//
//     logical row     address rows        owner
//     0               0                   the shim tile
//     1 to M          N per tile, from 1  the mem tiles
//     M + 1 and up    1 per tile          the core tiles (hw::kCoreRows)
//
//   A Tile is in the array of the device: column 0..hw::kCols-1, row 0..kLastRow.
//   locate() decodes any address, also past the array (it makes no Tile).
//
//   Tile has no virtual function and no pointer.
//
//   What is NOT here: which control packet channel and which packet id serve a
//   tile. That is the plan of the control routes, not a fact of the array. See
//   the `route` lines of the manifest (formats/package.hpp, Package::route_from).
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/hw/regs.hpp"

#include <compare>
#include <cstdint>
#include <format>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>

namespace launch {

class ShimTile;
class MemTile;
class CoreTile;

//===----------------------------------------------------------------------===//
// Tile
//===----------------------------------------------------------------------===//

class Tile {
public:
  /// The last logical row of a column (the shim tile, the mem tiles, then the
  /// core tiles). The columns are hw::kCols.
  static constexpr int kLastRow = hw::kMemRows + hw::kCoreRows;

  /// The tile at the logical position (`col`, `row`). Throws for a column or a
  /// row that is not in the array.
  Tile(int col, int row) : col_(col), row_(row) { check_position(); }

  int col() const { return col_; }
  int row() const { return row_; } ///< the logical row
  Kind kind() const { return detail::kind_of(row_); }

  /// The size of the window, in bytes: 1 MiB, or 5 MiB for a mem tile.
  uint32_t window_bytes() const {
    return (uint32_t)(kind() == Kind::mem ? hw::kMemAddressRows : 1) << hw::kAddressRowShift;
  }
  /// The array address of offset 0.
  uint32_t base() const { return detail::address_of(col_, row_); }

  /// The array addresses of the offsets `offs` of this tile (a view: no copy).
  auto addrs(std::span<const uint32_t> offs) const {
    return offs | std::views::transform([b = base()](uint32_t o) { return b + o; });
  }
  /// The routing registers of the stream switch (hw::info(kind).sw), sorted.
  auto switch_regs() const { return addrs(hw::info(kind()).sw); }
  /// The control register of each DMA channel (hw::info(kind).dma_ctrl), sorted.
  auto dma_ctrl_regs() const { return addrs(hw::info(kind()).dma_ctrl); }

  /// The array address of the byte `offset` of the window (the inverse of
  /// `offset_of`). Throws if the offset is outside the window.
  uint32_t addr(uint32_t offset) const {
    if (offset >= window_bytes())
      throw std::out_of_range(
          std::format("{}: offset {:#x} is outside its address space of {:#x} bytes", describe(), offset, window_bytes()));
    return base() + offset;
  }

  /// The offset of the array address `a` in the window (the inverse of `addr`).
  /// Throws if `a` is not in the window.
  uint32_t offset_of(uint32_t a) const {
    const Located at = locate(a);
    if (at.col != col_ || at.row != row_)
      throw std::out_of_range(std::format("address {:#x} is not in the {}", a, describe()));
    return at.offset;
  }

  std::string describe() const {
    return std::format("{} tile (column {}, row {})", kind_name(kind()), col_, row_);
  }

  /// The tile as its typed view, or nothing if it is of another kind.
  inline std::optional<ShimTile> as_shim() const;
  inline std::optional<MemTile> as_mem() const;
  inline std::optional<CoreTile> as_core() const;

  /// Sorted by column, then by logical row.
  auto operator<=>(const Tile &) const = default;

protected:
  /// The tile of a typed view: also throws if the row is not of `expected`.
  Tile(Kind expected, int col, int row) : Tile(col, row) {
    if (kind() != expected)
      throw std::invalid_argument(std::format("{} tile: logical row {} does not fit the kind", kind_name(expected), row));
  }

  /// The array address of register `id` of the numbered list `regs` of this tile.
  /// Throws if the list has no `id`; `what` names the list in the message.
  uint32_t reg_addr(std::span<const hw::RegArray> regs, uint32_t id, const std::string &what) const {
    for (const hw::RegArray &a : regs)
      if (id >= a.first && id - a.first < a.count)
        return addr(a.base + (id - a.first) * a.stride);
    // the arrays are in order: the last one ends the list
    throw std::out_of_range(regs.empty() ? std::format("{}: there is no {}", describe(), what)
                                         : std::format("{}: {} {} does not exist (0..{})", describe(), what, id,
                                                       regs.back().first + regs.back().count - 1));
  }

  /// The array address of lock `id` (hw::info(kind).locks). The kinds whose locks
  /// the library writes make it public.
  uint32_t lock_addr(unsigned id) const { return reg_addr(hw::info(kind()).locks, id, "lock"); }

private:
  void check_position() const {
    if (col_ < 0 || col_ >= hw::kCols)
      throw std::invalid_argument(std::format("tile: column {} is not in 0..{}", col_, hw::kCols - 1));
    if (row_ < 0 || row_ > kLastRow)
      throw std::invalid_argument(std::format("tile: logical row {} is outside the array", row_));
  }

  int col_, row_;
};

static_assert(hw::kColShift + hw::kColBits <= 32 && hw::kAddressRowShift + hw::kAddressRowBits <= hw::kColShift,
              "the column field and the address row field must be inside 32 bits and not overlap");
static_assert(hw::kCols <= 1 << hw::kColBits && detail::address_row(Tile::kLastRow) < 1 << hw::kAddressRowBits,
              "the array must fit the address fields");

//===----------------------------------------------------------------------===//
// ShimTile: the DMA channels (hw::kShimChans: control register, queue, BDs, token actor)
//===----------------------------------------------------------------------===//

class ShimTile : public Tile {
public:
  /// There is one shim tile in a column.
  explicit ShimTile(int col) : Tile(Kind::shim, col, 0) {}

  /// The control register and the task queue of one DMA channel (array addresses).
  struct Chan {
    uint32_t ctrl, queue;
  };

  /// Controller_ID[4:0] (bits 12:8 of a channel control register): the stream packet id of the
  /// task-complete token. Controller_ID[7:5] go to other token bits (Table 3-22, p.113); the mask
  /// keeps them, as mlir-aie AIEDmaToNpu.cpp does (mask 0x1F00).
  static constexpr uint32_t kTokenMask = 0x1f00;

  /// Channel `channel` of direction `dir`. Throws if the shim has no such channel.
  Chan chan(DmaDir dir, int channel) const {
    const hw::ShimChan &c = find(dir, channel);
    return {base() + c.ctrl, base() + c.queue};
  }

  /// BD `id` of channel `channel` of direction `dir`. The MM2S and S2MM channels
  /// share their BDs; each control channel and the trace channel has its own.
  uint32_t bd_addr(DmaDir dir, int channel, uint32_t id) const {
    return reg_addr(find(dir, channel).bds, id, std::format("{} {} BD", hw::kDmaDirName[(int)dir], channel));
  }

  /// The actor of the task-complete token of a channel (the source of each actor
  /// is in tools/device_npu9.py).
  static constexpr uint32_t actor(DmaDir dir, int channel) {
    const hw::ShimChan &c = find(dir, channel);
    if (c.actor < 0)
      throw std::runtime_error(std::format("shim {} {} has no token actor", hw::kDmaDirName[(int)dir], channel));
    return (uint32_t)c.actor;
  }

  /// The tile operand of WAIT_TCTS: the source tile of the token, (column << 5) | row.
  /// A token has Source Row in bits 20:16 and Source Column in bits 27:21 (AIE4 arch spec
  /// v1.6, §3.4.5.2, Table 3-22, p.113); the firmware takes bits 27:16 (mlir-aie
  /// AIENpuToCert.cpp, NpuSyncToCertWaitTCTS). A shim is row 0, so only the column remains.
  uint32_t wait_tile() const { return detail::wait_tile(col(), row()); }

  /// The value for `kTokenMask`.
  ///
  /// `packet_id` = the packet id of the route  shim Control32 -> Controller32 (the uC),
  /// i.e. `aie.packet_flow(packet_id)` from Control32 of this shim in the design.
  /// A task-complete token leaves the shim on Control32 and reaches the uC only if it
  /// carries that id (§8.4.1, p.398: Controller32 is the uC input for task-complete tokens).
  ///
  /// How: the token's packet id is Controller_ID[4:0] of the channel's control register
  /// (bits 12:8; token bits 4:0, §3.4.5.2, Table 3-22, p.113).
  ///
  /// WAIT_TCTS does not look at the id (it matches `wait_tile` and `actor`). A wrong id gives
  /// no error: the token is dropped and the wait hangs.
  ///
  /// Source of the id: the route from Control32:0 of the shim to its Controller32 (the uC)
  /// (`route` line of the manifest); `Package::route_from` finds it.
  static constexpr uint32_t token_field(int packet_id) { return (uint32_t)packet_id << 8; }

private:
  static constexpr const hw::ShimChan &find(DmaDir dir, int channel) {
    for (const hw::ShimChan &c : hw::kShimChans)
      if (c.dir == dir && c.n == channel)
        return c;
    throw std::runtime_error(std::format("shim DMA channel {} {} does not exist", hw::kDmaDirName[(int)dir], channel));
  }
};

static_assert((ShimTile::kTokenMask & ~hw::kDmaCtrlControllerId) == 0,
              "ShimTile::kTokenMask must be inside the Controller_ID field of a DMA control register");

//===----------------------------------------------------------------------===//
// MemTile: the locks
//===----------------------------------------------------------------------===//

class MemTile : public Tile {
public:
  /// There is one mem tile in a column (logical row 1).
  explicit MemTile(int col) : Tile(Kind::mem, col, 1) {}

  using Tile::lock_addr;
};

static_assert(hw::kMemRows == 1, "MemTile(col): a column must have one mem tile");

//===----------------------------------------------------------------------===//
// CoreTile: the core registers, the PM, the locks
//===----------------------------------------------------------------------===//

class CoreTile : public Tile {
public:
  /// `row` is the logical row (2 and up).
  CoreTile(int col, int row) : Tile(Kind::core, col, row) {}

  static constexpr uint32_t kPmOffset = hw::info(Kind::core).pm.base; ///< offset of the PM in the window

  uint32_t core_control() const { return base() + hw::kCoreControl; }
  uint32_t core_pc() const { return base() + hw::kCorePc; }
  uint32_t core_processor_bus() const { return base() + hw::kCoreProcessorBus; }

  /// Byte `offset` of the PM. The DM is at offset 0: use `addr`.
  uint32_t pm_addr(uint32_t offset) const { return addr(kPmOffset + offset); }

  using Tile::lock_addr;
};

static_assert(hw::info(Kind::core).dm.base == 0, "CoreTile: the DM is at offset 0 (addr gives a DM address)");

//===----------------------------------------------------------------------===//
// The kinds add functions, not data, so a copy of a kind into a Tile loses
// nothing. A kind that adds a member must not derive from Tile.
//===----------------------------------------------------------------------===//

static_assert(sizeof(Tile) == 2 * sizeof(int), "a Tile is a column and a row");
static_assert(sizeof(ShimTile) == sizeof(Tile) && sizeof(MemTile) == sizeof(Tile) && sizeof(CoreTile) == sizeof(Tile),
              "a typed view must not add data: a copy into Tile would lose it");

inline std::optional<ShimTile> Tile::as_shim() const {
  return kind() == Kind::shim ? std::optional<ShimTile>(ShimTile(col_)) : std::nullopt;
}
inline std::optional<MemTile> Tile::as_mem() const {
  return kind() == Kind::mem ? std::optional<MemTile>(MemTile(col_)) : std::nullopt;
}
inline std::optional<CoreTile> Tile::as_core() const {
  return kind() == Kind::core ? std::optional<CoreTile>(CoreTile(col_, row_)) : std::nullopt;
}

} // namespace launch
