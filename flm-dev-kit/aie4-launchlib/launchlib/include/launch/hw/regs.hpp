//===- regs.hpp - the registers of a tile ------------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// Lookups in the tables of hw_gen.hpp. No Tile object: that is in tile.hpp,
// which includes this file.
//
//   locate     an array address -> column, logical row, kind, offset in the
//              window, and the class of the register (BD, lock, start queue,
//              ...) from hw::kRanges. A register that is not in the table has
//              no class: the library stops.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/hw/hw_gen.hpp"

#include <cstdint>
#include <iterator>
#include <optional>

namespace launch {

using hw::Cls;
using hw::DmaDir;
using hw::Kind;

/// A packet id has 5 bits (packet header, bits [31:27] of a control word, and
/// the packet id of a shim BD).
inline constexpr int kMaxPacketId = 31;

inline const char *kind_name(Kind k) { return hw::kKindName[(int)k]; }
inline const char *cls_name(Cls c) {
  return (size_t)c < std::size(hw::kClsName) ? hw::kClsName[(size_t)c] : "?";
}

// The rows of a column, as aiecc (AIETargetModel.h, AIE4TargetModel): logical row
// 0 is the shim tile, rows 1..kMemRows the mem tiles (kMemAddressRows address
// rows each), the rows after them core tiles (one address row each). Tile
// (tile.hpp) uses these too.
namespace detail {
constexpr Kind kind_of(int row) {
  return row == 0 ? Kind::shim : row <= hw::kMemRows ? Kind::mem : Kind::core;
}

/// The first address row of the window of the tile at logical row `row`.
constexpr int address_row(int row) {
  return row <= hw::kMemRows ? (row == 0 ? 0 : 1 + (row - 1) * hw::kMemAddressRows)
                             : row + hw::kMemRows * (hw::kMemAddressRows - 1);
}

/// The logical row of the tile whose window holds address row `ar`.
constexpr int row_of(int ar) {
  return ar <= hw::kMemRows * hw::kMemAddressRows ? (ar == 0 ? 0 : 1 + (ar - 1) / hw::kMemAddressRows)
                                                  : ar - hw::kMemRows * (hw::kMemAddressRows - 1);
}

/// The array address of the first byte of the window of the tile (col, row).
constexpr uint32_t address_of(int col, int row) {
  return ((uint32_t)col << hw::kColShift) | ((uint32_t)address_row(row) << hw::kAddressRowShift);
}

/// The tile operand of WAIT_TCTS: (column << 5) | row (see ShimTile::wait_tile).
constexpr uint32_t wait_tile(int col, int row) { return (uint32_t)col << 5 | (uint32_t)row; }

/// The array address of the first byte of the tile of the WAIT_TCTS operand `t` (the inverse of `wait_tile`).
constexpr uint32_t wait_tile_address(uint32_t t) { return address_of((int)(t >> 5), (int)(t & 0x1f)); }
} // namespace detail

/// What an array address points to: the tile, the offset in its window, and
/// the class of the register there (nothing if hw::kRanges has no range for it).
struct Located {
  int col;
  int row; ///< logical row
  Kind kind;
  uint32_t offset; ///< from the first byte of the window of the tile
  std::optional<Cls> cls;
};

/// Decode the array address `address`. This cannot fail and makes no Tile: as
/// in aiecc, the column or the row may be past the tiles of the device.
constexpr Located locate(uint32_t address) {
  const int col = (int)((address >> hw::kColShift) & ((1u << hw::kColBits) - 1));
  const int row = detail::row_of((int)((address >> hw::kAddressRowShift) & ((1u << hw::kAddressRowBits) - 1)));
  const Kind kind = detail::kind_of(row);
  const uint32_t offset = address - detail::address_of(col, row);
  std::optional<Cls> cls;
  for (const hw::Range &r : hw::kRanges)
    if (r.kind == kind && offset >= r.lo && offset <= r.hi) {
      cls = r.cls;
      break;
    }
  return Located{col, row, kind, offset, cls};
}

} // namespace launch
