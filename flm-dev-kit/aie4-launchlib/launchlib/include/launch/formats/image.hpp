//===- formats/image.hpp - reader of an .img file ----------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// One of the three file formats of a package (see package.hpp). A pure
// parser: bytes in, structure out. It reads no file.
//
// The .img file has the PM and DM images of one core, linked at PM base 0 (b0)
// or 0x4000 (b1). tools/make_package.py reads the core ELF and writes it:
//   u32 'AIMG' (0x474D4941), u32 blocks, then for each block
//   u32 space (0 PM, 1 DM), u32 byte offset, u32 words, the words
// PM blocks first, each space in ascending order, no overlap. The tail of a
// segment inside a word and `.bss` are zero bytes (the writer did that).
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/hw/hw_gen.hpp"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <format>
#include <string>
#include <vector>

namespace launch {

inline constexpr uint32_t kImgMagic = 0x474D4941; // 'AIMG'
inline constexpr uint32_t kPmSize = hw::info(hw::Kind::core).pm.bytes;
inline constexpr uint32_t kDmSize = hw::info(hw::Kind::core).dm.bytes;
/// The PM base of a bank 1 program (b1.img): the second half of the PM.
inline constexpr uint32_t kBank1PmBase = kPmSize / 2;

/// One block of words in the PM or DM of a tile.
struct Image {
  bool pm = false;
  uint32_t offset = 0; ///< byte offset in the PM or DM
  std::vector<uint32_t> words;
};

/// The blocks of an .img file: PM first, then DM, each in ascending order and
/// without overlap. Throws std::runtime_error (the message has `name`).
inline std::vector<Image> parse_images(const std::vector<uint8_t> &bytes, const std::string &name) {
  const auto fail = [&](const std::string &m) { throw std::runtime_error(name + ": " + m); };
  size_t at = 0;
  const auto u32 = [&]() -> uint32_t {
    if (at + 4 > bytes.size())
      fail("cut file");
    uint32_t v;
    std::memcpy(&v, &bytes[at], 4);
    at += 4;
    return v;
  };
  if (u32() != kImgMagic)
    fail("not an image file (no 'AIMG')");
  const uint32_t n = u32();
  std::vector<Image> out;
  uint32_t end[2] = {0, 0}; // end of the last block of each space
  int last_space = 0;
  for (uint32_t b = 0; b < n; ++b) {
    const uint32_t space = u32(), offset = u32(), words = u32();
    const std::string where = std::format("block {}", b);
    if (space > 1)
      fail(std::format("{}: space {} is not 0 (PM) or 1 (DM)", where, space));
    if ((int)space < last_space)
      fail(where + ": PM blocks come before DM blocks");
    last_space = (int)space;
    if (offset % 4 || !words)
      fail(where + ": offset not a multiple of 4, or no words");
    const uint64_t size = space ? kDmSize : kPmSize;
    if ((uint64_t)offset + 4ull * words > size)
      fail(where + ": passes the end of the " + (space ? "DM" : "PM"));
    if (offset < end[space])
      fail(where + ": not in ascending order, or overlaps the block before");
    if (at + 4ull * words > bytes.size())
      fail("cut file");
    Image im;
    im.pm = space == 0;
    im.offset = offset;
    im.words.resize(words);
    std::memcpy(im.words.data(), &bytes[at], 4ull * words);
    at += 4ull * words;
    end[space] = offset + 4 * words;
    out.push_back(std::move(im));
  }
  if (at != bytes.size())
    fail("bytes after the last block");
  return out;
}

} // namespace launch
