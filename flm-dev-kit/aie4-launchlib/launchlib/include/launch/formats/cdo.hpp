//===- formats/cdo.hpp - reader of an AIE CDO binary -------------*- C++ -*-===//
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
// File format (MEASURED on the init CDO of vadd, vmul and vminus):
//   header of 5 words (`4, 'CDO', version, ...`), then commands.
//   Command word: id in bits 15:0, length (words) in bits 23:16. A length of
//   0xFF means that the next word is the length.
//     0x108  write       [addr_hi, addr_lo, value]
//     0x107  mask write  [addr_hi, addr_lo, mask, value]
//     0x105  block write [addr_hi, addr_lo, data...]
//     0x111  marker      no effect
// Any other command stops the reader.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <format>
#include <string>
#include <vector>

namespace launch {

struct CdoWrite {
  enum Op { write, mask_write, block_write } op = write;
  uint32_t addr = 0;          ///< array address (the high word must be 0)
  uint32_t mask = 0xffffffffu; ///< mask_write only
  std::vector<uint32_t> data; ///< one word for write and mask_write
};

inline std::vector<CdoWrite> parse_cdo(const std::vector<uint8_t> &bytes,
                                       const std::string &name = "cdo") {
  if (bytes.size() % 4 || bytes.size() < 20)
    throw std::runtime_error(std::format("{}: not a CDO (size {})", name, bytes.size()));
  std::vector<uint32_t> w(bytes.size() / 4);
  std::memcpy(w.data(), bytes.data(), bytes.size());
  if (w[1] != 0x4f4443)
    throw std::runtime_error(name + ": no CDO signature");
  std::vector<CdoWrite> out;
  size_t i = 5;
  while (i < w.size()) {
    const uint32_t h = w[i];
    const uint32_t cmd = h & 0xffff;
    uint32_t len = (h >> 16) & 0xff;
    size_t hdr = 1;
    if (len == 0xff) {
      if (i + 1 >= w.size())
        throw std::runtime_error(name + ": cut command");
      len = w[i + 1];
      hdr = 2;
    }
    if (i + hdr + len > w.size())
      throw std::runtime_error(name + ": command passes the end");
    const uint32_t *p = &w[i + hdr];
    switch (cmd) {
    case 0x111:
      break;
    case 0x108:
    case 0x107:
    case 0x105: {
      const size_t fixed = cmd == 0x108 ? 3 : cmd == 0x107 ? 4 : 3;
      if (len < fixed || (cmd != 0x105 && len != fixed) || p[0] != 0)
        throw std::runtime_error(name + ": bad command " + std::to_string(cmd));
      CdoWrite c;
      c.addr = p[1];
      if (cmd == 0x108) {
        c.op = CdoWrite::write;
        c.data = {p[2]};
      } else if (cmd == 0x107) {
        c.op = CdoWrite::mask_write;
        c.mask = p[2];
        c.data = {p[3]};
      } else {
        c.op = CdoWrite::block_write;
        c.data.assign(p + 2, p + len);
      }
      out.push_back(std::move(c));
      break;
    }
    default:
      throw std::runtime_error(std::format("{}: unknown CDO command {}", name, cmd));
    }
    i += hdr + len;
  }
  return out;
}

} // namespace launch
