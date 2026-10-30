//===- bind.hpp - a buffer of the call and a byte offset into it -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The engine keeps many tensors in one BO (an arena); a sequence names a
// tensor as (buffer of the call, byte offset): buffer 0 is the first BO the
// runlist call passes. Shim BDs count 32-bit words here.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/npu_sequence.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

struct Bind {
  unsigned arg = 0; // the call's buffer
  size_t byte_offset = 0;
  Bind at(size_t bytes) const { return {arg, byte_offset + bytes}; }
  /// The word offset of byte `bytes` further on, for a BD.
  uint32_t word(size_t bytes = 0) const {
    const size_t at_byte = byte_offset + bytes;
    if (at_byte % 4)
      throw std::invalid_argument("Bind: offset is not a whole word");
    return (uint32_t)(at_byte / 4);
  }
  npu_utils::buffer_arg mem() const { return npu_utils::buffer_arg{arg, 4}; }
};

/// One shim transfer of 32-bit words: [d0..d3] sizes / strides outer first,
/// from word offset `offset` of `buffer`.
inline void shim_copy(npu_utils::npu_sequence &seq, npu_utils::shim_channel channel, uint32_t bd, const Bind &buffer,
                      uint32_t offset, std::array<uint32_t, 4> sizes, std::array<uint32_t, 4> strides,
                      bool token = false) {
  seq.npu_dma_memcpy_nd({.metadata = channel, .bd_id = bd, .mem = buffer.mem(),
                         .offsets = {0, 0, 0, buffer.word() + offset}, .sizes = sizes, .strides = strides,
                         .issue_token = token});
}

/// A linear transfer of `words` words from word `offset` of `buffer`.
inline void shim_linear(npu_utils::npu_sequence &seq, npu_utils::shim_channel channel, uint32_t bd, const Bind &buffer,
                        uint32_t offset, uint32_t words, bool token = false) {
  shim_copy(seq, channel, bd, buffer, offset, {1, 1, 1, words}, {0, 0, 0, 1}, token);
}
