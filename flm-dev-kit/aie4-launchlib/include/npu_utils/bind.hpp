//===- bind.hpp - a buffer of the call and a byte offset into it -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The engine keeps many tensors in one BO (an arena); a sequence names a
// tensor as (buffer of the call, byte offset): buffer 0 is the first BO the
// runlist call passes. A shim transfer names its element type (Dtype): its
// offset, sizes and strides count elements of that type. The launch library
// changes them to the 32-bit words of the BD; it stops a transfer that is not
// whole words.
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

/// The element type of a shim transfer: Dtype::bf16 etc. Only its size has
/// an effect. (Not a namespace `dtype`: the FLM engine has a global typedef
/// of that name.)
struct Dtype {
  uint32_t bytes;
  static const Dtype bf16, f32, i32, u8, word;
};
inline constexpr Dtype Dtype::bf16{2};
inline constexpr Dtype Dtype::f32{4};
inline constexpr Dtype Dtype::i32{4};
inline constexpr Dtype Dtype::u8{1};
inline constexpr Dtype Dtype::word{4}; ///< a 32-bit word of any type

/// The element index in `buffer` of byte `bytes` further on.
inline uint32_t element_at(const Bind &buffer, Dtype type, size_t bytes = 0) {
  const size_t at_byte = buffer.byte_offset + bytes;
  if (at_byte % type.bytes)
    throw std::invalid_argument("Bind: offset is not a whole element");
  return (uint32_t)(at_byte / type.bytes);
}

/// One shim transfer of `type` elements: [d0..d3] sizes / strides outer
/// first, from element `offset` of `buffer`. All counts are in elements.
inline void shim_copy(npu_utils::npu_sequence &seq, npu_utils::shim_channel channel, uint32_t bd, Dtype type,
                      const Bind &buffer, uint32_t offset, std::array<uint32_t, 4> sizes,
                      std::array<uint32_t, 4> strides, bool token = false) {
  seq.npu_dma_memcpy_nd({.metadata = channel, .bd_id = bd, .mem = npu_utils::buffer_arg{buffer.arg, type.bytes},
                         .offsets = {0, 0, 0, element_at(buffer, type) + offset}, .sizes = sizes,
                         .strides = strides, .issue_token = token});
}

/// A linear transfer of `count` `type` elements from element `offset` of
/// `buffer`.
inline void shim_linear(npu_utils::npu_sequence &seq, npu_utils::shim_channel channel, uint32_t bd, Dtype type,
                        const Bind &buffer, uint32_t offset, uint32_t count, bool token = false) {
  shim_copy(seq, channel, bd, type, buffer, offset, {1, 1, 1, count}, {0, 0, 0, 1}, token);
}

/// The word forms of shim_copy and shim_linear (Dtype::word).
inline void shim_copy(npu_utils::npu_sequence &seq, npu_utils::shim_channel channel, uint32_t bd, const Bind &buffer,
                      uint32_t offset, std::array<uint32_t, 4> sizes, std::array<uint32_t, 4> strides,
                      bool token = false) {
  shim_copy(seq, channel, bd, Dtype::word, buffer, offset, sizes, strides, token);
}

inline void shim_linear(npu_utils::npu_sequence &seq, npu_utils::shim_channel channel, uint32_t bd, const Bind &buffer,
                        uint32_t offset, uint32_t words, bool token = false) {
  shim_copy(seq, channel, bd, Dtype::word, buffer, offset, {1, 1, 1, words}, {0, 0, 0, 1}, token);
}
