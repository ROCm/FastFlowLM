//===- packets.hpp - control packets for the packets transport -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// A control packet writes up to 16 words into one tile (SPEC 3.4.6, Tables 3-26
// and 3-27). The packets of one tile are one stream. The shim control DMA sends
// the stream from the host buffer with one BD. The BD adds the routing header
// once, so the buffer has none.
//
//   packet = [control word][data word] ... (at most 16 data words)
//
//   control word  [31:27] stream id of the answer
//                 [26:25] operation: 0 write, 1 read, 2 write with response
//                 [24:21] data words - 1
//                 [20:0]  tile-local WORD address
//
// The last packet of a stream is a write with response. The tile answers it
// with one header word when it has applied all packets before it. The uC waits
// for the answers (the barrier). The routes are in iron/launch_routes.py.
// No packet id is in this file: a stream takes its two routes (the request
// route shim DMAControl -> tile TileControl, the answer route tile Control32 ->
// shim DMATrace) from the package (`route` lines of manifest.txt, read from the
// `aie.packet_flow` ops of the design by tools/make_package.py).
//
// Facts that were measured (ctrlpkt_experiments/): many packets with ONE header
// in one BD work; a header in front of each packet does not (only the first
// packet arrives). A write with response to an address that has no memory gets
// no answer and hangs the launch.
//
// CLASSES
//   put_block     Appends the packets of one block write to a word vector.
//   PacketStream  One stream: the packets of one tile and its two routes. It
//                 takes the complete words (made by put_block) and makes the
//                 last packet the write with response. It has its offset after
//                 `PacketBuf::add`.
//   PacketBuf     The packet buffer (kernel argument packet_arg): the answer words (one for
//                 each acknowledged stream of a kernel), then the streams. It
//                 stores a stream once, however often it is added.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/cert/cert.hpp"
#include "launch/hw/regs.hpp"
#include "launch/rt/shimbd.hpp"
#include "launch/hw/tile.hpp"
#include "launch/formats/manifest.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>
#include <format>
#include <string>
#include <vector>

namespace launch::pkt {

constexpr uint32_t kOpWrite = 0, kOpWriteResp = 2;
constexpr size_t kPacketWords = 16; ///< data words in one control packet

inline uint32_t control_word(uint32_t op, size_t data_words, uint32_t stream_id, uint32_t byte_address) {
  return (stream_id << 27) | (op << 25) | ((uint32_t)(data_words - 1) << 21) | (byte_address >> 2);
}

/// Append the packets of a block write to `words`: packets of at most 16 data words.
inline void put_block(std::vector<uint32_t> &words, uint32_t tile_offset_bytes, const std::vector<uint32_t> &data) {
  for (size_t at = 0; at < data.size(); at += kPacketWords) {
    const size_t n = std::min(kPacketWords, data.size() - at);
    words.push_back(control_word(kOpWrite, n, 0, tile_offset_bytes + 4 * (uint32_t)at));
    words.insert(words.end(), data.begin() + at, data.begin() + at + n);
  }
}

//===----------------------------------------------------------------------===//
// PacketStream
//===----------------------------------------------------------------------===//

class PacketBuf;

/// The packets of one tile, sent on the route `request` (shim DMAControl -> the
/// tile) and answered on the route `answer` (the tile -> DMATrace:0 of the shim
/// of its column).
class PacketStream {
public:
  /// `words` are the complete packets of the tile, plain writes (put_block).
  /// The LAST packet becomes a write with response, answered with the id of the
  /// answer route. Its data and address stay, so no address is written that the
  /// design did not ask for.
  PacketStream(const Route &request, const Route &answer, std::vector<uint32_t> words)
      : request_(request), answer_(answer), words_(std::move(words)) {
    const Port &s = request.src;
    if (s.tile.kind() != Kind::shim || s.bundle != Bundle::dma_control)
      throw std::invalid_argument("PacketStream: the request route starts at the " + s.describe() +
                                  ", not at a shim DMAControl port");
    const Port trace{ShimTile(request.dst.tile.col()), Bundle::dma_trace, 0};
    if (answer.dst != trace)
      throw std::invalid_argument("PacketStream: the answer route ends at the " + answer.dst.describe() +
                                  ", not at the " + trace.describe());
    for (const int id : {request.id, answer.id})
      if (id < 0 || id > kMaxPacketId)
        throw std::invalid_argument(std::format("PacketStream: the packet id {} does not fit in 5 bits", id));
    if (words_.empty())
      throw std::invalid_argument("PacketStream: a stream with no packet has nothing to answer");
    size_t last = 0;
    for (size_t at = 0; at < words_.size(); at += 1 + ((words_[at] >> 21) & 0xf) + 1) {
      if ((words_[at] >> 25) != kOpWrite)
        throw std::invalid_argument(std::format("PacketStream: word {} is not the control word of a plain write", at));
      last = at;
    }
    if (last + 1 + ((words_[last] >> 21) & 0xf) + 1 != words_.size())
      throw std::invalid_argument("PacketStream: the last packet runs past the end of the words");
    words_[last] |= (kOpWriteResp << 25) | ((uint32_t)answer_.id << 27);
  }

  const std::vector<uint32_t> &words() const { return words_; }
  const Route &request() const { return request_; }
  const Route &answer() const { return answer_; }
  /// The word offset of the stream in the packet buffer. Only after `PacketBuf::add`.
  uint32_t offset() const {
    if (!offset_)
      throw std::logic_error("PacketStream::offset: the stream is not in a packet buffer (PacketBuf::add)");
    return *offset_;
  }

private:
  friend class PacketBuf;
  Route request_, answer_;
  std::vector<uint32_t> words_;
  std::optional<uint32_t> offset_;
};

//===----------------------------------------------------------------------===//
// PacketBuf
//===----------------------------------------------------------------------===//

/// The packet buffer (kernel argument packet_arg). Equal streams are stored once. Every
/// stream starts at a 64-byte boundary. The first `answer_words` words are the
/// area for the answers; the host never reads it. Each acknowledged stream of a
/// kernel makes one answer word, and each kernel uses the area from its start,
/// so the kernels share the words. The caller checks that the answers of one
/// kernel are not more than `answer_words()`.
class PacketBuf {
public:
  explicit PacketBuf(uint32_t answer_words) : words_(answer_words, 0), answer_words_(answer_words) {}

  /// The number of answer words at the start of the buffer.
  uint32_t answer_words() const { return answer_words_; }

  /// Store a stream and set its offset. Return the offset (words).
  uint32_t add(PacketStream &stream) {
    auto it = seen_.find(stream.words());
    if (it != seen_.end())
      return *(stream.offset_ = it->second);
    while (words_.size() % 16)
      words_.push_back(0);
    const uint32_t at = (uint32_t)words_.size();
    words_.insert(words_.end(), stream.words().begin(), stream.words().end());
    seen_[stream.words()] = at;
    return *(stream.offset_ = at);
  }

  /// The buffer as bytes.
  std::vector<char> bytes() const {
    std::vector<char> b(words_.size() * 4);
    std::memcpy(b.data(), words_.data(), b.size());
    return b;
  }

private:
  std::vector<uint32_t> words_;
  std::map<std::vector<uint32_t>, uint32_t> seen_;
  uint32_t answer_words_;
};

//===----------------------------------------------------------------------===//
// BDs of the shim tile
//===----------------------------------------------------------------------===//

// Each function returns uC-DMA copies; the caller puts them in a chain. A BD
// copy is patched with the address of the packet buffer (kernel argument `arg`).
// A push copy writes the start queue of the channel, so it must come after its
// BD copy.

/// The control BD `bd_id` of the shim and channel where the request route of
/// `s` starts: the words of `s` in the packet buffer go out with the id of the route.
inline cert::DmaSyncCopy ctrl_bd(const PacketStream &s, unsigned bd_id, unsigned arg) {
  const Port &src = s.request().src;
  ShimTransfer x;
  x.sizes = {1, 1, 1, 1, (uint32_t)s.words().size()};
  x.offset_elements = s.offset();
  x.packet_id = s.request().id;
  const ShimBdWords bw = build_shim_bd(x);
  return {src.tile.as_shim()->bd_addr(DmaDir::control_mm2s, src.chan, bd_id), {bw.begin(), bw.end()}, arg};
}
inline cert::DmaSyncCopy ctrl_push(const PacketStream &s, unsigned bd_id) {
  const Port &src = s.request().src;
  return {src.tile.as_shim()->chan(DmaDir::control_mm2s, src.chan).queue, {bd_id}};
}

/// The trace BD `bd_id` of `shim`: it takes `n_words` answers into the start of
/// the packet buffer. Its push asks for a task-complete token (bit 31).
inline cert::DmaSyncCopy answer_bd(const ShimTile &shim, unsigned bd_id, uint32_t n_words, unsigned arg) {
  ShimTransfer x;
  x.sizes = {1, 1, 1, 1, n_words};
  const ShimBdWords bw = build_shim_bd(x);
  return {shim.bd_addr(DmaDir::trace_s2mm, 0, bd_id), {bw.begin(), bw.end()}, arg};
}
inline cert::DmaSyncCopy answer_push(const ShimTile &shim, unsigned bd_id) {
  return {shim.chan(DmaDir::trace_s2mm, 0).queue, {0x80000000u | bd_id}};
}

} // namespace launch::pkt
