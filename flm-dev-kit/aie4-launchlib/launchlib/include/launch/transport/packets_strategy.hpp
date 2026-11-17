//===- transport/packets_strategy.hpp - the control packets transport -*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// The shim control DMA sends control packets (rt/packets.hpp) from a host
// buffer (kernel argument packet_arg_) to the tiles. Each tile with state gets
// one STREAM. It ends with the start of the tile (start queues, then
// Core_Control), so each tile starts as soon as its own state is in place.
//
// `send` sends a batch of streams (the app, or the PM of the next app):
//   1. ONE spread call on kSendSplit (the uC of the shim of each column):
//      a token mask-write on the trace channel of each column of the batch,
//      then the shim BDs of the batch, each patched with the address of the
//      packet buffer: one answer BD per column, one control BD per stream.
//      Then it pushes them. A push is a copy to a start queue, so it comes
//      after its BD.
//   2. A barrier on kSendSplit joins the uCs (rb2 app, rb3 next PM).
// The waits and shim starts of a column run on the uC that gets the tokens of
// its shim (rt/detail.hpp token_uc).
// `load` sends the app, waits for the answer token of each column (every tile
// is started), then writes the start queues of the shims inline. A barrier
// then joins those uCs with uC 0, where the runtime sequence starts. The shims get
// no control packets, so a shim BD or lock write fails (aiecc puts the shim BDs
// in the runtime sequence).
// `write_next_pm` sends the PM of the next app, before the runtime sequence;
// `wait_next_pm` waits for its answers after it.
// A warm load writes the last 32 B of the PM again after the reset (put_pm_tail):
// without it, a warm call can hang (HWSCH_FAILURE).
//
// ANSWERS. Each stream is acknowledged once and makes ONE answer word. The
// tiles of a column answer to the trace S2MM channel of the shim of that column
// (iron/launch_routes.py), so each column has its own answer BD and token. An
// answer BD takes as many words as its column has streams, at the start of the
// packet buffer. Nobody reads them, so the two answer BDs share the words: the
// trace channel runs BD 1 only after BD 0.
//
// STATE.
//   pbuf_       one build    the packet buffer: all kernels share it
//   free_bd_    one kernel   (column, channel) -> the next free control BD id;
//                            the next PM takes the ids that the app left
//   next_cols_  one kernel   the columns that write_next_pm sent to
// `load` resets the state of one kernel.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/rt/detail.hpp"
#include "launch/rt/packets.hpp"
#include "launch/transport/strategy.hpp"

#include <algorithm>
#include <format>
#include <map>
#include <optional>
#include <utility>
#include <vector>

namespace launch::detail {

class PacketsStrategy final : public TransportStrategy {
public:
  /// `packet_arg`: the kernel argument of the packet buffer (ConfigList::packet_arg).
  explicit PacketsStrategy(unsigned packet_arg) : packet_arg_(packet_arg) {}

  void load(KernelContext &k) override {
    free_bd_.clear();
    next_cols_.clear();
    check_shims(k);
    const std::vector<pkt::PacketStream> app = app_streams(k);
    send(k, app, kAppAnswerBd, cert::Barrier::rb2);
    const std::vector<int> cols = answer_columns(app);
    wait_answers(k, cols); // every tile is started
    start_shims(k);
    // The sequence starts on uC 0: join it with the uCs that waited (rb2 again, V5 allows it).
    // Only those uCs: a 1-column app gets no barrier (kSendSplit costs it 0.8 us).
    uint32_t mask = 1u;
    for (const int col : cols)
      mask |= 1u << token_uc(k.run, col);
    k.w.barrier(cert::Barrier::rb2, mask);
  }

  /// The PM of the next app goes now, before the runtime sequence, so it runs
  /// at the same time as the data.
  void write_next_pm(KernelContext &k) override {
    const std::vector<pkt::PacketStream> next = next_pm_streams(k);
    send(k, next, kNextPmAnswerBd, cert::Barrier::rb3);
    next_cols_ = answer_columns(next);
  }

  void wait_next_pm(KernelContext &k) override { wait_answers(k, next_cols_); }

  std::optional<unsigned> reserved_arg() const override { return packet_arg_; }

  std::optional<std::vector<char>> packet_buffer() const override { return pbuf_.bytes(); }

private:
  using Copies = std::vector<cert::DmaSyncCopy>;

  // --- load ------------------------------------------------------------------

  /// The shims take no control packets: they may only have start queues (written inline).
  static void check_shims(const KernelContext &k) {
    for (const auto &[tile, shim] : k.run.shims)
      if (!shim.init.bd.empty() || !shim.init.lock.empty())
        k.fail(std::format("the {} has BD or lock writes, but the shims get no control packets", tile.describe()));
  }

  /// Write the PM images of `images` to `words`.
  ///
  /// Found on the NPU (not in the spec): when a PM write packet is followed
  /// directly by a DMA BD write packet (0xAC000), the core tile stops taking
  /// packets: the BDs, Core_Control and the answer are never applied, and the
  /// app hangs. Proven with both compilers (2026-10-28): chess hangs the same
  /// way when its DM image is moved after the BDs. Chess never hit it before
  /// because its DM image (0xC00) always sat between PM and BDs; Peano images
  /// have no DM data. So add_init writes the locks before the BDs, and
  /// app_streams fails for a core with BDs but no locks or DM.
  static void put_pm(std::vector<uint32_t> &words, const std::vector<Image> &images) {
    for (const Image &im : images)
      if (im.pm)
        pkt::put_block(words, CoreTile::kPmOffset + im.offset, im.words);
  }

  /// Warm load (no PM write): write the last 32 B of each PM image again, with the same words.
  ///
  /// Found on the NPU (2026-11-17, cause not known): a warm call whose core runs from a PM bank
  /// that `next_pm` of the call before wrote, with no PM write after the `used_by` reset, can
  /// stop with HWSCH_FAILURE ("hw uncorrectable error" on the uCs). Pair reproducer: 9/40 hangs.
  /// One 32 B write inside the code after the reset: 0/40 (first 32 B: 0/40 too). Zeros in the
  /// PM after the code do not cure it (3/20). Same output, no time cost. Report:
  /// .github/memory/launch-runtime.md (warm-call hang) and r2/crash/CRASH_REPORT.md §5c.
  static void put_pm_tail(std::vector<uint32_t> &words, const std::vector<Image> &images) {
    constexpr size_t kTailWords = 8; // 32 B
    for (const Image &im : images)
      if (im.pm) {
        const size_t n = std::min(kTailWords, im.words.size());
        pkt::put_block(words, CoreTile::kPmOffset + im.offset + 4 * uint32_t(im.words.size() - n),
                       std::vector<uint32_t>(im.words.end() - n, im.words.end()));
      }
  }

  /// The streams of the app, in the order of (column, row): PM images (put_pm;
  /// a warm load writes only the PM tail, put_pm_tail), DM images, locks, BDs, start queues, then Core_Control = 1. A tile with no
  /// state to load (only switches) gets no stream; one with state must have routes.
  std::vector<pkt::PacketStream> app_streams(const KernelContext &k) {
    std::vector<std::pair<Tile, std::vector<uint32_t>>> tiles; // the words of each tile
    for (const auto &[tile, core] : k.run.cores) {
      if (!core.program && !has_init(core.init))
        continue;
      std::vector<uint32_t> &words = tiles.emplace_back(tile, std::vector<uint32_t>{}).second;
      const std::vector<Image> &images = core.bank[k.run_bank];
      if (k.load_pm)
        put_pm(words, images);
      else if (core.program)
        put_pm_tail(words, images);
      bool has_dm = false;
      for (const Image &im : images)
        if (!im.pm) {
          pkt::put_block(words, im.offset, im.words);
          has_dm = true;
        }
      if (core.program && !has_dm && core.init.lock.empty() && !core.init.bd.empty())
        k.fail(std::format("the {} has BDs but no locks or DM: a BD write would follow the PM (see put_pm)",
                           tile.describe()));
      add_init(words, tile, core.init);
      if (core.program)
        pkt::put_block(words, tile.offset_of(tile.core_control()), {hw::kCoreControlEnable});
    }
    for (const auto &[tile, mem] : k.run.mems)
      if (has_init(mem.init))
        add_init(tiles.emplace_back(tile, std::vector<uint32_t>{}).second, tile, mem.init);
    std::vector<pkt::PacketStream> out = streams(k.run, tiles);
    if (out.empty())
      k.fail("the app has no state to load");
    std::sort(out.begin(), out.end(), [](const pkt::PacketStream &a, const pkt::PacketStream &b) {
      return a.request().dst.tile < b.request().dst.tile;
    });
    return out;
  }

  /// The shims take no control packets: their start queues are inline writes,
  /// on the uC that waited for the answers of that column (token_uc).
  static void start_shims(KernelContext &k) {
    for (const auto &[tile, shim] : k.run.shims)
      for (const CdoWrite &q : shim.init.start_queue)
        k.w.spread(cert::uc(token_uc(k.run, tile.col())), {cert::Write32{q.addr, q.data[0]}});
  }

  // --- next_pm ---------------------------------------------------------------

  /// The PM of the next app: one stream for each core with a program, on the
  /// routes of the app that runs now.
  std::vector<pkt::PacketStream> next_pm_streams(const KernelContext &k) {
    std::vector<std::pair<Tile, std::vector<uint32_t>>> tiles; // the words of each tile
    for (const auto &[tile, core] : k.next->cores) {
      if (!core.program)
        continue;
      put_pm(tiles.emplace_back(tile, std::vector<uint32_t>{}).second, core.bank[k.next_bank]);
    }
    return streams(k.run, tiles);
  }

  // --- both ------------------------------------------------------------------

  /// Send `batch` in one spread call on kSendSplit: the token of each column,
  /// the answer BD `answer_bd` of each column, a control BD per stream, and
  /// the pushes of all of them. Then barrier `rb` joins the uCs of kSendSplit.
  void send(KernelContext &k, const std::vector<pkt::PacketStream> &batch, unsigned answer_bd, cert::Barrier rb) {
    std::vector<cert::Action> ops; // the tokens, then the BDs and pushes
    Copies bds, pushes;
    for (const auto &[col, n] : answers_per_column(batch)) {
      const ShimTile shim(col);
      if (n > pbuf_.answer_words())
        k.fail(std::format("column {}: {} answers > {} words (kAnswerWords)", col, n, pbuf_.answer_words()));
      ops.push_back(cert::MaskWrite32{shim.chan(DmaDir::trace_s2mm, 0).ctrl, ShimTile::kTokenMask,
                                         ShimTile::token_field(k.run.route_from({shim, Bundle::control32, 0}).id)});
      bds.push_back(pkt::answer_bd(shim, answer_bd, n, packet_arg_));
      pushes.push_back(pkt::answer_push(shim, answer_bd));
    }
    for (const pkt::PacketStream &stream : batch) {
      const Port &src = stream.request().src;
      const unsigned id = free_bd_[{src.tile.col(), src.chan}]++;
      bds.push_back(pkt::ctrl_bd(stream, id, packet_arg_));
      pushes.push_back(pkt::ctrl_push(stream, id));
    }
    ops.insert(ops.end(), bds.begin(), bds.end());
    ops.insert(ops.end(), pushes.begin(), pushes.end());
    k.w.spread(kSendSplit, ops);
    k.w.barrier(rb, kSendSplit);
  }

  /// Wait for the answer token of each column in `cols`, on the uC that gets
  /// the tokens of that shim (token_uc).
  static void wait_answers(KernelContext &k, const std::vector<int> &cols) {
    for (const int col : cols)
      k.w.spread(cert::uc(token_uc(k.run, col)), {cert::WaitTcts{ShimTile(col).wait_tile(), kAnswerActor, 1}});
  }

  /// One stream for each tile of `tiles` that has words, in that order, on the
  /// routes of `p` (request to its TileControl, answer from its Control32; throws
  /// if `p` has none). Each is put in the packet buffer.
  std::vector<pkt::PacketStream> streams(const Package &p,
                                         std::vector<std::pair<Tile, std::vector<uint32_t>>> &tiles) {
    std::vector<pkt::PacketStream> out;
    for (auto &[tile, words] : tiles) {
      if (words.empty())
        continue;
      out.emplace_back(p.route_to({tile, Bundle::tile_control, 0}), p.route_from({tile, Bundle::control32, 0}),
                       std::move(words));
      pbuf_.add(out.back());
    }
    return out;
  }

  static bool has_init(const TileInit &init) {
    return !init.bd.empty() || !init.lock.empty() || !init.start_queue.empty();
  }

  /// Append the packets of the init writes of `tile` to `words`: locks, BDs, start queues.
  /// Locks come first so a PM block is never followed directly by a BD write (see put_pm).
  static void add_init(std::vector<uint32_t> &words, const Tile &tile, const TileInit &init) {
    for (const CdoWrite &l : init.lock)
      pkt::put_block(words, tile.offset_of(l.addr), l.data);
    for (const CdoWrite &b : init.bd)
      pkt::put_block(words, tile.offset_of(b.addr), b.data);
    for (const CdoWrite &q : init.start_queue)
      pkt::put_block(words, tile.offset_of(q.addr), {q.data[0]});
  }

  /// Column -> the number of answer words it gets (one per stream of `v`).
  static std::map<int, uint32_t> answers_per_column(const std::vector<pkt::PacketStream> &v) {
    std::map<int, uint32_t> n;
    for (const pkt::PacketStream &stream : v)
      ++n[stream.answer().dst.tile.col()];
    return n;
  }

  /// The columns that get an answer from `v`, in order.
  static std::vector<int> answer_columns(const std::vector<pkt::PacketStream> &v) {
    std::vector<int> out;
    for (const auto &[col, _] : answers_per_column(v))
      out.push_back(col);
    return out;
  }

  /// The tokens, BDs, pushes and barrier of `send`. The same rule as the reset
  /// part (kResetSplit), so these uCs are in the reset barriers.
  static constexpr cert::UcSplit kSendSplit =
      cert::kMajorUcsOnly ? cert::UcSplit::per_column : cert::UcSplit::all;

  static_assert(cert::kMajorUcsOnly || cert::kHasMinorUc, "packets: UcSplit::all needs a minor uC in each column");
  const unsigned packet_arg_;                   ///< the kernel argument of the packet buffer (ConfigList::packet_arg)
  // TODO: auto increment in packetBuf?
  static constexpr uint32_t kAnswerWords = 256; ///< the area for the answers, at the start of the packet buffer
  /// The actor of the token of the answers: the trace S2MM channel of the shim tile.
  static constexpr uint32_t kAnswerActor = ShimTile::actor(DmaDir::trace_s2mm, 0);
  /// The answer BD of each batch on the trace S2MM channel of a shim.
  static constexpr unsigned kAppAnswerBd = 0;
  static constexpr unsigned kNextPmAnswerBd = 1;

  pkt::PacketBuf pbuf_{kAnswerWords};
  std::map<std::pair<int, int>, unsigned> free_bd_;
  std::vector<int> next_cols_;
};

} // namespace launch::detail
