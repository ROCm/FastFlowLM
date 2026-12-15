//===- mvm_mxw_seq.hpp - the runtime sequence of mvm, design mxw (MX33 W) -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// y[M] = act(W[M x K] x[K]) with MX33 W on all the cores (mvm/iron/mvm_design.py, programs mvm_mxw and
// mvm_mxw_glu): M / PANEL_ROWS panels in rounds of ROWS; round g goes to column g % COLS. The calls, the norm
// mode, GLU and act are those of mvm_q8w_seq.hpp (design q8w); only W and the x of the MMAC differ.
//
// W (seg.w): MX33 (block = 32 k: [E][32 int8 m], value m 2^(E - 133)), packed at load by pack_rows /
// pack_glu_rows below: [M / 64 panels][K / 256 chunks][kp 2][n 64][132 B]. A chunk (tile) = 64 rows x 256 k =
// 16896 B; a 132 B unit = the 4 blocks of k 256 c + 128 kp .. + 127 of row 64 p + n. Exactly M K 33 / 32 B, no
// padding; a zero row is E 0, m 0. GLU: panel p = gate rows 32 p .. 32 p + 31 (tile rows 0..31) over up rows
// 32 p .. (rows 32..63). prefill dqmm mxw reads the same bytes (one device copy). The Bind 4 B aligned (4 KiB best).
// x, h, add, gamma: bf16 [K] (norm mode K = D), contiguous. y: bf16 [M] (GLU [M / 2]).
// xh_out: [x | h'] bf16 [2][D] (rms_add bf16 at L = 1, bit for bit).
// Math: the cores make x_mx = MX33 of x with the hardware conversion (mxint8_ref quantize). Plain mode: of the bf16
// x. Norm mode: of the fp32 r = h' w s, the arithmetic of rms_add mxint8 (its y at L = 1, bit for bit); xh_out
// keeps rms_add bf16's x. y = act(sum_k x_mx[k] w[k]) on the MX MMAC (fp32 sums): per row two MMAC sums, k 0..63
// and k 64..127 of each 128-k unit, added in fp32 at the end; y rounded to bf16 (RNE) after act. GLU
// h = bf16(bf16(act(g)) u), g, u fp32 (design q8w's code).
// Limits: M a multiple of ROWS x PANEL_ROWS = 256; K a multiple of CHUNK_K = 256, at most X_K (the x slot is
// X_LEN = max(3 D, X_K) bf16); norm mode K = D; at most 5 segments a call; one act for all segments. Nothing
// outside the given M, K is read or written. Core DM: x slot X_LEN bf16 in bank 3; the core stack holds x_mx
// (X_K / 64 x XMX_UNIT_BYTES B).
//
//===----------------------------------------------------------------------===//

#pragma once

#include "seq_common.hpp"

#include "npu_utils/aie4/bind.hpp"
#include "mvm_mxw_glu_params.hpp"
#include "mvm_mxw_params.hpp"

#include <array>
#include <cstring>
#include <format>
#include <string>
#include <vector>

namespace mvm_mxw
{

    // mvm_mxw and mvm_mxw_glu write the same codes (both take them from common/act_codes.py)
    static_assert(ACT_NONE == mvm_mxw_glu::ACT_NONE && ACT_GELU == mvm_mxw_glu::ACT_GELU &&
                  ACT_SILU == mvm_mxw_glu::ACT_SILU);
    static_assert(W_MX == 1 && mvm_mxw_glu::W_MX == 1 && mvm_mxw_glu::X_LEN == X_LEN &&
                  mvm_mxw_glu::CHUNK_K == CHUNK_K && mvm_mxw_glu::CHUNK_WORDS == CHUNK_WORDS);

    // ---- Host packers: plain MX33 rows -> the packed tiles (the engine's converter writes the same bytes) ----
    inline constexpr int MX_BLOCK = 33;                             // bytes of an MX33 block: E, 32 int8 m
    inline constexpr size_t CHUNK_BYTES = 4 * (size_t)CHUNK_WORDS; // 16896

    /// Bytes of the packed W of M x K: M K 33 / 32 (M a multiple of PANEL_ROWS, K of CHUNK_K).
    inline size_t weight_bytes(int K, int M) { return (size_t)M * (K / TILE_K) * MX_BLOCK; }

    /// One panel (PANEL_ROWS rows) from plain MX33 rows (K / 32 blocks each); rows[n] == nullptr: a zero row.
    inline void pack_panel(int K, uint8_t *dst, const uint8_t *const *rows)
    {
        for (int c = 0; c < K / CHUNK_K; c++)
            for (int kp = 0; kp < 2; kp++)
                for (int n = 0; n < PANEL_ROWS; n++)
                {
                    uint8_t *unit = dst + c * CHUNK_BYTES + ((size_t)kp * PANEL_ROWS + n) * UNIT_BYTES;
                    if (!rows[n])
                    {
                        std::memset(unit, 0, UNIT_BYTES);
                        continue;
                    }
                    std::memcpy(unit, rows[n] + (size_t)(2 * c + kp) * UNIT_BYTES, UNIT_BYTES);
                }
    }

    /// dst (weight_bytes(K, M rounded up to PANEL_ROWS)) = the M plain MX33 rows mx_rows (row m at m (K / 32) 33 B).
    /// Rows of the last panel past M are zero rows; panels past it (e.g. lm_head's tail to a multiple of 256) are
    /// the caller's (zero-filled) bytes. K a multiple of CHUNK_K.
    inline void pack_rows(int K, uint8_t *dst, const uint8_t *mx_rows, int M)
    {
        if (K <= 0 || K % CHUNK_K || M <= 0)
            throw std::invalid_argument(std::format("mvm_mxw::pack_rows: K {} must be a multiple of {}", K, CHUNK_K));
        const size_t row_bytes = (size_t)(K / TILE_K) * MX_BLOCK;
        const int panels = (M + PANEL_ROWS - 1) / PANEL_ROWS;
#pragma omp parallel for
        for (int p = 0; p < panels; p++)
        {
            const uint8_t *rows[PANEL_ROWS];
            for (int n = 0; n < PANEL_ROWS; n++)
                rows[n] = p * PANEL_ROWS + n < M ? mx_rows + (size_t)(p * PANEL_ROWS + n) * row_bytes : nullptr;
            pack_panel(K, dst + (size_t)p * (K / CHUNK_K) * CHUNK_BYTES, rows);
        }
    }

    /// GLU W of program mvm_mxw_glu: panel p = gate rows 32 p .. 32 p + 31 over up rows 32 p .. (n_half rows each;
    /// rows past n_half in the last panel are zero rows). dst: weight_bytes(K, 2 n_half rounded up to PANEL_ROWS).
    inline void pack_glu_rows(int K, uint8_t *dst, const uint8_t *gate_rows, const uint8_t *up_rows, int n_half)
    {
        if (K <= 0 || K % CHUNK_K || n_half <= 0)
            throw std::invalid_argument(std::format("mvm_mxw::pack_glu_rows: K {} must be a multiple of {}", K, CHUNK_K));
        const size_t row_bytes = (size_t)(K / TILE_K) * MX_BLOCK;
        constexpr int HALF = PANEL_ROWS / 2;
        const int panels = (n_half + HALF - 1) / HALF;
#pragma omp parallel for
        for (int p = 0; p < panels; p++)
        {
            const uint8_t *rows[PANEL_ROWS];
            for (int n = 0; n < HALF; n++)
            {
                const bool in = p * HALF + n < n_half;
                rows[n] = in ? gate_rows + (size_t)(p * HALF + n) * row_bytes : nullptr;
                rows[HALF + n] = in ? up_rows + (size_t)(p * HALF + n) * row_bytes : nullptr;
            }
            pack_panel(K, dst + (size_t)p * (K / CHUNK_K) * CHUNK_BYTES, rows);
        }
    }

    using npu_utils::dma_dir;

    inline constexpr int ROUND_ROWS = PANEL_ROWS * ROWS; // rows of y in a round

    /// One matrix of a call: y[M] = W[M x K] x.
    struct Segment
    {
        Bind w, y;
        int M;
    };

    inline void check(int M, int K)
    {
        if (M <= 0 || M % ROUND_ROWS || K <= 0 || K % CHUNK_K || K > X_K)
            throw std::invalid_argument(std::format("mvm_mxw: M {} must be a multiple of {}, K {} a multiple of {} and at most {}",
                                                    M, ROUND_ROWS, K, CHUNK_K, X_K));
    }

    /// The other inputs and the output of norm mode: h' = h + add,
    /// x = rmsnorm(h') gamma; xh = [x | h'].
    /// add: the output of the previous block. gamma: the RMSNorm weight (not W).
    struct Norm
    {
        Bind add, gamma, xh;
    };

    /// All segments against the same x, in one call. The rounds of the segments
    /// are one list; round g goes to column g % COLS.
    /// With `norm`, x is h and the cores make x (K = D). `glu`: the program is
    /// mvm_glu, and the y of a segment has M / 2 values. `act`: ACT_NONE, ACT_GELU or ACT_SILU.
    inline void sequence(npu_utils::npu_sequence &seq, int K, Bind x, const std::vector<Segment> &segs,
                         const Norm *norm = nullptr, bool glu = false, int act = ACT_NONE)
    {
        if (norm && K != D)
            throw std::invalid_argument(std::format("mvm_mxw: norm mode takes K = {}", D));
        if (act != ACT_NONE && act != ACT_GELU && act != ACT_SILU)
            throw std::invalid_argument(std::format("mvm_mxw: act {} must be {} (none), {} (gelu) or {} (silu)", act, ACT_NONE,
                                                    ACT_GELU, ACT_SILU));
        int total_rounds = 0;
        for (const Segment &s : segs)
        {
            check(s.M, K);
            total_rounds += s.M / ROUND_ROWS;
        }
        if (total_rounds == 0)
            throw std::invalid_argument("mvm_mxw: empty segment list");
        const uint32_t chunks = K / CHUNK_K;
        const uint32_t w_len = chunks * CHUNK_WORDS;                 // int32 words of one panel of W (K / CHUNK_K chunks)
        const uint32_t y_len = ROWS * (glu ? mvm_mxw_glu::Y_LEN : Y_LEN); // bf16 values of y in one round
        const int array_rounds = (total_rounds + COLS - 1) / COLS;  // rounds of the whole array
        // Round g goes to column g % COLS: column c gets col_rounds(c) rounds. A column with
        // no round gets no RTP write and no x BD: its cores stay at the x lock (column 0 always works).
        auto col_rounds = [&](int c) { return (total_rounds - c + COLS - 1) / COLS; };

        // Register highest buffer index in Rt::args() on SHIM_BD_X of column 0 (immediately overwritten below).
        Bind max_b = x;
        auto take_max = [&](Bind b) {
            if (b.arg > max_b.arg)
                max_b = b;
        };
        for (const Segment &s : segs)
            take_max(s.w), take_max(s.y);
        if (norm)
            take_max(norm->add), take_max(norm->gamma), take_max(norm->xh);
        seq.npu_dma_memcpy_nd({.metadata = {0, dma_dir::mm2s, SHIM_X},
                               .bd_id = SHIM_BD_X,
                               .mem = max_b.mem(),
                               .offsets = {0, 0, 0, 0, 0},
                               .sizes = {1, 1, 1, 1, 1},
                               .strides = {0, 0, 0, 0, 1},
                               .push = false});

        auto bd_copy = [&](npu_utils::shim_channel ch, uint32_t bd_id, Dtype type, Bind b, uint32_t off,
                           std::array<uint32_t, 4> sz, std::array<uint32_t, 4> st, int pkt = -1) {
            launch::Memcpy m{.metadata = ch,
                             .bd_id = bd_id,
                             .mem = {npu_utils::detail::kFirstBufferArg + b.arg, type.bytes},
                             .offsets = {0, 0, 0, 0, element_at(b, type) + off},
                             .sizes = {1, sz[0], sz[1], sz[2], sz[3]},
                             .strides = {0, st[0], st[1], st[2], st[3]},
                             .push = false,
                             .packet_id = pkt};
            const auto w = launch::detail::memcpy_bd_words(m);
            return cert::DmaSyncCopy{seq.shim_bd_addr(ch, bd_id), {w.begin(), w.end()}, m.mem.index};
        };

        // All actions run on uC 0: the tokens of all shims go to the controller of column 0 (mvm_design.py).

        // The x slot (X_LEN = max(3 D, X_K) bf16) goes to all cores of a column as one packet
        // stream (PKT_X), and must be filled whole. Emit RTP + x BDs as one DES_SYNC + plain pushes per column.
        const uint32_t reps = X_LEN / K, pad_len = X_LEN % K;
        for (int c = 0; c < COLS; c++)
        {
            if (col_rounds(c) == 0)
                continue;
            std::vector<npu_utils::uc_op> ops, pushes;
            const uint32_t word = chunks | col_rounds(c) << RTP_PANELS_OFFSET | (uint32_t)act << RTP_ACT_OFFSET |
                                  (norm ? 1u : 0u) << RTP_NORM_OFFSET;
            for (int r = 0; r < ROWS; r++)
                ops.push_back(cert::DmaSyncCopy{
                    seq.buffer_addr(std::format("{}_{}_{}", RTP_BUF_NAME, c, r), RTP_IDX_PARAMS),
                    {word | (norm && c == 0 && r == 0 ? 1u : 0u) << RTP_XH_OFFSET}});
            const npu_utils::shim_channel ch{c, dma_dir::mm2s, SHIM_X};
            const uint32_t xq = launch::ShimTile(c).chan(dma_dir::mm2s, SHIM_X).queue;
            auto add_x = [&](uint32_t bd_id, Bind b, std::array<uint32_t, 4> sz, std::array<uint32_t, 4> st) {
                ops.push_back(bd_copy(ch, bd_id, Dtype::bf16, b, 0, sz, st, PKT_X));
                pushes.push_back(cert::Write32{xq, bd_id & 0xfu});
            };
            if (norm)
            {
                add_x(SHIM_BD_X, x, {1, 1, 1, (uint32_t)K}, {0, 0, 0, 1});
                add_x(SHIM_BD_X + 1, norm->add, {1, 1, 1, (uint32_t)K}, {0, 0, 0, 1});
                add_x(SHIM_BD_X + 2, norm->gamma, {1, 1, 1, (uint32_t)K}, {0, 0, 0, 1});
                if (X_LEN > 3 * (uint32_t)K)
                    add_x(SHIM_BD_X + 3, x, {1, 1, 1, X_LEN - 3 * (uint32_t)K}, {0, 0, 0, 1});
                if (c == 0)
                {
                    const npu_utils::shim_channel xh_ch{0, dma_dir::s2mm, SHIM_XH};
                    const auto xh_hw = launch::ShimTile(0).chan(dma_dir::s2mm, SHIM_XH);
                    ops.push_back(bd_copy(xh_ch, SHIM_BD_XH, Dtype::bf16, norm->xh, 0, {1, 1, 1, XH_LEN}, {0, 0, 0, 1}));
                    pushes.push_back(
                        cert::MaskWrite32{xh_hw.ctrl, launch::ShimTile::kTokenMask, launch::ShimTile::token_field(0)});
                    pushes.push_back(cert::Write32{xh_hw.queue, (SHIM_BD_XH & 0xfu) | 0x80000000u});
                }
            }
            else
            {
                add_x(SHIM_BD_X, x, {1, 1, reps, (uint32_t)K}, {0, 0, 0, 1});
                if (pad_len)
                    add_x(SHIM_BD_X + 1, x, {1, 1, 1, pad_len}, {0, 0, 0, 1});
            }
            ops.insert(ops.end(), pushes.begin(), pushes.end());
            seq.npu_uc_bundle(ops);
        }

        // The y BDs in flight on each column (at most SHIM_BD_DEPTH), and the next
        // ping-pong BD slot of each channel. Only y has a token: the y of round g - SHIM_BD_DEPTH
        // is done before round g is pushed, so the W BD slots of that round are free.
        std::vector<int> y_col_queue(COLS);
        std::vector<int> y_bd_ping_pong(COLS);
        std::vector<int> w_bd_ping_pong(COLS * ROWS);
        bool y_token_set[COLS] = {};

        size_t segment_index = 0;
        int segment_round = 0; // rounds of segs[segment_index] handed out so far
        for (int array_round = 0; array_round < array_rounds; array_round++)
        {
            for (int c = 0; c < COLS; c++)
            {
                if (segment_index < segs.size() && segment_round * ROUND_ROWS == segs[segment_index].M)
                {
                    segment_index++;
                    segment_round = 0;
                }
                if (segment_index == segs.size())
                    continue;
                const Segment &seg = segs[segment_index];

                // A full queue: wait for the oldest y BD.
                const npu_utils::shim_channel y_ch{c, dma_dir::s2mm, SHIM_Y};
                if (y_col_queue[c] == SHIM_BD_DEPTH)
                {
                    seq.npu_dma_wait(y_ch);
                    y_col_queue[c]--;
                }
                // One DES_SYNC of the 4 W BDs + 1 y BD, then plain queue pushes (W 0..3 first, y last).
                std::vector<npu_utils::uc_op> ops, pushes;
                ops.reserve(11);
                pushes.reserve(6);
                const launch::ShimTile shim(c);
                for (int r = 0; r < ROWS; r++)
                {
                    const int q = c * ROWS + r;
                    const npu_utils::shim_channel w_ch{c, dma_dir::mm2s, r};
                    const uint32_t w_bd = SHIM_BD_W[r] + w_bd_ping_pong[q];
                    ops.push_back(bd_copy(w_ch, w_bd, Dtype::i32, seg.w, (segment_round * ROWS + r) * w_len,
                                          {1, 1, 1, w_len}, {0, 0, 0, 1}, r == SHIM_X ? PKT_W[r] : -1));
                    pushes.push_back(cert::Write32{shim.chan(dma_dir::mm2s, r).queue, w_bd & 0xfu});
                    w_bd_ping_pong[q] = (w_bd_ping_pong[q] + 1) % SHIM_BD_DEPTH;
                }
                const uint32_t y_bd = SHIM_BD_Y + y_bd_ping_pong[c];
                const auto y_hw = shim.chan(dma_dir::s2mm, SHIM_Y);
                ops.push_back(bd_copy(y_ch, y_bd, Dtype::bf16, seg.y, segment_round * y_len, {1, 1, 1, y_len},
                                      {0, 0, 0, 1}));
                if (!y_token_set[c])
                {
                    pushes.push_back(
                        cert::MaskWrite32{y_hw.ctrl, launch::ShimTile::kTokenMask, launch::ShimTile::token_field(c)});
                    y_token_set[c] = true;
                }
                pushes.push_back(cert::Write32{y_hw.queue, (y_bd & 0xfu) | 0x80000000u});
                ops.insert(ops.end(), pushes.begin(), pushes.end());
                seq.npu_uc_bundle(ops);
                y_col_queue[c]++;
                y_bd_ping_pong[c] = (y_bd_ping_pong[c] + 1) % SHIM_BD_DEPTH;
                segment_round++;
            }
        }

        // Take the tokens of the BDs still in flight.
        for (int c = 0; c < COLS; c++)
            for (; y_col_queue[c] > 0; y_col_queue[c]--)
                seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_Y});
        if (norm)
            seq.npu_dma_wait({0, dma_dir::s2mm, SHIM_XH});
    }

    /// h' = h + add, x = rmsnorm(h') gamma; xh_out = [x | h'] (rms_add, L = 1);
    /// then the segments against x. K = D. glu: program mvm_glu. act: see sequence().
    inline void sequence_norm(npu_utils::npu_sequence &seq, int K, Bind h, Bind add, Bind gamma, Bind xh_out,
                              const std::vector<Segment> &segs, bool glu = false, int act = ACT_NONE)
    {
        const Norm norm{add, gamma, xh_out};
        sequence(seq, K, h, segs, &norm, glu, act);
    }

    /// sequence (all segments against x) as an op of an app (program <pkg>/mvm_mxw).
    struct metadata : npu_utils::npu_metadata
    {
        metadata(int K, Bind x, std::vector<Segment> segs, int act = ACT_NONE)
            : npu_metadata(std::string(PKG_NAME) + "/mvm_mxw", seq_gen), K(K), x(x), segs(std::move(segs)), act(act)
        {
            rerun = true;
        }
        int K;
        Bind x;
        std::vector<Segment> segs;
        int act;
        static void seq_gen(npu_utils::npu_sequence &seq, void *meta)
        {
            const metadata &op = npu_utils::metadata_cast<metadata>(meta);
            sequence(seq, op.K, op.x, op.segs, nullptr, false, op.act);
        }
    };

    /// sequence_norm as an op of an app (program <pkg>/mvm_mxw; glu: <pkg>/mvm_mxw_glu).
    struct norm_metadata : npu_utils::npu_metadata
    {
        norm_metadata(int K, Bind h, Bind add, Bind gamma, Bind xh_out, std::vector<Segment> segs, bool glu = false,
                      int act = ACT_NONE)
            : npu_metadata(std::string(PKG_NAME) + (glu ? "/mvm_mxw_glu" : "/mvm_mxw"), seq_gen), K(K), h(h), add(add), gamma(gamma), xh_out(xh_out),
              segs(std::move(segs)), glu(glu), act(act)
        {
            rerun = true;
        }
        int K;
        Bind h, add, gamma, xh_out;
        std::vector<Segment> segs;
        bool glu;
        int act;
        static void seq_gen(npu_utils::npu_sequence &seq, void *meta)
        {
            const norm_metadata &op = npu_utils::metadata_cast<norm_metadata>(meta);
            sequence_norm(seq, op.K, op.h, op.add, op.gamma, op.xh_out, op.segs, op.glu, op.act);
        }
    };

} // namespace mvm_mxw
