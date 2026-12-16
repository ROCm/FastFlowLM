// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file q4m_vgemm_seq.hpp
/// \brief Run-time sequence of the bfp16 GEMM (iron/gemm_aie.py): Y = act(X W^T + b), bf16 out.
///
/// Copy of FLM_Xclbin/bfp16_gemm/host/seq_gen.hpp and pack_bfp16.hpp in this engine's namespace (engines do not share
/// headers with inline functions); keep the two in sync with the kernel. The engine's gemm.xclbin is the GLU=1 build
/// (FLM_Xclbin/LiquidAI/d1o_switches/build.sh), so every call here programs y out (seq_gen's host_y_out always on).
///
/// One call runs R rounds of 256 rows against NB blocks of 1024 output columns, K = 128 KC.
/// Weights go through the memtiles in one of two modes:
///   panel   (KC <= 24): a column's whole block of weights stays in its memtile and is sent R times;
///                       read from DDR once per call. With KC <= 12 (hybrid) round 1 starts on the first
///                       chunk instead of waiting for the whole panel.
///   stream  (KC > 24, or forced): the memtile is a ring of chunk slots refilled from DDR; the weights
///                       are read once per round. KC multiple of 4, KC R <= 256 per call.
///   split   (stream with KC <= 36, one N block, R >= 2): the first KC - Q chunks stay in
///                       the memtile after round 1, only the last Q (KC - 20 rounded up to 4) are read each round.
/// DDR layouts (all bfp16ebs8, 9 B per 8 k; see pack_bfp16.hpp for the block encoding):
///   x  [M / 16 row blocks][KC][16 k tiles][2 row halves][8 rows][9 B]          (2304 B per block and kc)
///   w  [NB][8 columns][KC][lo | hi][4 jp][16 k tiles][2][8 columns][9 B] + 64 bf16 bias  (9344 B per half)
///   y  bf16 row-major, row pitch ldy elements; act 2 (SwiGLU), 3 (lo * hi): bfp16 in the x layout of the next product
/// The memtile weight path and y out are not in the design: each call writes their descriptors, panel locks and
/// start queues (check_memtile_bds.py verifies at build time that the design leaves them free).
#pragma once
#include <cassert>
#include <cstring>
#include "npu_utils/npu_utils.hpp"

namespace q4m_vgemm_seq {

/// 8 bf16 -> one 9 B block: the largest fp32 exponent field of the 8, then each
/// value's signed 24-bit mantissa shifted right by (17 + max_exp - exp), capped at
/// 31, rounded to nearest even (what the core's own bf16 -> bfp16 conversion does
/// under conv_even). A value is mantissa x 2^(exponent - 133).
inline void encode_block(uint8_t* out, const uint16_t* v) {
    int ex[8], mx = 0;
    for (int i = 0; i < 8; i++) { ex[i] = (v[i] >> 7) & 0xFF; if (ex[i] > mx) mx = ex[i]; }
    out[0] = (uint8_t)mx;
    for (int i = 0; i < 8; i++) {
        int32_t mag = (int32_t)(((uint32_t)v[i] & 0x7Fu) << 16);
        if (ex[i]) mag |= 0x800000;
        const int32_t s = (v[i] & 0x8000u) ? -mag : mag;
        int sh = 17 + mx - ex[i]; if (sh > 31) sh = 31;
        int32_t q = s >> sh;
        const int32_t rem = s - (int32_t)((uint32_t)q << sh), half = 1 << (sh - 1);
        if (rem > half || (rem == half && (q & 1))) q++;
        if (q > 127) q = 127;
        out[1 + i] = (uint8_t)(int8_t)q;
    }
}

// core RTP (iron/gemm_tile.py core_layout, GLU build): [0] KC, [1] rounds of 256 rows (all N blocks), [2] act
static constexpr uint32_t CT_RTP_ADDR = 60160;

static constexpr uint32_t X_BLOCK_WORDS = 576;    // 16 rows x 128 k
static constexpr uint32_t W_HALF_WORDS = 2336;    // 64 columns x 128 k + 64 bf16 bias
static constexpr uint32_t W_CHUNK_WORDS = 2 * W_HALF_WORDS;
static constexpr uint32_t ROUND_ROWS = 256, BLOCK_COLS = 1024, COLUMNS = 8, CORE_ROWS = 4;
static constexpr uint32_t MAX_ROUNDS = 31;        // panel locks count 2 credits per round, 7-bit lock values
static constexpr uint32_t KC_DOUBLE = 12, KC_SINGLE = 24;   // panel fits twice / once in the memtile

// memtile (row 1); keep in sync with iron/gemm_tile.py and check_memtile_bds.py
static constexpr uint32_t MT_BD_BASE = 0xA0000, MT_BD_STRIDE = 0x20, MT_LOCK_BASE = 0xC0000, MT_LOCK_STRIDE = 0x10;
static constexpr uint32_t MT_OWN_WORDS = 0x80000 / 4, MT_OWN_LOCK = 64;
static constexpr uint32_t MT_PANEL_ADDR[2] = {65536, 294912};
static constexpr uint32_t MT_S2MM0_BD[2] = {20, 21}, MT_LO_BD[2] = {22, 23}, MT_HI_BD[2] = {44, 45};
static constexpr uint32_t MT_PANEL_PROD[2] = {8, 9}, MT_PANEL_CONS[2] = {10, 11};
static constexpr uint32_t MT_S2MM0_QUEUE = 0xA0604, MT_MM2S0_QUEUE = 0xA0634, MT_MM2S1_QUEUE = 0xA063C;
// stream mode: ring at panel 0's address; locks: free slots, lo half ready, hi half ready
static constexpr uint32_t MT_RING_FREE = 8, MT_RING_LO = 10, MT_RING_HI = 11;
// hybrid mode: per panel "chunk lo ready" / "chunk hi ready" locks; rounds 2..R send the panel with these BDs
static constexpr uint32_t MT_CHUNK_LO[2] = {8, 9}, MT_CHUNK_HI[2] = {10, 11};
static constexpr uint32_t MT_LO_PANEL_BD[2] = {18, 19}, MT_HI_PANEL_BD[2] = {46, 47};
static constexpr uint32_t MAX_QUEUE_REPEAT = 256;   // start queue repeat field: 8 bits
// split mode: resident chunks at panel 0's address, then a ring of 2 slots of SPLIT_G chunks; locks: resident chunk
// landed (lo) / lo half sent (hi), and the stream mode's ring locks. One descriptor chain per send channel for the
// ring part of a round; S2MM0 fills with MT_S2MM0_BD[0] (resident) and MT_S2MM0_BD[1] (ring), MM2S0 / MM2S1 send
// round 1's resident chunks with MT_LO_BD[0] / MT_HI_BD[0] and later rounds' with MT_LO_BD[1] / MT_HI_BD[1].
static constexpr uint32_t SPLIT_RES_MAX = 20, SPLIT_Q_MAX = 16, SPLIT_G = 2;
static constexpr uint32_t MT_RES_LO = 12, MT_RES_HI = 13;
static constexpr uint32_t MT_SPLIT_CHAIN[2][SPLIT_Q_MAX / SPLIT_G] = {{8, 9, 10, 11, 16, 17, 18, 19},
                                                                      {32, 33, 34, 35, 36, 37, 38, 39}};
// y out (MM2S2): one descriptor per core row's 16 KB row block (4 strips of 4 KB at MT_Y_ADDR 0), chained in
// row order; it takes the row's 4 strip credits (lock 4 + r) and returns them (lock r)
static constexpr uint32_t MT_YOUT_BD[4] = {12, 13, 14, 15}, MT_MM2S2_QUEUE = 0xA0644;
static constexpr uint32_t MT_Y_ROW_WORDS = 4096, MT_Y_STRIP_WORDS = 1024;

inline uint32_t mt_lock_word(uint32_t acq_id, int acq_ge, uint32_t rel_id, int rel_val) {
    return (1u << 31) | ((uint32_t)(rel_val & 0x7F) << 24) | ((MT_OWN_LOCK + rel_id) << 16) | (1u << 15) |
           ((uint32_t)(-acq_ge & 0x7F) << 8) | (MT_OWN_LOCK + acq_id);
}
inline uint32_t mt_release_word(uint32_t rel_id, int rel_val) {
    return (1u << 31) | ((uint32_t)(rel_val & 0x7F) << 24) | ((MT_OWN_LOCK + rel_id) << 16);
}
inline uint32_t mt_acquire_word(uint32_t acq_id, int acq_ge) {
    return (1u << 31) | (1u << 15) | ((uint32_t)(-acq_ge & 0x7F) << 8) | (MT_OWN_LOCK + acq_id);
}
inline uint32_t mt_dim(uint32_t wrap, uint32_t stride) { return (wrap << 17) | (stride - 1); }
inline uint32_t mt_iter(uint32_t wrap, uint32_t stride) { return ((wrap - 1) << 17) | (stride - 1); }

/// @brief `seq` with every run of single register writes to consecutive addresses of one block (a memtile or shim BD,
///        or a core's data memory) turned into one block write: the same registers, values and order. The NPU spends
///        about 60 ns per instruction, so a GEMM call's ~1000 writes cost ~60 us; merged ~200 instructions remain.
///        Runs shorter than 3 words stay single writes (HRX rejects shorter block writes). A memtile's descriptors are
///        one block: emit_gemm writes them in BD order, so neighbouring descriptors become one block write.
inline void merge_writes(npu_sequence* seq) {
    static constexpr size_t WRITE_WORDS = 6, MIN_RUN = 3;
    // the block a register belongs to (tile bits included), or 0 if writes to it stay single
    auto block = [](uint32_t a) -> uint32_t {
        const uint32_t off = a & 0xFFFFF, tile = a & ~0xFFFFFu, row = (a >> 20) & 0x1F;
        if (off >= MT_BD_BASE && off < MT_BD_BASE + 48 * MT_BD_STRIDE) return tile | MT_BD_BASE | 1;   // all 48 BDs
        if (off >= 0x1D000 && off < 0x1D200) return tile | (off & ~0x1Fu) | 1;
        if (row >= 2 && off < 0x10000) return tile | 2;   // core data memory (RTPs)
        return 0;
    };
    auto [w, n] = seq->dump();
    std::vector<uint32_t> out(w, w + 4);
    out.reserve(n);
    uint32_t count = 0;
    size_t i = 4;
    while (i < n) {
        const uint32_t op = w[i];
        if (op != XAIE_IO_WRITE) {
            const size_t len = op == XAIE_IO_BLOCKWRITE ? w[i + 3] / 4 : op == XAIE_IO_MASKWRITE ? 7 : op == XAIE_IO_PREEMPT ? 1 : w[i + 1] / 4;
            out.insert(out.end(), w + i, w + i + len);
            i += len;
            count++;
            continue;
        }
        const uint32_t b = block(w[i + 2]);
        size_t j = i + WRITE_WORDS;
        while (b && j < n && w[j] == XAIE_IO_WRITE && w[j + 2] == w[j - WRITE_WORDS + 2] + 4 && block(w[j + 2]) == b) j += WRITE_WORDS;
        const size_t run = (j - i) / WRITE_WORDS;
        if (run < MIN_RUN) {
            out.insert(out.end(), w + i, w + j);
            count += (uint32_t)run;
        } else {
            out.insert(out.end(), {XAIE_IO_BLOCKWRITE, 0, w[i + 2], (uint32_t)(4 + run) * 4});
            for (size_t k = i; k < j; k += WRITE_WORDS) out.push_back(w[k + 4]);
            count++;
        }
        i = j;
    }
    out[2] = count;
    out[3] = (uint32_t)out.size() * 4;
    seq->from_vector(out);
}

/// One call's shape. x_words / y_elems / w_bytes: offsets into the three buffers.
struct call_t {
    uint32_t rounds;      //!< R: 256-row rounds, <= MAX_ROUNDS
    uint32_t kc;          //!< K / 128, <= KC_SINGLE
    uint32_t nb;          //!< N blocks of 1024 columns
    uint32_t ldy;         //!< row pitch of y in elements (>= 1024 nb); unused with act 2
    uint32_t act;         //!< 0 none, 1 GELU (tanh form), 2 SwiGLU (see below), 3 as 2 with lo * hi, 4 GELU to bfp16,
                          //!< 5 as 4 in the w layout (see below)
    size_t x_words = 0;   //!< first 16-row block of x
    uint32_t xp = 0;      //!< x's 16-row block pitch in words (0: KC x 576), to read chunks of a wider x
    size_t w_words = 0;   //!< first N block of w
    size_t y_elems = 0;   //!< y[0][0] of this call; act 2: 2 x the word offset of the next product's x chunk 0
    /// act 2: column c of an N block holds 64 gate columns (lo half) and the 64 up columns of the same hidden
    /// channels (hi half), so N block j makes the next product's x chunks 4 j .. 4 j + 3 (512 channels), written
    /// as bfp16 into y in the x layout above; ldx is that x's 16-row block pitch in words (its KC x 576).
    /// act 4: GELU of column c, all 128 columns: N block j makes the next product's x chunks 8 j .. 8 j + 7.
    /// act 5: the same GELU (the kernel runs act 4) written as the w of a transposed product, its columns the rows of
    /// this call: chunk h = 8 j + c goes to part h / ldx (ldx chunks each) as its chunk h % ldx. Part p starts
    /// p x NT x 8 x ldx x W_CHUNK_WORDS words after y_elems / 2 (NT: the call's rows in 1024-column blocks); each half's
    /// 64 biases are left as they are (zero).
    uint32_t ldx = 0;
    cache_flag_t x_cache = normal_cache;   //!< x is read once per N block
    bool stream = false;  //!< stream mode even if the panel fits (KC > KC_SINGLE always streams)
    bool hybrid = true;   //!< KC <= KC_DOUBLE: round 1 sends each chunk as it lands (false: after the whole panel)
    bool split = true;    //!< stream mode with one N block, R >= 2: keep what fits of the panel resident
};

inline bool streams(const call_t& c) { return c.stream || c.kc > KC_SINGLE; }
inline bool hybrids(const call_t& c) { return c.hybrid && !streams(c) && c.kc <= KC_DOUBLE; }
/// Split mode's streamed chunks per round (0: not split mode).
inline uint32_t split_q(const call_t& c) {
    const uint32_t q = (c.kc - SPLIT_RES_MAX + 3) / 4 * 4;
    return c.split && c.kc > KC_SINGLE && q <= SPLIT_Q_MAX && c.nb == 1 && c.rounds >= 2 ? q : 0;
}

inline size_t x_bytes(uint32_t m_pad, uint32_t K) { return (size_t)m_pad / 16 * (K / 128) * X_BLOCK_WORDS * 4; }
inline size_t w_bytes(uint32_t N, uint32_t K) { return (size_t)N / 128 * (K / 128) * W_CHUNK_WORDS * 4; }

/// The commands of one call, appended to seq's: y (bf16), x (bfp16) and w (bfp16 + bias) are arguments ay, ax and aw.
/// They end with the wait for the call's whole y, so the next call's writes (RTPs, memtile BDs) start after it.
inline void emit_gemm(npu_sequence* seq, const call_t& c, int ay, int ax, int aw) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    assert(c.rounds >= 1 && c.rounds <= MAX_ROUNDS);
    const bool stream = streams(c);
    assert(c.kc >= 1 && c.nb >= 1);
    assert(!stream || (c.kc % 4 == 0 && c.kc * c.rounds <= MAX_QUEUE_REPEAT));
    assert((uint64_t)16 * c.kc * X_BLOCK_WORDS <= (1u << 20));   // x round stride, in words
    const bool wt = c.act == 5, gx = c.act == 4 || wt, glu = c.act == 2 || c.act == 3 || gx;
    const uint32_t xp = c.xp ? c.xp : c.kc * X_BLOCK_WORDS;
    assert(xp >= c.kc * X_BLOCK_WORDS && (uint64_t)16 * xp <= (1u << 20));
    if (wt) {
        assert(c.ldx >= 1 && (uint64_t)c.ldx * W_CHUNK_WORDS <= (1u << 20) && c.y_elems % 2 == 0);
    } else if (glu) {
        assert(c.ldx >= (gx ? 8 : 4) * c.nb * X_BLOCK_WORDS && c.y_elems % 2 == 0);
        assert((uint64_t)16 * c.ldx <= (1u << 20));   // y round stride, in words
    } else {
        assert(c.ldy % 2 == 0 && c.ldy >= BLOCK_COLS * c.nb);
        assert((uint64_t)128 * c.ldy <= (1u << 20));   // y round stride, in words
    }
    const uint32_t R = c.rounds, KC = c.kc;
    const bool two_panels = !stream && KC <= KC_DOUBLE, hybrid = hybrids(c);
    const uint32_t panel_words = KC * W_CHUNK_WORDS;
    // ring slots divide the chunks of one N block, so a slot sequence restarted per task lands on
    // the same addresses as one carried over
    const uint32_t slots = (KC * R) % 8 == 0 ? 8 : 4;
    const uint32_t Q = split_q(c), P = KC - Q, NQ = Q / SPLIT_G, SLOT = SPLIT_G * W_CHUNK_WORDS;
    const bool split = Q > 0;

    for (int row = 2; row < 6; row++)
        for (uint32_t col = 0; col < COLUMNS; col++) {
            const npu_tiles t = get_tile(row, col);
            seq->rtp_write(t, CT_RTP_ADDR, KC);
            seq->rtp_write(t, CT_RTP_ADDR + 4, R * c.nb);
            seq->rtp_write(t, CT_RTP_ADDR + 8, wt ? 4 : c.act);
        }

    // memtile weight path. Panel b: S2MM0 fills it once per N block, then MM2S0 (lo halves) and MM2S1
    // (hi halves) send it R times each (start-queue repeats; the descriptor's locks run on every repeat).
    // The fill takes 2R producer credits and gives 2R consumer credits; each repeat of either channel takes
    // one consumer credit and returns one producer credit. A channel's task has exactly R repeats, so
    // neither channel can use the other's credits.
    // Stream mode: S2MM0 fills one slot per chunk (takes a free slot, gives "lo ready"), MM2S0 sends its
    // lo half (gives "hi ready"), MM2S1 its hi half (frees the slot). One descriptor per channel, its
    // iteration walks the ring, the start-queue repeat runs it once per chunk.
    // Hybrid mode (two panels): S2MM0 fills the panel chunk by chunk (gives "lo ready"); round 1 sends each
    // chunk as it lands (MM2S0: takes "lo ready", gives "hi ready"; MM2S1 takes "hi ready"), rounds 2..R
    // send the resident panel without locks. No lock guards the refill: the host has waited for y of
    // N block j - 2, the panel's previous user, before it pushes block j.
    // Split mode: S2MM0 fills the P resident chunks once, one by one (gives "res lo"), then Q chunks per round
    // into the ring (stream mode's locks, 2 free slots). Round 1 sends each resident chunk as it lands (MM2S0:
    // takes "res lo", gives "res hi"; MM2S1 takes "res hi"), later rounds send them without locks; every round
    // ends with the ring chain. The resident chunks are only ever read once landed, the ring is lock-guarded.
    auto bd_word = [](uint32_t bd, uint32_t w) { return MT_BD_BASE + MT_BD_STRIDE * bd + 4 * w; };
    // a column's descriptors are collected and written in BD order after its locks (merge_writes then makes each run
    // of neighbouring descriptors one block write); none of them is in use while the call's commands run
    uint32_t bds[48][8];
    uint64_t bd_set = 0;
    auto put_bd = [&](uint32_t bd, const uint32_t* v) {
        assert(bd < 48);
        std::memcpy(bds[bd], v, sizeof bds[bd]);
        bd_set |= 1ull << bd;
    };
    auto flush_bds = [&](npu_tiles mt) {
        for (uint32_t bd = 0; bd < 48; bd++)
            if (bd_set >> bd & 1)
                for (uint32_t w = 0; w < 8; w++) seq->rtp_write(mt, bd_word(bd, w), bds[bd][w]);
        bd_set = 0;
    };
    auto program_column = [&](npu_tiles mt) {   // its locks, and its descriptors into bds
        // y out: bf16 sends each row block whole (64 rows x 128 columns); act 2 sends the first 1152 B of each
        // strip, where the kernel left its bfp16 half chunk (act 4: the first 2304 B, a whole chunk)
        const uint32_t yw = gx ? X_BLOCK_WORDS : X_BLOCK_WORDS / 2;
        for (uint32_t r = 0; r < CORE_ROWS; r++) {
            const uint32_t base = MT_OWN_WORDS + MT_Y_ROW_WORDS * r;
            const uint32_t next = r + 1 < CORE_ROWS ? (1u << 19) | (MT_YOUT_BD[r + 1] << 20) : 0;
            const uint32_t lock = mt_lock_word(4 + r, 4, r, 4);
            const uint32_t bd_bf16[8] = {MT_Y_ROW_WORDS, base | next, 0, 0, 0, 0, 0, lock};
            const uint32_t bd_glu[8] = {4 * yw, base | next, mt_dim(yw, 1), mt_dim(4, MT_Y_STRIP_WORDS), 0, 0, 0, lock};
            put_bd(MT_YOUT_BD[r], glu ? bd_glu : bd_bf16);
        }
        if (split) {
            for (uint32_t lk : {MT_RING_LO, MT_RING_HI, MT_RES_LO, MT_RES_HI})
                seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * lk, 0);
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_RING_FREE, 2);
            const uint32_t base = MT_OWN_WORDS + MT_PANEL_ADDR[0] / 4, ring = base + P * W_CHUNK_WORDS;
            const uint32_t itp = mt_iter(P, W_CHUNK_WORDS);
            const uint32_t f_res[8] = {W_CHUNK_WORDS, base, 0, 0, 0, 0, itp, mt_release_word(MT_RES_LO, 1)};
            const uint32_t f_ring[8] = {SLOT, ring, 0, 0, 0, 0, mt_iter(2, SLOT), mt_lock_word(MT_RING_FREE, 1, MT_RING_LO, 1)};
            put_bd(MT_S2MM0_BD[0], f_res);
            put_bd(MT_S2MM0_BD[1], f_ring);
            for (uint32_t h = 0; h < 2; h++) {
                const uint32_t* chain = MT_SPLIT_CHAIN[h];
                const uint32_t res1[8] = {W_HALF_WORDS, base + h * W_HALF_WORDS, 0, 0, 0, 0, itp,
                                          h ? mt_acquire_word(MT_RES_HI, 1) : mt_lock_word(MT_RES_LO, 1, MT_RES_HI, 1)};
                const uint32_t resn[8] = {P * W_HALF_WORDS, (base + h * W_HALF_WORDS) | (1u << 19) | (chain[0] << 20),
                                          mt_dim(584, 1), mt_dim(4, 584), mt_dim(P, W_CHUNK_WORDS), 0, 0, 1u << 31};
                put_bd(h ? MT_HI_BD[0] : MT_LO_BD[0], res1);
                put_bd(h ? MT_HI_BD[1] : MT_LO_BD[1], resn);
                for (uint32_t i = 0; i < NQ; i++) {
                    const uint32_t next = i + 1 < NQ ? (1u << 19) | (chain[i + 1] << 20) : 0;
                    const uint32_t bd[8] = {SPLIT_G * W_HALF_WORDS, (ring + (i % 2) * SLOT + h * W_HALF_WORDS) | next,
                                            mt_dim(584, 1), mt_dim(4, 584), mt_dim(SPLIT_G, W_CHUNK_WORDS), 0, 0,
                                            h ? mt_lock_word(MT_RING_HI, 1, MT_RING_FREE, 1)
                                              : mt_lock_word(MT_RING_LO, 1, MT_RING_HI, 1)};
                    put_bd(chain[i], bd);
                }
            }
            return;
        }
        if (stream) {
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_RING_FREE, slots);
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_RING_LO, 0);
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_RING_HI, 0);
            const uint32_t base = MT_OWN_WORDS + MT_PANEL_ADDR[0] / 4, it = mt_iter(slots, W_CHUNK_WORDS);
            const uint32_t fill[8] = {W_CHUNK_WORDS, base, 0, 0, 0, 0, it, mt_lock_word(MT_RING_FREE, 1, MT_RING_LO, 1)};
            const uint32_t lo[8] = {W_HALF_WORDS, base, 0, 0, 0, 0, it, mt_lock_word(MT_RING_LO, 1, MT_RING_HI, 1)};
            const uint32_t hi[8] = {W_HALF_WORDS, base + W_HALF_WORDS, 0, 0, 0, 0, it, mt_lock_word(MT_RING_HI, 1, MT_RING_FREE, 1)};
            put_bd(MT_S2MM0_BD[0], fill);
            put_bd(MT_LO_BD[0], lo);
            put_bd(MT_HI_BD[0], hi);
            return;
        }
        if (hybrid) {
            for (uint32_t b = 0; b < 2; b++) {
                seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_CHUNK_LO[b], 0);
                seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_CHUNK_HI[b], 0);
                const uint32_t base = MT_OWN_WORDS + MT_PANEL_ADDR[b] / 4, it = mt_iter(KC, W_CHUNK_WORDS);
                const uint32_t fill[8] = {W_CHUNK_WORDS, base, 0, 0, 0, 0, it, mt_release_word(MT_CHUNK_LO[b], 1)};
                const uint32_t lo[8] = {W_HALF_WORDS, base, 0, 0, 0, 0, it, mt_lock_word(MT_CHUNK_LO[b], 1, MT_CHUNK_HI[b], 1)};
                const uint32_t hi[8] = {W_HALF_WORDS, base + W_HALF_WORDS, 0, 0, 0, 0, it, mt_acquire_word(MT_CHUNK_HI[b], 1)};
                put_bd(MT_S2MM0_BD[b], fill);
                put_bd(MT_LO_BD[b], lo);
                put_bd(MT_HI_BD[b], hi);
                for (uint32_t h = 0; h < 2 && R > 1; h++) {
                    const uint32_t send[8] = {KC * W_HALF_WORDS, base + h * W_HALF_WORDS,
                                              mt_dim(584, 1), mt_dim(4, 584), mt_dim(KC, W_CHUNK_WORDS), 0, 0, 1u << 31};
                    const uint32_t bd = h ? MT_HI_PANEL_BD[b] : MT_LO_PANEL_BD[b];
                    put_bd(bd, send);
                }
            }
            return;
        }
        for (uint32_t b = 0; b < (two_panels ? 2u : 1u); b++) {
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_PANEL_PROD[b], 2 * R);
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_PANEL_CONS[b], 0);
            const uint32_t base = MT_OWN_WORDS + MT_PANEL_ADDR[b] / 4;
            const uint32_t fill[8] = {panel_words, base, 0, 0, 0, 0, 0,
                                      mt_lock_word(MT_PANEL_PROD[b], 2 * (int)R, MT_PANEL_CONS[b], 2 * (int)R)};
            put_bd(MT_S2MM0_BD[b], fill);
            for (uint32_t h = 0; h < 2; h++) {
                // [kc][lo | hi] -> one half of every chunk: 584 x 4 contiguous words, then the next chunk
                const uint32_t send[8] = {KC * W_HALF_WORDS, base + h * W_HALF_WORDS,
                                          mt_dim(584, 1), mt_dim(4, 584), mt_dim(KC, W_CHUNK_WORDS), 0, 0,
                                          mt_lock_word(MT_PANEL_CONS[b], 1, MT_PANEL_PROD[b], 1)};
                const uint32_t bd = h ? MT_HI_BD[b] : MT_LO_BD[b];
                put_bd(bd, send);
            }
        }
    };
    for (uint32_t col = 0; col < COLUMNS; col++) {
        program_column(get_tile(1, col));
        flush_bds(get_tile(1, col));
    }

    for (uint32_t j = 0; j < c.nb; j++) {
        const uint32_t b = two_panels ? (j & 1) : 0;
        const uint32_t o = (j & 1) * 4;
        const uint32_t fills = stream ? KC * R : hybrid ? KC : 1, sends = stream ? KC * R : hybrid ? KC : R;
        for (uint32_t col = 0; col < COLUMNS; col++) {
            const npu_tiles mt = get_tile(1, col);
            if (split) {
                seq->rtp_write(mt, MT_S2MM0_QUEUE, ((P - 1) << 16) | MT_S2MM0_BD[0]);
                seq->rtp_write(mt, MT_S2MM0_QUEUE, ((NQ * R - 1) << 16) | MT_S2MM0_BD[1]);
                seq->rtp_write(mt, MT_MM2S0_QUEUE, ((P - 1) << 16) | MT_LO_BD[0]);
                seq->rtp_write(mt, MT_MM2S1_QUEUE, ((P - 1) << 16) | MT_HI_BD[0]);
                seq->rtp_write(mt, MT_MM2S0_QUEUE, MT_SPLIT_CHAIN[0][0]);
                seq->rtp_write(mt, MT_MM2S1_QUEUE, MT_SPLIT_CHAIN[1][0]);
                seq->rtp_write(mt, MT_MM2S0_QUEUE, ((R - 2) << 16) | MT_LO_BD[1]);
                seq->rtp_write(mt, MT_MM2S1_QUEUE, ((R - 2) << 16) | MT_HI_BD[1]);
                seq->rtp_write(mt, MT_MM2S2_QUEUE, ((R - 1) << 16) | MT_YOUT_BD[0]);
                continue;
            }
            seq->rtp_write(mt, MT_S2MM0_QUEUE, ((fills - 1) << 16) | MT_S2MM0_BD[b]);
            seq->rtp_write(mt, MT_MM2S0_QUEUE, ((sends - 1) << 16) | MT_LO_BD[b]);
            seq->rtp_write(mt, MT_MM2S1_QUEUE, ((sends - 1) << 16) | MT_HI_BD[b]);
            seq->rtp_write(mt, MT_MM2S2_QUEUE, ((R - 1) << 16) | MT_YOUT_BD[0]);
            if (hybrid && R > 1) {
                seq->rtp_write(mt, MT_MM2S0_QUEUE, ((R - 2) << 16) | MT_LO_PANEL_BD[b]);
                seq->rtp_write(mt, MT_MM2S1_QUEUE, ((R - 2) << 16) | MT_HI_PANEL_BD[b]);
            }
        }
        for (uint32_t col = 0; col < COLUMNS; col++) {
            // weights: the column's whole panel of this N block (stream mode: once per round)
            seq->npu_dma_memcpy_nd(4, aw, MM2S, IT[col], npu_bd_id(0 + o), it_channel_0,
                {0, 0, 0, (uint32_t)(c.w_words + ((size_t)j * COLUMNS + col) * panel_words)},
                {stream && !split ? R : 1, 1, 1, panel_words}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
            if (split)   // rounds 2 .. R: the ring chunks only
                seq->npu_dma_memcpy_nd(4, aw, MM2S, IT[col], npu_bd_id(3), it_channel_0,
                    {0, 0, 0, (uint32_t)(c.w_words + (size_t)col * panel_words + P * W_CHUNK_WORDS)},
                    {R - 1, 1, 1, Q * W_CHUNK_WORDS}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
            if (wt) {
                // y: 16-row block b of round t is the w's 16 columns 16 t + b of chunk h: 8-block group 2 t + b / 8 (a
                // column's chunks), half b / 4 % 2, sub-block b % 4 (one call's 2 R groups are consecutive columns)
                const uint32_t h = 8 * j + col, nt = (R * ROUND_ROWS + BLOCK_COLS - 1) / BLOCK_COLS;
                const size_t part = (size_t)nt * COLUMNS * c.ldx * W_CHUNK_WORDS;
                seq->npu_dma_memcpy_nd(4, ay, S2MM, IT[col], npu_bd_id(2 + o), it_channel_0,
                    {0, 0, 0, (uint32_t)(c.y_elems / 2 + h / c.ldx * part + (size_t)(h % c.ldx) * W_CHUNK_WORDS)},
                    {2 * R, 2, 4, X_BLOCK_WORDS}, {c.ldx * W_CHUNK_WORDS, W_HALF_WORDS, X_BLOCK_WORDS, 1}, -1, 0, true);
            } else if (gx) {
                // y: R rounds of 16 row blocks of x chunk 8 j + col
                seq->npu_dma_memcpy_nd(4, ay, S2MM, IT[col], npu_bd_id(2 + o), it_channel_0,
                    {0, 0, 0, (uint32_t)(c.y_elems / 2 + ((size_t)8 * j + col) * X_BLOCK_WORDS)},
                    {R, 1, 16, X_BLOCK_WORDS}, {16 * c.ldx, 0, c.ldx, 1}, -1, 0, true);
            } else if (glu) {
                // y: R rounds of 16 row blocks, each half (column parity) of x chunk 4 j + col / 2
                seq->npu_dma_memcpy_nd(4, ay, S2MM, IT[col], npu_bd_id(2 + o), it_channel_0,
                    {0, 0, 0, (uint32_t)(c.y_elems / 2 + ((size_t)4 * j + col / 2) * X_BLOCK_WORDS + (col % 2) * X_BLOCK_WORDS / 2)},
                    {R, 1, 16, X_BLOCK_WORDS / 2}, {16 * c.ldx, 0, c.ldx, 1}, -1, 0, true);
            } else {
                // y: R rounds of 256 rows x the column's 128 columns
                seq->npu_dma_memcpy_nd(4, ay, S2MM, IT[col], npu_bd_id(2 + o), it_channel_0,
                    {0, 0, 0, (uint32_t)((c.y_elems + (size_t)j * BLOCK_COLS + 128 * col) / 2)},
                    {R, 1, ROUND_ROWS, 64}, {128 * c.ldy, 0, c.ldy / 2, 1}, -1, 0, true);
            }
        }
        for (uint32_t r = 0; r < CORE_ROWS; r++) {
            // x of core row r: per round, per kc, its 4 strips (16-row blocks 16 t + 4 r + s)
            seq->npu_dma_memcpy_nd(4, ax, MM2S, IT[r], npu_bd_id(1 + o), it_channel_1,
                {0, 0, 0, (uint32_t)(c.x_words + (size_t)4 * r * xp)},
                {R, KC, 4, X_BLOCK_WORDS}, {16 * xp, X_BLOCK_WORDS, xp, 1},
                -1, 0, false, c.x_cache);
        }
        if (j > 0)
            for (uint32_t col = 0; col < COLUMNS; col++) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
    }
    for (uint32_t col = 0; col < COLUMNS; col++) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
}

/// Arguments: 0 = y (bf16), 1 = x (bfp16), 2 = w (bfp16 + bias).
inline void gen_gemm(npu_sequence* seq, const call_t& c) {
    seq->clear_cmds();
    emit_gemm(seq, c, 0, 1, 2);
    seq->cmds2seq();
    merge_writes(seq);
}

/// Two calls in one sequence, the second reading what the first wrote: a gate+up product (act 2) whose hidden chunks
/// are the x of w2's product. Arguments: 0 = y of w2, 1 = x of gate+up, 2 = its w, 3 = the hidden (y of the first,
/// x of the second), 4 = w2. The cores read a call's RTPs only once its first W chunk has landed, after the first
/// call's y is whole.
inline void gen_chain(npu_sequence* seq, const call_t& c1, const call_t& c2) {
    seq->clear_cmds();
    emit_gemm(seq, c1, 3, 1, 2);
    emit_gemm(seq, c2, 0, 3, 4);
    seq->cmds2seq();
    merge_writes(seq);
}

/// Two calls in one sequence on the same x: a lo * hi product (act 3, a gated conv's b x) into one buffer, then a plain
/// product (its c) into y. Arguments as gen_chain's: 0 = y of the second, 1 = x of both, 2 = w of the first, 3 = its out,
/// 4 = w of the second.
inline void gen_pair(npu_sequence* seq, const call_t& c1, const call_t& c2) {
    seq->clear_cmds();
    emit_gemm(seq, c1, 3, 1, 2);
    emit_gemm(seq, c2, 0, 1, 4);
    seq->cmds2seq();
    merge_writes(seq);
}

}  // namespace q4m_vgemm_seq
