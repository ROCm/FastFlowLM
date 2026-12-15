// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file parakeet_tdt_npu_seq.hpp
/// \brief Run sequences of the fused Parakeet encoder block (FLM_Xclbin/parakeet_tdt/block_fused, block_fused.xclbin): the
///        products of a Conformer block and its glue passes (LayerNorm, residual adds, conv module) as kernel modes of one
///        core program. A copy of that folder's host/seq_gen.hpp (minus its test runs) and host/glue_seq.hpp, in this
///        engine's namespace.
///
/// A run is a list of passes whose activations stay in the memtiles. Memtile m = 2 r + h holds the rows of core row r
/// (S strips of 16, row r 16 S + 16 s + i) and, of every 512-column block j, the columns 512 j + 256 h + [0, 256).
///   bfp16 activations (an x, or an act 2 / 3 y): [j][s][q 2][16 rows x 128 k = 2304 B], 128-k chunk 4 j + 2 h + q.
///   bf16 activations (act 0 y): [j][s][core column % 4][16 rows][64 columns].
///   weights: memtile c streams the 64 columns of array column c, chunks of 64 columns x 128 k (9216 B) in the order
///            [product][N block][k chunk]; even chunks over shim MM2S 0, odd ones over MM2S 1, into a ring of 6 slots
///            per parity. Glue passes put their params and "column slabs" (DDR tensors in per-column order) on the same ring.
/// Arguments: 0 out (read-back, then 8 x 16 fence words per memtile), 1 in (load), 2 weights, 3 slabs, 4 params.
/// Waits: every y descriptor counts its strips on a lock of its channel, and a fence (4 chained one-word memtile
/// descriptors, each waiting for its channel's count) sends 4 words to the shim, whose S2MM token the host waits for.
#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <deque>
#include <utility>
#include <vector>

#include "npu_utils/npu_utils.hpp"

namespace parakeet_tdt_seq {
static constexpr uint32_t COLUMNS = 8, CORE_ROWS = 4, MAX_STRIPS = 6, BLOCK_COLS = 512;
static constexpr uint32_t CT_RTP_ADDR = 64000, RTP_SLOT_BYTES = 32;
static constexpr uint32_t CHUNK_WORDS = 2304;    // a weight chunk: 64 columns x 128 k bfp16
static constexpr uint32_t STRIP_WORDS = 576;     // an x strip: 16 rows x 128 k bfp16
static constexpr uint32_t HALF_WORDS = 288;      // a core's bfp16 y: 16 rows x 64 k
static constexpr uint32_t YCORE_WORDS = 512;     // what a core sends per strip: 16 rows x 64 columns bf16
static constexpr uint32_t W_SLOTS = 6;           // weight ring slots per parity

// memtile memory (bytes)
static constexpr uint32_t MT_W = 0, MT_XA = 110592, MT_BIG = 165888, MT_Y = 387072, MT_JUNK = 485376, MT_END = 486400;

// memtile registers
static constexpr uint32_t MT_BD_BASE = 0xA0000, MT_BD_STRIDE = 0x20, MT_LOCK_BASE = 0xC0000, MT_LOCK_STRIDE = 0x10;
static constexpr uint32_t MT_OWN = 0x80000 / 4, MT_EAST = 0x100000 / 4, MT_OWN_LOCK = 64;
static constexpr uint32_t MT_S2MM_CTRL = 0xA0600, MT_S2MM_QUEUE = 0xA0604, MT_MM2S_QUEUE = 0xA0634;
// descriptors: even channels use 0-23, odd ones 24-47
static constexpr uint32_t BD_W_IN_E = 0, BD_W_OUT_E = 1, BD_W_OUT_O = 2, BD_JUNK_E = 3, BD_LOAD = 12;
static constexpr uint32_t BD_W_IN_O = 24, BD_JUNK_O = 25, BD_READ = 30, BD_FENCE[2] = {32, 36}, BD_LOAD_FENCE = 40;
static constexpr uint32_t BD_Y[2][4] = {{4, 26, 5, 27}, {8, 28, 9, 29}};   // [set][S2MM 2 + k]
static constexpr uint32_t BD_X_OWN[2] = {6, 10}, BD_X_EAST[2] = {7, 11};
static constexpr uint32_t L_FREE_E = 0, L_READY_E = 1, L_FREE_O = 2, L_READY_O = 3, L_Y = 4, L_LOAD = 8;   // L_Y + k: S2MM 2 + k
// shim descriptors per column
static constexpr uint32_t SH_W_E = 0, SH_W_O = 1, SH_LOAD = 2, SH_READ = 3, SH_FENCE[2] = {4, 5}, SH_LOAD_FENCE = 6;
static constexpr uint32_t SH_W[2][2] = {{SH_W_E, SH_W_O}, {7, 8}};   // [segment % 2][parity]
static constexpr uint32_t FENCE_WORDS = 16;   // per memtile, after the read-back area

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
inline uint32_t mt_next(uint32_t bd) { return (1u << 19) | (bd << 20); }
static constexpr uint32_t MT_VALID = 1u << 31;

/// One product: x from a memtile region, y into one.
struct prod_t {
    uint32_t k = 1024, n = 1024;  //!< K, N (multiples of 512)
    uint32_t act = 0;             //!< 0: bf16 y; 2: bfp16 y (the next product's x); 3: 2 after SiLU
    uint32_t x_at = MT_XA, y_at = MT_Y;   //!< memtile byte addresses of the x and y regions
    uint32_t nb() const { return n / BLOCK_COLS; }
    uint32_t kc() const { return k / 128; }
    uint32_t chunks() const { return nb() * kc(); }   //!< weight chunks per array column
};


/// bytes of a bfp16 region with K columns / a bf16 region with N columns, per memtile
inline uint32_t bfp16_bytes(uint32_t K, uint32_t S) { return K / BLOCK_COLS * S * 2 * STRIP_WORDS * 4; }
inline uint32_t bf16_bytes(uint32_t N, uint32_t S) { return N / BLOCK_COLS * S * 4 * YCORE_WORDS * 4; }

/// Register writes to consecutive registers of one memtile BD or one core RTP slot become blockwrites (runs of 1-2
/// words stay write32: HRX rejects shorter blockwrites). Same registers, values and order.
inline void merge_sequence(npu_sequence& seq) {
    constexpr uint32_t OPC_WRITE = 0, OPC_BLOCKWRITE = 1, OPC_MASKWRITE = 3;
    auto group_of = [](uint32_t off, uint32_t& g) {
        struct range { uint32_t lo, hi, bytes; };
        static constexpr range ranges[] = {{0xA0000, 0xA0600, 0x20}, {CT_RTP_ADDR, CT_RTP_ADDR + 2 * RTP_SLOT_BYTES, RTP_SLOT_BYTES}};
        for (const range& r : ranges)
            if (off >= r.lo && off < r.hi) {
                g = (off - r.lo) / r.bytes + (r.lo << 4);
                return true;
            }
        return false;
    };
    auto op_len = [](const uint32_t* w, size_t i) -> size_t {
        const uint32_t op = w[i] & 0xFF;
        if (op == OPC_WRITE) return 6;
        if (op == OPC_BLOCKWRITE) return w[i + 3] / 4;
        if (op == OPC_MASKWRITE) return 7;
        return w[i + 1] / 4;
    };
    auto [w, n] = seq.dump();
    std::vector<uint32_t> out(w, w + 4);
    uint32_t count = 0;
    uint32_t run_addr = 0, run_group = 0, run_tile = 0;
    std::vector<uint32_t> run;
    auto flush = [&] {
        if (run.empty()) return;
        if (run.size() < 3) {
            for (size_t k = 0; k < run.size(); k++) out.insert(out.end(), {OPC_WRITE, 0, run_addr + 4 * (uint32_t)k, 0, run[k], 24});
            count += (uint32_t)run.size();
        } else {
            out.insert(out.end(), {OPC_BLOCKWRITE, 0, run_addr, (uint32_t)(4 + run.size()) * 4});
            out.insert(out.end(), run.begin(), run.end());
            count++;
        }
        run.clear();
    };
    size_t i = 4;
    while (i < n) {
        const size_t len = op_len(w, i);
        if ((w[i] & 0xFF) == OPC_WRITE) {
            const uint32_t addr = w[i + 2], value = w[i + 4];
            uint32_t g = 0;
            if (group_of(addr & 0xFFFFF, g)) {
                if (!run.empty() && g == run_group && (addr >> 20) == run_tile && addr == run_addr + 4 * run.size()) {
                    run.push_back(value);
                } else {
                    flush();
                    run_addr = addr;
                    run_group = g;
                    run_tile = addr >> 20;
                    run.push_back(value);
                }
                i += len;
                continue;
            }
        }
        flush();
        out.insert(out.end(), w + i, w + i + len);
        count++;
        i += len;
    }
    flush();
    out[2] = count;
    out[3] = (uint32_t)(out.size() * 4);
    seq.from_vector(out);
}
static constexpr uint32_t MODE_LN = 16, MODE_CONV = 17;      // kernel/glue.h modes
static constexpr uint32_t GROUP = 3, RN_S = 6;                 // LN pass: most strips per group; RN region strips per j
static constexpr uint32_t MT_RN = MT_Y;                        // LN R units [j 2][s 6][k 4][512 words] (the Y region)
static constexpr uint32_t MT_ST = MT_END;                      // LN stats units [2][k 4][512 words] + 64 words read slack
/// LN pass groups of S strips: G groups of GS strips (SP = G GS >= S strips computed, the rest zero rows)
inline uint32_t ln_group_strips(uint32_t S) {
    return (S + (S + GROUP - 1) / GROUP - 1) / ((S + GROUP - 1) / GROUP);
}
inline uint32_t ln_groups(uint32_t S) { return (S + ln_group_strips(S) - 1) / ln_group_strips(S); }
inline uint32_t ln_strips(uint32_t S) { return ln_groups(S) * ln_group_strips(S); }
static constexpr uint32_t L_ST = 9;                            // memtile lock: stats units landed
static constexpr uint32_t SLAB_WORDS = 2048, SLAB_CHUNKS = 12; // per chunk; chunks per column (2 x MAX_STRIPS)
static constexpr uint32_t SLAB_COL_WORDS = SLAB_CHUNKS * SLAB_WORDS;
static constexpr uint32_t SLAB_WORDS_ALL = 8 * SLAB_COL_WORDS + 256;   // one slab tensor (+ window slack)
static constexpr uint32_t ARG_OUT = 0, ARG_IN = 1, ARG_W = 2, ARG_G = 3, ARG_P = 4;
static constexpr uint32_t MT_EAST_LOCK = 128;
// LN pass descriptors (single set): even bank 13-23, odd bank 31, 41-47
static constexpr uint32_t BD_LN_RST[4] = {13, 41, 16, 44}, BD_LN_ST1[4] = {14, 42, 17, 45}, BD_LN_X[4] = {15, 43, 18, 46};
static constexpr uint32_t BD_STX[4] = {19, 20, 21, 22}, BD_SYNC = 23, BD_READ_G = 31;
static constexpr uint32_t SH_READ_G = 15;
static constexpr uint32_t SH_POOL[2][5] = {{0, 7, 9, 11, 13}, {1, 8, 10, 12, 14}};

inline uint32_t mt_acquire_east(uint32_t acq_id, int acq_ge) {
    return (1u << 31) | (1u << 15) | ((uint32_t)(-acq_ge & 0x7F) << 8) | (MT_EAST_LOCK + acq_id);
}
inline uint32_t mt_lock_east_acq(uint32_t acq_id, int acq_ge) { return mt_acquire_east(acq_id, acq_ge); }

/// a source of ring chunks for one (column, parity) stream: n chunks of 2304 words, chunk i at off + i * stride (words)
struct stream_t {
    uint32_t arg = ARG_W;
    size_t off = 0;
    uint32_t n = 0, stride = CHUNK_WORDS;
};
/// one ring item: per column, per parity, up to two consecutive sources (e.g. params, then a slab)
struct item_t {
    stream_t s[8][2][4];
    uint32_t parts = 1;
    uint32_t chunks_per_parity() const {
        uint32_t n = 0;
        for (uint32_t i = 0; i < parts; i++) n += s[0][0][i].n;
        return n;
    }
};

/// a pass: a product (mode < 16) or an LN pass
struct pass_t {
    prod_t prod;                 //!< product: k, n, act, x_at, y_at; LN: act = 16
    item_t item;                 //!< its ring chunks
    bool x_xa = false;           //!< product: x from XA in the [s][j][q] layout (written by glue passes)
    uint32_t ln_flags = 0;       //!< LN: 1 residual, 2 two LayerNorms
    uint32_t t_rows = 0;         //!< conv: rows of the chunk (T)
    float ln_scale = 1.f;
    int readback_y = -1;         //!< after the pass: read back its Y region (N = 1024 bf16) to this slab (word offset in ARG_G); -1: no
    int readback_y2 = -1;        //!< the Y region's columns 1024 ... 2047 (pw1: the GLU gate) to this slab
    int readback_rn = -1;        //!< LN: read back the R units to this slab (word offset in ARG_G)
    bool wait_after = false;     //!< the host waits for this pass's read-back before the next pass's item is queued
};

inline uint32_t bf16_to_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

/// stream of a column slab tensor at word offset `slab` in ARG_G for (column c, parity par):
/// alternate = true: chunks g = par, par + 2, ... (n of them); false: all chunks g = 0, 1, ... (n) on this parity
inline stream_t slab_stream(size_t slab, uint32_t c, uint32_t par, uint32_t n, bool alternate) {
    stream_t t;
    t.arg = ARG_G;
    t.off = slab + (size_t)c * SLAB_COL_WORDS + (alternate ? par * SLAB_WORDS : 0);
    t.n = n;
    t.stride = alternate ? 2 * SLAB_WORDS : SLAB_WORDS;
    return t;
}

class flow_t {
   public:
    npu_sequence* seq;
    uint32_t S = 6, G = 2, GS = 3;
    size_t fence_words = 0;
    std::vector<pass_t> passes;

    flow_t(npu_sequence* s, uint32_t strips, size_t fence_w) : seq(s), S(strips), G(ln_groups(strips)), GS(ln_group_strips(strips)), fence_words(fence_w) {}

    void gen(bool merge = true, uint32_t load_bytes = 0, uint32_t load_at = 0, uint32_t in_pitch = 0, uint32_t read_at = 0,
             uint32_t read_bytes = 0, uint32_t out_pitch = 0, bool timer = false);

   private:
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    std::deque<int> pending;     // shim S2MM 0 tokens queued per column (same on all columns), oldest first: pass index or -1
    std::deque<std::pair<int, uint32_t>> shim_bd_busy[2];   // (consumer pass, bd) per parity
    uint32_t shim_pool_next[2] = {0, 0};
    size_t items_queued = 0, fences_waited = 0;

    npu_tiles mt(uint32_t m) const { return get_tile(1, m); }
    void bd(uint32_t m, uint32_t id, const std::array<uint32_t, 8>& d) {
        for (uint32_t w = 0; w < 8; w++) seq->rtp_write(mt(m), MT_BD_BASE + MT_BD_STRIDE * id + 4 * w, d[w]);
    }
    void push(uint32_t m, bool s2mm, uint32_t ch, uint32_t id, uint32_t repeat) {
        seq->rtp_write(mt(m), (s2mm ? MT_S2MM_QUEUE : MT_MM2S_QUEUE) + 8 * ch, ((repeat - 1) << 16) | id);
    }
    void wait_oldest() {
        for (uint32_t m = 0; m < COLUMNS; m++) seq->npu_dma_wait(IT[m], S2MM, it_channel_0);
        if (pending.front() >= 0) fences_waited = (size_t)pending.front() + 1;
        pending.pop_front();
    }
    void wait_fence_of(size_t p) {
        while (fences_waited <= p) wait_oldest();
    }
    void wait_all() {
        while (!pending.empty()) wait_oldest();
        rb_lo = rb_hi = 0;
        rb_inflight = false;
    }
    bool rb_inflight = false;   // a read-back still uses the read-back descriptors (one memtile BD, one shim BD)
    uint32_t rb_lo = 0, rb_hi = 0;   // memtile bytes of read-backs not waited for yet
    void note_readback(uint32_t lo, uint32_t hi) {
        rb_lo = rb_hi == 0 ? lo : std::min(rb_lo, lo);
        rb_hi = std::max(rb_hi, hi);
    }
    void token(int tag) {
        if (pending.size() >= 4) wait_oldest();
        pending.push_back(tag);
    }
    uint32_t shim_bd(uint32_t par, int consumer) {
        // a shim BD is free once its consumer pass's fence was waited
        while (true) {
            const uint32_t id = SH_POOL[par][shim_pool_next[par]];
            bool busy = false;
            for (auto& b : shim_bd_busy[par])
                if (b.second == id && (size_t)b.first >= fences_waited) busy = true;
            if (!busy) {
                shim_pool_next[par] = (shim_pool_next[par] + 1) % 5;
                shim_bd_busy[par].push_back({consumer, id});
                if (shim_bd_busy[par].size() > 8) shim_bd_busy[par].pop_front();
                return id;
            }
            wait_oldest();
        }
    }
    void write_rtp(size_t p);
    void queue_item(size_t p);
    void fence(size_t p, uint32_t count);
    void y_tasks_product(size_t p);
    void x_task_product(size_t p);
    void ln_tasks(size_t p);
    void conv_tasks(size_t p);
    void readback(uint32_t region_at, uint32_t s_rows, uint32_t j_stride_words, size_t slab);
};

inline void flow_t::write_rtp(size_t p) {
    const pass_t& c = passes[p];
    const uint32_t base = CT_RTP_ADDR + (uint32_t)(p % 2) * RTP_SLOT_BYTES;
    for (uint32_t row = 2; row < 6; row++)
        for (uint32_t col = 0; col < COLUMNS; col++) {
            const npu_tiles t = get_tile(row, col);
            seq->rtp_write(t, base, c.prod.kc());
            seq->rtp_write(t, base + 4, c.prod.nb());
            seq->rtp_write(t, base + 8, c.prod.act);
            seq->rtp_write(t, base + 12, c.prod.act == MODE_LN ? G * GS : S);
            seq->rtp_write(t, base + 16, c.prod.act == MODE_CONV ? c.t_rows : c.ln_flags);
            seq->rtp_write(t, base + 20, bf16_to_bits(c.ln_scale));
            seq->rtp_write(t, base + 28, GS);
        }
}

inline void flow_t::queue_item(size_t p) {
    const item_t& it = passes[p].item;
    const uint32_t half = it.chunks_per_parity();
    assert(half >= 1 && half <= 256);
    for (uint32_t m = 0; m < COLUMNS; m++) {
        push(m, true, 0, BD_W_IN_E, half);
        push(m, true, 1, BD_W_IN_O, half);
        push(m, false, 0, BD_W_OUT_E, half);
    }
    for (uint32_t part = 0; part < it.parts; part++)
        for (uint32_t par = 0; par < 2; par++) {
            const uint32_t id = shim_bd(par, (int)p);
            for (uint32_t m = 0; m < COLUMNS; m++) {
                const stream_t& s = it.s[m][par][part];
                if (s.stride == CHUNK_WORDS)
                    seq->npu_dma_memcpy_nd(4, s.arg, MM2S, IT[m], npu_bd_id(id), par ? it_channel_1 : it_channel_0, {0, 0, 0, (uint32_t)s.off},
                                           {1, 1, 1, s.n * CHUNK_WORDS}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
                else
                    seq->npu_dma_memcpy_nd(4, s.arg, MM2S, IT[m], npu_bd_id(id), par ? it_channel_1 : it_channel_0, {0, 0, 0, (uint32_t)s.off},
                                           {1, s.n, 4, CHUNK_WORDS / 4}, {0, s.stride, CHUNK_WORDS / 4, 1}, -1, 0, false, aggressive_cache);
            }
        }
    items_queued = p + 1;
}

inline void flow_t::fence(size_t p, uint32_t count) {
    const uint32_t set = p % 2;
    for (uint32_t m = 0; m < COLUMNS; m++) {
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t next = k < 3 ? mt_next(BD_FENCE[set] + k + 1) : 0;
            bd(m, BD_FENCE[set] + k, {1, (MT_OWN + MT_JUNK / 4) | next, 0, 0, 0, 0, 0, mt_acquire_word(L_Y + k, (int)count)});
        }
        push(m, false, 3, BD_FENCE[set], 1);
    }
    token((int)p);
    for (uint32_t m = 0; m < COLUMNS; m++)
        seq->npu_dma_memcpy_nd(4, ARG_OUT, S2MM, IT[m], npu_bd_id(SH_FENCE[set]), it_channel_0, {0, 0, 0, (uint32_t)(fence_words + m * FENCE_WORDS)},
                               {1, 1, 1, 4}, {0, 0, 0, 1}, -1, 0, true);
}

inline void flow_t::y_tasks_product(size_t p) {
    const prod_t& c = passes[p].prod;
    const uint32_t set = p % 2, ys = c.nb() * S;
    for (uint32_t m = 0; m < COLUMNS; m++)
        for (uint32_t k = 0; k < 4; k++) {
            if (c.act == 0) {
                bd(m, BD_Y[set][k], {YCORE_WORDS, MT_OWN + c.y_at / 4 + k * YCORE_WORDS, 0, 0, 0, 0, mt_iter(ys, 4 * YCORE_WORDS),
                                     mt_release_word(L_Y + k, 1)});
            } else {
                const uint32_t junk = k % 2 ? BD_JUNK_O : BD_JUNK_E;
                bd(m, BD_Y[set][k], {HALF_WORDS, (MT_OWN + c.y_at / 4 + k * HALF_WORDS) | mt_next(junk), 0, 0, 0, 0, mt_iter(ys, 2 * STRIP_WORDS),
                                     mt_release_word(L_Y + k, 1)});
            }
            push(m, true, 2 + k, BD_Y[set][k], ys);
        }
    fence(p, ys);
}

inline void flow_t::x_task_product(size_t p) {
    const pass_t& ps = passes[p];
    const prod_t& c = ps.prod;
    const uint32_t set = p % 2, nbk = c.k / BLOCK_COLS;
    for (uint32_t r = 0; r < CORE_ROWS; r++) {
        const uint32_t m = 2 * r, len = 2 * S * STRIP_WORDS;
        uint32_t d2 = mt_dim(STRIP_WORDS, 1), d3 = mt_dim(S, 2 * STRIP_WORDS), d4 = mt_dim(2, STRIP_WORDS), it = mt_iter(nbk, 2 * S * STRIP_WORDS);
        if (ps.x_xa) d3 = mt_dim(S, 4 * STRIP_WORDS), it = mt_iter(nbk, 2 * STRIP_WORDS);   // XA: [s][j][q][576]
        bd(m, BD_X_OWN[set], {len, (MT_OWN + c.x_at / 4) | mt_next(BD_X_EAST[set]), d2, d3, d4, 0, it, MT_VALID});
        bd(m, BD_X_EAST[set], {len, MT_EAST + c.x_at / 4, d2, d3, d4, 0, it, MT_VALID});
        push(m, false, 2, BD_X_OWN[set], nbk * c.nb());
    }
}

/// LN pass p: y units per channel and group: [stats], [R units (2 GS), stats] (residual) or [stats 1, R units, stats 2]
/// (two LayerNorms), then 2 GS bfp16 half strips into XA ([s][j][q][576 words]). The stats units go back over the x
/// stream to the 8 cores of the core row once the 4 + 4 units landed (lock L_ST of memtile 2 r and of its east neighbour).
inline void flow_t::ln_tasks(size_t p) {
    const pass_t& ps = passes[p];
    const bool res = ps.ln_flags & 1, two = ps.ln_flags & 2;
    const uint32_t units_x = 2 * GS, set = p % 2;
    const uint32_t st1 = MT_ST / 4, st2 = MT_ST / 4 + 4 * 512;
    for (uint32_t m = 0; m < COLUMNS; m++) {
        seq->rtp_write(mt(m), MT_LOCK_BASE + MT_LOCK_STRIDE * L_ST, 0);
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t q = k / 2, half = k % 2, junk = k % 2 ? BD_JUNK_O : BD_JUNK_E;
            const uint32_t bd_st2 = BD_Y[set][k];   // free: pass p's own product descriptor set
            bd(m, bd_st2, {512, MT_OWN + st2 + k * 512, 0, 0, 0, 0, 0, mt_release_word(L_ST, 1)});
            bd(m, BD_LN_RST[k], {2 * GS * 512, (MT_OWN + MT_RN / 4 + k * 512) | mt_next(bd_st2), mt_dim(512, 1), mt_dim(2, RN_S * 2048), mt_dim(GS, 2048), 0,
                                 mt_iter(G, GS * 2048), MT_VALID});
            bd(m, BD_LN_ST1[k], {512, (MT_OWN + st1 + k * 512) | mt_next(BD_LN_RST[k]), 0, 0, 0, 0, 0, mt_release_word(L_ST, 1)});
            bd(m, BD_LN_X[k], {HALF_WORDS, (MT_OWN + MT_XA / 4 + q * STRIP_WORDS + half * HALF_WORDS) | mt_next(junk), 0, 0, 0, 0,
                               mt_iter(units_x * G, 2 * STRIP_WORDS), mt_release_word(L_Y + k, 1)});
            for (uint32_t g = 0; g < G; g++) {
                push(m, true, 2 + k, two ? BD_LN_ST1[k] : res ? BD_LN_RST[k] : bd_st2, 1);
                push(m, true, 2 + k, BD_LN_X[k], units_x);
            }
        }
    }
    // stats exchange on memtile 2 r MM2S 2: the sync unit, then per group its own 4 units and the east memtile's 4
    for (uint32_t r = 0; r < CORE_ROWS; r++) {
        const uint32_t m = 2 * r, d0 = mt_dim(STRIP_WORDS, 1), d1 = mt_dim(4, 512);
        const uint32_t a = two ? st1 : st2;
        bd(m, BD_STX[0], {4 * STRIP_WORDS, (MT_OWN + a) | mt_next(BD_STX[1]), d0, d1, 0, 0, 0, mt_acquire_word(L_ST, 4)});
        bd(m, BD_STX[1], {4 * STRIP_WORDS, (MT_EAST + a) | (two ? mt_next(BD_STX[2]) : 0), d0, d1, 0, 0, 0, mt_acquire_east(L_ST, 4)});
        bd(m, BD_STX[2], {4 * STRIP_WORDS, (MT_OWN + st2) | mt_next(BD_STX[3]), d0, d1, 0, 0, 0, mt_acquire_word(L_ST, 4)});
        bd(m, BD_STX[3], {4 * STRIP_WORDS, MT_EAST + st2, d0, d1, 0, 0, 0, mt_acquire_east(L_ST, 4)});
        bd(m, BD_SYNC, {STRIP_WORDS, MT_OWN + MT_XA / 4, 0, 0, 0, 0, 0, MT_VALID});
        push(m, false, 2, BD_SYNC, 1);
        push(m, false, 2, BD_STX[0], G);
    }
    fence(p, units_x * G);
}

/// conv pass p: the sync unit, then per channel k the 2 S bfp16 half strips, j-major, into XA ([s][j][q][576 words])
inline void flow_t::conv_tasks(size_t p) {
    for (uint32_t r = 0; r < CORE_ROWS; r++) {
        bd(2 * r, BD_SYNC, {STRIP_WORDS, MT_OWN + MT_XA / 4, 0, 0, 0, 0, 0, MT_VALID});
        push(2 * r, false, 2, BD_SYNC, 1);
    }
    for (uint32_t m = 0; m < COLUMNS; m++)
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t q = k / 2, half = k % 2, junk = k % 2 ? BD_JUNK_O : BD_JUNK_E;
            const uint32_t ids[2] = {BD_LN_RST[k], BD_LN_X[k]};
            for (uint32_t j = 0; j < 2; j++) {
                bd(m, ids[j], {HALF_WORDS, (MT_OWN + MT_XA / 4 + j * 2 * STRIP_WORDS + q * STRIP_WORDS + half * HALF_WORDS) | mt_next(junk), 0, 0, 0, 0,
                               mt_iter(S, 4 * STRIP_WORDS), mt_release_word(L_Y + k, 1)});
                push(m, true, 2 + k, ids[j], S);
            }
        }
    fence(p, 2 * S);
}

/// memtile region [j 2][s < S][k 4][512 words] (j stride j_stride_words) of every memtile -> the column slab at `slab`
inline void flow_t::readback(uint32_t region_at, uint32_t s_rows, uint32_t j_stride_words, size_t slab) {
    if (rb_inflight) wait_all();   // its descriptors are rewritten below
    rb_inflight = true;
    for (uint32_t m = 0; m < COLUMNS; m++) {
        bd(m, BD_READ_G, {2 * s_rows * 2048, MT_OWN + region_at / 4, mt_dim(512, 1), mt_dim(4 * s_rows, 512), mt_dim(2, j_stride_words), 0, 0, MT_VALID});
        push(m, false, 3, BD_READ_G, 1);
    }
    token(-1);
    for (uint32_t m = 0; m < COLUMNS; m++) {
        const uint32_t r = m / 2, h = m % 2;
        seq->npu_dma_memcpy_nd(4, ARG_G, S2MM, IT[m], npu_bd_id(SH_READ_G), it_channel_0, {0, 0, 0, (uint32_t)(slab + 4 * h * SLAB_COL_WORDS + r * 512)},
                               {2, s_rows, 4, 512}, {SLAB_WORDS, 2 * SLAB_WORDS, SLAB_COL_WORDS, 1}, -1, 0, true);
    }
}

inline void flow_t::gen(bool merge, uint32_t load_bytes, uint32_t load_at, uint32_t in_pitch, uint32_t read_at, uint32_t read_bytes,
                        uint32_t out_pitch, bool timer) {
    seq->clear_cmds();
    if (timer)
        for (uint32_t row = 2; row < 6; row++)
            for (uint32_t col = 0; col < COLUMNS; col++) seq->rtp_write(get_tile(row, col), 0x32038, 1);
    write_rtp(0);
    if (passes.size() > 1) write_rtp(1);
    for (uint32_t row = 2; row < 6; row++)
        for (uint32_t col = 0; col < COLUMNS; col++) {
            seq->rtp_write(get_tile(row, col), CT_RTP_ADDR + 2 * RTP_SLOT_BYTES, 1);
            seq->rtp_write(get_tile(row, col), CT_RTP_ADDR + 2 * RTP_SLOT_BYTES + 4, row - 2);
        }
    if (load_bytes) {
        const uint32_t words = load_bytes / 4;
        for (uint32_t m = 0; m < COLUMNS; m++) {
            bd(m, BD_LOAD, {words, MT_OWN + load_at / 4, 0, 0, 0, 0, 0, mt_release_word(L_LOAD, 1)});
            push(m, true, 0, BD_LOAD, 1);
            seq->npu_dma_memcpy_nd(4, ARG_IN, MM2S, IT[m], npu_bd_id(SH_LOAD), it_channel_0, {0, 0, 0, m * in_pitch / 4}, {1, 1, 1, words},
                                   {0, 0, 0, 1}, -1, 0, false, normal_cache);
        }
    }
    for (uint32_t m = 0; m < COLUMNS; m++) {
        seq->rtp_write(mt(m), MT_LOCK_BASE + MT_LOCK_STRIDE * L_FREE_E, W_SLOTS);
        seq->rtp_write(mt(m), MT_LOCK_BASE + MT_LOCK_STRIDE * L_READY_E, 0);
        seq->rtp_write(mt(m), MT_LOCK_BASE + MT_LOCK_STRIDE * L_FREE_O, W_SLOTS);
        seq->rtp_write(mt(m), MT_LOCK_BASE + MT_LOCK_STRIDE * L_READY_O, 0);
        const uint32_t base = MT_OWN + MT_W / 4, it = mt_iter(W_SLOTS, 2 * CHUNK_WORDS);
        bd(m, BD_W_IN_E, {CHUNK_WORDS, base, 0, 0, 0, 0, it, mt_lock_word(L_FREE_E, 1, L_READY_E, 1)});
        bd(m, BD_W_IN_O, {CHUNK_WORDS, base + CHUNK_WORDS, 0, 0, 0, 0, it, mt_lock_word(L_FREE_O, 1, L_READY_O, 1)});
        bd(m, BD_W_OUT_E, {CHUNK_WORDS, base | mt_next(BD_W_OUT_O), 0, 0, 0, 0, it, mt_lock_word(L_READY_E, 1, L_FREE_E, 1)});
        bd(m, BD_W_OUT_O, {CHUNK_WORDS, base + CHUNK_WORDS, 0, 0, 0, 0, it, mt_lock_word(L_READY_O, 1, L_FREE_O, 1)});
        bd(m, BD_JUNK_E, {224, MT_OWN + MT_JUNK / 4, 0, 0, 0, 0, 0, MT_VALID});
        bd(m, BD_JUNK_O, {224, MT_OWN + MT_JUNK / 4, 0, 0, 0, 0, 0, MT_VALID});
    }
    if (load_bytes) {
        for (uint32_t m = 0; m < COLUMNS; m++) {
            bd(m, BD_LOAD_FENCE, {1, MT_OWN + MT_JUNK / 4, 0, 0, 0, 0, 0, mt_acquire_word(L_LOAD, 1)});
            push(m, false, 3, BD_LOAD_FENCE, 1);
        }
        token(-1);
        for (uint32_t m = 0; m < COLUMNS; m++)
            seq->npu_dma_memcpy_nd(4, ARG_OUT, S2MM, IT[m], npu_bd_id(SH_LOAD_FENCE), it_channel_0, {0, 0, 0, (uint32_t)(fence_words + m * FENCE_WORDS + 8)},
                                   {1, 1, 1, 1}, {0, 0, 0, 1}, -1, 0, true);
        wait_all();
    }
    const auto is_ln = [&](size_t p) { return passes[p].prod.act >= 16; };
    const auto ready_early = [&](size_t p) { return !is_ln(p); };   // product weights are static
    for (size_t p = 0; p < passes.size(); p++) {
        pass_t& ps = passes[p];
        if (is_ln(p)) {
            // its slabs: the previous pass's read-back (waited) and the R slab written earlier
            if (p > 0) wait_fence_of(p - 1);
            wait_all();
        }
        if (items_queued <= p) queue_item(p);
        if (is_ln(p)) {
            if (ps.prod.act == MODE_LN) ln_tasks(p);
            else conv_tasks(p);
        } else {
            const uint32_t y_end = ps.prod.y_at + (ps.prod.act ? bfp16_bytes(ps.prod.n, S) : bf16_bytes(ps.prod.n, S));
            if (rb_hi && ps.prod.y_at < rb_hi && y_end > rb_lo) wait_all();   // its y would land on a region still being read back
            y_tasks_product(p);
            const bool dep = p > 0 && (ps.prod.x_at == passes[p - 1].prod.y_at || is_ln(p - 1));
            if (dep && p > 0) wait_fence_of(p - 1);
            x_task_product(p);
        }
        const bool rb = ps.readback_y >= 0 || ps.readback_y2 >= 0 || ps.readback_rn >= 0;
        if (rb) {
            wait_fence_of(p);
            if (ps.readback_y >= 0) readback(ps.prod.y_at, S, S * 2048, (size_t)ps.readback_y);
            if (ps.readback_y2 >= 0) readback(ps.prod.y_at + 2 * S * 2048 * 4, S, S * 2048, (size_t)ps.readback_y2);
            note_readback(ps.prod.y_at, ps.prod.y_at + bf16_bytes(ps.prod.n, S));
            if (ps.readback_rn >= 0) readback(MT_RN, S, RN_S * 2048, (size_t)ps.readback_rn);
            if (ps.readback_rn >= 0) note_readback(MT_RN, MT_RN + 2 * RN_S * 2048 * 4);
        }
        if (p > 0) wait_fence_of(p - 1);
        if (p + 1 < passes.size()) {
            write_rtp(p + 1);
            if (ready_early(p + 1) && items_queued <= p + 1 && !rb && ps.item.parts <= 2) queue_item(p + 1);
        }
    }
    wait_all();
    if (read_bytes) {
        const uint32_t words = read_bytes / 4;
        for (uint32_t m = 0; m < COLUMNS; m++) {
            bd(m, BD_READ, {words, MT_OWN + read_at / 4, 0, 0, 0, 0, 0, MT_VALID});
            push(m, false, 3, BD_READ, 1);
            seq->npu_dma_memcpy_nd(4, ARG_OUT, S2MM, IT[m], npu_bd_id(SH_READ), it_channel_0, {0, 0, 0, m * out_pitch / 4}, {1, 1, 1, words},
                                   {0, 0, 0, 1}, -1, 0, true);
        }
        for (uint32_t m = 0; m < COLUMNS; m++) seq->npu_dma_wait(IT[m], S2MM, it_channel_0);
    }
    seq->cmds2seq();
    if (merge) merge_sequence(*seq);
}

}  // namespace parakeet_tdt_seq
