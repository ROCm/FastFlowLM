// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file seq_gen.hpp
/// \brief Run-time sequence of the fused Parakeet block products (iron/block_fused_aie.py).
///
/// A run is a list of products whose activations stay in the memtiles. Memtile m = 2 r + h holds the rows of core
/// row r (S strips of 16, row r 16 S + 16 s + i) and, of every 512-column block j, the columns 512 j + 256 h + [0, 256).
///   bfp16 activations (an x, or an act 2 / 3 y): [j][s][q 2][16 rows x 128 k = 2304 B], 128-k chunk 4 j + 2 h + q.
///   bf16 activations (act 0 y): [j][s][core column % 4][16 rows][64 columns].
///   weights: memtile c streams the 64 columns of array column c, chunks of 64 columns x 128 k (9216 B) in the
///            order [product][N block][k chunk]; even chunks come over shim MM2S 0, odd ones over MM2S 1, each a single
///            task for the whole run into a ring of 6 slots per parity.
/// Arguments: 0 out (read-back, then 8 x 16 words of fence words), 1 in (load), 2 weights.
/// Waits: the memtiles' own task tokens are not routed to the host, so every y descriptor counts its strips on a lock
/// of its channel, and a fence (4 chained one-word memtile descriptors, each waiting for its channel's count of the
/// product) sends 4 words to the shim, whose S2MM token the host waits for. The load counts on a lock the same way.
#ifndef __PARAKEET_BLOCK_FUSED_SEQ_GEN_HPP__
#define __PARAKEET_BLOCK_FUSED_SEQ_GEN_HPP__
#pragma once
#include <cassert>
#include <vector>
#include "npu_utils/npu_utils.hpp"

namespace block_fused {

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

/// One run: S strips per core, the products, an optional load of a region before them and read-back after.
struct run_t {
    uint32_t strips = 6;
    std::vector<prod_t> prods;
    uint32_t load_at = 0, load_bytes = 0;   //!< bytes per memtile from in[m][load_bytes] (0: no load)
    uint32_t read_at = 0, read_bytes = 0;   //!< to out[m][read_bytes] (0: no read-back)
    size_t fence_words = 0;      //!< word offset in out of the fence words (8 x FENCE_WORDS)
    uint32_t in_pitch = 0, out_pitch = 0;   //!< bytes between the memtiles' parts of in / out
    int probe_n = -1;            //!< GEMM_PROBE kernels only (>= 0): extra strip passes at the end of each call
    size_t w_words = 0;          //!< weights of the first product: the run's chunks start at chunk w_words / 2304 of each stream
    size_t w_stream_chunks = 0;  //!< chunks per (column, parity) stream in the weight buffer
    bool x_wait = true;          //!< a product whose x is the previous product's y starts only after that y landed
    bool timer = false;          //!< GEMM_PROF kernels: let the cores read their timer (Core_Processor_Bus enable)
    uint32_t seg_prods = 0;      //!< > 0: the weight tasks are split into segments of this many products (e.g. 8 = one block),
                                 //!< segment g + 1 is queued when product g * seg_prods is (the 256-repeat limit of one task)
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

inline void gen_run(npu_sequence* seq, const run_t& run, bool merge = true) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const uint32_t S = run.strips;
    const auto& prods = run.prods;
    assert(S >= 1 && S <= MAX_STRIPS && !prods.empty());
    assert(run.load_bytes <= run.in_pitch && run.read_bytes <= run.out_pitch);
    seq->clear_cmds();
    auto mt = [](uint32_t m) { return get_tile(1, m); };
    auto bd = [&](uint32_t m, uint32_t id, const uint32_t (&d)[8]) {
        for (uint32_t w = 0; w < 8; w++) seq->rtp_write(mt(m), MT_BD_BASE + MT_BD_STRIDE * id + 4 * w, d[w]);
    };
    auto push = [&](uint32_t m, bool s2mm, uint32_t ch, uint32_t id, uint32_t repeat, bool token) {
        seq->rtp_write(mt(m), (s2mm ? MT_S2MM_QUEUE : MT_MM2S_QUEUE) + 8 * ch, (token ? 1u << 31 : 0) | ((repeat - 1) << 16) | id);
    };
    auto write_rtp = [&](size_t p) {
        const prod_t& c = prods[p];
        const uint32_t base = CT_RTP_ADDR + (uint32_t)(p % 2) * RTP_SLOT_BYTES;
        for (uint32_t row = 2; row < 6; row++)
            for (uint32_t col = 0; col < COLUMNS; col++) {
                const npu_tiles t = get_tile(row, col);
                seq->rtp_write(t, base, c.kc());
                seq->rtp_write(t, base + 4, c.nb());
                seq->rtp_write(t, base + 8, c.act);
                seq->rtp_write(t, base + 12, S);
                if (run.probe_n >= 0) seq->rtp_write(t, base + 24, (uint32_t)run.probe_n);
            }
    };
    // fence of product p: 4 one-word descriptors on MM2S 3, each waiting for count strips on its y lock
    auto fence = [&](size_t p, uint32_t count) {
        const uint32_t set = p % 2;
        for (uint32_t m = 0; m < COLUMNS; m++) {
            for (uint32_t k = 0; k < 4; k++) {
                const uint32_t next = k < 3 ? mt_next(BD_FENCE[set] + k + 1) : 0;
                bd(m, BD_FENCE[set] + k, {1, (MT_OWN + MT_JUNK / 4) | next, 0, 0, 0, 0, 0, mt_acquire_word(L_Y + k, (int)count)});
            }
            push(m, false, 3, BD_FENCE[set], 1, false);
            seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[m], npu_bd_id(SH_FENCE[set]), it_channel_0,
                                   {0, 0, 0, (uint32_t)(run.fence_words + m * FENCE_WORDS)}, {1, 1, 1, 4}, {0, 0, 0, 1}, -1, 0, true);
        }
    };
    auto wait_fence = [&]() {
        for (uint32_t m = 0; m < COLUMNS; m++) seq->npu_dma_wait(IT[m], S2MM, it_channel_0);
    };

    if (run.timer)
        for (uint32_t row = 2; row < 6; row++)
            for (uint32_t col = 0; col < COLUMNS; col++) seq->rtp_write(get_tile(row, col), 0x32038, 1);
    // RTPs of products 0 and 1 (slot 1's last user is in an earlier run); call 0 of the run reads slot 0
    write_rtp(0);
    if (prods.size() > 1) write_rtp(1);
    for (uint32_t row = 2; row < 6; row++)
        for (uint32_t col = 0; col < COLUMNS; col++) seq->rtp_write(get_tile(row, col), CT_RTP_ADDR + 2 * RTP_SLOT_BYTES, 1);

    // load: in[m] -> memtile m (S2MM 0, ahead of the weights in its queue)
    if (run.load_bytes) {
        const uint32_t words = run.load_bytes / 4;
        for (uint32_t m = 0; m < COLUMNS; m++) {
            bd(m, BD_LOAD, {words, MT_OWN + run.load_at / 4, 0, 0, 0, 0, 0, mt_release_word(L_LOAD, 1)});
            push(m, true, 0, BD_LOAD, 1, false);
            seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[m], npu_bd_id(SH_LOAD), it_channel_0, {0, 0, 0, m * run.in_pitch / 4}, {1, 1, 1, words},
                                   {0, 0, 0, 1}, -1, 0, false, normal_cache);
        }
    }

    // weights: one task per (column, parity) per segment; the ring descriptors keep their slot between tasks
    const uint32_t seg_prods = run.seg_prods ? run.seg_prods : (uint32_t)prods.size();
    assert(run.seg_prods == 0 || run.seg_prods >= 2);
    std::vector<uint32_t> seg_first_chunk;   // per parity, at the segment's first product
    uint32_t chunks = 0;
    for (size_t p = 0; p < prods.size(); p++) {
        assert(prods[p].chunks() % 2 == 0);
        if (p % seg_prods == 0) seg_first_chunk.push_back(chunks / 2);
        chunks += prods[p].chunks();
    }
    seg_first_chunk.push_back(chunks / 2);
    const size_t n_segs = seg_first_chunk.size() - 1;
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
    auto push_weights = [&](size_t g) {
        const uint32_t half = seg_first_chunk[g + 1] - seg_first_chunk[g];
        assert(half >= 1 && half <= 256);
        for (uint32_t m = 0; m < COLUMNS; m++) {
            push(m, true, 0, BD_W_IN_E, half, false);
            push(m, true, 1, BD_W_IN_O, half, false);
            push(m, false, 0, BD_W_OUT_E, half, false);
            for (uint32_t par = 0; par < 2; par++) {
                const size_t off = ((size_t)m * 2 + par) * run.w_stream_chunks * CHUNK_WORDS + run.w_words + (size_t)seg_first_chunk[g] * CHUNK_WORDS;
                seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[m], npu_bd_id(SH_W[g % 2][par]), par ? it_channel_1 : it_channel_0,
                                       {0, 0, 0, (uint32_t)off}, {1, 1, 1, half * CHUNK_WORDS}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
            }
        }
    };
    push_weights(0);
    if (n_segs > 1) push_weights(1);
    if (run.load_bytes) {
        for (uint32_t m = 0; m < COLUMNS; m++) {
            bd(m, BD_LOAD_FENCE, {1, MT_OWN + MT_JUNK / 4, 0, 0, 0, 0, 0, mt_acquire_word(L_LOAD, 1)});
            push(m, false, 3, BD_LOAD_FENCE, 1, false);
            seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[m], npu_bd_id(SH_LOAD_FENCE), it_channel_0,
                                   {0, 0, 0, (uint32_t)(run.fence_words + m * FENCE_WORDS + 8)}, {1, 1, 1, 1}, {0, 0, 0, 1}, -1, 0, true);
        }
        wait_fence();
    }

    for (size_t p = 0; p < prods.size(); p++) {
        const prod_t& c = prods[p];
        const uint32_t set = p % 2, ys = c.nb() * S;
        assert(ys <= 64 && c.k % BLOCK_COLS == 0 && c.n % BLOCK_COLS == 0);
        // y: core (r, 4 h + k) -> memtile 2 r + h, S2MM 2 + k
        for (uint32_t m = 0; m < COLUMNS; m++)
            for (uint32_t k = 0; k < 4; k++) {
                if (c.act == 0) {
                    bd(m, BD_Y[set][k], {YCORE_WORDS, MT_OWN + c.y_at / 4 + k * YCORE_WORDS, 0, 0, 0, 0, mt_iter(ys, 4 * YCORE_WORDS),
                                         mt_release_word(L_Y + k, 1)});
                } else {
                    const uint32_t junk = k % 2 ? BD_JUNK_O : BD_JUNK_E;
                    bd(m, BD_Y[set][k], {HALF_WORDS, (MT_OWN + c.y_at / 4 + k * HALF_WORDS) | mt_next(junk), 0, 0, 0, 0,
                                         mt_iter(ys, 2 * STRIP_WORDS), mt_release_word(L_Y + k, 1)});
                }
                push(m, true, 2 + k, BD_Y[set][k], ys, false);
            }
        fence(p, ys);
        const bool dep = p > 0 && c.x_at == prods[p - 1].y_at;
        if (dep && run.x_wait) wait_fence();   // fence p - 1
        // x: memtile 2 r sends its own and its east neighbour's chunks of every 512 k, for each N block again
        const uint32_t nbk = c.k / BLOCK_COLS;
        for (uint32_t r = 0; r < CORE_ROWS; r++) {
            const uint32_t m = 2 * r, len = 2 * S * STRIP_WORDS, it = mt_iter(nbk, 2 * S * STRIP_WORDS);
            const uint32_t d2 = mt_dim(STRIP_WORDS, 1), d3 = mt_dim(S, 2 * STRIP_WORDS), d4 = mt_dim(2, STRIP_WORDS);
            bd(m, BD_X_OWN[set], {len, (MT_OWN + c.x_at / 4) | mt_next(BD_X_EAST[set]), d2, d3, d4, 0, it, MT_VALID});
            bd(m, BD_X_EAST[set], {len, MT_EAST + c.x_at / 4, d2, d3, d4, 0, it, MT_VALID});
            push(m, false, 2, BD_X_OWN[set], nbk * c.nb(), false);
        }
        if (p > 0 && !(dep && run.x_wait)) wait_fence();   // y of p - 1: its RTP slot and descriptor sets are free
        if (p >= 1 && p + 1 < prods.size()) write_rtp(p + 1);
        // segment g + 1 reuses segment g - 1's shim descriptors: queue it once product g * seg_prods is done
        if (p % seg_prods == 1 && p / seg_prods >= 1 && p / seg_prods + 1 < n_segs) push_weights(p / seg_prods + 1);
    }
    wait_fence();

    if (run.read_bytes) {
        const uint32_t words = run.read_bytes / 4;
        for (uint32_t m = 0; m < COLUMNS; m++) {
            bd(m, BD_READ, {words, MT_OWN + run.read_at / 4, 0, 0, 0, 0, 0, MT_VALID});
            push(m, false, 3, BD_READ, 1, false);
            seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[m], npu_bd_id(SH_READ), it_channel_0, {0, 0, 0, m * run.out_pitch / 4}, {1, 1, 1, words},
                                   {0, 0, 0, 1}, -1, 0, true);
        }
        for (uint32_t m = 0; m < COLUMNS; m++) seq->npu_dma_wait(IT[m], S2MM, it_channel_0);
    }
    seq->cmds2seq();
    if (merge) merge_sequence(*seq);
}

}  // namespace block_fused

#endif
