// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "d1o_attn.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "npu_utils/npu_instr_utils.hpp"
#include "npu_sequences/image_attention_sequence.hpp"
#include "d1o_gemm_seq.hpp"
#include "d1o_simd.hpp"

namespace simd = d1o_simd;

namespace {
// the kernel's tiling (attn.xclbin): 4 compute units of 2 columns x 4 rows, 64 query rows per core against 64-key chunks;
// the host packs K and V in blocks of 512 keys and sends a head's ceil(S / 64) chunks (a core's RTP S counts keys)
constexpr uint32_t DH = 64, HEADS = 16, LQ_PER_CT = 64, LK_PER_CT = 512, LK_INTERNAL = 64;
constexpr uint32_t COLUMNS = 8, ROWS = 4, CU_COLUMNS = 2, CUS = COLUMNS / CU_COLUMNS;
constexpr uint32_t LQ_PER_COLUMN = LQ_PER_CT * ROWS, LQ_PER_CU = LQ_PER_COLUMN * CU_COLUMNS;
constexpr int ARG_O = 0, ARG_Q = 1, ARG_KV = 2;
constexpr size_t MAX_APPS = 256;   // call layouts kept (one per request shape)
// the cores' RTP (S, query rows, scale) and its lock; the shim BD ids and channels are those of image_attention_sequence.hpp
constexpr uint32_t CT_RTP_ADDR = 6144, CT_LOCK_BASE = 0x1F000, CT_RTP_LOCK = 10;
constexpr npu_it_channel IT_Q = it_channel_0, IT_KV = it_channel_1, IT_O = it_channel_0;
// bfp16 K / V (d1o_bfpkv.h): a 64-key chunk of K or V^T is 64 tiles of 72 B; a 512-key block of a head is its 8 chunks,
// each K then V^T (the memtile's K/V block), and a head's blocks follow each other
constexpr size_t TILE = 72, CHUNK = 64 * TILE, BLOCK = 2 * (LK_PER_CT / LK_INTERNAL) * CHUNK;   // bytes
constexpr uint32_t BLOCK_ELEMS = BLOCK / 2, PAIR_ELEMS = CHUNK;   // as bf16 elements, the unit of the sequence's offsets

/// chunk c (keys 64 c ...) of the 512-key block of head h at rows k / v (pitch D) -> out (its K then V^T, 2 CHUNK bytes):
/// built in place, then streamed to out (every byte of them written; the caller fences)
void pack_chunk(uint8_t* out, const uint16_t* k, const uint16_t* v, int h, size_t D, uint32_t c) {
    alignas(64) uint8_t ok[2 * CHUNK];
    // K: tile (key group g, dim block d) at ((g / 2) * 8 + d) * 2 + g % 2, row r = key g * 8 + r, its block over the 8 dims
    for (int g = 0; g < 8; g++)
        for (int r = 0; r < 8; r++) {
            const uint16_t* row = k + (size_t)(c * LK_INTERNAL + g * 8 + r) * D + h * DH;
            for (int d = 0; d < 8; d += 2) {
                const size_t t = ((g / 2) * 8 + d) * 2 + g % 2;
                simd::encode2_bf16(ok + t * TILE + r * 9, ok + (t + 2) * TILE + r * 9, simd::load_bf16(row + d * 8));
            }
        }
    // V^T: tile (key group kg, dim block j) at (j / 2) * 16 + kg * 2 + j % 2 (the cores' P V takes two dim blocks at a
    // time), row r = dim j * 8 + r, its block over the 8 keys; 16 keys x 16 dims transposed at a time (kg = 2 kb)
    uint8_t* ov = ok + CHUNK;
    for (uint32_t kb = 0; kb < 4; kb++)
        for (uint32_t db = 0; db < 4; db++) {
            __m512 z[16];
            for (uint32_t i = 0; i < 16; i++) z[i] = simd::load_bf16(v + (size_t)(c * LK_INTERNAL + kb * 16 + i) * D + h * DH + db * 16);
            simd::transpose16(z);
            for (uint32_t j = 0; j < 16; j++) {
                const uint32_t d = db * 16 + j;
                const size_t t = db * 16 + kb * 4 + j / 8, r = d % 8;
                simd::encode2_bf16(ov + t * TILE + r * 9, ov + (t + 2) * TILE + r * 9, z[j]);
            }
        }
    simd::stream_copy(out, ok, sizeof(ok));
}

/// the 512-key block of head h at rows k / v (pitch D) -> out (BLOCK bytes)
void pack_block(uint8_t* out, const uint16_t* k, const uint16_t* v, int h, size_t D = d1o_attn::D) {
    for (uint32_t c = 0; c < LK_PER_CT / LK_INTERNAL; c++) pack_chunk(out + 2 * c * CHUNK, k, v, h, D, c);
    _mm_sfence();
}

/// image_attention_sequence.hpp's setup_SHM_configuration for this tiling (CU mode 3, a query block per core, Q / O rows
/// of pitch D), with K and V from the packed blocks (nb per head): each compute unit's are one descriptor per 512 query
/// rows, the head's ceil(S / 64) chunks. gqa: heads 2g and 2g + 1 both read head 2g's blocks.
void build_seq(npu_sequence& seq, const std::vector<d1o_attn::seq_t>& seqs, int heads, float scale, uint32_t nb, bool gqa) {
    constexpr uint32_t D = d1o_attn::D;
    std::vector<npu_tiles> shim;
    for (uint32_t c = 0; c < COLUMNS; c++) shim.push_back(get_tile(0, c));
    std::vector<int> q_n(COLUMNS, 0), o_n(COLUMNS, 0), kv_n(COLUMNS, 0), q_pp(COLUMNS, 0), o_pp(COLUMNS, 0), kv_pp(COLUMNS, 0);
    uint32_t scale_bits;
    std::memcpy(&scale_bits, &scale, 4);
    seq.clear_cmds();
    seq.npu_preemption(0);
    for (const d1o_attn::seq_t& s : seqs) {
        const uint32_t lq = d1o_attn::pad(s.L) / LQ_PER_CU, chunks = (s.S + LK_INTERNAL - 1) / LK_INTERNAL;
        for (uint32_t cu = 0; cu < CUS; cu++) {
            uint32_t n = 0;   // query blocks per core in this unit: lq per head it runs
            for (uint32_t h = cu; h < (uint32_t)heads; h += CUS) n += lq;
            for (uint32_t col = cu * CU_COLUMNS; col < (cu + 1) * CU_COLUMNS; col++)
                for (uint32_t row = 0; row < ROWS; row++) {
                    const npu_tiles t = get_tile(row + 2, col);
                    seq.rtp_write(t, CT_RTP_ADDR, s.S);
                    seq.rtp_write(t, CT_RTP_ADDR + 4, n * LQ_PER_CT);
                    seq.rtp_write(t, CT_RTP_ADDR + 8, scale_bits);
                    seq.rtp_write(t, CT_LOCK_BASE + 16 * CT_RTP_LOCK, 1);
                }
        }
        // a column's Q and its O are one task each for the whole seq: its rows of every query block (a dimension) of each
        // head its unit runs (the iterations), in the order the unit runs them (head, then query block)
        assert(lq <= 256);
        for (uint32_t cu = 0; cu < CUS && cu < (uint32_t)heads; cu++) {
            const uint32_t nh = ((uint32_t)heads - cu + CUS - 1) / CUS;
            for (uint32_t i = 0; i < CU_COLUMNS; i++) {
                const uint32_t col = cu * CU_COLUMNS + i;
                const uint32_t off = (s.q_row + i * LQ_PER_COLUMN) * D + cu * DH;
                wait_DMA_queue_if_full(seq, col, q_n, shim[col], MM2S, IT_Q);
                seq.npu_dma_memcpy_nd(2, ARG_Q, MM2S, shim[col], (npu_bd_id)get_Q_bd_id(q_pp[col]), IT_Q, {0, 0, 0, off},
                                      {nh, lq, LQ_PER_COLUMN, DH}, {CUS * DH, LQ_PER_CU * D, D, 1}, -1, 0, true);
                update_ping_pong_flag(q_pp[col]);
                increment_DMA_queue(seq, col, q_n);
                wait_DMA_queue_if_full(seq, col, o_n, shim[col], S2MM, IT_O);
                seq.npu_dma_memcpy_nd(2, ARG_O, S2MM, shim[col], (npu_bd_id)get_O_bd_id(o_pp[col]), IT_O, {0, 0, 0, off},
                                      {nh, lq, LQ_PER_COLUMN, DH}, {CUS * DH, LQ_PER_CU * D, D, 1}, -1, 0, true);
                update_ping_pong_flag(o_pp[col]);
                increment_DMA_queue(seq, col, o_n);
            }
        }
        // K and V of the unit's head go out on its first column: the head's chunks, 9 x 512 elements each, one task per
        // head that repeats them for each of its query blocks
        for (uint32_t h0 = 0; h0 < (uint32_t)heads; h0 += CUS)
            for (uint32_t cu = 0; cu < CUS && h0 + cu < (uint32_t)heads; cu++) {
                const uint32_t col = cu * CU_COLUMNS;
                const uint32_t kh = gqa ? (h0 + cu) & ~1u : h0 + cu;
                const uint32_t off = (kh * nb + s.kv_row / LK_PER_CT) * BLOCK_ELEMS;
                wait_DMA_queue_if_full(seq, col, kv_n, shim[col], MM2S, IT_KV);
                seq.npu_dma_memcpy_nd(2, ARG_KV, MM2S, shim[col], (npu_bd_id)get_K_bd_id(kv_pp[col]), IT_KV, {0, 0, 0, off},
                                      {lq, chunks, PAIR_ELEMS / 512, 512}, {0, PAIR_ELEMS, 512, 1}, -1, 0, true,
                                      aggressive_cache);
                update_ping_pong_flag(kv_pp[col]);
                increment_DMA_queue(seq, col, kv_n);
            }
        // drain every queue before the next sequence's RTP: Q and K / V, then O
        for (uint32_t col = 0; col < COLUMNS; col++) {
            while (q_n[col] > 0) force_wait_DMA_queue(seq, col, q_n, shim[col], MM2S, IT_Q);
            while (kv_n[col] > 0) force_wait_DMA_queue(seq, col, kv_n, shim[col], MM2S, IT_KV);
        }
        for (uint32_t col = 0; col < COLUMNS; col++)
            while (o_n[col] > 0) force_wait_DMA_queue(seq, col, o_n, shim[col], S2MM, IT_O);
    }
    seq.cmds2seq();
}

/// o rows [qr, qr + L) = softmax(q k^T / 8) v over the keys [kr, kr + S) of the first `heads` heads (rows of D bf16, 64 per
/// head), fp32 inside: a task takes one head, up to KC keys and up to 4 query rows (K and V read once per 4 rows), the
/// key chunks then merged (each chunk's max, sum and unnormalized output rescaled to the row's max). kv, when set: key row
/// i's K at kv[i] and its V D after it, instead of k / v
static void attn_host_rows(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* o, int qr, int kr, int L, int S,
                           int heads, const uint16_t* const* kv) {
    constexpr int D = d1o_attn::D;
    constexpr int KC = 256, RG = 4, W = 64 + 2;   // keys per chunk, rows per task, floats per partial (out, max, sum)
    const int nc = (S + KC - 1) / KC, ng = (L + RG - 1) / RG;
    std::vector<float> part((size_t)heads * nc * L * W);
    auto pt = [&](int h, int c, int r) { return &part[(((size_t)h * nc + c) * L + r) * W]; };
#pragma omp parallel num_threads(simd::threads())
    {
        alignas(64) float p[RG][KC + 16];
#pragma omp for schedule(dynamic)   // (flat: MSVC's OpenMP 2.0 has no collapse)
        for (int it = 0; it < heads * nc * ng; ++it) {
            const int h = it / (nc * ng), c = it / ng % nc, g = it % ng;
            const int c0 = c * KC, nk = std::min(KC, S - c0), r0 = g * RG, nr = std::min(RG, L - r0);
            __m512 qv[RG][4], acc[RG][4];
            float m[RG], l[RG];
            for (int j = 0; j < RG; ++j) {
                const uint16_t* qp = &q[(size_t)(qr + r0 + std::min(j, nr - 1)) * D + h * 64];
                for (int i = 0; i < 4; ++i) {
                    qv[j][i] = _mm512_mul_ps(d1o_simd::load_bf16(qp + 16 * i), _mm512_set1_ps(0.125f));
                    acc[j][i] = _mm512_setzero_ps();
                }
                m[j] = -3.4e38f;   // not -INFINITY: built with -ffast-math
            }
            for (int t = 0; t < nk; ++t) {
                const uint16_t* kp = (kv ? kv[kr + c0 + t] : &k[(size_t)(kr + c0 + t) * D]) + h * 64;
                const __m512 k0 = d1o_simd::load_bf16(kp), k1 = d1o_simd::load_bf16(kp + 16),
                             k2 = d1o_simd::load_bf16(kp + 32), k3 = d1o_simd::load_bf16(kp + 48);
                for (int j = 0; j < nr; ++j) {
                    const __m512 d = _mm512_fmadd_ps(qv[j][3], k3, _mm512_fmadd_ps(qv[j][2], k2,
                                     _mm512_fmadd_ps(qv[j][1], k1, _mm512_mul_ps(qv[j][0], k0))));
                    p[j][t] = d1o_simd::hsum(d);
                    m[j] = std::max(m[j], p[j][t]);
                }
            }
            for (int j = 0; j < nr; ++j) {
                __m512 lv = _mm512_setzero_ps();
                for (int t = 0; t < nk; t += 16) {   // (p's tail past nk: masked out of l, never read)
                    const __m512 e = d1o_simd::exp(_mm512_sub_ps(_mm512_load_ps(&p[j][t]), _mm512_set1_ps(m[j])));
                    _mm512_store_ps(&p[j][t], e);
                    lv = _mm512_add_ps(lv, _mm512_maskz_mov_ps(nk - t >= 16 ? 0xFFFF : (__mmask16)((1u << (nk - t)) - 1), e));
                }
                l[j] = d1o_simd::hsum(lv);
            }
            for (int t = 0; t < nk; ++t) {
                const uint16_t* vp = (kv ? kv[kr + c0 + t] + D : &v[(size_t)(kr + c0 + t) * D]) + h * 64;
                const __m512 v0 = d1o_simd::load_bf16(vp), v1 = d1o_simd::load_bf16(vp + 16),
                             v2 = d1o_simd::load_bf16(vp + 32), v3 = d1o_simd::load_bf16(vp + 48);
                for (int j = 0; j < nr; ++j) {
                    const __m512 pj = _mm512_set1_ps(p[j][t]);
                    acc[j][0] = _mm512_fmadd_ps(pj, v0, acc[j][0]);
                    acc[j][1] = _mm512_fmadd_ps(pj, v1, acc[j][1]);
                    acc[j][2] = _mm512_fmadd_ps(pj, v2, acc[j][2]);
                    acc[j][3] = _mm512_fmadd_ps(pj, v3, acc[j][3]);
                }
            }
            for (int j = 0; j < nr; ++j) {
                float* pp = pt(h, c, r0 + j);
                for (int i = 0; i < 4; ++i) _mm512_storeu_ps(pp + 16 * i, acc[j][i]);
                pp[64] = m[j];
                pp[65] = l[j];
            }
        }
#pragma omp for
        for (int it = 0; it < heads * L; ++it) {
            const int h = it / L, r = it % L;
            float mx = -3.4e38f;
            for (int c = 0; c < nc; ++c) mx = std::max(mx, pt(h, c, r)[64]);
            __m512 a[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
            float sum = 0.f;
            for (int c = 0; c < nc; ++c) {
                const float* pp = pt(h, c, r);
                const float f = std::exp(pp[64] - mx);
                sum += f * pp[65];
                for (int i = 0; i < 4; ++i) a[i] = _mm512_fmadd_ps(_mm512_set1_ps(f), _mm512_loadu_ps(pp + 16 * i), a[i]);
            }
            const __m512 inv = _mm512_set1_ps(1.f / sum);
            for (int i = 0; i < 4; ++i) d1o_simd::store_bf16(&o[(size_t)(qr + r) * D + h * 64 + 16 * i], _mm512_mul_ps(a[i], inv));
        }
    }
}
}  // namespace

d1o_attn::d1o_attn(npu_app_manager* mgr, std::mutex* npu_lock, d1o_launch* ll)
    : mgr_(mgr), ll_(ll && ll->ready ? ll : nullptr), io_app_(mgr->create_app()), mu_(npu_lock ? *npu_lock : own_mu_) {}

void d1o_attn::reserve(int q_rows, int kv_rows) {
    if (q_.size() < (size_t)q_rows * D) {
        q_ = io_app_.create_bo_buffer<bf16>((size_t)q_rows * D);
        o_ = io_app_.create_bo_buffer<bf16>((size_t)q_rows * D);
        o_.sync_to_device();   // only the NPU writes o: no zero-fill left in the host cache to land over its output later
        q_sent_.assign((size_t)q_rows / PAD + 1, 0);
#if !defined(FLM_USE_HRX)
        rls_.clear();
#endif
    }
    if (k_.size() < (size_t)kv_rows * D) {
        k_.resize((size_t)kv_rows * D);
        v_.resize((size_t)kv_rows * D);
        kv_blocks_ = pad(kv_rows) / LK_PER_CT;
        packed_.assign(kv_blocks_, 0);
        kv_ = io_app_.create_bo_buffer<bf16>((size_t)kv_blocks_ * HEADS * BLOCK_ELEMS);
        drop_apps();   // their K / V offsets follow kv_blocks_
    }
}

void d1o_attn::drop_apps() {
#if !defined(FLM_USE_HRX)
    rls_.clear();
#endif
    apps_.clear();
}

npu_app& d1o_attn::app_for(const std::vector<seq_t>& seqs, int heads, bool gqa) {
    if (heads < 1 || heads > (int)HEADS) throw std::runtime_error("d1o_attn: heads out of range");
    auto it = apps_.find({heads, gqa, seqs});
    if (it != apps_.end()) return *it->second;
    if (apps_.size() >= MAX_APPS) drop_apps();
    for (const seq_t& s : seqs)
        if (s.kv_row % PAD) throw std::runtime_error("d1o_attn: kv_row not a multiple of 512");
    auto app = std::make_unique<npu_app>(mgr_->create_app());
    build_seq(*app->seq(), seqs, heads, 1.0f / std::sqrt((float)DH), kv_blocks_, gqa);
    d1o_gemm_seq::merge_writes(app->seq());
    return *apps_.emplace(std::make_tuple(heads, gqa, seqs), std::move(app)).first->second;
}

void d1o_attn::pack_rows(int lo, int hi, int heads, bool gqa, const par_fn& par, const uint16_t* src, size_t pitch) {
    if (lo < 0 || (size_t)hi * D > k_.size()) throw std::runtime_error("d1o_attn: pack_rows past the buffers");
    const int b0 = (lo + PAD - 1) / PAD, b1 = hi / PAD, step = gqa ? 2 : 1;
    if (b1 <= b0) return;
    uint8_t* kv = (uint8_t*)kv_.data();
    // an item: a 64-key chunk of a block for G heads, its rows asked for all at once first (they are pitch apart, which
    // the hardware prefetch does not follow: an item per block and head took about 1.5x as long on a lane's threads)
    static const bool blocks = std::getenv("D1O_PACK_BLOCKS") != nullptr;   // (A/B: an item per block and head)
    constexpr int CH = LK_PER_CT / LK_INTERNAL, G = 2;
    const int nh = (heads + step - 1) / step, ng = blocks ? nh : (nh + G - 1) / G, per_b = blocks ? nh : CH * ng;
    auto item = [&](int i) {
        const int b = b0 + i / per_b;
        const uint16_t* k = src ? src + (size_t)(b * PAD - lo) * pitch : k_.data() + (size_t)b * PAD * D;
        const uint16_t* v = src ? k + D : v_.data() + (size_t)b * PAD * D;
        const size_t p = src ? pitch : D;
        if (blocks) {
            const int h = i % nh * step;
            pack_block(kv + ((size_t)h * kv_blocks_ + b) * BLOCK, k, v, h, p);
            return;
        }
        const int c = i / ng % CH, g0 = i % ng * G, g1 = std::min(nh, g0 + G);
        for (int g = g0; g < g1; g++)
            for (uint32_t r = 0; r < LK_INTERNAL; r++) {
                const size_t at = (size_t)(c * LK_INTERNAL + r) * p + g * step * DH;
                _mm_prefetch((const char*)(k + at), _MM_HINT_T0);
                _mm_prefetch((const char*)(k + at) + 64, _MM_HINT_T0);
                _mm_prefetch((const char*)(v + at), _MM_HINT_T0);
                _mm_prefetch((const char*)(v + at) + 64, _MM_HINT_T0);
            }
        for (int g = g0; g < g1; g++)
            pack_chunk(kv + ((size_t)g * step * kv_blocks_ + b) * BLOCK + 2 * c * CHUNK, k, v, g * step, p, c);
        _mm_sfence();
    };
    if (par)
        par((b1 - b0) * per_b, item);
    else {
#pragma omp parallel for num_threads(simd::threads()) schedule(dynamic)
        for (int i = 0; i < (b1 - b0) * per_b; i++) item(i);
    }
    send_kv(b0, b1, heads, gqa);
    for (int b = b0; b < b1; b++) packed_[b] = packed_tag(heads, gqa);
}

void d1o_attn::send_kv(int b0, int b1, int heads, bool gqa) {
    // a head's range at a time, over the threads (a sync is one thread flushing its lines); the full team even for fewer
    // heads, as libgomp ends the pool threads a smaller team leaves out (see sync_par in d1o_gemm.cpp)
    const int step = gqa ? 2 : 1, nh = (heads + step - 1) / step;
#pragma omp parallel for num_threads(simd::threads())
    for (int g = 0; g < nh; g++)
        kv_.sync_range_to_device_exact(((size_t)g * step * kv_blocks_ + b0) * BLOCK, (size_t)(b1 - b0) * BLOCK);
}

void d1o_attn::send_q(int lo, int hi, bool later) {
    const int b0 = later ? lo / PAD : (lo + PAD - 1) / PAD, b1 = later ? (hi + PAD - 1) / PAD : hi / PAD;
    if (b1 <= b0) return;
    if ((size_t)b1 > q_sent_.size() || (size_t)b1 * PAD * D > q_.size()) throw std::runtime_error("d1o_attn: send_q past the buffers");
    if (!later) q_.sync_range_to_device_exact((size_t)b0 * PAD * D * 2, (size_t)(b1 - b0) * PAD * D * 2);
    for (int b = b0; b < b1; b++) q_sent_[b] = 1;
}

void d1o_attn::sync_q(int lo, int hi) {
    const int b0 = lo / PAD, b1 = (hi + PAD - 1) / PAD;
    if (b1 <= b0) return;
    if ((size_t)b1 * PAD * D > q_.size()) throw std::runtime_error("d1o_attn: sync_q past the buffers");
    q_.sync_range_to_device_exact((size_t)b0 * PAD * D * 2, (size_t)(b1 - b0) * PAD * D * 2);
}

void d1o_attn::run(const std::vector<seq_t>& seqs, int heads, bool gqa) {
    stage(seqs, heads, gqa);
    launch(seqs, heads, gqa);
}

void d1o_attn::stage(const std::vector<seq_t>& seqs, int heads, bool gqa) {
    if (seqs.empty()) return;
    int q_end = 0, kv_end = 0;
    for (const seq_t& s : seqs) {
        q_end = std::max(q_end, s.q_row + pad(s.L));
        kv_end = std::max(kv_end, s.kv_row + pad(s.S));
    }
    if ((size_t)q_end * D > q_.size() || (size_t)kv_end * D > k_.size()) throw std::runtime_error("d1o_attn: buffers too small");
    static const bool prof = std::getenv("D1O_ATTN_PROF") != nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    // pack the blocks the sequences use, for their heads (each block once)
    std::vector<int> blocks;
    for (const seq_t& s : seqs)
        for (int b = s.kv_row / PAD; b < (s.kv_row + pad(s.S)) / PAD; b++)
            if (packed_[b] != packed_tag(heads, gqa)) {
                blocks.push_back(b);
                packed_[b] = packed_tag(heads, gqa);
            }
    uint8_t* kv = (uint8_t*)kv_.data();
    const int step = gqa ? 2 : 1;
#pragma omp parallel for collapse(2) num_threads(simd::threads()) schedule(dynamic)
    for (int i = 0; i < (int)blocks.size(); i++)
        for (int h = 0; h < heads; h += step) {
            const size_t r = (size_t)blocks[i] * PAD * D;
            pack_block(kv + ((size_t)h * kv_blocks_ + blocks[i]) * BLOCK, k_.data() + r, v_.data() + r, h);
        }
    const auto t1 = std::chrono::steady_clock::now();
    // sync what pack_rows / send_q did not send: the blocks packed here, the Q rows of the blocks not sent (pads included)
    std::sort(blocks.begin(), blocks.end());
    for (size_t i = 0, j; i < blocks.size(); i = j) {
        for (j = i + 1; j < blocks.size() && blocks[j] == blocks[j - 1] + 1;) j++;
        send_kv(blocks[i], blocks[j - 1] + 1, heads, gqa);
    }
    int lo = 0, hi = 0;   // a run of Q rows to sync
    auto flush_q = [&] {
        if (hi > lo) q_.sync_range_to_device_exact((size_t)lo * D * 2, (size_t)(hi - lo) * D * 2);
        lo = hi = 0;
    };
    for (const seq_t& s : seqs)
        for (int r = s.q_row, e = s.q_row + pad(s.L); r < e;) {
            const int b = r / PAD, n = std::min(e, (b + 1) * PAD);
            if (!q_sent_[b]) {
                if (r != hi) flush_q(), lo = r;
                hi = n;
            }
            r = n;
        }
    flush_q();
    std::fill(packed_.begin(), packed_.end(), 0);
    std::fill(q_sent_.begin(), q_sent_.end(), 0);
    if (prof) {
        auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
        std::fprintf(stderr, "[d1o_attn] stage %zu seqs, heads %d, q %d kv %d rows: pack %.2f sync in %.2f ms\n", seqs.size(), heads,
                     q_end, kv_end, ms(t1 - t0), ms(std::chrono::steady_clock::now() - t1));
    }
}

void d1o_attn::launch(const std::vector<seq_t>& seqs, int heads, bool gqa) {
    if (seqs.empty()) return;
    std::lock_guard<std::mutex> lock(mu_);
    static const bool prof = std::getenv("D1O_ATTN_PROF") != nullptr;
    int q_lo = seqs[0].q_row, q_end = 0;   // (for the profile)
    for (const seq_t& s : seqs) {
        q_lo = std::min(q_lo, s.q_row);
        q_end = std::max(q_end, s.q_row + pad(s.L));
    }
    const auto t2 = std::chrono::steady_clock::now();
    npu_app& app = app_for(seqs, heads, gqa);
#if !defined(FLM_USE_HRX)
    if (ll_) {
        // window() waits, so no app of the window can be evicted from apps_ while it runs
        std::vector<d1o_launch::hop> hops(1);
        hops[0].to = "mm_then_attn";
        hops[0].runs.push_back(app.create_run(o_, q_, kv_, kv_));
        ll_->window(mgr_, hops, "attn_then_mm");
    } else
#endif
        app(o_, q_, kv_, kv_);
    const auto t3 = std::chrono::steady_clock::now();
    get_o(seqs);
    if (prof) {
        auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
        std::fprintf(stderr, "[d1o_attn] launch %zu seqs, q %d-%d rows: run %.2f out %.2f ms\n", seqs.size(), q_lo, q_end, ms(t3 - t2),
                     ms(std::chrono::steady_clock::now() - t3));
    }
}

void d1o_attn::get_o(const std::vector<seq_t>& seqs) {
    int q_lo = seqs[0].q_row, q_end = 0;
    for (const seq_t& s : seqs) {
        q_lo = std::min(q_lo, s.q_row);
        q_end = std::max(q_end, s.q_row + pad(s.L));
    }
    o_on_host_ = false;
    o_.sync_range_from_device((size_t)q_lo * D * 2, (size_t)(q_end - q_lo) * D * 2);
    std::atomic_thread_fence(std::memory_order_seq_cst);   // see buffer::sync_from_device_bytes
}

#if !defined(FLM_USE_HRX)
/// the first part of a window switches into the attention again even after switch_in(): on the out-of-tree amdxdna
/// driver (which has /sys/module/amdxdna/version; the in-tree one has not), a part that goes without its switch now and
/// then finds the array not as switch_in()'s runlist left it, and the device times out under load (with the switch
/// again, it did not). switch_in() still starts early: what it loads is warm for the part's switch. D1O_ESW_REDO=1 / 0
/// forces it either way.
static bool switch_again() {
    static const bool v = [] {
        if (const char* e = std::getenv("D1O_ESW_REDO")) return e[0] == '1';
#if defined(_WIN32)
        return false;
#else
        return std::ifstream("/sys/module/amdxdna/version").good();
#endif
    }();
    return v;
}
#endif

void d1o_attn::submit(const std::vector<std::vector<seq_t>>& parts, int heads, bool gqa, int held) {
    parts_.clear();
    parts_.resize(parts.size());
    for (size_t i = 0; i < parts.size(); i++) parts_[i] = {parts[i], heads, gqa};
#if !defined(FLM_USE_HRX)
    held_ = nullptr;
    if (!ll_) return;
    if (held >= 0 && ((size_t)held >= parts.size() || parts[held].empty())) held = -1;
    std::vector<size_t> run;   // the parts with sequences, in the order they run (the held one last)
    for (size_t i = 0; i < parts.size(); i++)
        if (!parts[i].empty() && (int)i != held) run.push_back(i);
    if (held >= 0) run.push_back(held);
    if (run.empty()) return;
    std::lock_guard<std::mutex> lock(mu_);
    const bool switched = sw_started_ && !switch_again();
    auto key = std::make_tuple(switched, heads, gqa, parts, held);
    auto it = rls_.find(key);
    if (it == rls_.end()) {
        if (rls_.size() >= MAX_APPS || apps_.size() + run.size() > MAX_APPS) drop_apps();   // none evicted while built
        std::vector<std::unique_ptr<xrt::runlist>> rls;
        for (size_t n = 0; n < run.size(); n++) {
            std::vector<xrt::run> runs;
            runs.push_back(app_for(parts_[run[n]].seqs, heads, gqa).create_run(o_, q_, kv_, kv_));
            rls.push_back(std::make_unique<xrt::runlist>(
                ll_->build_part(mgr_, n == 0 && !switched ? "mm_then_attn" : nullptr, runs, n + 1 == run.size() ? "attn_then_mm" : nullptr)));
        }
        it = rls_.emplace(std::move(key), std::move(rls)).first;
    }
    for (size_t n = 0; n < run.size(); n++) {
        parts_[run[n]].rl = it->second[n].get();
        if ((int)run[n] == held) held_ = parts_[run[n]].rl;
        else parts_[run[n]].rl->execute();
    }
    open_ = held_ != nullptr;   // (the last part, the held one if any, carries the switch back)
    if (sw_started_) {   // (done long ago, normally: it only has to be waited for before it is executed again)
        sw_in_->wait();
        sw_started_ = false;
    }
#endif
}

void d1o_attn::go() {
#if !defined(FLM_USE_HRX)
    if (!held_) return;
    std::lock_guard<std::mutex> lock(mu_);
    held_->execute();
    held_ = nullptr;
    open_ = false;
#endif
}

bool d1o_attn::switch_in() {
#if !defined(FLM_USE_HRX)
    if (!ll_) return false;
    std::lock_guard<std::mutex> lock(mu_);
    if (sw_started_) return true;
    if (!sw_in_) {
        std::vector<xrt::run> none;
        sw_in_ = std::make_unique<xrt::runlist>(ll_->build_part(mgr_, "mm_then_attn", none, nullptr));
    }
    sw_in_->execute();
    sw_started_ = true;
    open_ = true;
    return true;
#else
    return false;
#endif
}

void d1o_attn::close_window() noexcept {
#if !defined(FLM_USE_HRX)
    if (!ll_) return;
    try {
        std::lock_guard<std::mutex> lock(mu_);
        if (held_) {
            held_->execute();   // (its Q rows as they are)
            held_ = nullptr;
            open_ = false;
        }
        if (open_) {
            if (!sw_out_) {
                std::vector<xrt::run> none;
                sw_out_ = std::make_unique<xrt::runlist>(ll_->build_part(mgr_, nullptr, none, "attn_then_mm"));
            }
            sw_out_->execute();
            sw_out_->wait();
            open_ = false;
        }
        for (part_t& p : parts_)
            if (p.rl) {
                p.rl->wait();
                p.rl = nullptr;
            }
        if (sw_started_) {
            sw_in_->wait();
            sw_started_ = false;
        }
    } catch (...) {   // (a device that does not answer: the next call reports it)
    }
#endif
}

void d1o_attn::wait(size_t part) {
    part_t& p = parts_.at(part);
    if (p.seqs.empty()) return;
#if !defined(FLM_USE_HRX)
    if (p.rl) {
        p.rl->wait();
        p.rl = nullptr;
        get_o(p.seqs);
        return;
    }
#endif
    launch(p.seqs, p.heads, p.gqa);
}

void d1o_attn::run_host(const std::vector<seq_t>& seqs, int heads, const uint16_t* const* kv) {
    std::fill(packed_.begin(), packed_.end(), 0);
    std::fill(q_sent_.begin(), q_sent_.end(), 0);
    const uint16_t *q = this->q(), *k = this->k(), *v = this->v();
    if (o_host_.size() < o_.size()) o_host_.resize(o_.size());
    uint16_t* o = o_host_.data();
    o_on_host_ = true;
    for (const seq_t& s : seqs) attn_host_rows(q, k, v, o, s.q_row, s.kv_row, s.L, s.S, heads, kv);
}
