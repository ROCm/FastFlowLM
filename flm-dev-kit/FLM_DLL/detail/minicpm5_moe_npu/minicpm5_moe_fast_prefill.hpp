// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// minicpm5_moe_fast_prefill.hpp : High-throughput (>50% roofline) 100% NPU prefill for
// MiniCPM5-15B-A2.5B using control-packet switches (minicpm5_prefill.switches):
//   - mm   : dequant_mm_bfp16_acc16_512x1024 (MODEL_TYPE=SHARE, 30+ TFLOPS dense Q4_K GEMM + act=5 GLU)
//   - attn : Bonsai/prefill_attn (32-core bfp16 DH=128 causal GQA flash attention)
//   - moe  : MiniCPM5/moe_prefill (16-channel fused Q4_K routed MoE, zero-copy proj_weights)
//
// Kill switch: MC5_NO_FAST_PREFILL=1 (or missing mm_acc16s.xclbin / minicpm5_prefill.switches, or HRX)
// falls back cleanly to prefill_overlay.xclbin.
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "minicpm5_moe_cpu_functions.hpp"
#include "minicpm5_moe_decode_launch.hpp"
#include "minicpm5_moe_model_def.hpp"
#include "minicpm5_moe_prefill.hpp"
#include "npu_utils/npu_utils.hpp"

#if !defined(FLM_USE_HRX)
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_kernel.h>
#include <xrt/experimental/xrt_module.h>
#include <aiebu/aiebu.h>
#endif

namespace mc5_fast {

using namespace minicpm5_moe_cpu;

// =============================================================================
// Constants for mm_acc16s (SHARE), Bonsai/prefill_attn (DH=128), MiniCPM5/moe_prefill
// =============================================================================
static constexpr uint32_t MM_K_DIV_K_ADDR = 5376u;
static constexpr uint32_t MM_ACT_ADDR = 5440u;
static constexpr uint32_t MM_ROUND_M = 512u;
static constexpr uint32_t MM_ROUND_N = 1024u;
static constexpr uint32_t MM_K_SLICE = 256u;
static constexpr uint32_t MM_TILE_BYTES = 72u;
static constexpr uint32_t MM_QW_WORDS = 4736u / 4u;
static constexpr uint32_t MM_HID_REGION_BYTES_S = 72u * 1024u;
static constexpr uint32_t MM_HID_SCRATCH_WORDS_S = 23552u;

static constexpr uint32_t ATTN_L_BEGIN_ADDR = 8960u;
static constexpr uint32_t ATTN_L_CHUNKS_ADDR = 43392u;
static constexpr uint32_t ATTN_WINDOW_ADDR = 54912u;

static constexpr uint32_t MOE_COLS = 8u;
static constexpr uint32_t MOE_ROWS = 4u;
static constexpr uint32_t MOE_RTP_ADDR = 54656u;
static constexpr uint32_t MOE_GO_LOCK_REG = 0x1F000u + 16u * 11u;
static constexpr uint32_t MOE_M16_MAX = 10u;
static constexpr uint32_t MOE_MT_H_E_OFF = 92160u;
static constexpr uint32_t MOE_UNIT_WORDS = 1184u;
static constexpr uint32_t MOE_GU_HALF_WORDS = 128u * MOE_UNIT_WORDS;
static constexpr uint32_t MOE_DN_HALF_WORDS = 64u * MOE_UNIT_WORDS;
static constexpr uint32_t MOE_CHANNEL_WORDS = MOE_GU_HALF_WORDS + MOE_DN_HALF_WORDS;
static constexpr uint32_t MOE_EXPERT_WORDS = 2u * MOE_CHANNEL_WORDS;
static constexpr uint32_t MOE_X_HALF_WORDS_PER_M16 = 4608u;
static constexpr uint32_t MOE_X_WORDS_PER_M16 = 9216u;
static constexpr uint32_t MOE_Y_PAIR_WORDS_PER_M16 = 8192u;

inline size_t mm_x_bytes(size_t rows, uint32_t Din) { return rows * Din / 8 * 9; }
inline size_t mm_hid_bytes_s(size_t rows, uint32_t ch) {
    return rows / 256 * (ch / MM_K_SLICE) * MM_HID_REGION_BYTES_S + (size_t)MM_HID_SCRATCH_WORDS_S * 4;
}

// =============================================================================
// Fast AVX-512 bfp16ebs8 block encoding (exact RNE, 2 blocks = 16 lanes per call)
// =============================================================================
inline void encode_bfp16_block8_f32_avx512(const __m256 v, uint8_t* dst9) {
    // 8 fp32 -> 1 exponent byte + 8 int8 mantissas (exact RNE, value = q * 2^(e - 133))
    const __m256i bits = _mm256_castps_si256(v);
    const __m256i ex = _mm256_and_si256(_mm256_srli_epi32(bits, 23), _mm256_set1_epi32(0xFF));
    // horizontal max of 8 int32 exponents
    const __m128i ex_lo = _mm256_castsi256_si128(ex);
    const __m128i ex_hi = _mm256_extracti128_si256(ex, 1);
    __m128i m = _mm_max_epi32(ex_lo, ex_hi);
    m = _mm_max_epi32(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(1, 0, 3, 2)));
    m = _mm_max_epi32(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(2, 3, 0, 1)));
    int mx = _mm_cvtsi128_si32(m);
    if (mx < 6) {
        std::memset(dst9, 0, 9);
        return;
    }
    // scale = 2^(133 - mx)
    uint32_t sc_bits = (uint32_t)(127 + 133 - mx) << 23;
    float sc;
    std::memcpy(&sc, &sc_bits, 4);
    __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(v, _mm256_set1_ps(sc)));  // RNE default MXCSR
    // Check if any lane rounded to +128 (overflows int8)
    const __m256i ov = _mm256_cmpgt_epi32(q, _mm256_set1_epi32(127));
    if (!_mm256_testz_si256(ov, ov)) {
        mx++;
        sc_bits = (uint32_t)(127 + 133 - mx) << 23;
        std::memcpy(&sc, &sc_bits, 4);
        q = _mm256_cvtps_epi32(_mm256_mul_ps(v, _mm256_set1_ps(sc)));
    }
    q = _mm256_max_epi32(_mm256_min_epi32(q, _mm256_set1_epi32(127)), _mm256_set1_epi32(-128));
    dst9[0] = (uint8_t)mx;
    // Pack 8 int32 -> 8 int8 in one instruction (AVX-512VL _mm256_cvtepi32_epi8)
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst9 + 1), _mm256_cvtepi32_epi8(q));
}

inline void encode_bfp16_block8_bf16_avx512(const bf16* src8, uint8_t* dst9) {
    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src8));
    const __m256 f = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
    encode_bfp16_block8_f32_avx512(f, dst9);
}

inline void encode_bfp16_block8_f32(const float* v, uint8_t* dst9) {
    encode_bfp16_block8_f32_avx512(_mm256_loadu_ps(v), dst9);
}

inline void encode_bfp16_block8_bf16(const uint16_t* src8, uint8_t* dst9) {
    encode_bfp16_block8_bf16_avx512(reinterpret_cast<const bf16*>(src8), dst9);
}

inline void parallel_sync_to_device(buffer<uint8_t>& bo, size_t nbytes) { bo.sync_to_device_bytes(nbytes); }
inline void parallel_sync_from_device(buffer<bf16>& bo, size_t nbytes) { bo.sync_from_device_bytes(nbytes); }
inline void parallel_sync_u32_to_device(buffer<uint32_t>& bo, size_t nbytes) { bo.sync_to_device_bytes(nbytes); }
inline void parallel_sync_u32_from_device(buffer<uint32_t>& bo, size_t nbytes) { bo.sync_from_device_bytes(nbytes); }

// =============================================================================
// Fused AVX-512 host kernels
// =============================================================================
// Fused optional residual-add + RMSNorm + acc16 bfp16 packing in ONE pass over x!
inline void rms_norm_and_pack_acc16(
    uint8_t* x_packed, bf16* xn_out, bf16* x, const bf16* w,
    int L, int L_pad, int D, float eps,
    const bf16* res_bf16 = nullptr, const float* res_f32 = nullptr) {
    const uint32_t kt_n = (uint32_t)D / 8u;
    const int n_g = L_pad / 8;
    prefill_pool().run(n_g, [&](int64_t g0, int64_t g1, int) {
        alignas(64) float xf[2048];
        for (int64_t g = g0; g < g1; g++) {
            uint8_t* grp_dst = x_packed + (size_t)g * kt_n * MM_TILE_BYTES;
            for (int r = 0; r < 8; r++) {
                const int l = (int)(8 * g + r);
                if (l >= L) {
                    for (uint32_t kt = 0; kt < kt_n; kt++) {
                        std::memset(grp_dst + (size_t)kt * MM_TILE_BYTES + r * 9, 0, 9);
                    }
                    continue;
                }
                bf16* xr = x + (size_t)l * D;
                __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
                if (res_bf16) {
                    const bf16* rr = res_bf16 + (size_t)l * D;
                    for (int d = 0; d < D; d += 32) {
                        const __m512 v0 = round_bf16(_mm512_add_ps(load_bfloat16_to_m512(xr + d), load_bfloat16_to_m512(rr + d)));
                        const __m512 v1 = round_bf16(_mm512_add_ps(load_bfloat16_to_m512(xr + d + 16), load_bfloat16_to_m512(rr + d + 16)));
                        store_bf16(xr + d, v0);
                        store_bf16(xr + d + 16, v1);
                        _mm512_store_ps(xf + d, v0);
                        _mm512_store_ps(xf + d + 16, v1);
                        acc0 = _mm512_fmadd_ps(v0, v0, acc0);
                        acc1 = _mm512_fmadd_ps(v1, v1, acc1);
                    }
                } else if (res_f32) {
                    const float* rr = res_f32 + (size_t)l * D;
                    for (int d = 0; d < D; d += 32) {
                        const __m512 v0 = round_bf16(_mm512_add_ps(load_bfloat16_to_m512(xr + d), _mm512_loadu_ps(rr + d)));
                        const __m512 v1 = round_bf16(_mm512_add_ps(load_bfloat16_to_m512(xr + d + 16), _mm512_loadu_ps(rr + d + 16)));
                        store_bf16(xr + d, v0);
                        store_bf16(xr + d + 16, v1);
                        _mm512_store_ps(xf + d, v0);
                        _mm512_store_ps(xf + d + 16, v1);
                        acc0 = _mm512_fmadd_ps(v0, v0, acc0);
                        acc1 = _mm512_fmadd_ps(v1, v1, acc1);
                    }
                } else {
                    for (int d = 0; d < D; d += 32) {
                        const __m512 v0 = load_bfloat16_to_m512(xr + d);
                        const __m512 v1 = load_bfloat16_to_m512(xr + d + 16);
                        _mm512_store_ps(xf + d, v0);
                        _mm512_store_ps(xf + d + 16, v1);
                        acc0 = _mm512_fmadd_ps(v0, v0, acc0);
                        acc1 = _mm512_fmadd_ps(v1, v1, acc1);
                    }
                }
                const float ss = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
                const float inv = 1.0f / std::sqrt(ss / (float)D + eps);
                const __m512 rv = _mm512_set1_ps(inv);
                bf16* dst_xn = xn_out ? (xn_out + (size_t)l * D) : nullptr;
                for (int d = 0; d < D; d += 16) {
                    const __m512 n = round_bf16(_mm512_mul_ps(_mm512_load_ps(xf + d), rv));
                    const __m512 y = _mm512_mul_ps(n, load_bfloat16_to_m512(w + d));
                    if (dst_xn) store_bf16(dst_xn + d, y);
                    const uint32_t kt = (uint32_t)d / 8u;
                    encode_bfp16_block8_f32_avx512(_mm512_castps512_ps256(y), grp_dst + (size_t)kt * MM_TILE_BYTES + r * 9);
                    encode_bfp16_block8_f32_avx512(_mm512_extractf32x8_ps(y, 1), grp_dst + (size_t)(kt + 1u) * MM_TILE_BYTES + r * 9);
                }
            }
        }
    });
}

// Fused attn_gate (attn *= sigmoid(gate)) + acc16 bfp16 packing directly from AVX-512 registers
inline void attn_gate_and_pack_acc16(
    uint8_t* x_packed, const bf16* attn, const bf16* kvqg,
    int L, int L_pad, int kvqg_stride, int gate_off, int DQ) {
    const float* sig = sigmoid_bf16_table();
    const uint32_t kt_n = (uint32_t)DQ / 8u;
    const int n_g = L_pad / 8;
    prefill_pool().run(n_g, [&](int64_t g0, int64_t g1, int) {
        for (int64_t g = g0; g < g1; g++) {
            uint8_t* grp_dst = x_packed + (size_t)g * kt_n * MM_TILE_BYTES;
            for (int r = 0; r < 8; r++) {
                const int l = (int)(8 * g + r);
                if (l >= L) {
                    for (uint32_t kt = 0; kt < kt_n; kt++) {
                        std::memset(grp_dst + (size_t)kt * MM_TILE_BYTES + r * 9, 0, 9);
                    }
                    continue;
                }
                const bf16* gptr = kvqg + (size_t)l * kvqg_stride + gate_off;
                const bf16* aptr = attn + (size_t)l * DQ;
                for (int i = 0; i < DQ; i += 16) {
                    const __m512i gi = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(gptr + i)));
                    const __m512 y = _mm512_mul_ps(load_bfloat16_to_m512(aptr + i), _mm512_i32gather_ps(gi, sig, 4));
                    const uint32_t kt = (uint32_t)i / 8u;
                    encode_bfp16_block8_f32_avx512(_mm512_castps512_ps256(y), grp_dst + (size_t)kt * MM_TILE_BYTES + r * 9);
                    encode_bfp16_block8_f32_avx512(_mm512_extractf32x8_ps(y, 1), grp_dst + (size_t)(kt + 1u) * MM_TILE_BYTES + r * 9);
                }
            }
        }
    });
}

// Bonsai/prefill_attn packing offsets (DH = 128)
inline size_t attn_row_block_off(int r, int kb, int DH) {
    return (((size_t)(r / 16) * (DH / 8) + kb) * 2 + (r % 16) / 8) * 72 + (r % 8) * 9;
}
inline size_t attn_vt_block_off(int t, int d, int DH) {
    const int bpc = DH / 64;     // 2
    const int pairs = bpc / 2;   // 1
    const int jb = d / 8;
    const size_t tile = (size_t)(t / 128) * (16 * DH / 8)
                      + (size_t)(jb / bpc) * (32 * pairs)
                      + (size_t)((jb % bpc) / 2) * 32
                      + (size_t)((t % 128) / 16) * 4
                      + (size_t)(jb % 2) * 2
                      + (size_t)((t % 16) / 8);
    return tile * 72 + (d % 8) * 9;
}

// Out-of-place RoPE on one head (leaves NPU-output BO read-only so CPU never dirties its cache lines!)
inline void head_rope_copy(bf16* dst, const bf16* src, int half, const float* cos_t, const float* sin_t) {
    for (int i = 0; i < half; i += 16) {
        const __m512 x1 = load_bfloat16_to_m512(src + i), x2 = load_bfloat16_to_m512(src + i + half);
        const __m512 c = _mm512_loadu_ps(cos_t + i), s = _mm512_loadu_ps(sin_t + i);
        store_bf16(dst + i, _mm512_fmsub_ps(x1, c, _mm512_mul_ps(x2, s)));
        store_bf16(dst + i + half, _mm512_fmadd_ps(x2, c, _mm512_mul_ps(x1, s)));
    }
}

// Fused RoPE + decode KV store + bfp16 Q/K/V^T pack for Bonsai/prefill_attn
// kvqg layout (no 2KV->4KV dup): [K 256 | V 256 | Q 4096 | Gate 4096], stride = 8704
// IMPORTANT: kvqg is strictly READ-ONLY here so we never dirty CPU cache lines of y_kvqg_bo!
inline void rope_kv_and_pack_attn(
    const bf16* kvqg, int L, int L_attn, int pos0, int L_kv_pad,
    const minicpm5_moe_desc& desc, const rope_table& rope, const kv_cache_view& kv,
    uint8_t* q_bfp, uint8_t* kv_bfp) {
    const int DH = (int)desc.DH;
    const int half = rope.half;
    const int H = (int)desc.num_heads;
    const int HKV = (int)desc.model_kv_heads;
    const int DK_m = HKV * DH;
    const int stride = 2 * DK_m + 2 * (int)desc.DQ;
    const size_t rb = (size_t)DH * 9 / 8;
    const float q_scale = 1.4426950408889634f / std::sqrt((float)DH);  // log2(e) / sqrt(128)

    // 1. RoPE K & Q, store K & V into decode KV cache, and pack Q directly into q_bfp
    prefill_pool().run(L_attn, [&](int64_t l0, int64_t l1, int) {
        for (int l = (int)l0; l < (int)l1; l++) {
            if (l >= L) {
                for (int h = 0; h < H; h++) {
                    uint8_t* qh = q_bfp + (size_t)h * L_attn * rb;
                    for (int kb = 0; kb < DH / 8; kb++) {
                        std::memset(qh + attn_row_block_off(l, kb, DH), 0, 9);
                    }
                }
                continue;
            }
            const float* c = rope.cos_t.data() + (size_t)l * half;
            const float* s = rope.sin_t.data() + (size_t)l * half;
            const bf16* row = kvqg + (size_t)l * stride;
            for (int h = 0; h < HKV; h++) {
                head_rope_copy(kv.row(0, h, pos0 + l), row + h * DH, half, c, s);
                std::memcpy(kv.row(1, h, pos0 + l), row + DK_m + h * DH, (size_t)DH * sizeof(bf16));
            }
            for (int h = 0; h < H; h++) {
                const bf16* qsrc = row + 2 * DK_m + h * DH;
                uint8_t* qh_dst = q_bfp + (size_t)h * L_attn * rb;
                const __m512 q_sc512 = _mm512_set1_ps(q_scale);
                for (int i = 0; i < half; i += 16) {
                    const __m512 x1 = load_bfloat16_to_m512(qsrc + i), x2 = load_bfloat16_to_m512(qsrc + i + half);
                    const __m512 cv = _mm512_loadu_ps(c + i), sv = _mm512_loadu_ps(s + i);
                    const __m512 y1 = _mm512_mul_ps(_mm512_fmsub_ps(x1, cv, _mm512_mul_ps(x2, sv)), q_sc512);
                    const __m512 y2 = _mm512_mul_ps(_mm512_fmadd_ps(x2, cv, _mm512_mul_ps(x1, sv)), q_sc512);
                    const int kb1 = i / 8, kb2 = (i + half) / 8;
                    encode_bfp16_block8_f32_avx512(_mm512_castps512_ps256(y1), qh_dst + attn_row_block_off(l, kb1, DH));
                    encode_bfp16_block8_f32_avx512(_mm512_extractf32x8_ps(y1, 1), qh_dst + attn_row_block_off(l, kb1 + 1, DH));
                    encode_bfp16_block8_f32_avx512(_mm512_castps512_ps256(y2), qh_dst + attn_row_block_off(l, kb2, DH));
                    encode_bfp16_block8_f32_avx512(_mm512_extractf32x8_ps(y2, 1), qh_dst + attn_row_block_off(l, kb2 + 1, DH));
                }
            }
        }
    });

    // 2. Pack K and V^T for [0, L_kv_pad) from decode KV cache into kv_bfp
    uint8_t* k_out = kv_bfp;
    uint8_t* v_out = kv_bfp + (size_t)HKV * L_kv_pad * rb;
    const int n_t8 = L_kv_pad / 8;
    prefill_pool().run(HKV * n_t8, [&](int64_t idx0, int64_t idx1, int) {
        for (int64_t idx = idx0; idx < idx1; idx++) {
            const int h = (int)(idx / n_t8);
            const int t0 = (int)((idx % n_t8) * 8);
            uint8_t* kh = k_out + (size_t)h * L_kv_pad * rb;
            uint8_t* vh = v_out + (size_t)h * L_kv_pad * rb;
            for (int dt = 0; dt < 8; dt++) {
                const int t = t0 + dt;
                if (t < pos0 + L) {
                    const bf16* ksrc = kv.row(0, h, t);
                    for (int kb = 0; kb < DH / 8; kb++) {
                        encode_bfp16_block8_bf16_avx512(ksrc + kb * 8, kh + attn_row_block_off(t, kb, DH));
                    }
                } else {
                    for (int kb = 0; kb < DH / 8; kb++) {
                        std::memset(kh + attn_row_block_off(t, kb, DH), 0, 9);
                    }
                }
            }
            // V^T: AVX2 8x8 transpose of 8 consecutive keys [t0 .. t0+7] x 8 dims at a time
            const bf16* vrows[8];
            for (int dt = 0; dt < 8; dt++) {
                vrows[dt] = (t0 + dt < pos0 + L) ? kv.row(1, h, t0 + dt) : nullptr;
            }
            for (int d0 = 0; d0 < DH; d0 += 8) {
                __m128i r0 = vrows[0] ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(vrows[0] + d0)) : _mm_setzero_si128();
                __m128i r1 = vrows[1] ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(vrows[1] + d0)) : _mm_setzero_si128();
                __m128i r2 = vrows[2] ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(vrows[2] + d0)) : _mm_setzero_si128();
                __m128i r3 = vrows[3] ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(vrows[3] + d0)) : _mm_setzero_si128();
                __m128i r4 = vrows[4] ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(vrows[4] + d0)) : _mm_setzero_si128();
                __m128i r5 = vrows[5] ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(vrows[5] + d0)) : _mm_setzero_si128();
                __m128i r6 = vrows[6] ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(vrows[6] + d0)) : _mm_setzero_si128();
                __m128i r7 = vrows[7] ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(vrows[7] + d0)) : _mm_setzero_si128();
                __m128i t01l = _mm_unpacklo_epi16(r0, r1), t01h = _mm_unpackhi_epi16(r0, r1);
                __m128i t23l = _mm_unpacklo_epi16(r2, r3), t23h = _mm_unpackhi_epi16(r2, r3);
                __m128i t45l = _mm_unpacklo_epi16(r4, r5), t45h = _mm_unpackhi_epi16(r4, r5);
                __m128i t67l = _mm_unpacklo_epi16(r6, r7), t67h = _mm_unpackhi_epi16(r6, r7);
                __m128i u0 = _mm_unpacklo_epi32(t01l, t23l), u1 = _mm_unpackhi_epi32(t01l, t23l);
                __m128i u2 = _mm_unpacklo_epi32(t01h, t23h), u3 = _mm_unpackhi_epi32(t01h, t23h);
                __m128i u4 = _mm_unpacklo_epi32(t45l, t67l), u5 = _mm_unpackhi_epi32(t45l, t67l);
                __m128i u6 = _mm_unpacklo_epi32(t45h, t67h), u7 = _mm_unpackhi_epi32(t45h, t67h);
                __m128i cols[8] = {
                    _mm_unpacklo_epi64(u0, u4), _mm_unpackhi_epi64(u0, u4),
                    _mm_unpacklo_epi64(u1, u5), _mm_unpackhi_epi64(u1, u5),
                    _mm_unpacklo_epi64(u2, u6), _mm_unpackhi_epi64(u2, u6),
                    _mm_unpacklo_epi64(u3, u7), _mm_unpackhi_epi64(u3, u7),
                };
                uint8_t* vbase = vh + attn_vt_block_off(t0, d0, DH);
                for (int dd = 0; dd < 8; dd++) {
                    const __m256 fv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(cols[dd]), 16));
                    encode_bfp16_block8_f32_avx512(fv, vbase + dd * 9);
                }
            }
        }
    });
}

// =============================================================================
// Sequence generators (mm_acc16s SHARE, Bonsai/prefill_attn, MiniCPM5/moe_prefill)
// =============================================================================
inline void gen_mm_acc16s_seq(
    npu_sequence* seq, uint32_t rows, uint32_t Din, uint32_t Dout,
    size_t w_offset, size_t y_offset, int act, size_t x_offset = 0,
    uint32_t y_pitch = 0, bool x_hid = false) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const bool glu = (act == 3 || act == 5);
    const bool half = (Dout % MM_ROUND_N == 512u);
    if (y_pitch == 0u) y_pitch = Dout;
    const uint32_t slices = Din / MM_K_SLICE;
    const uint32_t pair_words = 2u * MM_QW_WORDS;
    const uint32_t pair_all_k = slices * pair_words;
    const uint32_t x_row8_words = Din / 8u * MM_TILE_BYTES / 4u;

    seq->clear_cmds();
    for (int row = 2; row < 6; row++) {
        for (uint32_t col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), MM_K_DIV_K_ADDR, slices);
            seq->rtp_write(get_tile(row, col), MM_ACT_ADDR, (uint32_t)act);
        }
    }

    uint32_t round = 0;
    auto emit = [&](uint32_t rm, auto pair, uint32_t pair_step, auto col) {
        const uint32_t bd_offset = (round % 2u) * 8u;
        const npu_bd_id y_bd = npu_bd_id(0 + bd_offset), x_bd = npu_bd_id(1 + bd_offset),
                        w_bd = npu_bd_id(2 + bd_offset), y2_bd = npu_bd_id(3 + bd_offset);
        for (uint32_t c = 0; c < 8u; c++) {
            const uint32_t w_word = (uint32_t)(w_offset / 4u) + pair(c) * pair_all_k;
            seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], w_bd, it_channel_1,
                {0, 0, 0, w_word}, {slices, 2, 4, pair_words / 4u},
                {pair_words, pair_step * pair_all_k, pair_words / 4u, 1},
                -1, 0, false, aggressive_cache);
            const uint32_t a = c / 2u, ycol = col(2u * a) + 256u * (a % 2u);
            if (act == 5) {
                const uint32_t region = (2u * rm + c % 2u) * (Dout / 512u) + ycol / 512u;
                const uint32_t y_word = (uint32_t)(y_offset / 2u) + region * (MM_HID_REGION_BYTES_S / 4u)
                                      + (a % 2u) * (MM_HID_REGION_BYTES_S / 8u);
                const uint32_t s_word = (uint32_t)(y_offset / 2u)
                                      + (rows / 256u) * (Dout / 512u) * (MM_HID_REGION_BYTES_S / 4u);
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_word}, {1, 72, 4, 32}, {0, 32, MM_HID_REGION_BYTES_S / 32u, 1}, -1, 0, true);
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], y2_bd, it_channel_0,
                    {0, 0, 0, s_word}, {1, 1, 1, MM_HID_SCRATCH_WORDS_S}, {0, 0, 0, 1}, -1, 0, true);
            } else {
                const uint32_t y_elem = (uint32_t)y_offset + (MM_ROUND_M * rm + 256u * (c % 2u)) * y_pitch + ycol;
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_elem}, {1, 1, 256, 256}, {0, 0, y_pitch, 1}, -1, 0, true);
            }
        }
        for (uint32_t i = 0; i < 4u; i++) {
            if (x_hid) {
                const uint32_t x_word = (uint32_t)(x_offset / 4u)
                                      + (2u * rm + i / 2u) * slices * (MM_HID_REGION_BYTES_S / 4u)
                                      + (i % 2u) * (MM_HID_REGION_BYTES_S / 8u);
                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2u * i], x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {slices, 32, 4, 4u * MM_TILE_BYTES / 4u},
                    {MM_HID_REGION_BYTES_S / 4u, 4u * MM_TILE_BYTES / 4u, MM_HID_REGION_BYTES_S / 32u, 1});
            } else {
                const uint32_t x_word = (uint32_t)(x_offset / 4u)
                                      + (64u * rm + 32u * (i / 2u)) * x_row8_words
                                      + (i % 2u) * (16u * MM_TILE_BYTES / 4u);
                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2u * i], x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {1, slices, 32, 16u * MM_TILE_BYTES / 4u},
                    {0, 32u * MM_TILE_BYTES / 4u, x_row8_words, 1});
            }
        }
        if (round > 0u) {
            for (uint32_t c = 0; c < 8u; c++) {
                seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
                if (act == 5) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
            }
        }
        round++;
    };

    const uint32_t rounds_m = rows / MM_ROUND_M, rounds_n = Dout / MM_ROUND_N;
    const uint32_t col0 = half ? 512u : 0u, pair0 = half ? 8u : 0u;
    for (uint32_t rm = 0; rm < rounds_m; rm++) {
        if (half) {
            emit(rm, [](uint32_t c) { return 2u * (c % 4u); }, 1u, [](uint32_t c) { return c < 4u ? 0u : 1024u; });
        }
        for (uint32_t rn = 0; rn < rounds_n; rn++) {
            if (glu) {
                emit(rm, [&](uint32_t c) { return 16u * rn + c; }, 8u,
                     [&](uint32_t c) { return MM_ROUND_N * rn + 512u * (c / 4u); });
            } else {
                emit(rm, [&](uint32_t c) { return pair0 + 16u * rn + 2u * c; }, 1u,
                     [&](uint32_t c) { return col0 + MM_ROUND_N * rn + 512u * (c / 4u); });
            }
        }
    }
    for (uint32_t c = 0; c < 8u; c++) {
        seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
        if (act == 5) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

inline void gen_attn_bfp16_seq(
    npu_sequence* seq, uint32_t L_begin, uint32_t L_wanted, int L_kv_pad,
    int Heads, int KV_heads, int DH) {
    const uint32_t row_bytes = (uint32_t)DH * 9u / 8u;
    static constexpr npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    const int data_per_round = 256;
    const int rows_per_mt = 128;
    const int Q_chunks = (int)L_wanted / data_per_round;
    const int num_cu = 4;
    const int q_per_kv = Heads / KV_heads;

    seq->clear_cmds();
    for (int row = 2; row < 6; row++) {
        for (int col = 0; col < 8; col++) {
            npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, ATTN_L_BEGIN_ADDR, L_begin);
            seq->rtp_write(tile, ATTN_L_CHUNKS_ADDR, (uint32_t)Q_chunks);
            seq->rtp_write(tile, ATTN_WINDOW_ADDR, (uint32_t)L_kv_pad);
        }
    }
    auto wait_y = [&]() {
        for (int cu = 0; cu < num_cu; cu++)
            for (int col = 0; col < 2; col++)
                seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
    };
    for (int pass = 0; pass < Heads / num_cu; pass++) {
        const int kv_head = (pass * num_cu) / q_per_kv;
        for (int round = 0; round < Q_chunks; round++) {
            const int Lq_cur = (int)L_begin + round * data_per_round;
            const int kv_end = (Lq_cur + data_per_round + 127) / 128 * 128;
            const int bd_off = (round % 2) * 8;
            for (int cu = 0; cu < num_cu; cu++) {
                const int h_off = pass * num_cu + cu;
                for (int col = 0; col < 2; col++) {
                    const size_t y_off = (size_t)h_off * DH + (size_t)(round * data_per_round + col * rows_per_mt) * DH * Heads;
                    seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[cu][col], npu_bd_id(bd_off + 0), it_channel_0,
                        {0, 0, 0, (uint32_t)y_off}, {1, 1, (uint32_t)rows_per_mt, (uint32_t)DH},
                        {0, 0, (uint32_t)(DH * Heads), 1}, -1, 0, true);
                }
                const uint32_t q_bytes = (uint32_t)((size_t)(h_off * (int)L_wanted + round * data_per_round) * row_bytes);
                for (int half = 0; half < 2; half++) {
                    seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[cu][0], npu_bd_id(bd_off + 1 + half),
                        half == 0 ? it_channel_0 : it_channel_1,
                        {0, 0, 0, q_bytes + (uint32_t)half * rows_per_mt * row_bytes},
                        {1, 1, (uint32_t)rows_per_mt * row_bytes / 512u, 512u},
                        {0, 0, 512u, 1}, -1, 0, false);
                }
            }
            for (int part = 0; part < 2; part++) {
                const uint32_t kv_bytes = (uint32_t)((size_t)(part * KV_heads + kv_head) * L_kv_pad * row_bytes);
                seq->npu_dma_memcpy_nd(1, 2, MM2S, IT[1][1], npu_bd_id(bd_off + 3 + part),
                    part == 0 ? it_channel_0 : it_channel_1,
                    {0, 0, 0, kv_bytes},
                    {1, (uint32_t)kv_end / 128u, 128u * row_bytes / 512u, 512u},
                    {0, 128u * row_bytes, 512u, 1}, -1, 0, false);
            }
            if (round > 0) wait_y();
        }
        wait_y();
    }
    seq->cmds2seq();
}

struct moe_job {
    uint32_t expert_id = 0;
    uint32_t m16 = 2;
    uint32_t x_word_off = 0;
    uint32_t y0_word_off = 0;
    uint32_t y1_word_off = 0;
    uint32_t w_base_word = 0;
};

inline void emit_moe_rearm_m16(npu_sequence* seq, uint32_t m16) {
    struct mt_ch { uint32_t ctrl, start_bd; };
    static constexpr mt_ch MT_CH[7] = {
        {0xA0600u, 2u}, {0xA0610u, 3u}, {0xA0620u, 0u},
        {0xA0640u, 4u}, {0xA0648u, 24u}, {0xA0650u, 5u}, {0xA0658u, 25u},
    };
    static constexpr uint32_t MT_LK[7][2] = {{0,1},{1,0},{2,0},{3,1},{4,0},{5,0},{6,0}};
    auto bd_w = [](uint32_t bd, uint32_t w) { return 0xA0000u + 0x20u * bd + 4u * w; };
    const uint32_t x_len = MOE_X_HALF_WORDS_PER_M16 * m16;
    const uint32_t h_half = 576u * m16;
    const uint32_t h_full = 1152u * m16;
    const uint32_t h_d2 = (m16 << 17) | 0x23fu;
    for (uint32_t col = 0; col < MOE_COLS; col++) {
        const npu_tiles mt = get_tile(1, col);
        for (const auto& ch : MT_CH) seq->rtp_write(mt, ch.ctrl, 0x2u);
        for (const auto& lk : MT_LK) {
            seq->rtp_write(mt, 0xC0000u + 0x10u * lk[0], 63u);
            seq->rtp_write(mt, 0xC0000u + 0x10u * lk[0], lk[1]);
        }
        seq->rtp_write(mt, bd_w(0u, 0u), x_len);
        seq->rtp_write(mt, bd_w(1u, 0u), x_len);
        seq->rtp_write(mt, bd_w(2u, 0u), h_half);
        seq->rtp_write(mt, bd_w(2u, 4u), h_d2);
        seq->rtp_write(mt, bd_w(22u, 0u), h_half);
        seq->rtp_write(mt, bd_w(22u, 1u), (0x002a0000u + MOE_MT_H_E_OFF) + h_half);
        seq->rtp_write(mt, bd_w(22u, 4u), h_d2);
        seq->rtp_write(mt, bd_w(3u, 0u), h_half);
        seq->rtp_write(mt, bd_w(3u, 4u), h_d2);
        seq->rtp_write(mt, bd_w(23u, 0u), h_half);
        seq->rtp_write(mt, bd_w(23u, 1u), (0x003a0000u + MOE_MT_H_E_OFF) + h_half + 72u);
        seq->rtp_write(mt, bd_w(23u, 4u), h_d2);
        seq->rtp_write(mt, bd_w(4u, 0u), 0x81000000u | x_len);
        seq->rtp_write(mt, bd_w(6u, 0u), 0x81800000u | (h_full - 1152u));
        for (uint32_t bd = 7u; bd <= 21u; bd++) seq->rtp_write(mt, bd_w(bd, 0u), 0x81800000u | h_full);
        seq->rtp_write(mt, bd_w(24u, 0u), 0x82000000u | x_len);
        for (uint32_t bd = 25u; bd <= 40u; bd++) seq->rtp_write(mt, bd_w(bd, 0u), 0x82800000u | h_full);
        for (const auto& ch : MT_CH) {
            seq->rtp_write(mt, ch.ctrl, 0u);
            seq->rtp_write(mt, ch.ctrl + 4u, ch.start_bd);
        }
    }
}

inline void gen_moe_prefill_seq(npu_sequence* seq, const std::vector<moe_job>& jobs, uint32_t& cur_m16) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    seq->clear_cmds();
    if (jobs.empty()) { seq->cmds2seq(); return; }
    std::array<std::vector<const moe_job*>, MOE_M16_MAX + 1> buckets;
    for (const auto& j : jobs) buckets[j.m16].push_back(&j);

    for (uint32_t m16 = MOE_M16_MAX; m16 >= 2u; m16 -= 2u) {
        const auto& b = buckets[m16];
        if (b.empty()) continue;
        if (m16 != cur_m16) { emit_moe_rearm_m16(seq, m16); cur_m16 = m16; }
        const uint32_t n_total = (uint32_t)b.size();
        const uint32_t n_waves = (n_total + MOE_COLS - 1u) / MOE_COLS;
        std::array<uint32_t, MOE_COLS> col_n{};
        for (uint32_t c = 0; c < MOE_COLS; c++)
            if (c < n_total) col_n[c] = (n_total - 1u - c) / MOE_COLS + 1u;
        for (uint32_t c = 0; c < MOE_COLS; c++) {
            if (!col_n[c]) continue;
            for (uint32_t r = 0; r < MOE_ROWS; r++) {
                const npu_tiles ct = get_tile(r + 2u, c);
                seq->rtp_write(ct, MOE_RTP_ADDR + 0u, col_n[c]);
                seq->rtp_write(ct, MOE_RTP_ADDR + 4u, m16);
            }
        }
        for (uint32_t c = 0; c < MOE_COLS; c++) {
            if (!col_n[c]) continue;
            for (uint32_t r = 0; r < MOE_ROWS; r++) seq->rtp_write(get_tile(r + 2u, c), MOE_GO_LOCK_REG, 1u);
        }
        const uint32_t x_words = MOE_X_WORDS_PER_M16 * m16;
        const uint32_t y_words = MOE_Y_PAIR_WORDS_PER_M16 * m16;
        auto wait_gu = [&](uint32_t wave) {
            const uint32_t base = wave * MOE_COLS;
            const uint32_t n_act = std::min<uint32_t>(MOE_COLS, n_total - base);
            for (uint32_t c = 0; c < n_act; c++) {
                seq->npu_dma_wait(IT[c], MM2S, it_channel_0);
                seq->npu_dma_wait(IT[c], MM2S, it_channel_1);
            }
        };
        auto wait_s2mm = [&](uint32_t wave) {
            const uint32_t base = wave * MOE_COLS;
            const uint32_t n_act = std::min<uint32_t>(MOE_COLS, n_total - base);
            for (uint32_t c = 0; c < n_act; c++) {
                seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
                seq->npu_dma_wait(IT[c], S2MM, it_channel_1);
            }
        };
        for (uint32_t w = 0; w < n_waves; w++) {
            if (w >= 2u) wait_s2mm(w - 2u);
            if (w >= 1u) wait_gu(w - 1u);
            const uint32_t base = w * MOE_COLS;
            const uint32_t n_act = std::min<uint32_t>(MOE_COLS, n_total - base);
            const int db = (w & 1u) ? 10 : 6;
            for (uint32_t c = 0; c < n_act; c++) {
                const moe_job& job = *b[base + c];
                const uint32_t eb = job.w_base_word + job.expert_id * MOE_EXPERT_WORDS;
                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[c], bd_0, it_channel_0,
                    {0, 0, 0, job.x_word_off}, {1, 1, 1, x_words}, {0, 0, 0, 1}, 0, 0, false, normal_cache);
                seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], bd_1, it_channel_0,
                    {0, 0, 0, eb}, {32u, 2u, 32u, 37u}, {2u * MOE_UNIT_WORDS, MOE_CHANNEL_WORDS, 37u, 1u},
                    1, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], bd_2, it_channel_0,
                    {0, 0, 0, eb + 64u * MOE_UNIT_WORDS}, {32u, 2u, 32u, 37u},
                    {2u * MOE_UNIT_WORDS, MOE_CHANNEL_WORDS, 37u, 1u}, 1, 0, true, aggressive_cache);
                seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], npu_bd_id(db + 0), it_channel_0,
                    {0, 0, 0, eb + MOE_GU_HALF_WORDS}, {1, 1, 1, MOE_DN_HALF_WORDS}, {0, 0, 0, 1},
                    1, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], bd_3, it_channel_1,
                    {0, 0, 0, eb + MOE_UNIT_WORDS}, {32u, 2u, 32u, 37u},
                    {2u * MOE_UNIT_WORDS, MOE_CHANNEL_WORDS, 37u, 1u}, -1, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], bd_4, it_channel_1,
                    {0, 0, 0, eb + 65u * MOE_UNIT_WORDS}, {32u, 2u, 32u, 37u},
                    {2u * MOE_UNIT_WORDS, MOE_CHANNEL_WORDS, 37u, 1u}, -1, 0, true, aggressive_cache);
                seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], npu_bd_id(db + 1), it_channel_1,
                    {0, 0, 0, eb + MOE_CHANNEL_WORDS + MOE_GU_HALF_WORDS}, {1, 1, 1, MOE_DN_HALF_WORDS}, {0, 0, 0, 1},
                    -1, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], npu_bd_id(db + 2), it_channel_0,
                    {0, 0, 0, job.y0_word_off}, {1, 1, 1, y_words}, {0, 0, 0, 1}, -1, 0, true);
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], npu_bd_id(db + 3), it_channel_1,
                    {0, 0, 0, job.y1_word_off}, {1, 1, 1, y_words}, {0, 0, 0, 1}, -1, 0, true);
            }
        }
        if (n_waves >= 2u) wait_s2mm(n_waves - 2u);
        if (n_waves >= 1u) { wait_gu(n_waves - 1u); wait_s2mm(n_waves - 1u); }
    }
    seq->cmds2seq();
}

// =============================================================================
// Fast Prefill Engine (mm_acc16s + attn_bfp16 + mc5_moe via minicpm5_prefill.switches)
// =============================================================================
#if !defined(FLM_USE_HRX)

class fast_prefill_engine {
public:
    bool ready = false;

    fast_prefill_engine(npu_xclbin_manager* npu, const std::string& xclbin_dir, const minicpm5_moe_desc& d)
        : desc(d) {
        const char* no = std::getenv("MC5_NO_FAST_PREFILL");
        if (no && no[0] == '1') return;
        const std::string mm_path = utils::path_join(xclbin_dir, "mm_acc16s.xclbin");
        const std::string sw_path = utils::path_join(xclbin_dir, "minicpm5_prefill.switches");
        std::ifstream f1(mm_path, std::ios::binary), f2(sw_path, std::ios::binary);
        if (!f1 || !f2) return;
        f1.close(); f2.close();

        mm_mgr = npu->register_xclbin(mm_path);
        if (!load_switches(sw_path)) return;

        attn_app = mm_mgr->create_app();
        for (int i = 0; i < 4; i++) {
            moe_apps[i] = mm_mgr->create_app();
            rl_moes[i] = mm_mgr->create_runlist();
        }
        rl_attn = mm_mgr->create_runlist();
        rl_shexp = mm_mgr->create_runlist();
        rl_dense = mm_mgr->create_runlist();
        rl_cold = mm_mgr->create_runlist();

        dense_w.resize(desc.num_hidden_layers);
        const uint32_t D = desc.D, DQ = desc.DQ, DK_m = desc.model_kv_heads * desc.DH;
        const size_t kvqg_b = q4k_bytes(2 * DK_m + 2 * DQ, D);
        const size_t o_b = q4k_bytes(D, DQ);
        off_kvqg = 0;
        off_o = kvqg_b;
        off_ug = off_o + o_b;
        off_dense_dn = off_ug + q4k_bytes(2 * desc.dense_width, D);
        dense_total = off_dense_dn + q4k_bytes(D, desc.dense_width);
        off_shexp_dn = off_ug + q4k_bytes(2 * desc.expert_width, D);
        moe_total = off_shexp_dn + q4k_bytes(D, desc.expert_width);

        for (uint32_t l = 0; l < desc.num_hidden_layers; l++) {
            const bool is_dense = desc.layer_kind(l) == minicpm5_moe_layer_kind::dense;
            dense_w[l] = attn_app.create_bo_buffer<uint8_t>(is_dense ? dense_total : moe_total);
        }
        ready = true;
    }

    void load_layer_weights(int l, Q4NX& q4nx) {
        if (!ready) return;
        const uint32_t D = desc.D, DQ = desc.DQ, DK_m = desc.model_kv_heads * desc.DH;
        const std::string pfx = "model.layer." + std::to_string(l) + ".";
        uint8_t* dst = dense_w[l].data();

        auto load_re2 = [&](const std::string& name, size_t off, uint32_t rows, uint32_t cols) {
            buffer<uint8_t> tmp;
            q4nx.load_weights(tmp, name);
            if (tmp.size() != q4k_bytes(rows, cols)) {
                throw std::runtime_error("mc5_fast: weight size mismatch for " + name);
            }
            reorder_cpy2(dst + off, tmp.data(), tmp.size(), (int)cols);
        };
        // kvqg: k(256), v(256), q(4096), gate(4096) back to back (each reorder_cpy2)
        size_t o = off_kvqg;
        load_re2(pfx + "self_attn.k_proj.weight", o, DK_m, D); o += q4k_bytes(DK_m, D);
        load_re2(pfx + "self_attn.v_proj.weight", o, DK_m, D); o += q4k_bytes(DK_m, D);
        load_re2(pfx + "self_attn.q_proj.weight", o, DQ, D);   o += q4k_bytes(DQ, D);
        load_re2(pfx + "self_attn.gate_proj.weight", o, DQ, D);
        load_re2(pfx + "self_attn.o_proj.weight", off_o, D, DQ);

        const bool is_dense = desc.layer_kind(l) == minicpm5_moe_layer_kind::dense;
        if (is_dense) {
            buffer<uint8_t> wu, wg;
            q4nx.load_weights(wu, pfx + "mlp.up_proj.weight");
            q4nx.load_weights(wg, pfx + "mlp.gate_proj.weight");
            std::vector<uint8_t> inter(wu.size() + wg.size());
            const size_t slab = q4k_bytes(512, D);
            for (uint32_t s = 0; s < desc.dense_width / 512; s++) {
                std::memcpy(inter.data() + (size_t)s * 2 * slab, wu.data() + (size_t)s * slab, slab);
                std::memcpy(inter.data() + ((size_t)s * 2 + 1) * slab, wg.data() + (size_t)s * slab, slab);
            }
            reorder_cpy2(dst + off_ug, inter.data(), inter.size(), (int)D);
            load_re2(pfx + "mlp.down_proj.weight", off_dense_dn, D, desc.dense_width);
        } else {
            buffer<uint8_t> wu, wg;
            q4nx.load_weights(wu, pfx + "mlp.share_up_exps_proj.weight");
            q4nx.load_weights(wg, pfx + "mlp.share_gate_exps_proj.weight");
            std::vector<uint8_t> inter(wu.size() + wg.size());
            std::memcpy(inter.data(), wu.data(), wu.size());
            std::memcpy(inter.data() + wu.size(), wg.data(), wg.size());
            reorder_cpy2(dst + off_ug, inter.data(), inter.size(), (int)D);
            load_re2(pfx + "mlp.share_down_exps_proj.weight", off_shexp_dn, D, desc.expert_width);
        }
        dense_w[l].sync_to_device();
    }

    void forward(bf16* x, int L, int pos0, std::vector<minicpm5_moe_layer_buffers>& layers, uint32_t MAX_L) {
        const bool time_host = std::getenv("MC5_TIME_HOST") != nullptr;
        const bool dbg = std::getenv("MC5_FAST_DEBUG") != nullptr;
        auto print_stat = [&](const char* tag, uint32_t layer, const bf16* p, size_t n) {
            if (!dbg || layer > 1) return;
            double s2 = 0, mx = 0; int nans = 0;
            for (size_t i = 0; i < n; i++) {
                float v = (float)p[i];
                if (!std::isfinite(v)) { nans++; continue; }
                s2 += (double)v * v;
                if (std::fabs(v) > mx) mx = std::fabs(v);
            }
            std::printf("[mc5_fast dbg L%u] %-10s rms=%.4f max=%.4f nans=%d first4=(%.3f,%.3f,%.3f,%.3f)\n",
                        layer, tag, std::sqrt(s2 / std::max<size_t>(n, 1)), mx, nans,
                        (float)p[0], (float)p[1], (float)p[2], (float)p[3]);
            std::fflush(stdout);
        };
        using clk = std::chrono::steady_clock;
        double t_norm = 0, t_mm = 0, t_rope_pack = 0, t_attn = 0, t_o = 0, t_shexp = 0, t_moe = 0, t_host_end = 0;
        double t_router = 0, t_xnbfp = 0, t_pack_a = 0, t_seq_a = 0, t_shexp_wait = 0;
        double t_elf_a = 0, t_pack_b = 0, t_seq_b = 0, t_wait_a = 0, t_elf_b = 0, t_scat_a = 0, t_wait_b = 0;
        size_t total_jobs = 0, total_m16 = 0;
        auto lap = [](double& acc, clk::time_point& t) {
            auto n = clk::now();
            acc += std::chrono::duration<double, std::micro>(n - t).count();
            t = n;
        };

        mc5::array_lock alock;
        const int D = (int)desc.D, DQ = (int)desc.DQ, DK_m = (int)(desc.model_kv_heads * desc.DH);
        const int kvqg_N = 2 * DK_m + 2 * DQ;  // 8704
        const uint32_t L_pad = ((uint32_t)L + MM_ROUND_M - 1u) / MM_ROUND_M * MM_ROUND_M;
        const uint32_t L_attn = ((uint32_t)L + 255u) / 256u * 256u;
        const int L_kv_pad = ((pos0 + (int)L_attn + 127) / 128) * 128;

        ensure_buffers(L_pad, L_attn, L_kv_pad);
        mm_cache_entry& mc = get_mm_cache(L_pad);
        gen_attn_bfp16_seq(attn_app.seq(), (uint32_t)pos0, L_attn, L_kv_pad,
                           (int)desc.num_heads, (int)desc.model_kv_heads, (int)desc.DH);
        rope.build(L, desc, pos0);
        xn.resize((size_t)L * D);
        router_out.resize((size_t)L * desc.num_experts);
        moe_sum.resize((size_t)L * D);

        // Cold switch into mm once at start of prefill chunk
        rl_cold.reset();
        rl_cold.add(sw_run("cold_mm"));
        rl_cold.execute();
        wait_rl(rl_cold, "mc5_fast cold_mm");

        bool pending_res_f32 = false;
        for (uint32_t l = 0; l < desc.num_hidden_layers; l++) {
            auto& buf = layers[l];
            const minicpm5_moe_layer_def& Wd = desc.layer_def(l);
            const u8* rms = (const u8*)buf.rms->data();
            auto t = clk::now();

            // ---- 1. Input RMSNorm (+ fused previous layer MoE residual) + pack X + KVQG GEMM ----
            rms_norm_and_pack_acc16(x_bo.data(), nullptr, x,
                reinterpret_cast<const bf16*>(rms + Wd.input_layer_norm.offset),
                L, (int)L_pad, D, desc.rms_norm_eps,
                nullptr, pending_res_f32 ? moe_sum.data() : nullptr);
            pending_res_f32 = false;
            parallel_sync_to_device(x_bo, mm_x_bytes(L_pad, D));
            lap(t_norm, t);

            auto r_kvqg = mc.kvqg.create_run(y_kvqg_bo, x_bo, dense_w[l]);
            r_kvqg.start();
            flm::npu::wait_for_completion(r_kvqg, "mc5_fast kvqg");
            parallel_sync_from_device(y_kvqg_bo, (size_t)L * kvqg_N * sizeof(bf16));
            print_stat("kvqg", l, y_kvqg_bo.data(), (size_t)L * kvqg_N);
            if (dbg && l <= 1) {
                std::vector<bf16> xn_ref((size_t)L * D);
                rms_norm(xn_ref.data(), x, reinterpret_cast<const bf16*>(rms + Wd.input_layer_norm.offset), L, D, desc.rms_norm_eps);
                q4k_matrix mq; mq.base = buf.proj->data() + Wd.attn_q.offset; mq.K = D; mq.N = DQ; mq.relaid = true;
                std::vector<bf16> q_ref((size_t)L * DQ);
                dequant_mm(q_ref.data(), mq, xn_ref.data(), L);
                double dot=0, na=0, nb=0;
                for (int r = 0; r < L; r++) for (int c = 0; c < DQ; c++) {
                    double a = (float)y_kvqg_bo.data()[(size_t)r * kvqg_N + 2 * DK_m + c];
                    double b = (float)q_ref[(size_t)r * DQ + c];
                    dot += a*b; na += a*a; nb += b*b;
                }
                std::printf("[mc5_fast cmp L%u] Q cos=%.6f\n", l, dot / std::sqrt(na * nb));
            }
            lap(t_mm, t);

            // ---- 2. RoPE + decode KV store + bfp16 Q/K/V^T pack ----
            kv_cache_view kv;
            kv.base = buf.kv_cache->data();
            kv.MAX_L = MAX_L;
            kv.DH = (int)desc.DH;
            kv.heads_per_col = (int)(desc.model_kv_heads / minicpm5_moe_desc::ATTN_COLS);
            if (pos0 > 0) {
                for (int c = 0; c < 2; c++) {
                    for (int kvi = 0; kvi < 2; kvi++) {
                        const size_t off = desc.kv_block_offset(c, kvi, MAX_L) * sizeof(bf16);
                        buf.kv_cache->sync_range_from_device_exact(off, (size_t)pos0 * desc.kv_col_row() * sizeof(bf16));
                    }
                }
            }
            rope_kv_and_pack_attn(y_kvqg_bo.data(), L, (int)L_attn, pos0, L_kv_pad, desc, rope, kv,
                                  q_bfp_bo.data(), kv_bfp_bo.data());
            for (int c = 0; c < 2; c++) {
                for (int kvi = 0; kvi < 2; kvi++) {
                    const size_t off = (desc.kv_block_offset(c, kvi, MAX_L) + (size_t)pos0 * desc.kv_col_row()) * sizeof(bf16);
                    buf.kv_cache->sync_range_to_device_exact(off, (size_t)L * desc.kv_col_row() * sizeof(bf16));
                }
            }
            parallel_sync_to_device(q_bfp_bo, (size_t)desc.num_heads * L_attn * (desc.DH * 9 / 8));
            parallel_sync_to_device(kv_bfp_bo, (size_t)2 * desc.model_kv_heads * L_kv_pad * (desc.DH * 9 / 8));
            lap(t_rope_pack, t);

            // ---- 3. 32-core bfp16 Attention (mm_then_attn -> attn -> attn_then_mm) ----
            rl_attn.reset();
#ifdef _WIN32
            rl_attn.add(sw_run("cold_mm"));
#endif
            rl_attn.add(sw_run("mm_then_attn"));
            rl_attn.add(attn_app.create_run(y_attn_bo, q_bfp_bo, kv_bfp_bo));
            rl_attn.add(sw_run("attn_then_mm"));
            rl_attn.execute();
            wait_rl(rl_attn, "mc5_fast attn");
            parallel_sync_from_device(y_attn_bo, (size_t)L * DQ * sizeof(bf16));
            print_stat("attn", l, y_attn_bo.data(), (size_t)L * DQ);
            if (dbg && l <= 1) {
                // Build roped Q on host for CPU attention reference
                std::vector<bf16> q_roped((size_t)L * DQ);
                for (int r = 0; r < L; r++) {
                    const float* c = rope.cos_t.data() + (size_t)r * rope.half;
                    const float* s = rope.sin_t.data() + (size_t)r * rope.half;
                    for (uint32_t h = 0; h < desc.num_heads; h++)
                        head_rope_copy(q_roped.data() + (size_t)r * DQ + h * desc.DH,
                                       y_kvqg_bo.data() + (size_t)r * kvqg_N + 2 * DK_m + h * desc.DH, rope.half, c, s);
                }
                std::vector<bf16> a_ref((size_t)L * DQ);
                attention(a_ref.data(), q_roped.data(), DQ, kv, L, pos0, (int)desc.num_heads, (int)desc.model_kv_heads);
                double dot=0, na=0, nb=0;
                for (size_t i = 0; i < a_ref.size(); i++) {
                    double a = (float)y_attn_bo.data()[i], b = (float)a_ref[i];
                    dot += a*b; na += a*a; nb += b*b;
                }
                std::printf("[mc5_fast cmp L%u] ATTN cos=%.6f\n", l, dot / std::sqrt(na * nb));
            }
            lap(t_attn, t);

            // ---- 4. Attn gate + pack X + O GEMM + residual ----
            attn_gate_and_pack_acc16(x_bo.data(), y_attn_bo.data(), y_kvqg_bo.data(),
                                     L, (int)L_pad, kvqg_N, 2 * DK_m + DQ, DQ);
            parallel_sync_to_device(x_bo, mm_x_bytes(L_pad, DQ));
            auto r_o = mc.o.create_run(y_proj_bo, x_bo, dense_w[l]);
            r_o.start();
            flm::npu::wait_for_completion(r_o, "mc5_fast o_proj");
            parallel_sync_from_device(y_proj_bo, (size_t)L * D * sizeof(bf16));
            print_stat("o_proj", l, y_proj_bo.data(), (size_t)L * D);
            lap(t_o, t);

            // ---- 5. Post-attn RMSNorm (+ fused o_proj residual!) + MLP (Dense L0 or MoE L1..27) ----
            const bool is_dense = desc.layer_kind(l) == minicpm5_moe_layer_kind::dense;
            rms_norm_and_pack_acc16(x_bo.data(), is_dense ? nullptr : xn.data(), x,
                reinterpret_cast<const bf16*>(rms + Wd.post_attntion_norm.offset),
                L, (int)L_pad, D, desc.rms_norm_eps,
                y_proj_bo.data(), nullptr);
            parallel_sync_to_device(x_bo, mm_x_bytes(L_pad, D));
            lap(t_norm, t);

            if (is_dense) {
                rl_dense.reset();
                rl_dense.add(mc.dense_ug.create_run(hid_bo, x_bo, dense_w[l]));
                rl_dense.add(mc.dense_dn.create_run(y_proj_bo, hid_bo, dense_w[l]));
                rl_dense.execute();
                wait_rl(rl_dense, "mc5_fast dense_mlp");
                y_proj_bo.sync_from_device_bytes((size_t)L * D * sizeof(bf16));
                print_stat("dense_dn", l, y_proj_bo.data(), (size_t)L * D);
                add_rows(x, y_proj_bo.data(), (size_t)L * D);
                lap(t_shexp, t);
            } else {
                // Launch shared expert on NPU while CPU runs router + packs jobs_a!
                rl_shexp.reset();
                rl_shexp.add(mc.shexp_ug.create_run(hid_bo, x_bo, dense_w[l]));
                rl_shexp.add(mc.shexp_dn.create_run(y_proj_bo, hid_bo, dense_w[l]));
                rl_shexp.execute();

                // CPU in parallel with shared expert: router (using prepacked vdpbf16ps weights!) + build routed jobs
                auto ts = clk::now();
#if defined(__GNUC__) && defined(__x86_64__)
                static const bool has_bf16 = __builtin_cpu_supports("avx512bf16");
                if (has_bf16 && desc.num_experts == 160) {
                    if (router_wp.size() < desc.num_hidden_layers) router_wp.resize(desc.num_hidden_layers);
                    if (router_wp[l].empty()) {
                        router_wp[l].resize((size_t)D * desc.num_experts);
                        prepack_router_w_bf16(reinterpret_cast<const bf16*>(rms + Wd.ffn_gate_inp.offset),
                                              router_wp[l].data(), D, (int)desc.num_experts);
                    }
                    router_logits_bf16_prepacked(router_out.data(), xn.data(), router_wp[l].data(),
                                                 L, D, (int)desc.num_experts);
                } else {
                    router_logits(router_out.data(), xn.data(),
                                  reinterpret_cast<const bf16*>(rms + Wd.ffn_gate_inp.offset),
                                  L, D, (int)desc.num_experts);
                }
#else
                router_logits(router_out.data(), xn.data(),
                              reinterpret_cast<const bf16*>(rms + Wd.ffn_gate_inp.offset),
                              L, D, (int)desc.num_experts);
#endif
                auto tasks = route(router_out.data(), *buf.router_bias, L,
                                   (int)desc.num_experts, (int)desc.top_k, desc.router_scaling);
                lap(t_router, ts);

                // Split tasks into jobs with m16 in {2, 4, 6, 8, 10} (max 160 rows/job)
                struct job_meta {
                    int task_idx;
                    int tok_start;
                    int n_rows;
                    moe_job mj;
                };
                std::vector<job_meta> all_jobs;
                all_jobs.reserve(tasks.size() * 2);
                const uint32_t w_base_w = (uint32_t)(Wd.ffn_up_exps.offset / 4u);
                for (int ti = 0; ti < (int)tasks.size(); ti++) {
                    const int total_n = (int)tasks[ti].tokens.size();
                    for (int off = 0; off < total_n; ) {
                        const int nr = std::min<int>((int)(16u * MOE_M16_MAX), total_n - off);
                        const uint32_t m16 = std::min<uint32_t>(MOE_M16_MAX, ((uint32_t)(nr + 31) / 32u) * 2u);
                        job_meta jm;
                        jm.task_idx = ti;
                        jm.tok_start = off;
                        jm.n_rows = nr;
                        jm.mj.expert_id = (uint32_t)tasks[ti].expert;
                        jm.mj.m16 = m16;
                        jm.mj.w_base_word = w_base_w;
                        all_jobs.push_back(jm);
                        off += nr;
                    }
                }
                // 4-stage MoE pipeline (14% / 26% / 42% / 18%) reusing ping-pong A/B buffers:
                //   - Stage 0 (14%) cuts pre-launch pack+seq+ELF to ~30 ms (overlapped with shexp!)
                //   - Each stage k+1's pack+seq+ELF + stage k-1's scatter hides inside stage k's NPU run!
                //   - Only stage 3's scatter (18%, ~12 ms) is exposed at the end.
                // Sort all_jobs by m16 descending BEFORE staging so each stage has minimal m16 buckets,
                // zero extra emit_moe_rearm_m16 calls, and 8-aligned cuts avoid half-empty waves!
                std::stable_sort(all_jobs.begin(), all_jobs.end(),
                                 [](const job_meta& a, const job_meta& b) { return a.mj.m16 > b.mj.m16; });

                const size_t n_all = all_jobs.size();
                struct stage_t {
                    size_t j0 = 0, j1 = 0;
                    uint32_t xw = 0, yw = 0;
                    std::vector<moe_job> jobs;
                };
                std::vector<stage_t> stages;
                static const bool single_stage = std::getenv("MC5_SINGLE_STAGE_MOE") != nullptr;
                if (single_stage && n_all >= 1) {
                    stages.push_back({0, n_all, 0, 0, {}});
                } else if (n_all >= 40) {
                    // Geometric 4-stage ramp (16 / 48 / ~180 / ~50): tiny 2-wave stage 0 hides ELF
                    // behind xn_bfp + pack_0, and 8-aligned cuts avoid half-empty waves!
                    auto align8 = [&](size_t x) { return std::min(n_all, ((x + 4) / 8) * 8); };
                    const size_t c1 = std::min<size_t>(n_all, 16);
                    const size_t c2 = std::min<size_t>(n_all, std::max<size_t>(c1 + 8, 80));
                    const size_t c3 = std::min<size_t>(n_all, std::max<size_t>(c2 + 8, align8(n_all * 84 / 100)));
                    const size_t cuts[5] = {0, c1, c2, c3, n_all};
                    for (int s = 0; s < 4; s++) {
                        if (cuts[s] < cuts[s + 1]) stages.push_back({cuts[s], cuts[s + 1], 0, 0, {}});
                    }
                } else if (n_all >= 2) {
                    const size_t mid = n_all / 2;
                    stages.push_back({0, mid, 0, 0, {}});
                    stages.push_back({mid, n_all, 0, 0, {}});
                } else if (n_all == 1) {
                    stages.push_back({0, 1, 0, 0, {}});
                }
                uint32_t max_xw = 0, max_yw = 0;
                for (auto& st : stages) {
                    st.jobs.reserve(st.j1 - st.j0);
                    for (size_t i = st.j0; i < st.j1; i++) {
                        auto& jm = all_jobs[i];
                        jm.mj.x_word_off = st.xw;
                        jm.mj.y0_word_off = st.yw;
                        jm.mj.y1_word_off = st.yw + MOE_Y_PAIR_WORDS_PER_M16 * jm.mj.m16;
                        st.xw += MOE_X_WORDS_PER_M16 * jm.mj.m16;
                        st.yw += 2u * MOE_Y_PAIR_WORDS_PER_M16 * jm.mj.m16;
                        st.jobs.push_back(jm.mj);
                    }
                    max_xw = std::max(max_xw, st.xw);
                    max_yw = std::max(max_yw, st.yw);
                }
                // Never allocate/destroy XRT BOs while rl_shexp is in flight (Windows XRT WDDM/MCDM
                // can stall and hit ERT_CMD_STATE_TIMEOUT on concurrent BO growth).
                bool shexp_waited = false;
                if (needs_moe_buffers(max_xw, max_yw)) {
                    wait_rl(rl_shexp, "mc5_fast shexp");
                    shexp_waited = true;
                }
                ensure_moe_buffers(max_xw, max_yw);

                buffer<uint32_t>* mx[2] = {&moe_x_a, &moe_x_b};
                buffer<uint32_t>* my[2] = {&moe_y_a, &moe_y_b};
                const size_t ns = stages.size();

                auto build_elf = [&](size_t s) {
                    const int slot = (int)(s & 1u);
                    uint32_t cm = 0u;
                    gen_moe_prefill_seq(moe_apps[s].seq(), stages[s].jobs, cm);
                    rl_moes[s].reset();
#ifdef _WIN32
                    // On Windows XRT, WDDM/IPU preemption can reload the base xclbin (mm) between
                    // submissions, so keep every MoE stage runlist a self-contained mm->moe->mm window.
                    rl_moes[s].add(sw_run("cold_mm"));
                    rl_moes[s].add(sw_run("mm_then_moe"));
                    rl_moes[s].add(moe_apps[s].create_run(*my[slot], *mx[slot], *buf.proj));
                    rl_moes[s].add(sw_run("moe_then_mm"));
#else
                    if (s == 0) rl_moes[s].add(sw_run("mm_then_moe"));
                    rl_moes[s].add(moe_apps[s].create_run(*my[slot], *mx[slot], *buf.proj));
                    if (s + 1 == ns) rl_moes[s].add(sw_run("moe_then_mm"));
#endif
                };

                // Launch ALL stages' ELF assemblies (0..ns-1) asynchronously IMMEDIATELY,
                // overlapping stage 0 ELF with xn_bfp + pack_half(0) + shexp!
                // On Windows XRT, hw_context is not safe to mutate (xrt::ext::kernel) concurrently
                // from multiple threads or while rl_shexp is executing, so build ELFs after rl_shexp completes.
#ifndef _WIN32
                std::vector<std::future<void>> elf_futs;
                elf_futs.reserve(ns);
                for (size_t s = 0; s < ns; s++) {
                    elf_futs.push_back(std::async(std::launch::async, [&, s] { build_elf(s); }));
                }
#endif

                // Pre-encode xn once per token into xn_bfp [L][256 blocks x 9 B] (16x less work than per-expert encode!)
                total_jobs += all_jobs.size();
                for (const auto& jm : all_jobs) total_m16 += jm.mj.m16;
                ts = clk::now();
                xn_bfp.resize((size_t)L * (D / 8) * 9u);
                prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
                    for (int64_t l = l0; l < l1; l++) {
                        const bf16* src = xn.data() + (size_t)l * D;
                        uint8_t* dst = xn_bfp.data() + (size_t)l * (D / 8) * 9u;
                        for (int kb = 0; kb < D / 8; kb++) {
                            encode_bfp16_block8_bf16_avx512(src + kb * 8, dst + kb * 9);
                        }
                    }
                });
                lap(t_xnbfp, ts);

                auto copy9 = [](uint8_t* dst, const uint8_t* src) {
                    uint64_t v;
                    std::memcpy(&v, src, 8);
                    std::memcpy(dst, &v, 8);
                    dst[8] = src[8];
                };
                auto pack_half = [&](size_t j0, size_t j1, buffer<uint32_t>& xbuf) {
                    static const uint8_t zero9[9] = {};
                    const size_t row_b = (size_t)(D / 8) * 9u;
                    const uint8_t* xbfp = xn_bfp.data();
                    uint8_t* xbase = reinterpret_cast<uint8_t*>(xbuf.data());
                    prefill_pool().run((int64_t)(j1 - j0), [&](int64_t a, int64_t b, int) {
                        for (int64_t k = a; k < b; k++) {
                            const auto& jm = all_jobs[j0 + (size_t)k];
                            const auto& toks = tasks[jm.task_idx].tokens;
                            const uint32_t m16 = jm.mj.m16;
                            uint8_t* dst_e = xbase + (size_t)jm.mj.x_word_off * 4u;
                            uint8_t* dst_o = dst_e + (size_t)MOE_X_HALF_WORDS_PER_M16 * m16 * 4u;
                            for (uint32_t ks = 0; ks < 8u; ks++) {
                                for (uint32_t m = 0; m < m16; m++) {
                                    uint8_t* pe = dst_e + (size_t)(ks * m16 + m) * 2304u;
                                    uint8_t* po = dst_o + (size_t)(ks * m16 + m) * 2304u;
                                    const uint8_t* se_r[8];
                                    const uint8_t* so_r[8];
                                    for (uint32_t r = 0; r < 8u; r++) {
                                        const int re = (int)(16u * m + r);
                                        const int ro = (int)(16u * m + 8u + r);
                                        se_r[r] = (re < jm.n_rows) ? (xbfp + (size_t)toks[jm.tok_start + re] * row_b + ks * 32u * 9u) : nullptr;
                                        so_r[r] = (ro < jm.n_rows) ? (xbfp + (size_t)toks[jm.tok_start + ro] * row_b + ks * 32u * 9u) : nullptr;
                                    }
                                    for (uint32_t k8 = 0; k8 < 32u; k8++) {
                                        uint8_t* de = pe + k8 * 72u;
                                        uint8_t* do_ = po + k8 * 72u;
                                        const size_t koff = k8 * 9u;
                                        for (uint32_t r = 0; r < 8u; r++) {
                                            copy9(de + r * 9u, se_r[r] ? (se_r[r] + koff) : zero9);
                                            copy9(do_ + r * 9u, so_r[r] ? (so_r[r] + koff) : zero9);
                                        }
                                    }
                                }
                            }
                        }
                    });
                };

                // Helper: token-parallel AVX-512 scatter-add from moe_y into moe_sum
                auto scatter_half = [&](size_t j0, size_t j1, const buffer<uint32_t>& ybuf) {
                    std::vector<int> cnt(L + 1, 0);
                    for (size_t j = j0; j < j1; j++) {
                        const auto& toks = tasks[all_jobs[j].task_idx].tokens;
                        for (int r = 0; r < all_jobs[j].n_rows; r++) cnt[toks[all_jobs[j].tok_start + r] + 1]++;
                    }
                    for (int i = 0; i < L; i++) cnt[i + 1] += cnt[i];
                    struct ref_t { uint32_t job; uint16_t r; float w; };
                    std::vector<ref_t> refs(cnt[L]);
                    std::vector<int> pos(cnt.begin(), cnt.begin() + L);
                    for (size_t j = j0; j < j1; j++) {
                        const auto& tk = tasks[all_jobs[j].task_idx];
                        for (int r = 0; r < all_jobs[j].n_rows; r++) {
                            const int tok = tk.tokens[all_jobs[j].tok_start + r];
                            refs[pos[tok]++] = {(uint32_t)j, (uint16_t)r, tk.weights[all_jobs[j].tok_start + r]};
                        }
                    }
                    const uint32_t* ybase = ybuf.data();
                    prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
                        for (int tok = (int)l0; tok < (int)l1; tok++) {
                            float* acc = moe_sum.data() + (size_t)tok * D;
                            for (int e = cnt[tok]; e < cnt[tok + 1]; e++) {
                                const auto& rf = refs[e];
                                const auto& jm = all_jobs[rf.job];
                                const uint32_t m16 = jm.mj.m16;
                                const size_t g_stride = (size_t)m16 * 1024u;
                                const bf16* y0 = reinterpret_cast<const bf16*>(ybase + jm.mj.y0_word_off) + (size_t)rf.r * 64u;
                                const bf16* y1 = reinterpret_cast<const bf16*>(ybase + jm.mj.y1_word_off) + (size_t)rf.r * 64u;
                                const __m512 wv = _mm512_set1_ps(rf.w);
                                for (uint32_t g = 0; g < 16u; g++) {
                                    const bf16* b0 = y0 + (size_t)g * g_stride;
                                    const bf16* b1 = y1 + (size_t)g * g_stride;
                                    float* dst0 = acc + g * 128u;
                                    float* dst1 = acc + g * 128u + 64u;
                                    for (int k = 0; k < 64; k += 16) {
                                        _mm512_storeu_ps(dst0 + k, _mm512_fmadd_ps(wv, load_bfloat16_to_m512(b0 + k), _mm512_loadu_ps(dst0 + k)));
                                        _mm512_storeu_ps(dst1 + k, _mm512_fmadd_ps(wv, load_bfloat16_to_m512(b1 + k), _mm512_loadu_ps(dst1 + k)));
                                    }
                                }
                            }
                        }
                    });
                };

                // Pack stage 0 while elf_futs[0..ns-1] assemble in parallel and shared expert finishes!
                ts = clk::now();
                if (ns > 0) {
                    pack_half(stages[0].j0, stages[0].j1, *mx[0]);
                    lap(t_pack_a, ts);
                    mx[0]->sync_to_device_bytes((size_t)stages[0].xw * 4u);
#ifndef _WIN32
                    elf_futs[0].get();
#endif
                    lap(t_elf_b, ts);
                }

                // Wait for shared expert, immediately launch stage 0 on NPU!
                if (!shexp_waited) wait_rl(rl_shexp, "mc5_fast shexp");
#ifdef _WIN32
                for (size_t s = 0; s < ns; s++) build_elf(s);
#endif
                lap(t_shexp_wait, ts);
                lap(t_shexp, t);

                auto tm = clk::now();
                if (ns > 0) rl_moes[0].execute();

                y_proj_bo.sync_from_device_bytes((size_t)L * D * sizeof(bf16));
                print_stat("shexp_dn", l, y_proj_bo.data(), (size_t)L * D);
                prefill_pool().run((int64_t)((size_t)L * D / 16), [&](int64_t b0, int64_t b1, int) {
                    for (int64_t i = b0 * 16; i < b1 * 16; i += 16)
                        _mm512_storeu_ps(moe_sum.data() + i, load_bfloat16_to_m512(y_proj_bo.data() + i));
                });

                // Pipeline stages 0 .. ns-1: while stage s runs on NPU, scatter stage s-1 AND pack stage s+1!
                for (size_t s = 0; s < ns; s++) {
                    if (s > 0) {
                        const int prev = (int)((s - 1) & 1u);
                        my[prev]->sync_from_device_bytes((size_t)stages[s - 1].yw * 4u);
                        scatter_half(stages[s - 1].j0, stages[s - 1].j1, *my[prev]);
                    }
                    if (s + 1 < ns) {
                        const int nxt = (int)((s + 1) & 1u);
                        pack_half(stages[s + 1].j0, stages[s + 1].j1, *mx[nxt]);
                        mx[nxt]->sync_to_device_bytes((size_t)stages[s + 1].xw * 4u);
#ifndef _WIN32
                        elf_futs[s + 1].get();  // stage s+1 ELF already assembled in parallel!
#endif
                    }
                    wait_rl(rl_moes[s], "mc5_fast moe");
                    if (s + 1 < ns) {
                        rl_moes[s + 1].execute();
                    }
                }
                lap(t_wait_b, tm);
                lap(t_moe, t);

                if (ns > 0) {
                    const int last = (int)((ns - 1) & 1u);
                    my[last]->sync_from_device_bytes((size_t)stages[ns - 1].yw * 4u);
                    scatter_half(stages[ns - 1].j0, stages[ns - 1].j1, *my[last]);
                }
                if (l + 1 < desc.num_hidden_layers) {
                    pending_res_f32 = true;
                } else {
                    add_rows_f32(x, moe_sum.data(), (size_t)L * D);
                }
                print_stat("after_moe", l, x, (size_t)L * D);
                lap(t_host_end, t);
            }
        }

        if (time_host) {
            const double tot = (t_norm + t_mm + t_rope_pack + t_attn + t_o + t_shexp + t_moe + t_host_end) / 1e3;
            std::cout << "[mc5_fast prefill] L=" << L << " pos0=" << pos0 << " total=" << tot << " ms"
                      << "\n    norm+pack=" << t_norm / 1e3 << " kvqg=" << t_mm / 1e3
                      << " rope+kv+pack=" << t_rope_pack / 1e3 << " attn=" << t_attn / 1e3
                      << " gate+o=" << t_o / 1e3 << " dense/shexp+router=" << t_shexp / 1e3
                      << " moe=" << t_moe / 1e3 << " scatter_b+add=" << t_host_end / 1e3 << " ms"
                      << "\n    [moe sub] jobs=" << total_jobs << " sum_m16=" << total_m16
                      << " router=" << t_router / 1e3 << " xnbfp=" << t_xnbfp / 1e3
                      << " pack_a=" << t_pack_a / 1e3 << " seq_a=" << t_seq_a / 1e3
                      << " shexp_w=" << t_shexp_wait / 1e3
                      << " elf_a=" << t_elf_a / 1e3 << " pack_b=" << t_pack_b / 1e3
                      << " seq_b=" << t_seq_b / 1e3 << " wait_a=" << t_wait_a / 1e3
                      << " elf_b=" << t_elf_b / 1e3 << " scat_a=" << t_scat_a / 1e3
                      << " wait_b=" << t_wait_b / 1e3 << " ms" << std::endl;
        }
    }

private:
    struct sw_t {
        std::unique_ptr<xrt::elf> elf;
        std::unique_ptr<xrt::module> mod;
        std::unique_ptr<xrt::kernel> kernel;
        xrt::bo pkt;
        int arg = 3;
    };
    struct mm_cache_entry {
        npu_app kvqg, o, dense_ug, dense_dn, shexp_ug, shexp_dn;
    };

    const minicpm5_moe_desc& desc;
    npu_app_manager* mm_mgr = nullptr;
    std::unordered_map<std::string, sw_t> sws;
    std::unordered_map<uint32_t, mm_cache_entry> mm_cache;

    npu_app attn_app, moe_apps[4];
    flm_rt::runlist rl_attn, rl_moes[4], rl_shexp, rl_dense, rl_cold;

    std::vector<buffer<uint8_t>> dense_w;
    size_t off_kvqg = 0, off_o = 0, off_ug = 0, off_dense_dn = 0, dense_total = 0;
    size_t off_shexp_dn = 0, moe_total = 0;

    buffer<uint8_t> x_bo, hid_bo, q_bfp_bo, kv_bfp_bo;
    buffer<bf16> y_kvqg_bo, y_attn_bo, y_proj_bo;
    buffer<uint32_t> moe_x_a, moe_x_b, moe_y_a, moe_y_b;

    rope_table rope;
    std::vector<bf16> xn;
    std::vector<uint8_t> xn_bfp;
    std::vector<float> router_out, moe_sum;
    std::vector<std::vector<uint16_t>> router_wp;

    static size_t q4k_bytes(uint32_t rows, uint32_t cols) {
        return (size_t)(rows / 32u) * (cols / 256u) * 4736u;
    }

    static void reorder_cpy2(uint8_t* dst, const uint8_t* src, size_t src_bytes, int col) {
        constexpr size_t BLK = 4736;
        const int bpr = col / 256;
        const size_t rb = BLK * bpr;
        const int rows = (int)(src_bytes / rb);
        const uint8_t* end = src + src_bytes;
        uint8_t* dp = dst;
        const uint8_t* s0 = src;
        const uint8_t* s1 = src + rb;
        for (int r = 0; r < rows; r += 2) {
            for (int c = 0; c < bpr; c++) {
                std::memcpy(dp, s0, BLK); dp += BLK; s0 += BLK;
                std::memcpy(dp, s1, BLK); dp += BLK; s1 += BLK;
            }
            s0 += rb; if (s0 + rb > end) s0 = src;
            s1 += rb; if (s1 + rb > end) s1 = src;
        }
    }

    xrt::run sw_run(const char* name) {
        auto& s = sws.at(name);
        xrt::run r(*s.kernel);
        r.set_arg(0, 3);
        r.set_arg(1, 0);
        r.set_arg(2, 0);
        r.set_arg(s.arg, s.pkt);
        return r;
    }

    bool load_switches(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        std::string magic;
        if (!std::getline(f, magic)) return false;
        if (!magic.empty() && magic.back() == '\r') magic.pop_back();
        if (magic != "Q35SW1") return false;
        struct ent { std::string name; int arg = 0; size_t tb = 0, pb = 0; };
        std::vector<ent> ents;
        for (std::string line; std::getline(f, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "END") break;
            if (line.empty()) continue;
            std::istringstream ss(line);
            ent e;
            if (!(ss >> e.name >> e.arg >> e.tb >> e.pb)) return false;
            ents.push_back(std::move(e));
        }
        xrt::device* dev = mm_mgr->get_device();
        xrt::hw_context* ctx = mm_mgr->get_context();
        if (!dev || !ctx) return false;
        for (const auto& e : ents) {
            std::vector<uint8_t> txn(e.tb), pkt(e.pb);
            if (e.tb) f.read(reinterpret_cast<char*>(txn.data()), (std::streamsize)e.tb);
            if (e.pb) f.read(reinterpret_cast<char*>(pkt.data()), (std::streamsize)e.pb);
            if (!f) { sws.clear(); return false; }
            void* elf_buf = nullptr;
            int elf_sz = aiebu_assembler_get_elf(
                aiebu_assembler_buffer_type_blob_instr_transaction,
                reinterpret_cast<const char*>(txn.data()), txn.size(),
                nullptr, 0, &elf_buf, nullptr, 0, "", "", nullptr, 0);
            if (elf_sz <= 0 || !elf_buf) { if (elf_buf) std::free(elf_buf); sws.clear(); return false; }
            sw_t s;
            s.elf = std::make_unique<xrt::elf>(reinterpret_cast<const char*>(elf_buf), (size_t)elf_sz);
            std::free(elf_buf);
            s.mod = std::make_unique<xrt::module>(*s.elf);
            s.kernel = std::make_unique<xrt::kernel>(xrt::ext::kernel(*ctx, *s.mod, "MLIR_AIE"));
            const int arg = 3 + e.arg;
            s.arg = arg;
            s.pkt = xrt::bo(*dev, std::max<size_t>(e.pb, 4), XRT_BO_FLAGS_HOST_ONLY, s.kernel->group_id(arg));
            if (e.pb) std::memcpy(s.pkt.map<void*>(), pkt.data(), e.pb);
            s.pkt.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            sws.emplace(e.name, std::move(s));
        }
        return sws.count("cold_mm") && sws.count("mm_then_attn") && sws.count("attn_then_mm")
            && sws.count("mm_then_moe") && sws.count("moe_then_mm");
    }

    mm_cache_entry& get_mm_cache(uint32_t L_pad) {
        auto it = mm_cache.find(L_pad);
        if (it != mm_cache.end()) return it->second;
        mm_cache_entry e;
        const uint32_t D = desc.D, DQ = desc.DQ, DK_m = desc.model_kv_heads * desc.DH;
        e.kvqg = mm_mgr->create_app();
        e.o = mm_mgr->create_app();
        e.dense_ug = mm_mgr->create_app();
        e.dense_dn = mm_mgr->create_app();
        e.shexp_ug = mm_mgr->create_app();
        e.shexp_dn = mm_mgr->create_app();
        gen_mm_acc16s_seq(e.kvqg.seq(), L_pad, D, 2u * DK_m + 2u * DQ, off_kvqg, 0, 0);
        gen_mm_acc16s_seq(e.o.seq(), L_pad, DQ, D, off_o, 0, 0);
        gen_mm_acc16s_seq(e.dense_ug.seq(), L_pad, D, 2u * desc.dense_width, off_ug, 0, 5);
        gen_mm_acc16s_seq(e.dense_dn.seq(), L_pad, desc.dense_width, D, off_dense_dn, 0, 0, 0, 0, true);
        gen_mm_acc16s_seq(e.shexp_ug.seq(), L_pad, D, 2u * desc.expert_width, off_ug, 0, 5);
        gen_mm_acc16s_seq(e.shexp_dn.seq(), L_pad, desc.expert_width, D, off_shexp_dn, 0, 0, 0, 0, true);
        return mm_cache.emplace(L_pad, std::move(e)).first->second;
    }

    void ensure_buffers(uint32_t L_pad, uint32_t L_attn, int L_kv_pad) {
        const uint32_t D = desc.D, DQ = desc.DQ, DK_m = desc.model_kv_heads * desc.DH;
        const size_t need_x = mm_x_bytes(L_pad, DQ);
        const size_t need_hid = mm_hid_bytes_s(L_pad, desc.dense_width);
        const size_t need_kvqg = (size_t)L_pad * (2u * DK_m + 2u * DQ);
        const size_t need_attn = (size_t)L_attn * DQ;
        const size_t need_proj = (size_t)L_pad * D;
        const size_t need_qbfp = (size_t)desc.num_heads * L_attn * (desc.DH * 9u / 8u);
        const size_t need_kvbfp = (size_t)2u * desc.model_kv_heads * (size_t)L_kv_pad * (desc.DH * 9u / 8u);
        if (x_bo.size() < need_x) x_bo = attn_app.create_bo_buffer<uint8_t>(need_x);
        if (hid_bo.size() < need_hid) hid_bo = attn_app.create_bo_buffer<uint8_t>(need_hid);
        if (y_kvqg_bo.size() < need_kvqg) y_kvqg_bo = attn_app.create_bo_buffer<bf16>(need_kvqg);
        if (y_attn_bo.size() < need_attn) y_attn_bo = attn_app.create_bo_buffer<bf16>(need_attn);
        if (y_proj_bo.size() < need_proj) y_proj_bo = attn_app.create_bo_buffer<bf16>(need_proj);
        if (q_bfp_bo.size() < need_qbfp) q_bfp_bo = attn_app.create_bo_buffer<uint8_t>(need_qbfp);
        if (kv_bfp_bo.size() < need_kvbfp) kv_bfp_bo = attn_app.create_bo_buffer<uint8_t>(need_kvbfp);
    }

    static void wait_rl(flm_rt::runlist& rl, const char* op) {
        try {
            flm::npu::wait_for_completion(rl, op);
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string(op) + ": " + e.what());
        }
    }

    bool needs_moe_buffers(uint32_t max_xw, uint32_t max_yw) const {
        return (max_xw > 0 && moe_x_a.size() < max_xw) || (max_yw > 0 && moe_y_a.size() < max_yw);
    }

    void ensure_moe_buffers(uint32_t max_xw, uint32_t max_yw) {
        if (max_xw > 0 && moe_x_a.size() < max_xw) {
            moe_x_a = attn_app.create_bo_buffer<uint32_t>(max_xw);
            moe_x_b = attn_app.create_bo_buffer<uint32_t>(max_xw);
        }
        if (max_yw > 0 && moe_y_a.size() < max_yw) {
            moe_y_a = attn_app.create_bo_buffer<uint32_t>(max_yw);
            moe_y_b = attn_app.create_bo_buffer<uint32_t>(max_yw);
        }
    }
};

#else

class fast_prefill_engine {
public:
    bool ready = false;
    fast_prefill_engine(npu_xclbin_manager*, const std::string&, const minicpm5_moe_desc&) {}
    void load_layer_weights(int, Q4NX&) {}
    void forward(bf16*, int, int, std::vector<minicpm5_moe_layer_buffers>&, uint32_t) {}
};

#endif

}  // namespace mc5_fast
