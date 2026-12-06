//===- attn_core_q8.hpp - GQA attention on Q8_1 KV cache ---------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// K / V block in L1 is flat BLK x 288 B Q8_1 rows (32 B aligned per row).
// K and V sub-blocks are dequantized directly into the bf16 MMAC staging register
// via insert_staging (0 extra L1 bounce buffer) and multiplied with exact bf16 Q / P.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <aie_api/aie.hpp>
#include <stdint.h>

namespace attn_core {
using namespace params;
using bf16 = bfloat16;

static_assert((GROUP & (GROUP - 1)) == 0, "GROUP must be a power of 2");
static_assert(BLK == 64 && HEAD_DIM == 256 && Q8_ROW_BYTES == 288);

struct KvRing {
  uint8_t *buf[2];
  int32_t *pp;
  int32_t prod, cons;
};

static inline __attribute__((always_inline)) uint8_t *kv_acquire(KvRing &kv) {
  const int i = kv.pp[PP_IDX_KV];
  kv.pp[PP_IDX_KV] = i ^ 1;
  acquire_greater_equal(kv.buf[i], kv.cons, 1);
  return kv.buf[i];
}

static inline __attribute__((always_inline)) void kv_release(KvRing &kv, uint8_t *blk) {
  release(blk, kv.prod, 1);
}

static inline __attribute__((always_inline)) uint32_t keep_bits(int n) {
  return n <= 0 ? 0u : n >= 32 ? ~0u : (1u << n) - 1u;
}

template <unsigned N>
static inline __attribute__((always_inline)) aie::vector<float, N> recip(aie::vector<float, N> d) {
  const aie::vector<int32, N> magic = aie::broadcast<int32, N>(0x7EF311C7);
  const aie::vector<float, N> two = aie::broadcast<float, N>(2.0f);
  aie::vector<float, N> y = aie::sub(magic, d.template cast_to<int32>()).template cast_to<float>();
#pragma unroll
  for (int i = 0; i < 2; i++) {
    aie::vector<float, N> t = aie::sub(two, aie::mul(d, y).template to_vector<float>());
    y = aie::mul(y, t).template to_vector<float>();
  }
  return y;
}

static inline void clear_partial(float *y) {
  for (int i = 0; i < Y_M / 32; i++)
    aie::store_v(y + i * 32, aie::zeros<float, 32>());
  aie::store_v(y + Y_M, aie::broadcast<float, GROUP>(NEG_INF));
  aie::store_v(y + Y_L, aie::zeros<float, GROUP>());
}

static inline void make_eye(bf16 *eye) {
  for (int r = 0; r < 32; r++) {
    aie::store_v(eye + r * 32, aie::zeros<bf16, 32>());
    eye[r * 32 + r] = bf16(1.0f);
  }
}

static inline __attribute__((always_inline)) void copy_row_q8(uint8_t *__restrict dst, const uint8_t *__restrict src) {
  const v8int32 *__restrict s = (const v8int32 *)src;
  v8int32 *__restrict d = (v8int32 *)dst;
#pragma unroll
  for (int i = 0; i < 9; ++i)
    d[i] = s[i];
}

static __attribute__((noinline)) void zero_stale_q8(uint8_t *blk, int lim) {
  const aie::vector<bf16, 16> z = aie::zeros<bf16, 16>();
  for (int r = lim; r < BLK; ++r)
    aie::store_v((bf16 *)(blk + r * Q8_ROW_BYTES + 256), z);
}

static inline __attribute__((always_inline)) float score_row(v64accfloat acc, bf16 *__restrict out,
                                                             aie::mask<32> keep0, aie::mask<32> keep1) {
  const aie::vector<float, 64> S = aie::accum<accfloat, 64>(acc).to_vector<float>();
  aie::vector<float, 32> S0 = aie::mul(S.extract<32>(0), SCORE_SCALE).to_vector<float>();
  aie::vector<float, 32> S1 = aie::mul(S.extract<32>(1), SCORE_SCALE).to_vector<float>();
  const aie::vector<float, 32> ninf = aie::broadcast<float, 32>(NEG_INF);
  S0 = aie::select(ninf, S0, keep0);
  S1 = aie::select(ninf, S1, keep1);
  const float mb = aie::reduce_max(aie::max(S0, S1));
  aie::accum<accfloat, 32> R0, R1;
  R0.from_vector(aie::sub(S0, mb));
  R1.from_vector(aie::sub(S1, mb));
  aie::store_v(out, R0.to_vector<bf16>());
  aie::store_v(out + 32, R1.to_vector<bf16>());
  return mb;
}

static inline __attribute__((always_inline)) aie::vector<bf16, 32> deq_sub32(const uint8_t *row, int db) {
  const bf16 d = ((const bf16 *)(row + 256))[db];
  const aie::vector<int8, 32> q = aie::load_v<32>((const int8 *)(row + db * 32));
  return aie::mul(aie::to_float<float>(q, 0), (float)d).to_vector<bf16>();
}

template <bool Patch = false>
static __attribute__((noinline)) void attn_qk(const bf16 *__restrict q, KvRing &kv, bf16 *__restrict s,
                                              float *__restrict m_blk, int lim,
                                              const uint8_t *__restrict k_new = nullptr) {
  v64accfloat acc[GROUP];
  uint8_t *k = kv_acquire(kv);
  if constexpr (Patch)
    if (lim <= BLK)
      copy_row_q8(k + (lim - 1) * Q8_ROW_BYTES, k_new);
  if (lim < BLK)
    zero_stale_q8(k, lim);

#pragma clang loop unroll(disable)
  for (int db = 0; db < HEAD_DIM / 32; ++db) {
#pragma clang loop unroll(disable)
    for (int i = 0; i < 32; ++i) {
      const aie::vector<bf16, 32> b0 = deq_sub32(k + (2 * i) * Q8_ROW_BYTES, db);
      const aie::vector<bf16, 32> b1 = deq_sub32(k + (2 * i + 1) * Q8_ROW_BYTES, db);
      insert_staging(aie::concat(b0, b1), i);
    }
    staging_to_matrix_m32x64bfloat16();
    const bf16 *__restrict pQ = q + db * 32;
#pragma unroll
    for (int r = 0; r < GROUP; ++r) {
      acc[r] = mac_conf(*(const v32bfloat16 *)pQ, acc[r], db == 0);
      pQ += HEAD_DIM;
    }
  }
  kv_release(kv, k);

  const aie::mask<32> keep0 = aie::mask<32>::from_uint32(keep_bits(lim));
  const aie::mask<32> keep1 = aie::mask<32>::from_uint32(keep_bits(lim - 32));
#pragma clang loop unroll(disable)
  for (int r = 0; r < GROUP; ++r)
    m_blk[r] = score_row(acc[r], s + r * BLK, keep0, keep1);
}

static inline __attribute__((always_inline)) void update_softmax(const bf16 *__restrict s_in, bf16 *__restrict s_out,
                                                                 const float *__restrict m_blk, float *__restrict m,
                                                                 float *__restrict c, float *__restrict l) {
  alignas(aie::vector_decl_align) float l_blk[GROUP];
  alignas(aie::vector_decl_align) float shift[GROUP];

  aie::vector<float, GROUP> m_old = aie::load_v<GROUP>(m);
  aie::vector<float, GROUP> mb = aie::load_v<GROUP>(m_blk);
  aie::vector<float, GROUP> m_new = aie::max(m_old, mb);
  aie::vector<float, GROUP> c_vec = aie::exp2<float>(aie::sub(m_old, m_new));
  aie::store_v(c, c_vec);
  aie::store_v(m, m_new);
  aie::store_v(shift, aie::sub(mb, m_new));

#pragma clang loop min_iteration_count(GROUP)
  for (int r = 0; r < GROUP; r++) {
    aie::accum<accfloat, 32> A0, A1;
    A0.from_vector(aie::load_v<32>(s_in + r * BLK));
    A1.from_vector(aie::load_v<32>(s_in + r * BLK + 32));
    aie::accum<accfloat, 32> E0, E1;
    E0.from_vector(aie::exp2<float>(aie::add(A0.to_vector<float>(), shift[r])));
    E1.from_vector(aie::exp2<float>(aie::add(A1.to_vector<float>(), shift[r])));
    aie::vector<bf16, 32> P0 = E0.to_vector<bf16>();
    aie::vector<bf16, 32> P1 = E1.to_vector<bf16>();
    aie::store_v(s_out + r * BLK, P0);
    aie::store_v(s_out + r * BLK + 32, P1);
    aie::accum<accfloat, 32> P_sum;
    P_sum.from_vector(P0);
    P_sum = aie::add(P_sum, P1);
    l_blk[r] = aie::reduce_add(P_sum.to_vector<float>());
  }
  aie::store_v(l, aie::add(aie::mul(aie::load_v<GROUP>(l), c_vec).to_vector<float>(), aie::load_v<GROUP>(l_blk)));
}

static inline __attribute__((always_inline)) void transpose_v(v64accfloat *t, const bf16 *__restrict eye) {
#pragma unroll
  for (int r = 0; r < 32; r++)
    t[r] = mac_conf(*(const v32bfloat16 *)(eye + r * 32), t[r], 1);
}

static inline __attribute__((always_inline)) void insert_vt(const v64accfloat *t) {
#pragma unroll
  for (int r = 0; r < 32; r++)
    insert_staging(aie::accum<accfloat, 64>(t[r]).to_vector<bf16>(), r);
}

template <bool Patch = false>
static __attribute__((noinline)) void attn_fv(const float *__restrict y_in, float *__restrict y,
                                              const bf16 *__restrict p_buf, const bf16 *__restrict eye,
                                              const float *__restrict c, KvRing &kv, bool first, int v_lim,
                                              const uint8_t *__restrict v_new = nullptr) {
  uint8_t *v = kv_acquire(kv);
  if constexpr (Patch)
    if (v_lim <= BLK)
      copy_row_q8(v + (v_lim - 1) * Q8_ROW_BYTES, v_new);
  if (v_lim < BLK)
    zero_stale_q8(v, v_lim);

#pragma clang loop unroll(disable)
  for (int dt = 0; dt < HEAD_DIM / 64; ++dt) {
    v64accfloat acc[GROUP];
#pragma clang loop unroll(disable)
    for (int jh = 0; jh < 2; ++jh) {
      const uint8_t *vh = v + (32 * jh) * Q8_ROW_BYTES;
      const int db0 = 2 * dt, db1 = 2 * dt + 1;
#pragma clang loop unroll(disable)
      for (int i = 0; i < 16; ++i) {
        insert_staging(aie::concat(deq_sub32(vh + (2 * i) * Q8_ROW_BYTES, db0),
                                   deq_sub32(vh + (2 * i + 1) * Q8_ROW_BYTES, db0)), i);
        insert_staging(aie::concat(deq_sub32(vh + (2 * i) * Q8_ROW_BYTES, db1),
                                   deq_sub32(vh + (2 * i + 1) * Q8_ROW_BYTES, db1)), 16 + i);
      }
      staging_to_matrix_m32x64bfloat16();
      v64accfloat t[32];
      transpose_v(t, eye);
      insert_vt(t);
      staging_to_matrix_m32x64bfloat16();
#pragma unroll
      for (int r = 0; r < GROUP; ++r)
        acc[r] = mac_conf(*(const v32bfloat16 *)(p_buf + r * BLK + 32 * jh), acc[r], jh == 0);
    }
#pragma unroll
    for (int r = 0; r < GROUP; ++r) {
      const int at = (dt * GROUP + r) * 64;
      const aie::accum<accfloat, 64> A(acc[r]);
      if (first)
        aie::store_v(y + at, A.to_vector<float>());
      else
        aie::store_v(y + at, aie::mac(A, aie::load_v<64>(y_in + at), c[r]).to_vector<float>());
    }
  }
  kv_release(kv, v);
}

} // namespace attn_core
