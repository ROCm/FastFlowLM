//===- qk_norm_rope_mx.cc - q / k RMSNorm + partial rope, MXINT8 K / V -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// For each head x[HEAD_DIM]: n = bf16(x w / rms(x)). Then on n[0 .. ROPE_DIM):
//   out[d]             = n[d] cos[d] - n[d + ROPE_HALF] sin[d]
//   out[d + ROPE_HALF] = n[d + ROPE_HALF] cos[d] + n[d] sin[d]     d < ROPE_HALF
// w is q_norm or k_norm as q4nx keeps it (it is 1 + w already).
// A copy of qk_norm_rope.cc. Changes: the k core sends its k and v rows as MXINT8 blocks on its output
// stream (put_ms_v32mxint8_ebs32 of the bf16 values; no core MM2S), the BD offsets use MX_ROW_BYTES, and the
// sum of squares ends in a fixed lane tree (not aie::reduce_add) so that the test models q and K bit for bit.
// The q row goes out as MX36 units (QM_ROW_BYTES): the q core converts its bf16 row into a qm slot.
// The qkv input is MX36 (the dqmm_mxint8 x36 output): each core decodes its rows to bf16 in place (deq36,
// an identity MX MMAC; stage() once a launch, norm_rope does not change the matrix).
//
// qr_q: one launch of a q core. qr_kv: one launch of the k core. The kernels
// do their locks (iron/qk_norm_rope_mx_design.py gives the lock values as
// arguments). Each launch starts with a header in the rope ring: the norm
// table (W_PIECES rope items), and for the k core the pos param before it.
// So no BD runs only once: a `rerun` works. The host writes the RTP words
// before it pushes the header: a kernel reads them when the header is there.
// pp[PP_IDX_SLOT] is the slot of the next row, pp[PP_IDX_ROPE] the slot of
// the next rope item, pp[PP_IDX_PHASE] (q core) the count of rows of the
// column so far, mod Q_CORES, pp[PP_IDX_QM] (q core) the qm slot of the next row. The numbers come
// from qk_norm_rope_mx_params.hpp, which qk_norm_rope_mx_design.py --header makes (read-only).
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <algorithm>
#include <type_traits>

#include "aie4_mx.hpp"
#include "qk_norm_rope_mx_params.hpp"

/// Step 3 of norm_rope for a q row (heads = 2 pairs): kernel/asm/qn_heads.s (made by gen_qn_asm.py for these sizes).
extern "C" void qn_heads_asm(bfloat16 *x, const bfloat16 *w, int8_t *mx, const float *inv, const bfloat16 *cs,
                             int32_t pairs);
extern "C" void qnr_deq36_asm(bfloat16 *o, const uint8_t *mx, int32_t pairs, int32_t step);
extern "C" void qnr_put_mx33_asm(const bfloat16 *x, int32_t blocks, int32_t tlast_last);
extern "C" void qnr_v_deq36_put_asm(const uint8_t *mx, int32_t heads, int32_t step, int32_t tlast_last);

namespace qk_norm_rope_mx {

using bf16 = bfloat16;
using vbf = aie::vector<bf16, VEC>;
using vf16 = aie::vector<float, MAX_HEADS>;

// 1 / sqrt(v): a bit-trick seed and RSQRT_STEPS Newton steps. AIE4 has no
// vector rsqrt.
constexpr int32_t RSQRT_MAGIC = 0x5f3759df;
constexpr int RSQRT_STEPS = 2;
constexpr int STEPS = HEAD_DIM / VEC; // vectors in a head

// The asm step 3 of a q row needs these sizes and at least 3 head pairs.
constexpr bool QN_ASM = HEAD_DIM == 256 && ROPE_DIM == 64 && VEC == 32 && Q_HEADS % 2 == 0 && Q_HEADS >= 6;

// The shim BD address: bits 24:0 of BD word 0 are the high address bits.
constexpr uint32_t BD_ADDR_HIGH_MASK = 0x1FFFFFFu;

/// 1 / sqrt(v) on MAX_HEADS lanes.
inline vf16 rsqrt16(vf16 v) {
  aie::vector<int32_t, MAX_HEADS> i = aie::vector_cast<int32_t>(v);
  i = aie::sub(aie::broadcast<int32_t, MAX_HEADS>(RSQRT_MAGIC), aie::downshift(i, 1));
  vf16 y = aie::vector_cast<float>(i);
  const vf16 h = aie::mul(v, 0.5f).to_vector<float>();
  for (int it = 0; it < RSQRT_STEPS; it++) {
    const vf16 yy = aie::mul(y, y).to_vector<float>();
    const vf16 t = aie::sub(aie::broadcast<float, MAX_HEADS>(1.5f), aie::mul(h, yy).to_vector<float>());
    y = aie::mul(y, t).to_vector<float>();
  }
  return y;
}

/// The sum of the VEC lanes of s in a fixed order (the test models it): 32 -> 16, then shuffle_down 8, 4, 2, 1.
inline float lane_sum(aie::accum<accfloat, VEC> s) {
  const aie::vector<float, VEC> t32 = s.to_vector<float>();
  vf16 t = aie::add(t32.extract<16>(0), t32.extract<16>(1));
  t = aie::add(t, aie::shuffle_down(t, 8));
  t = aie::add(t, aie::shuffle_down(t, 4));
  t = aie::add(t, aie::shuffle_down(t, 2));
  t = aie::add(t, aie::shuffle_down(t, 1));
  return t[0];
}

/// `heads` (<= MAX_HEADS) heads of x in place. Head h uses the rope row
/// cs + (h / HPR) ROPE_DIM: HPR = Q_HEADS: all the heads of a q row use one
/// rope row; HPR = 1: each head (a k row) has its own.
/// 1. the sums of squares, 4 heads at a time (4 independent chains: a fp32
///    accumulate has a latency of 2 cycles), 2. one rsqrt for all heads,
/// 3. the norm and the rope, 2 heads at a time (independent chains).
template <int HPR>
__attribute__((noinline)) void norm_rope(bf16 *restrict x, const bf16 *restrict w, const bf16 *restrict cs,
                                         int heads, int8_t *restrict mx) {
  alignas(64) float inv[MAX_HEADS];
  int h = 0;
  for (; h + 4 <= heads; h += 4) {
    const bf16 *x0 = x + h * HEAD_DIM, *x1 = x0 + HEAD_DIM, *x2 = x1 + HEAD_DIM, *x3 = x2 + HEAD_DIM;
    aie::accum<accfloat, VEC> s0 = aie::mul_square(aie::load_v<VEC>(x0));
    aie::accum<accfloat, VEC> s1 = aie::mul_square(aie::load_v<VEC>(x1));
    aie::accum<accfloat, VEC> s2 = aie::mul_square(aie::load_v<VEC>(x2));
    aie::accum<accfloat, VEC> s3 = aie::mul_square(aie::load_v<VEC>(x3));
#pragma unroll
    for (int i = 1; i < STEPS; i++) {
      s0 = aie::mac_square(s0, aie::load_v<VEC>(x0 + VEC * i));
      s1 = aie::mac_square(s1, aie::load_v<VEC>(x1 + VEC * i));
      s2 = aie::mac_square(s2, aie::load_v<VEC>(x2 + VEC * i));
      s3 = aie::mac_square(s3, aie::load_v<VEC>(x3 + VEC * i));
    }
    inv[h] = lane_sum(s0);
    inv[h + 1] = lane_sum(s1);
    inv[h + 2] = lane_sum(s2);
    inv[h + 3] = lane_sum(s3);
  }
  for (; h < heads; h++) {
    const bf16 *xh = x + h * HEAD_DIM;
    aie::accum<accfloat, VEC> ss = aie::mul_square(aie::load_v<VEC>(xh));
#pragma unroll
    for (int i = 1; i < STEPS; i++)
      ss = aie::mac_square(ss, aie::load_v<VEC>(xh + VEC * i));
    inv[h] = lane_sum(ss);
  }
  {
    aie::accum<accfloat, MAX_HEADS> m(aie::broadcast<float, MAX_HEADS>(EPS));
    m = aie::mac(m, aie::load_v<MAX_HEADS>(inv), 1.0f / HEAD_DIM);
    aie::store_v(inv, rsqrt16(m.to_vector<float>()));
  }
  // 3. Software pipeline over the heads. stage1(x, r): n = bf16(x w r) of the HEAD_DIM of one
  //    head; the vectors 2.. are stored, the first two (the rope halves) are given back.
  //    rope(x, cs): the rope on them. Iteration h does rope(h) and stage1(h + 1): they do not
  //    depend on each other, so the multiplies of one fill the latency of the other. All the
  //    addresses are constant offsets of one pointer, so the compiler sees that the stores of
  //    head h do not alias the loads of head h + 1.
  // the q call passes heads = Q_HEADS = HPR (any head count up to MAX_HEADS), the k call HPR = 1
  static_assert(HPR == 1 || HPR == Q_HEADS, "all the heads of a q row share a rope row, or each k row has its own");
  if constexpr (HPR != 1 && QN_ASM) {
    qn_heads_asm(x, w, mx, inv, cs, Q_HEADS / 2);
    return;
  }
  constexpr int CS_STEP = HPR == 1 ? ROPE_DIM : 0;
  v64mxint8_ebs32_unaligned *pm = (v64mxint8_ebs32_unaligned *)mx;
  fifo_state_t fs;
  if constexpr (HPR != 1)
    fifo_st_reset(fs);
  auto stage1 = [&](bf16 *xh, float r, vbf &n0, vbf &n1) __attribute__((always_inline)) {
    vbf n[STEPS];
#pragma unroll
    for (int i = 0; i < STEPS; i++) {
      const aie::vector<float, VEC> xw =
          aie::mul(aie::load_v<VEC>(xh + VEC * i), aie::load_v<VEC>(w + VEC * i)).to_vector<float>();
      n[i] = aie::mul(xw, r).to_vector<bf16>();
    }
#pragma unroll
    for (int i = 2; i < STEPS; i++)
      aie::store_v(xh + VEC * i, n[i]);
    n0 = n[0];
    n1 = n[1];
  };
  auto rope = [&](bf16 *xh, const bf16 *csh, vbf n0, vbf n1) __attribute__((always_inline)) {
    // ROPE_DIM == 2 VEC: n0 is the low half, n1 the high half
    const vbf c = aie::load_v<VEC>(csh);
    const vbf sn = aie::load_v<VEC>(csh + ROPE_HALF);
    aie::accum<accfloat, VEC> lo = aie::mul(n0, c);
    lo = aie::msc(lo, n1, sn);
    aie::accum<accfloat, VEC> hi = aie::mul(n1, c);
    hi = aie::mac(hi, n0, sn);
    if constexpr (HPR == 1) {
      aie::store_v(xh, lo.to_vector<bf16>());
      aie::store_v(xh + VEC, hi.to_vector<bf16>());
    } else { // q: the head goes out as MX36; the rope half from the registers, the rest from x
      constexpr int N = HEAD_DIM / (2 * VEC);
      aie::accum<accfloat, 2 * VEC> a[N]; // all loads before the first push: a push orders the memory
      a[0].from_vector(aie::concat(lo.to_vector<bf16>(), hi.to_vector<bf16>()));
#pragma unroll
      for (int i = 1; i < N; i++)
        a[i].from_vector(aie::load_v<2 * VEC>(xh + 2 * VEC * i));
#pragma unroll
      for (int i = 0; i < N; i++)
        fifo_st_push_conv_v64mxint8_ebs32(pm, a[i].to_native(), fs);
    }
  };
  if (heads > 0) {
    vbf n0, n1;
    bf16 *xp = x;
    const bf16 *csp = cs;
    stage1(xp, inv[0], n0, n1);
    for (h = 0; h + 1 < heads; h++) {
      vbf m0, m1;
      stage1(xp + HEAD_DIM, inv[h + 1], m0, m1);
      rope(xp, csp, n0, n1);
      n0 = m0;
      n1 = m1;
      xp += HEAD_DIM;
      csp += CS_STEP;
    }
    rope(xp, csp, n0, n1);
  }
  if constexpr (HPR != 1)
    fifo_st_flush(pm, fs);
}

/// BD words 0, 1 of `base` (BD word 1, word 0) + `bytes`. The bits of word 0
/// above the address field stay the same.
inline void bd_address(int32_t *bd, const int32_t *base, uint64_t bytes) {
  const uint32_t lo = (uint32_t)base[0], w0 = (uint32_t)base[1];
  const uint64_t a = ((uint64_t)(w0 & BD_ADDR_HIGH_MASK) << 32 | lo) + bytes;
  bd[0] = (int32_t)((w0 & ~BD_ADDR_HIGH_MASK) | ((uint32_t)(a >> 32) & BD_ADDR_HIGH_MASK));
  bd[1] = (int32_t)(uint32_t)a;
}

/// The slot after slot s of n slots (no modulo: a modulo is a library call).
inline int32_t next_slot(int32_t s, int32_t n) { return s + 1 == n ? 0 : s + 1; }

/// One rope item (ROPE_DIM bf16) of the ring to dst: a piece of a norm table.
inline void copy_piece(bf16 *restrict dst, const bf16 *restrict src) {
  for (int i = 0; i < ROPE_DIM; i += VEC)
    aie::store_v(dst + i, aie::load_v<VEC>(src + i));
}

/// The locks of a kernel (lock values for the lock intrinsics): rows full / done (free), rope items free / full.
// The MX36 qkv input (a copy of attn_prefill_mx.cc): the identity MX MMAC makes the units bf16 (exact: an int8 has
// 7 bits). The matrix is 32 pops of 132 B (pop j = columns 2 j, 2 j + 1); the identity is 64 columns of 2 blocks.
constexpr int MX_POP = 132;
static_assert(QM_ROW_WORDS == 32 * 36 && HEAD_MX_WORDS == 2 * 36 && IDM_BYTES == 32 * MX_POP && Q_MX_OFFSET % 32 == 0, "the identity and the slot tail");

__attribute__((noinline)) void stage(const uint8_t *p) {
  fifo_state_t f;
#pragma clang loop unroll(disable)
  for (unsigned j = 0; j < 32; j++) {
    v128mxint8_ebs32_unaligned *pb = (v128mxint8_ebs32_unaligned *)(p + j * MX_POP);
    fifo_ld_reset(pb, f);
    fifo_ld_pop_1d_byte_staging(pb, f, 0, j);
  }
  staging_to_matrix_m64x64mxint8();
}

/// The identity at idm (column n < 32: block 0 has E 127, m 64 at k = n, block 1 is 0; n >= 32: the other way).
__attribute__((noinline)) void make_identity(int8_t *idm) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < IDM_BYTES / 64; i++)
    aie::store_v(idm + 64 * i, aie::zeros<int8_t, 64>());
#pragma clang loop unroll(disable)
  for (int n = 0; n < 64; n++) {
    int8_t *b = idm + n * 66 + n / 32 * 33;
    b[0] = 127;
    b[1 + n % 32] = 64;
  }
}

/// MX36 -> bf16, in place: `pairs` steps; each step decodes 2 ebs8 pops of 144 B (4 units, 128 values each) at q
/// and q + 144 into 256 bf16 at y, then q += step B, y += 256. A write never passes a later read, so the loads can
/// move up (restrict). The matrix holds the identity. A FIFO reset for each pop (conv1d: one FIFO gave wrong values).
__attribute__((noinline)) void deq36(bf16 *restrict o, const uint8_t *restrict mx, int pairs, int step) {
  if (pairs >= 4 && (pairs & 1) == 0) {
    qnr_deq36_asm(o, mx, pairs, step);
    return;
  }
  const uint8_t *restrict q = mx;
  bf16 *restrict y = o;
#pragma clang loop min_iteration_count(1)
  for (int i = 0; i < pairs; i++, q += step, y += 256) {
    v128mxint8_ebs8_unaligned *restrict p0 = (v128mxint8_ebs8_unaligned *)q;
    v128mxint8_ebs8_unaligned *restrict p1 = (v128mxint8_ebs8_unaligned *)(q + 144);
    fifo_state_t f0, f1;
    addr_t c0 = 0, c1 = 0;
    fifo_ld_reset(p0, f0);
    const v128mxint8_ebs8 a0 = fifo_ld_pop_2d_byte(p0, f0, 0, 0, c0, 0);
    fifo_ld_reset(p1, f1);
    const v128mxint8_ebs8 a1 = fifo_ld_pop_2d_byte(p1, f1, 0, 0, c1, 0);
    aie::store_v(y, aie::accum<accfloat, 64>(mac_conf(extract_v64mxint8_ebs8(a0, 0), v64accfloat{}, 1)).to_vector<bf16>());
    aie::store_v(y + 64, aie::accum<accfloat, 64>(mac_conf(extract_v64mxint8_ebs8(a0, 1), v64accfloat{}, 1)).to_vector<bf16>());
    aie::store_v(y + 128, aie::accum<accfloat, 64>(mac_conf(extract_v64mxint8_ebs8(a1, 0), v64accfloat{}, 1)).to_vector<bf16>());
    aie::store_v(y + 192, aie::accum<accfloat, 64>(mac_conf(extract_v64mxint8_ebs8(a1, 1), v64accfloat{}, 1)).to_vector<bf16>());
  }
}

struct Locks {
  unsigned k_full, k_done, rope_free, rope_full; // the k core: k_done is its free lock
};

} // namespace qk_norm_rope_mx

using namespace qk_norm_rope_mx;

// The q entry point takes one argument for each slot.
static_assert(Q_SLOTS == 2 && ROPE_SLOTS == 2 && QM_SLOTS == 2 && HEAD_DIM % 64 == 0, "change the slot arguments of qr_q");
static_assert(W_PIECES * ROPE_DIM == HEAD_DIM && K_HDR_ROWS == K_HDR_PARAM_ROWS + W_PIECES, "the header layout");
static_assert(K_BATCH <= MAX_HEADS && K_BATCH <= K_SLOTS && K_BATCH <= ROPE_SLOTS_K, "a k batch is one rsqrt");

// Peano moves a bare event0() past a call. A call to a noinline function keeps the order.
__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

/// pp[0 .. n) = 0, and stage the E = 127 MX identity matrix one time before the launch loop.
extern "C" void qk_norm_rope_mx_init(int32_t *p, int32_t n, int8_t *idm) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
  aie4_common::mx_load_identity(idm, 127);
}

/// One launch of q core r of a column. The header: W_PIECES rope items = q_norm. Then the column has
/// rtp[RTP_IDX_ROW_COUNT] rows; the mem tile deals them (and their rope rows) to the q cores in turn, and it
/// goes on where the launch before stopped: row i of the launch is for core (pp[PP_IDX_PHASE] + i) % Q_CORES.
/// A row (Q_HEADS heads) is in the slot pp[PP_IDX_SLOT], its rope row in the slot pp[PP_IDX_ROPE], its MX36
/// output in the qm slot pp[PP_IDX_QM].
extern "C" void qr_q(bf16 *qa0, bf16 *qa1, int8_t *qm0, int8_t *qm1, bf16 *w, bf16 *ro0, bf16 *ro1,
                     const int32_t *rtp, int32_t *pp, int32_t r, int32_t q_full, int32_t q_free, int32_t rope_free,
                     int32_t rope_full, int32_t qm_free, int32_t qm_full) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  bf16 *const qa[Q_SLOTS] = {qa0, qa1};
  bf16 *const ro[ROPE_SLOTS] = {ro0, ro1};
  int8_t *const qm[QM_SLOTS] = {qm0, qm1};
  const Locks lk{(unsigned)q_full, (unsigned)q_free, (unsigned)rope_free, (unsigned)rope_full};
  int slot = pp[PP_IDX_SLOT], rope = pp[PP_IDX_ROPE], qs = pp[PP_IDX_QM];
  for (int i = 0; i < W_PIECES; i++) { // the header
    acquire_greater_equal(ro[rope], lk.rope_full, 1);
    copy_piece(w + i * ROPE_DIM, ro[rope]);
    release(ro[rope], lk.rope_free, 1);
    rope = next_slot(rope, ROPE_SLOTS);
  }
  const int rows = rtp[RTP_IDX_ROW_COUNT]; // written before the push of the header
  int i = r - pp[PP_IDX_PHASE];            // the first row of this core
  if (i < 0)
    i += Q_CORES;
  for (; i < rows; i += Q_CORES) {
    acquire_greater_equal(ro[rope], lk.rope_full, 1);
    acquire_greater_equal(qa[slot], lk.k_full, 1);
    acquire_greater_equal(qm[qs], (unsigned)qm_free, 1);
    trace_sync0(); // trace sync points (make trace)
    deq36(qa[slot], (const uint8_t *)(qa[slot] + Q_MX_OFFSET), 16, 288); // 32 pops
    norm_rope<Q_HEADS>(qa[slot], w, ro[rope], Q_HEADS, qm[qs]);
    trace_sync1();
    release(ro[rope], lk.rope_free, 1);
    release(qm[qs], (unsigned)qm_full, 1);
    release(qa[slot], lk.k_done, 1); // the q core: k_done is the free lock of qa
    slot = next_slot(slot, Q_SLOTS);
    rope = next_slot(rope, ROPE_SLOTS);
    qs = next_slot(qs, QM_SLOTS);
  }
  // i - rows rows of the next launch go to other cores first: the phase of the next launch
  const int phase = r - (i - rows);
  pp[PP_IDX_PHASE] = phase < 0 ? phase + Q_CORES : phase;
  pp[PP_IDX_SLOT] = slot;
  pp[PP_IDX_ROPE] = rope;
  pp[PP_IDX_QM] = qs;
}

/// The k core of each column: the pos-dependent shim BD words of its column. pos is
/// param[PARAM_IDX_POS]; the rope row of row 0 is pos + param[PARAM_IDX_ROPE_OFFSET] (M-RoPE
/// text after an image; 0 for plain text).
static void bd_words(const int32_t *param, const int32_t *rtp, int32_t *bdw) {
  const uint64_t pos = (uint32_t)param[PARAM_IDX_POS], kv_rows = (uint32_t)rtp[RTP_IDX_KV_ROWS];
  const int64_t rope_pos = (int64_t)param[PARAM_IDX_POS] + param[PARAM_IDX_ROPE_OFFSET];
  const int32_t row0 = rtp[RTP_IDX_ROW0];
  const uint64_t row = pos + (uint32_t)row0;
  bd_address(bdw + BDW_IDX_ROPE, rtp + RTP_IDX_ROPE_BD, (uint64_t)(rope_pos + row0) * ROPE_DIM * sizeof(bf16));
  for (int i = 0; i < 2 * KV_HEADS; i++) {
    const int32_t *base = rtp + (i < KV_HEADS ? RTP_IDX_K_BD : RTP_IDX_V_BD);
    const uint64_t head = i < KV_HEADS ? i : i - KV_HEADS;
    bd_address(bdw + BDW_IDX_OUT + 2 * i, base, (head * kv_rows + row) * MX_ROW_BYTES);
  }
}

/// One launch of the k core. The header: K_HDR_ROWS rope items = [pos param | pad (K_HDR_PARAM_ROWS items) |
/// k_norm (W_PIECES items)]. The kernel writes the pos-dependent BD words to bdw and releases the BDW lock (the
/// controller waits for it). Then the rows of 4 passes of n = rtp[RTP_IDX_ROW_COUNT] rows each: k head 0,
/// k head 1 (normed, roped), then v head 0, v head 1 (as they are). A row is one slot (HEAD_DIM)
/// of the ring ka; the rope row of a k row is a slot of the ring ro (the k rows have 2 n rope rows).
/// A batch is up to K_BATCH rows, in the ring up to its end: a few lock operations and one rsqrt for
/// all of them. Each row goes out on the output stream as HEAD_DIM / 32 MXINT8 blocks (33 B each).
extern "C" void qr_kv(bf16 *ka, bf16 *w, bf16 *ro, const int32_t *rtp, int32_t *bdw, int32_t *pp, int32_t k_full,
                      int32_t k_free, int32_t rope_free, int32_t rope_full, int32_t bdw_lock) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const Locks lk{(unsigned)k_full, (unsigned)k_free, (unsigned)rope_free, (unsigned)rope_full};
  int slot = pp[PP_IDX_SLOT], rope = pp[PP_IDX_ROPE];
  acquire_greater_equal(ro, lk.rope_full, K_HDR_ROWS); // the header
  bd_words((const int32_t *)(ro + rope * ROPE_DIM), rtp, bdw); // the RTP words: written before the push of the header
  release(bdw, (unsigned)bdw_lock, 1);
  for (int i = 0; i < K_HDR_ROWS; i++) {
    if (i >= K_HDR_PARAM_ROWS)
      copy_piece(w + (i - K_HDR_PARAM_ROWS) * ROPE_DIM, ro + rope * ROPE_DIM);
    rope = next_slot(rope, ROPE_SLOTS_K);
  }
  release(ro, lk.rope_free, K_HDR_ROWS);
  const int rows = rtp[RTP_IDX_ROW_COUNT];
  for (int j = 0; j < KV_HEADS * rows;) { // the k rows
    const int b = std::min(std::min(KV_HEADS * rows - j, K_BATCH), std::min(K_SLOTS - slot, ROPE_SLOTS_K - rope));
    bf16 *x = ka + slot * HEAD_DIM, *cs = ro + rope * ROPE_DIM;
    acquire_greater_equal(x, lk.k_full, b);
    acquire_greater_equal(cs, lk.rope_full, b);
    deq36(x, (const uint8_t *)(x + HEAD_MX_OFFSET), b, 2 * HEAD_DIM);
    norm_rope<1>(x, w, cs, b, nullptr);
    release(cs, lk.rope_free, b);
    const int k_blocks = b * (HEAD_DIM / MX_BLOCK);
    if (k_blocks >= 8 && k_blocks % 4 == 0) {
      qnr_put_mx33_asm(x, k_blocks, 0);
    } else {
      for (int i = 0; i < b * HEAD_DIM; i += MX_BLOCK) {
        aie::accum<accfloat, MX_BLOCK> a;
        a.from_vector(aie::load_v<MX_BLOCK>(x + i));
        put_ms_v32mxint8_ebs32((v32accfloat)a, 0);
      }
    }
    release(x, lk.k_done, b);
    j += b;
    slot += b;
    rope += b;
    if (slot == K_SLOTS)
      slot = 0;
    if (rope == ROPE_SLOTS_K)
      rope = 0;
  }
  for (int j = 0; j < KV_HEADS * rows;) { // the v rows
    const int b = std::min(KV_HEADS * rows - j, K_SLOTS - slot);
    bf16 *x = ka + slot * HEAD_DIM;
    const int32_t last = j + b == KV_HEADS * rows;
    acquire_greater_equal(x, lk.k_full, b);
    if constexpr (HEAD_DIM == 256) {
      if (b >= 3) {
        qnr_v_deq36_put_asm((const uint8_t *)(x + HEAD_MX_OFFSET), b, 2 * HEAD_DIM, last);
      } else {
        deq36(x, (const uint8_t *)(x + HEAD_MX_OFFSET), b, 2 * HEAD_DIM);
        qnr_put_mx33_asm(x, b * (HEAD_DIM / MX_BLOCK), last);
      }
    } else {
      deq36(x, (const uint8_t *)(x + HEAD_MX_OFFSET), b, 2 * HEAD_DIM);
      const int v_blocks = b * (HEAD_DIM / MX_BLOCK);
      if (v_blocks >= 8 && v_blocks % 4 == 0) {
        qnr_put_mx33_asm(x, v_blocks, last);
      } else {
        for (int i = 0; i < b * HEAD_DIM - MX_BLOCK; i += MX_BLOCK) {
          aie::accum<accfloat, MX_BLOCK> a;
          a.from_vector(aie::load_v<MX_BLOCK>(x + i));
          put_ms_v32mxint8_ebs32((v32accfloat)a, 0);
        }
        aie::accum<accfloat, MX_BLOCK> a;
        a.from_vector(aie::load_v<MX_BLOCK>(x + b * HEAD_DIM - MX_BLOCK));
        put_ms_v32mxint8_ebs32((v32accfloat)a, last);
      }
    }
    release(x, lk.k_done, b);
    j += b;
    slot += b;
    if (slot == K_SLOTS)
      slot = 0;
  }
  pp[PP_IDX_SLOT] = slot;
  pp[PP_IDX_ROPE] = rope;
}
