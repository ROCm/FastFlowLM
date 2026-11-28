//===- attn_prefill_mx.cc - prefill attention, 64 q rows a core --*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One core of attn_prefill_mx, one call a launch. The MMAC work is in the asm leaves of
// kernel/asm_row/attn_asm.s (kernel/asm_row/gen_attn_asm.py); the 64 accumulators hold a 64 x 64 tile between the calls.
//
// A launch: the header block (pos, L, key blocks, BD lengths) on stream port PORT_K; core (c, 0) releases the header
// lock (the uC of the column copies the BD lengths from the L1 header buffer). First the dequant pass (all 12 cores):
//   the MX K and V units of the column on PORT_K; core r takes unit r of each group of ROWS units, makes bf16 K rows
//   or V^T d tiles and sends them as out chunks to the scratch buffer in DDR (see dequant()). Then for each kv head:
//   rounds: the q block of the core (ROWS_Q rows = TOKENS tokens x GROUP q heads, step order) comes into L1;
//     for each pass of PASS key blocks (the block count of the class of the round is in the header): QK (K images on
//     PORT_K) + bias step + exp2 -> P in L1, then PV (V^T images on PORT_V, x = P) a d tile onto y (attn_pv:
//     load y, MMAC steps, store y), then the range check of l (rescale); then 1 / l, the sigmoid gate (HAS_GATE) and bf16 out, in 2
//     chunks. No HAS_GATE: no gate chunk; the out chunk (y / l) is written into P, and the gate locks are not used.
// Row r of a q block is token r / GROUP, q head r % GROUP. The numbers are in attn_prefill_mx_params.hpp.
//
//===----------------------------------------------------------------------===//

#include "attn_prefill_mx_params.hpp"

#include <aie_api/aie.hpp>
#include <stdint.h>

using namespace attn_prefill_mx;
using bf16 = bfloat16;

extern "C" {
// attn_pv = attn_mm with the accumulators loaded from yl first; store != 0: the result goes to ys (fp32 [64][64]);
// store == 0: ys is not written. attn_mm is a later entry of attn_pv (no loads; asm_row/gen_attn_asm.py).
void attn_mm(const bf16 *x, const void *port, const float *yl, float *ys, int steps, int cfg0, int store);
void attn_pv(const bf16 *x, const void *port, const float *yl, float *ys, int steps, int cfg0, int store);
void attn_exp(bf16 *P, const bf16 *xb, const bf16 *img, bf16 *P1, float c, float *ones_l);  // and l += P . ones
void attn_hdr(int32_t *dst, const void *port, int pairs);
void attn_fin_asm(bf16 *g, const float *y, const float *l, int n);
}
// The leaves are part of this object (the include path of the kernel build has kernel/).
__asm__(".include \"asm_row/attn_asm.s\"");
__asm__(".include \"asm_row/fin_asm.s\"");

namespace {
const void *const PORT_K = (const void *)0;  // header, natural V images, K images
const void *const PORT_V = (const void *)1;  // V^T images
constexpr int HALF_ELEMS = ROWS_Q * 32;      // bf16 of half a P block ([row][32 keys]) or of a matrix image
constexpr uint16_t BF16_ONE = 0x3f80, BF16_MASK = 0xc580;  // 1.0 and -4096 (a masked score: P = 0)
constexpr uint16_t BF16_RESCALE = 0xc380;                  // -256 = -RESCALE_RAW
static_assert(RESCALE_RAW == 256.0f);
// The PM holds 16 KiB and the asm leaves take 10.3 KiB: the code that runs a few times a q block is built for size.
#define COLD __attribute__((noinline, minsize))

/// The mask of 32 lanes: bit k is 1 for k < n.
inline __attribute__((always_inline)) uint32_t keep_bits(int n) { return n <= 0 ? 0u : n >= 32 ? ~0u : (1u << n) - 1u; }

/// Const tables (data memory). tab: the pieces of the bias image (piece k: lane 0 = 1, lanes MASK_LANE .. MASK_LANE +
/// k - 1 = BF16_MASK, lanes RS_LANE .. 31 = -RESCALE_RAW). xrow: the bias x row of token i (lane MASK_LANE + i = 1;
/// lane 0 gets the row bias; the lanes from RS_LANE count the rescales of the row).
struct Tables {
  uint16_t tab[(TOKENS + 1) * 32], xrow[TOKENS * 32];
};
constexpr Tables make_tables() {
  Tables t{};
  for (int k = 0; k <= TOKENS; k++)
    for (int i = 0; i < 32; i++)
      t.tab[k * 32 + i] = i == 0 ? BF16_ONE : i >= RS_LANE ? BF16_RESCALE : i >= MASK_LANE && i < MASK_LANE + k ? BF16_MASK : 0;
  for (int k = 0; k < TOKENS; k++)
    t.xrow[k * 32 + MASK_LANE + k] = BF16_ONE;
  return t;
}
alignas(aie::vector_decl_align) const Tables TABLES = make_tables();

/// The bias x rows of a q block: lane 0 = bf16(BIAS0 - m_ref[row]), lane MASK_LANE + token = 1; m_ref = the largest score
/// of key block 0 that the token of the row sees (keys 0 .. t0 + token). S: the scores of block 0, fp32 [row][64].
/// cnt[row] = 0: no rescale yet.
COLD void row_bias(const float *__restrict S, uint16_t *__restrict xb, uint16_t *__restrict cnt, int t0) {
  alignas(aie::vector_decl_align) float m[ROWS_Q];
  alignas(aie::vector_decl_align) bf16 b[ROWS_Q];
  const aie::vector<float, 32> ninf = aie::broadcast<float, 32>(NEG_INF);
  for (int r = 0; r < ROWS_Q; r++) {
    aie::vector<float, 32> S0 = aie::load_v<32>(S + r * BLK), S1 = aie::load_v<32>(S + r * BLK + 32);
    const int lm = t0 + r / GROUP + 1;
    S0 = aie::select(ninf, S0, aie::mask<32>::from_uint32(keep_bits(lm)));
    S1 = aie::select(ninf, S1, aie::mask<32>::from_uint32(keep_bits(lm - 32)));
    m[r] = aie::reduce_max(aie::max(S0, S1));
  }
  for (int i = 0; i < ROWS_Q; i += 32) {
    aie::accum<accfloat, 32> B;
    B.from_vector(aie::sub(aie::broadcast<float, 32>(BIAS0), aie::load_v<32>(m + i)));
    aie::store_v(b + i, B.to_vector<bf16>());
    aie::store_v((int16 *)cnt + i, aie::zeros<int16, 32>());
  }
  const uint16_t *bu = (const uint16_t *)b;
  for (int r = 0; r < ROWS_Q; r++) {
    aie::store_v((int16 *)xb + r * 32, aie::load_v<32>((const int16 *)TABLES.xrow + (r / GROUP) * 32));
    xb[r * 32] = bu[r];
  }
}

/// Softmax range. The reference score of a row is from key block 0; a later score can be far above it. A row whose l is
/// above L_LIMIT: y and l times RESCALE = 2^-(SCORE_SCALE RESCALE_RAW), and one more lane (from RS_LANE) of its bias x
/// row gets a 1: the bias image has -RESCALE_RAW there, so the P of the later keys have the new scale (exact).
/// cnt[row]: the lanes in use (at most 32 - RS_LANE). Returns true when a row changed: the caller calls again.
COLD bool rescale(float *const *y, float *__restrict l, uint16_t *__restrict xb, uint16_t *__restrict cnt) {
  uint32_t any = 0;
  for (int i = 0; i < ROWS_Q; i += 32) {
    const aie::vector<float, 32> lv = aie::load_v<32>(l + i);
    const aie::mask<32> big = aie::lt(aie::broadcast<float, 32>(L_LIMIT), lv);
    const uint32_t bits = big.to_uint32();
    if (!bits)
      continue;
    any = bits;
    aie::store_v(l + i, aie::select(lv, aie::mul(lv, RESCALE).to_vector<float>(), big));
    for (int r = i; r < i + 32; r++) {
      if (!(bits >> (r - i) & 1))
        continue;
      const int c = cnt[r];
      cnt[r] = c + (c < 31 - RS_LANE);
      xb[r * 32 + RS_LANE + c] = BF16_ONE;
      for (int t = 0; t < 2 * TILES; t++) {
        float *__restrict p = y[t / 2] + r * 64 + (t & 1) * 32;
        aie::store_v(p, aie::mul(aie::load_v<32>(p), RESCALE).to_vector<float>());
      }
    }
  }
  return any != 0;
}

/// The bias image of a key block: piece n (key key0 + n) = tab[k], k = the tokens of the q block before the key
/// (they do not see it): lanes MASK_LANE .. MASK_LANE + k - 1 hold BF16_MASK.
__attribute__((noinline)) void mask_image(bf16 *__restrict img, const bf16 *__restrict tab, int key0, int t0) {
  for (int n = 0; n < BLK; n++) {
    const int d = key0 + n - t0, k = d < 0 ? 0 : d > TOKENS ? TOKENS : d;
    aie::store_v(img + n * 32, aie::load_v<32>(tab + k * 32));
  }
}

/// 64 rows of 2 x 32 keys: the keys from `valid` on hold no data (cache rows after pos + L): they are set to 0. The rows
/// are `row` elements apart, the 2 halves `half`: P of a key block [half][row][32 keys] (32, HALF_ELEMS); a V^T d
/// tile [64 d][64 keys] (BLK, 32). One AND a row (a half with no data too: PM before time).
COLD void zero_after(bf16 *__restrict P, int valid, int row, int half) {
  const aie::vector<int16, 32> zero = aie::zeros<int16, 32>();
  for (int h = 0; h < 2; h++) {
    const int n = valid - 32 * h;
    if (n >= 32)
      continue;
    bf16 *__restrict p = P + h * half;
    const aie::vector<int16, 32> keep = aie::select(zero, aie::broadcast<int16, 32>(-1), aie::mask<32>::from_uint32(keep_bits(n)));
    for (int r = 0; r < ROWS_Q; r++)
      aie::store_v(p + r * row, aie::bit_and(aie::load_v<32>(p + r * row).cast_to<int16>(), keep).cast_to<bf16>());
  }
}

/// No gate: out = y / l, CHUNK_ROWS rows from row0, into o (bf16 [row][HEAD_DIM], the P buffer). One reciprocal a row
/// (guess 0x7EF311C7 - bits(D), 3 Newton steps: 4e-8 relative), then HEAD_DIM / 32 products. The gate path is attn_fin_asm.
__attribute__((noinline, unused)) void finalize_plain(bf16 *__restrict o, float *const *y, const float *__restrict l, int row0) {
  const aie::vector<int32, 32> magic = aie::broadcast<int32, 32>((int32)0xFEF311C7);  // 0x7EF311C7 - bits(D) from bits(-D)
  for (int r = 0; r < CHUNK_ROWS; r++) {
    const aie::vector<float, 32> D = aie::broadcast<float, 32>(-l[row0 + r]);
    aie::vector<float, 32> R = aie::sub(magic, D.cast_to<int32>()).cast_to<float>();
#pragma unroll
    for (int i = 0; i < 3; i++) {
      const aie::vector<float, 32> T = aie::add(aie::mul(D, R).to_vector<float>(), 2.0f);
      R = aie::mul(R, T).to_vector<float>();
    }
    for (int t = 0; t < HEAD_DIM / 64; t++) {
      const float *__restrict py = y[t] + (row0 + r) * 64;
      bf16 *__restrict po = o + r * HEAD_DIM + t * 64;
      const aie::accum<accfloat, 32> O0 = aie::mul(aie::load_v<32>(py), R);
      const aie::accum<accfloat, 32> O1 = aie::mul(aie::load_v<32>(py + 32), R);
      aie::store_v(po, O0.to_vector<bf16>());
      aie::store_v(po + 32, O1.to_vector<bf16>());
    }
  }
}

// MXINT8 cache rows: 8 blocks [E][32 int8] (value int8 2^(E - 133)) = MX_ROW_BYTES. The identity MX MMAC makes them
// bf16 (exact: an int8 has 7 bits). A fifo pop is 132 B (4 blocks, 128 d); one reset a pop (as gdn_prefill_mxint8).
constexpr int MX_POP = 132, MX_BLOCK_BYTES = BLK * MX_ROW_BYTES, SS_WORDS = BLOCK_WORDS / 32;  // 128 B stream words
static_assert(HEAD_DIM == 256 && MX_ROW_BYTES == 2 * MX_POP && PIECE_WORDS == BLK / PIECES * ROW_WORDS &&
              PIECE_WORDS == BLOCK_WORDS / TILES && P_WORDS == 2 * PIECE_WORDS);
using mxp = v128mxint8_ebs32_unaligned;
inline __attribute__((always_inline)) aie::vector<bf16, 64> deq64(v64mxint8 a) {
  return aie::accum<accfloat, 64>(mac_conf(a, v64accfloat{}, 1)).to_vector<bf16>();
}

/// The MMAC matrix: 32 pops of 132 B, `stride` bytes apart (pop j = matrix columns 2 j, 2 j + 1, 64 k each).
__attribute__((noinline)) void stage(const uint8_t *p, int stride) {
  fifo_state_t f;
#pragma clang loop unroll(disable)
  for (unsigned j = 0; j < 32; j++) {
    mxp *pb = (mxp *)(p + j * stride);
    fifo_ld_reset(pb, f);
    fifo_ld_pop_1d_byte_staging(pb, f, 0, j);
  }
  staging_to_matrix_m64x64mxint8();
}

/// BLK / PIECES K rows (natural) to bf16 [rows][256] at o. The matrix holds the identity: row x I = row.
COLD void deq_k(const uint8_t *mx, bf16 *o, int valid) {
  for (int r = 0; r < 2 * BLK / PIECES; r += 2, mx += 2 * MX_POP, o += 256) {  // a pop: half a row; 2 pops share the load latency
    fifo_state_t f0, f1;
    addr_t c0 = 0, c1 = 0;
    mxp *p0 = (mxp *)mx, *p1 = (mxp *)(mx + MX_POP);
    fifo_ld_reset(p0, f0);
    fifo_ld_reset(p1, f1);
    const v128mxint8 a = fifo_ld_pop_2d_byte(p0, f0, 0, 0, c0, 0), b = fifo_ld_pop_2d_byte(p1, f1, 0, 0, c1, 0);
    const bool z = r >= 2 * valid;  // row r / 2; keys from kv_end: K = 0 (finite scores)
    const aie::vector<bf16, 64> zero = aie::zeros<bf16, 64>();
    aie::store_v(o, z ? zero : deq64(extract_v64mxint8(a, 0)));
    aie::store_v(o + 64, z ? zero : deq64(extract_v64mxint8(a, 1)));
    aie::store_v(o + 128, z ? zero : deq64(extract_v64mxint8(b, 0)));
    aie::store_v(o + 192, z ? zero : deq64(extract_v64mxint8(b, 1)));
  }
}

/// The V^T d tiles 2 h, 2 h + 1 ([64 d][64 keys] bf16 each, at oe and oo) of a V block: the V rows are the matrix
/// (32 keys x d 128 h .. 128 h + 127; column 2 j + e = key j, d 128 h + 64 e ..), identity row a x matrix = lane 2 j + e:
/// d 128 h + 64 e + a of key j. Even lanes -> tile 2 h, odd lanes -> tile 2 h + 1.
__attribute__((noinline)) void deq_vt(const uint8_t *mx, const uint8_t *idm, bf16 *oe, bf16 *oo, int h) {
  for (int s = 0; s < 2; s++) {
    stage(mx + 32 * s * MX_ROW_BYTES + h * MX_POP, MX_ROW_BYTES);
    for (int a = 0; a < 64; a += 4) {  // 2 identity pops share the load latency
      fifo_state_t f0, f1;
      addr_t c0 = 0, c1 = 0;
      mxp *p0 = (mxp *)(idm + a / 2 * MX_POP), *p1 = (mxp *)(idm + (a / 2 + 1) * MX_POP);
      fifo_ld_reset(p0, f0);
      fifo_ld_reset(p1, f1);
      const v128mxint8 x = fifo_ld_pop_2d_byte(p0, f0, 0, 0, c0, 0), y = fifo_ld_pop_2d_byte(p1, f1, 0, 0, c1, 0);
      const aie::vector<bf16, 64> v0 = deq64(extract_v64mxint8(x, 0)), v1 = deq64(extract_v64mxint8(x, 1));
      const aie::vector<bf16, 64> v2 = deq64(extract_v64mxint8(y, 0)), v3 = deq64(extract_v64mxint8(y, 1));
      bf16 *t = oe + a * BLK + 32 * s, *u = oo + a * BLK + 32 * s;
      aie::store_v(t, aie::filter_even(v0));
      aie::store_v(u, aie::filter_odd(v0));
      aie::store_v(t + BLK, aie::filter_even(v1));
      aie::store_v(u + BLK, aie::filter_odd(v1));
      aie::store_v(t + 2 * BLK, aie::filter_even(v2));
      aie::store_v(u + 2 * BLK, aie::filter_odd(v2));
      aie::store_v(t + 3 * BLK, aie::filter_even(v3));
      aie::store_v(u + 3 * BLK, aie::filter_odd(v3));
    }
  }
}

/// The identity matrix in the MX form of `stage` at idm (64 columns n of 2 blocks; n < 32: block 0 has E 127, m 64 at
/// k = n, block 1 is 0; n >= 32: the other way). 4224 B. Two callers (PM: one copy).
COLD void make_identity(uint8_t *idm) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < 66; i++)  // 64-B vector stores (idm is 64-B aligned): once a gate chunk, so not scalar
    aie::store_v((int8_t *)idm + 64 * i, aie::zeros<int8_t, 64>());
#pragma clang loop unroll(disable)
  for (int n = 0; n < 64; n++) {
    uint8_t *b = idm + n * 66 + n / 32 * 33;
    b[0] = 127;
    b[1 + n % 32] = 64;
  }
}

/// MX36 at mx (the tail of the buffer at o) -> bf16 from o up, in place (a write never passes the next read): the q
/// block ([step][row][36 B] -> [step][row][32]) or a gate chunk ([row][HEAD_DIM]). A 144-B ebs8 pop is 4 units:
/// 2 x 64 values x the identity (exact: an int8 has 7 bits). idm: 4224 B of free L1 (may be below mx in o).
COLD void deq_mx(bf16 *o, const uint8_t *mx, int words, uint8_t *idm) {
  make_identity(idm);
  stage(idm, MX_POP);
  for (int i = 0; i < words / 36; i++, mx += 144, o += 128) {
    fifo_state_t f;
    addr_t c = 0;
    v128mxint8_ebs8_unaligned *p = (v128mxint8_ebs8_unaligned *)mx;
    fifo_ld_reset(p, f);
    const v128mxint8_ebs8 a = fifo_ld_pop_2d_byte(p, f, 0, 0, c, 0);
    aie::store_v(o, aie::accum<accfloat, 64>(mac_conf(extract_v64mxint8_ebs8(a, 0), v64accfloat{}, 1)).to_vector<bf16>());
    aie::store_v(o + 64, aie::accum<accfloat, 64>(mac_conf(extract_v64mxint8_ebs8(a, 1), v64accfloat{}, 1)).to_vector<bf16>());
  }
}

/// An out chunk: bf16 [CHUNK_ROWS][HEAD_DIM] in P -> MX36 rows (the HW quantize, 72 B a 64 values) from P up, in place.
COLD void quant_out(bf16 *P) {
  v64mxint8_ebs32_unaligned *p = (v64mxint8_ebs32_unaligned *)P;
  fifo_state_t fs;
  fifo_st_reset(fs);
  for (int i = 0; i < CHUNK_ROWS * HEAD_DIM / 64; i++) {
    aie::accum<accfloat, 64> a;
    a.from_vector(aie::load_v<64>(P + 64 * i));
    fifo_st_push_conv_v64mxint8_ebs32(p, a.to_native(), fs);
  }
  fifo_st_flush(p, fs);
}

/// n MX units (n <= ROWS) on PORT_K: core `row` keeps unit `row` in L1 (natural rows), the others drop it.
/// The shim sends a unit as 32 sub-units j of 256 words, 128 words apart; after the step gather of the mem tile,
/// stream word w (s = w / 32, j = w % 32) holds MX bytes 512 j + 64 s (low half) and 512 (j + 1) + 64 s (high half).
/// The high half is the low half of the next j (the same DDR bytes; stored twice). 2 stores a word: the stream rate.
/// The units of the other cores go to 576 B of junk (one loop for all units: PM).
__attribute__((noinline)) void read_mx(uint8_t *mx, uint8_t *junk, int row, int n) {
  for (int i = 0; i < n; i++) {
    const bool own = i == row;
    uint8_t *const b = own ? mx : junk;
    const int js = own ? 512 : 0, ss = own ? 64 : 0;
    for (int s = 0; s < 8; s++) {
      uint8_t *d = b + ss * s;
      for (int j = 0; j < 32; j++, d += js) {
        const aie::vector<uint8_t, 128> v = get_ss_v128uint8(0);
        aie::store_v(d, v.extract<64>(0));
        aie::store_v(d + 512, v.extract<64>(1));
      }
    }
  }
}

/// The dequant pass of a launch. The column has `cnt` MX units in each segment
/// (kv head h, K then V): key blocks col, col + COLS, .. (unit k = block col + COLS k). The segments come in a row on
/// PORT_K, DQ_GROUP units a group. The mem tile sends 2 out chunks of each core in turn, so SHARE cores make a unit:
/// core `row` takes unit row / SHARE and its pieces 2 (row % SHARE), + 1 (K: 16 rows [16 keys][256] each; V: V^T d
/// tile; keys past kv_end: 0). A core with no unit in the last group sends 2 pad chunks. q holds the MX unit and the identity [64 n][2 blocks]
/// (n < 32: block 0 has E 127, m 64 at k = n; block 1 is 0; n >= 32: other way).
COLD void dequant(uint16_t *q, bf16 *P, uint8_t *junk, int cnt, int col, int row, int kv_end) {
  uint8_t *const mx = (uint8_t *)q, *const idm = mx + MX_BLOCK_BYTES;
  make_identity(idm);
  const int units = 2 * KV_HEADS * cnt;
  release(P, CORE_LOCK_O_DONE, 1);  // P is free (the DMA releases it after each out chunk)
  constexpr int SHARE = PIECES / 2, DQ_GROUP = ROWS / SHARE;
  static_assert(PIECES % 2 == 0 && ROWS % SHARE == 0);
  const int own = (unsigned)row / SHARE;
  const unsigned c0 = 2 * ((unsigned)row % SHARE);  // the unit of this core in a group, its first piece
  for (int g = 0; g < units; g += DQ_GROUP) {
    const int n = units - g < DQ_GROUP ? units - g : DQ_GROUP;
    read_mx(mx, junk, own, n);
    const int t = g + own;  // the unit of this core: unit k of segment seg (no division: a library call here)
    int seg = 0;
#pragma unroll
    for (int i = 1; i < 2 * KV_HEADS; i++)
      seg += t >= i * cnt;
    const int k = t - seg * cnt;
    const bool mine = own < n, is_k = !(seg & 1);
    const int valid = kv_end - BLK * (col + COLS * k);
    if (mine && is_k)
      stage(idm, MX_POP);
    constexpr int R = BLK / PIECES;  // K rows of a piece
    for (unsigned c = c0; c < c0 + 2; c++) {  // a piece: PIECE_WORDS of data in an out chunk
      acquire_greater_equal(P, CORE_LOCK_O_DONE, 1);
      if (!mine) {
      } else if (is_k) {
        deq_k(mx + R * c * MX_ROW_BYTES, P, valid - R * c);
      } else {  // V^T d tile c to P (the other tile of the pair to P + 4096: not used; PM before time)
        if (valid > 0)
          deq_vt(mx, idm, c & 1 ? P + 4096 : P, c & 1 ? P : P + 4096, c / 2);
        if (valid < BLK)
          zero_after(P, valid, BLK, 32);
      }
      release(P, CORE_LOCK_O_CONS, 1);
    }
  }
  acquire_greater_equal(P, CORE_LOCK_O_DONE, 1);
}
} // namespace

// Trace sync points (make trace): the start and the end of the launch. Peano moves a bare event0() past a call.
__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

extern "C" __attribute__((minsize)) void attn_prefill_mx_core(uint16_t *q, float *y0, float *y1, float *y2, float *y3, uint16_t *ol,
                                      uint16_t *Pu, uint16_t *imgu, uint16_t *xb, int32_t *hdr,
                                      int32_t col, int32_t row) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  float *const y[4] = {y0, y1, y2, y3};
  bf16 *const P = (bf16 *)Pu, *const img = (bf16 *)imgu;
  const bf16 *const tab = (const bf16 *)TABLES.tab;
  float *const l = (float *)ol + L_AT;
  uint16_t *const cnt = ol + CNT_AT;

  attn_hdr(hdr, PORT_K, HDR_PAIRS);
  if (row == 0)
    release(hdr, CORE_LOCK_HDR, 1);  // the uC of the column copies the BD lengths from the header buffer
  trace_sync0();
  aie::store_v((bf16 *)ol, aie::broadcast<bf16, 32>(bf16(1.0f)));  // the ones of the l MMAC
  const int pos = hdr[HDR_IDX_POS], L = hdr[HDR_IDX_L];
  const int kv_end = pos + L;
  const int rounds = hdr[HDR_IDX_ROUNDS + col];  // from the host: a division by COLS is a library call here
  const int per = hdr[HDR_IDX_PER];              // rounds of a class
  const int gs = hdr[HDR_IDX_GSTRIDE];           // token groups from a core to the next one: COLS, or 1 (short call)
  const int tok0 = pos + (gs == 1 ? 0 : TOKENS * col);

  dequant(q, P, (uint8_t *)y0, hdr[HDR_IDX_DQ + col] >> BLOCK_SHIFT, col, row, kv_end);  // all kv heads; the uC waits for all columns
  for (int h = hdr[HDR_IDX_HEADS]; h > 0; h--) {  // the kv heads of the column (short call: 1, column c runs head c)
    if (rounds)
      release(q, CORE_LOCK_Q_PROD, 1);  // the q block of round 0 can come
    const int32_t *len = hdr + HDR_IDX_LEN + K_CLASSES * col;  // the K BD length of each class of rounds
    for (int j = 0, left = 0, nb = 0; j < rounds; j++) {
      if (left == 0)
        nb = *len++ >> BLOCK_SHIFT, left = per;  // the key blocks of the rounds of this class (host: class_blocks)
      left--;
      const int t0 = tok0 + TOKENS * gs * (ROWS * j + row);  // token i of the q block sees the keys 0 .. t0 + i
      acquire_greater_equal(q, CORE_LOCK_Q_CONS, 1);
      deq_mx((bf16 *)q, (const uint8_t *)(q + 2 * QM_OFFSET), QM_CORE_WORDS, (uint8_t *)P);  // P is free: the identity
      aie::store_v(l, aie::zeros<float, 32>());
      aie::store_v(l + 32, aie::zeros<float, 32>());
      int state = -1;  // the mask state of the bias image: 0 no key masked, 1 some, 2 all
      for (int b0 = 0; b0 < nb; b0 += PASS) {
        for (int b = b0; b < b0 + PASS; b++) {
          const int key0 = BLK * b;
          bf16 *Pb = P + (b - b0) * 2 * HALF_ELEMS;
          attn_mm((const bf16 *)q, PORT_K, (const float *)Pb, (float *)Pb, STEPS, 1, b == 0);  // b 0: S to P
          if (b == 0)
            row_bias((const float *)P, xb, cnt, t0);
          if (key0 >= kv_end) {  // no key of the block holds data
            zero_after(Pb, 0, 32, HALF_ELEMS);
            continue;
          }
          const int s = key0 + BLK - 1 <= t0 ? 0 : key0 > t0 + TOKENS - 1 ? 2 : 1;
          if (s != state || s == 1)
            mask_image(img, tab, key0, t0);
          state = s;
          attn_exp(Pb, (const bf16 *)xb, img, Pb + HALF_ELEMS, SCORE_SCALE, (float *)ol);  // keys from kv_end: K = 0, masked
        }
        for (int t = 0; t < TILES; t++) {
          if (b0 > 0)  // the tile adds to y of the passes before
            attn_pv(P, PORT_V, y[t], y[t], 2 * PASS, 0, 1);
          else
            attn_mm(P, PORT_V, y[t], y[t], 2 * PASS, 1, 1);
        }
        for (int i = 0; i < 6 && rescale(y, l, xb, cnt); i++)  // 6: a pad core can have l = inf
          ;
      }
      if (j + 1 < rounds)
        release(q, CORE_LOCK_Q_PROD, 1);  // the next q block can come (after the gate chunks of this round)
      for (int chunk = 0; chunk < ROWS_Q / CHUNK_ROWS; chunk++) {
        if constexpr (HAS_GATE) {
          release(P, CORE_LOCK_G_PROD, 1);  // the gate chunk comes into P
          acquire_greater_equal(P, CORE_LOCK_G_CONS, 1);
          deq_mx(P, (const uint8_t *)P + 4 * GM_OFFSET, OUT_CHUNK_WORDS, (uint8_t *)P);  // MX36 gate chunk -> bf16
          for (int t = 0; t < TILES; t++)  // asm_row/gen_fin_asm.py: one call a half d tile (32 lanes)
            for (int hf = 0; hf < 2; hf++)
              attn_fin_asm(P + t * 64 + hf * 32, y[t] + CHUNK_ROWS * chunk * 64 + hf * 32, l + CHUNK_ROWS * chunk,
                           CHUNK_ROWS);
        } else {
          finalize_plain(P, y, l, CHUNK_ROWS * chunk);  // P is free: the out chunk is made in it
        }
        quant_out(P);
        release(P, CORE_LOCK_O_CONS, 1);
        acquire_greater_equal(P, CORE_LOCK_O_DONE, 1);
      }
    }
  }
  trace_sync1();
}
