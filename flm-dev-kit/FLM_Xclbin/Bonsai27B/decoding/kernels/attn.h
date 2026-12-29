// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
//===- attn.h ----------------------------------------------*- C++ -*-===//
//
// Full-attention decode step (one token, one core), after the q/k/v (and gate) GEMVs:
//   q' = rope( rms_HD(q_h) * qn )     NH heads x HD   (qn = effective norm weight)
//   k' = rope( rms_HD(k_h) * kn )     KVH heads x HD, v as is; k', v -> bf16 cache rows
// ATTN_QKNORM_POST swaps the last two steps -- q' = rope( rms_HD(q_h) ) * qn -- which is
// HunYuan's order (query_layernorm AFTER apply_rotary_pos_emb). RoPE is orthogonal and the
// rotary dim is the whole head there, so the RMS is the same either way; what moves is the
// per-dim weight, which does not commute with the pair rotation.
// ATTN_QKV_BIAS adds a per-channel bias to q, k and v first -- q = q + bq before the norm --
// which is Qwen2's shape (its q/k/v projections carry one; o_proj and the FFN do not). The
// bias arrives as its own fifo element beside the projection's, bf16 and already in the
// same channel order, so the add is one vector pass and nothing downstream changes.
// ATTN_SINK adds a learned per-head logit to the softmax denominator with no value vector
// behind it, which is GPT-OSS's shape: the head can spend some of its weight on nothing, so
// its output weights sum to less than one. That is one more row of the online softmax whose
// score is the logit and whose V is zero, so the whole of it is the state attn_init starts
// from -- m = sink, l = 1 -- and the row loop is untouched. The sinks are one bf16 per head
// for the whole layer, so they ride in the meta element after qn | kn rather than on a fifo.
// Reference: open_kernels/model/replica_dense.py sink_softmax.
//   for head h (kv head h / (NH/KVH)): s_t = q'_h . K_t / sqrt(HD) over t in [0, pos] (cache rows + new)
//   o_h = softmax(s) V  (online softmax, fp32 accumulators), og_h = o_h [* sigmoid(gate_h)]
// RoPE over the first ROT dims of each head, half-split pairs (i, i + ROT/2); cos/sin for
// position p come from the host in the position record (layout below).
// Reference: open_kernels/model/replica.py attn_decode.
//
// Compile-time knobs (the whole-layer designs pass them from the ModelSpec; the defaults are
// the Qwen3.6-27B point, recipes/catalogue.py's `attn` set): ATTN_NH, ATTN_KVH, ATTN_HD,
// ATTN_ROT, ATTN_GATE (1: a sigmoid output gate arrives with the q heads, as in Qwen3.5/3.6;
// 0: no gate, as in Qwen3 dense / Llama), ATTN_QKNORM, ATTN_QKNORM_POST, ATTN_EPS.
//
// Elements: the attention core's fifo element is ONE cache-row half, E_A = KVH * HD bf16
// bytes (1 KB for the 27B, 2 KB for Qwen3-4B). So a q / k / v / gate element of fp32 heads
// carries kHPE = KVH/2 heads, an og element kHPO = KVH heads, and a cache row is two elements
// (K_t, V_t). With ONE kv head (ATTN_KVH 1) a row half cannot hold an fp32 head, so the
// element is the whole cache row [K_t | V_t] = HD * 4 bytes: one head per q / k / v element,
// one element per cached row. meta = two elements: [qn bf16[HD] @0 | kn @HD*2 | sinks bf16[NH] @4*HD, only
// with ATTN_SINK] (per layer) and the position
// record [int32 pos @0 | int32 nf @4 | cos f32[ROT/2] @512 | sin f32[ROT/2] @512 + 2*ROT]
// (ptab row pos; nf = the number of cache rows streamed). pb (int32[4]) = [pos, nf, rows seen]:
// attn_meta fills it, the core loops nf times, attn_step masks rows t >= pos (the whole-layer
// design streams one dummy row at position 0: a zero-length DMA is not an option).

#include "vecmath.h"

#ifndef ATTN_NH
#define ATTN_NH 16
#endif
#ifndef ATTN_KVH
#define ATTN_KVH 2
#endif
#ifndef ATTN_HD
#define ATTN_HD 256
#endif
#ifndef ATTN_ROT
#define ATTN_ROT 64
#endif
#ifndef ATTN_GATE
#define ATTN_GATE 1
#endif
#ifndef ATTN_QKNORM
#define ATTN_QKNORM 1        // 1: rms over the head * qn / kn (Qwen3); 0: RoPE only (Llama)
#endif
#ifndef ATTN_QKNORM_POST
#define ATTN_QKNORM_POST 0   // 1: the norm weight multiplies AFTER RoPE (HunYuan); 0: before (Qwen3)
#endif
#ifndef ATTN_VNORM
#define ATTN_VNORM 0   // Gemma 4: a weightless RMSNorm on V (attn_v_impl)
#endif
#ifndef ATTN_EPS
#define ATTN_EPS 1e-6f       // the qk RMSNorm's epsilon (the model's rms_norm_eps)
#endif
#if ATTN_QKNORM_POST && !ATTN_QKNORM
#error "ATTN_QKNORM_POST needs ATTN_QKNORM"
#endif
#ifndef ATTN_QKV_BIAS
#define ATTN_QKV_BIAS 0      // 1: q/k/v carry a per-channel bias, added before the norm (Qwen2)
#endif
#ifndef ATTN_SINK
#define ATTN_SINK 0          // 1: a learned per-head logit joins the softmax denominator with no
#endif                       // value vector behind it, so a head can attend to nothing (GPT-OSS)
#ifndef ATTN_PTAB_SPLIT
#define ATTN_PTAB_SPLIT 0    // 1: the position record is wider than a fifo element, so cos / sin
#endif                       // arrive in a second one (Qwen2.5-3B: a 1024 B record, 512 B elements)
#ifndef ATTN_PTAB_CS_OFF
#define ATTN_PTAB_CS_OFF 512 // the record offset of [cos | sin]; an element boundary when 512 would straddle two
#endif
#ifndef ATTN_KV_SHARED
#define ATTN_KV_SHARED 0     // 1: a KV-shared layer at one kv head reads this position's row back as one element
#endif
#ifndef ATTN_NORM_SHARED
#define ATTN_NORM_SHARED 0   // 1: the q/k norms and the v norm share one noinline 1/rms (Gemma 4 E-series program memory)
#endif
#ifndef ATTN_VEXP
#define ATTN_VEXP 0          // 1: batch the online-softmax exponentials over heads (see attn_row_impl)
#endif
#ifndef ATTN_NULL
#define ATTN_NULL 0          // PROBE ONLY: consume the cached rows without computing. Wrong answers,
#endif                       // but it prices the fifo traffic against the arithmetic on top of it.
#ifndef ATTN_ABL
#define ATTN_ABL 3           // PROBE ONLY: 1 = score only, 2 = score + softmax, 3 = the real thing.
#endif

#ifndef ATTN_G5_MMUL
#define ATTN_G5_MMUL 0       // the block scorers (G5 in dx, TREE8 in dxl) as bf16 8x8x4 mmuls, S^T = K . Q^T; needs ATTN_HI_ONLY 1
#endif
#ifndef ATTN_HI_ONLY
#define ATTN_HI_ONLY 0       // 1: bf16 q and p (lo halves zero; the G5 kernel skips them); 2: bf16 p only. Either takes ATTN_EXPA 3's exp
#endif
#ifndef ATTN_RB
#define ATTN_RB 1            // cached rows per kernel call (see attn_rowb_impl); 1 = one row, as before
#endif
#ifndef ATTN_BLOCK_ONLY
// 1: EVERY row goes through the block kernel, including the new position's, and the
// single-row path (attn_step / attn_step_new / attn_row_impl) is not built at all.
// That retirement is what pays for the block kernel on a core that is also carrying the
// output gate's exponential and reciprocal -- the 35B's attention core, where a plain
// ATTN_RB=2 overflows the 16 KB of program memory by itself (attn-block-rb2.md).
// The design streams RB*ceil((valid+1)/RB) - 1 cached rows so that cached + new is a
// whole number of blocks, runs pb[4] full blocks off the fifo and peels the last one
// (attn_stepb_new), whose final slot is the new row from core-local scratch. The rows
// between `pos` and the end of that last block are padding: attn_stepb_new masks them
// with -1e30, the same mechanism the kernel already uses for the padding LANES at
// ATTN_NHL < 8. 0 = the path every other family compiles, byte for byte.
#define ATTN_BLOCK_ONLY 0
#endif
#ifndef ATTN_INTFP
// 1: the three scalar float operations the core cannot do natively -- the RMS scale and
// the Newton steps of norm_rope's 1/sqrt, and attn_fin_impl's 1/l -- go through
// scalar_fp.h's integer routines instead of compiler-rt's __mulsf3 / __divsf3. Same
// IEEE round-to-nearest-even results bit for bit (utilities/scalar_fp_test.cpp), ~1.8 KB
// less program memory. On with the block-only path, the one core that needs the room;
// 0 = the path every other family compiles, byte for byte.
#define ATTN_INTFP ATTN_BLOCK_ONLY
#endif
#if ATTN_INTFP
#include "scalar_fp.h"
#endif
#ifndef ATTN_T8_UNROLL
#define ATTN_T8_UNROLL 1     // rows of ATTN_TREE8's score loop unrolled (1, 2 or 4)
#endif
#ifndef ATTN_T8_SPLIT
#define ATTN_T8_SPLIT 0      // 1: TREE8 scores in two passes (dot products, then trees), bit-identical; _U1 / _U2 unroll the passes
#endif
#define ATTN_PRAGMA_(x) _Pragma(#x)
#define ATTN_PRAGMA(x) ATTN_PRAGMA_(x)
#ifndef ATTN_T8_SPLIT_U1
#define ATTN_T8_SPLIT_U1 1
#endif
#ifndef ATTN_T8_SPLIT_U2
#define ATTN_T8_SPLIT_U2 1
#endif
#ifndef ATTN_TREE8
#define ATTN_TREE8 0         // 1: the 8-head block kernel reduces its scores as a tree (attn_score2g); bit-identical to reduce_add
#endif
#ifndef ATTN_TREE
// 1: the block kernel's score phase reduces its RB x NHL dot products as ONE tree across
// all of them (attn_rowb_impl) instead of one aie::reduce_add per (row, head), and its
// score and PV loops read the K / V rows through restrict parameters (attn_score2,
// attn_pv) so the scheduler may overlap them with the stores. The tree pairs lanes
// exactly as reduce_add does (i with i + half, halving), so every score is the same sum
// in the same order: bit-identical. On with the block-only path; 0 = the path every other
// family compiles, byte for byte.
#define ATTN_TREE (ATTN_BLOCK_ONLY && ATTN_NHL == 4)
#endif
#if ATTN_BLOCK_ONLY && (ATTN_RB < 2 || !ATTN_VEXP)
#error "attn.h: ATTN_BLOCK_ONLY needs the block kernel (ATTN_RB > 1) on the vector-softmax path (ATTN_VEXP)"
#endif
#ifndef ATTN_BLOCK_WIN
// 1: the block-only walk in the order the merged dense layer image streams it
// (designs/layer_x/dux.py, whose attention cores take the cached window BEFORE the new
// position's k and v, so the window streams while the main cores are still on gate | k | v).
// ATTN_BLOCK_ONLY's peeled last block cannot run in that order: its fifo rows sit in front
// of k and v in the stream, while its final slot needs the k'/v' they produce. Here instead
//   * the window is whole blocks of kRB rows: the host streams kRB * max(1, ceil(pos / kRB))
//     rows (stream_patch::attn_apply, manifest `rb_win`), the ones at or past `pos` padding
//     that attn_stepb masks -- and at position 0 that one block is all padding and skipped;
//   * the new position's row is a block of its own (attn_stepb_nr): the new row in the final
//     slot, the slots before it masked.
// The single-row kernel is not built. 0 = the path every other family compiles.
#define ATTN_BLOCK_WIN 0
#endif
#if ATTN_BLOCK_WIN && (ATTN_RB < 2 || !ATTN_VEXP || ATTN_BLOCK_ONLY)
#error "attn.h: ATTN_BLOCK_WIN needs the block kernel (ATTN_RB > 1) on the vector-softmax path, and not ATTN_BLOCK_ONLY"
#endif
#ifndef ATTN_KVS_BLOCK_ONLY
// 1 (with ATTN_KVS): the KVSLICE walk's last rows go through the block kernel as well, so the
// single-row kernel (attn_row_impl) is not built. The padded tail element (attn_tailw) is one
// block whose slots past its real rows are masked, and the new position's row (attn_step_new) is
// a block of its own with every slot after the first masked (ATTN_BLOCK_WIN's attn_stepb_nr form).
// A masked slot points at a real row of the same call -- the block's first, or the new row -- so
// whatever the cache holds past `pos` is never read. The masked scores are -1e30 like the padding
// LANES, so they never win the max, and their weight is the exponential's value at its -87 clamp
// (~1e-38: far below one ulp of l and o). Not bit-identical to the one-row path: a block takes its
// max and its exponentials over the block. 0 = what every family compiles.
#define ATTN_KVS_BLOCK_ONLY 0
#endif
#ifndef ATTN_KVS_FUSE
// 1 (with ATTN_KVS_BLOCK_ONLY): the tail element's real rows and the new row share ONE block, the new row in
// the last slot and the slots between masked -- ATTN_BLOCK_ONLY's peeled last block -- so the KVSLICE walk
// groups rows as the broadcast walk does and its logits match it (and the verify image's) bit for bit.
#define ATTN_KVS_FUSE 0
#endif
#ifndef ATTN_NHL
#define ATTN_NHL ATTN_NH     // heads THIS core owns; < ATTN_NH splits attention over several cores
#endif
static constexpr unsigned kNH = ATTN_NH;
static constexpr unsigned kNHL = ATTN_NHL;   // local head count; oacc / ml / og are indexed by it
static constexpr unsigned kKVH = ATTN_KVH;
static constexpr unsigned kHD = ATTN_HD;
static constexpr unsigned kRot = ATTN_ROT;
static constexpr unsigned kV = 32;
// ATTN_QLOCAL: a core keeps only the q heads it scores -- the caller hands attn_q its own
// elements, numbered from 0 -- so q is kNHL heads wide instead of kNH. Gemma 4's global layers
// (16 heads x 512) need it: all sixteen pre-split are 32 KB of a core's 64.
#ifndef ATTN_QLOCAL
#define ATTN_QLOCAL 0
#endif
#if ATTN_QLOCAL
static constexpr unsigned kQW = ATTN_NHL * kHD;   // q, stored PRE-SPLIT: [hi bf16[QW] | lo bf16[QW]], local heads
#else
static constexpr unsigned kQW = kNH * kHD;   // q, stored PRE-SPLIT: [hi bf16[QW] | lo bf16[QW]]
#endif
// the head index into q: the global one, or the core-local one under ATTN_QLOCAL
#define ATTN_QH(h, hl) (ATTN_QLOCAL ? (hl) : (h))
// ATTN_VEXP stores q as that bf16 pair; without it q stays the fp32 vector it always was,
// so a family that does not take this path compiles byte-for-byte what it compiled before.
#if ATTN_VEXP
#define ATTN_QT bfloat16
#else
#define ATTN_QT float
#endif
#if ATTN_KVH == 1
static constexpr unsigned kEA = kHD * 4;      // one fifo element: a whole KV cache row, one fp32 head
static constexpr unsigned kHPE = 1;
static constexpr unsigned kHPO = 2;
static_assert(kHD % kV == 0 && kRot % kV == 0 && kRot <= kHD && kNH % kHPO == 0,
              "attn.h: HD a multiple of 32, rotary dim a multiple of 32 within HD, an even head count");
#else
static constexpr unsigned kEA = kKVH * kHD * 2;   // one fifo element: half a KV cache row
static constexpr unsigned kHPE = kKVH / 2;    // fp32 heads per element
static constexpr unsigned kHPO = kKVH;        // bf16 og heads per element
static_assert(kHD % kV == 0 && kRot % kV == 0 && kRot <= kHD && kKVH % 2 == 0 && kNH % kKVH == 0 &&
              kNH % kHPO == 0 && kKVH % kHPE == 0,
              "attn.h: HD a multiple of 32, rotary dim a multiple of 32 within HD, an even kv-head count that divides NH");
#endif
// ATTN_SCALE replaces 1/sqrt(HD) outright: Gemma 4 scores with 1.0 (its q_norm / k_norm carry
// the scale), at head dims 256 AND 512. A power of two, so it takes the scale-in-q path below.
#ifdef ATTN_SCALE
static constexpr float kScale = ATTN_SCALE;
#else
static constexpr float kScale = kHD == 256 ? 0.0625f : kHD == 128 ? 0.08838834764831845f
                                : kHD == 64 ? 0.125f : 0.0f;   // 1/sqrt(HD); a new HD adds its constant here
#endif
static_assert(kScale > 0.0f, "attn.h: no 1/sqrt(HD) for this head dim");
// Where 1/sqrt(HD) goes on the ATTN_VEXP path. At HD 64 and 256 it is a power of two, so
// scaling each bf16 half of q is an exponent shift and the scores come out bit-identical
// (attn_q_impl). At HD 128 it is 2^-3.5: folding it into q would round both halves, so
// there it multiplies the SCORES instead -- one fmulN per position per vector of heads
// (three bf16 macs, ~2^-16 relative), on the vector unit, where the scalar version of
// that same multiply was the 25 ms the fold removed. The HD 64 / 256 builds contain
// neither branch of that #if and compile byte-for-byte what they did.
#ifdef ATTN_SCALE
#define ATTN_SCALE_IN_Q 1     // the override is a power of two (the recipe only emits 1.0)
#else
#define ATTN_SCALE_IN_Q (ATTN_HD == 64 || ATTN_HD == 256)
#endif
// ml stride: [m: kMLS][l: kMLS]. With ATTN_VEXP the head count is rounded up to
// a whole vector so BOTH halves are aligned for a 32-float load; without it the
// halves are packed and ml is 2 * NH as before.
#if ATTN_VEXP
static constexpr unsigned kMLS = ((kNHL + kV - 1) / kV) * kV;
#else
static constexpr unsigned kMLS = kNHL;
#endif
// The exponential is batched over heads, so its vector is as wide as the head
// count -- NOT as wide as kV. A core owning 8 heads ran vexpN<32> and threw
// three quarters of the lanes away; fp32 is 8 lanes native here, so those
// quarters are real cycles. kMLS (the ml STRIDE) stays at kV so the l half
// keeps its 128-byte alignment; only the number of lanes touched narrows.
static constexpr unsigned kVE = kNHL >= 32 ? 32 : (kNHL >= 16 ? 16 : 8);
static constexpr unsigned kMLU = ((kNHL + kVE - 1) / kVE) * kVE;
#ifndef ATTN_EXP32
#define ATTN_EXP32 0         // 1: the narrow exponentials run on the 32-lane routine (vexpN is lane-wise, so the same values), dropping the 8-lane copy from program memory
#endif
#if ATTN_TREE8 && !ATTN_EXP32
#error "attn.h: ATTN_TREE8 needs ATTN_EXP32"
#endif
#ifndef ATTN_EXPA
#define ATTN_EXPA 0          // 1: exp with each Horner step's constant folded into the accumulator (not bit-identical to vexpN)
#endif
#if ATTN_EXPA == 3 || (ATTN_EXPA == 2 && ATTN_HI_ONLY)
// bf16-p precision (~2^-10); fp32 magic-number rounding avoids float-to-int's saturation-mode writes
template <unsigned N>
__attribute__((noinline)) inline vfN<N> attn_expa(vfN<N> x) {
  constexpr float kMagic = 12582912.0f;
  x = aie::max(x, aie::broadcast<float, N>(-87.0f));
  const vfN<N> t = fmulN<N>(x, aie::broadcast<float, N>(1.44269504f));
  accN<N> r;
  r.from_vector(t);
  r = aie::add(r, aie::broadcast<float, N>(kMagic));
  const vfN<N> tv = r.template to_vector<float>();
  const aie::vector<int32_t, N> n = aie::sub(tv.template cast_to<int32_t>(), aie::broadcast<int32_t, N>(0x4B400000));
  accN<N> nf;
  nf.from_vector(tv);
  nf = aie::sub(nf, aie::broadcast<float, N>(kMagic));
  accN<N> fa;
  fa.from_vector(t);
  fa = aie::sub(fa, nf.template to_vector<float>());
  const vbN<N> f = fa.template to_vector<bfloat16>();
  constexpr float c[5] = {9.68571144e-3f, 5.59220257e-2f, 2.40218655e-1f, 6.93121036e-1f, 1.00000015f};
  vbN<N> p = aie::broadcast<bfloat16, N>((bfloat16)c[0]);
  accN<N> acc;
  AIE_LOOP_UNROLL_FULL
  for (unsigned i = 1; i < 5; ++i) {
    acc.from_vector(aie::broadcast<float, N>(c[i]));
    acc = aie::mac(acc, p, f);
    if (i < 4) p = acc.template to_vector<bfloat16>();
  }
  return aie::add(acc.template to_vector<float>().template cast_to<int32_t>(), aie::upshift(n, 23)).template cast_to<float>();
}
#define ATTN_EXPN attn_expa
#elif ATTN_EXPA
template <unsigned N>
__attribute__((noinline)) inline vfN<N> attn_expa(vfN<N> x) {
  x = aie::max(x, aie::broadcast<float, N>(-87.0f));
  const vfN<N> t = fmulN<N>(x, aie::broadcast<float, N>(1.44269504f));
  const aie::vector<int32_t, N> n = aie::to_fixed<int32_t>(t, 0);
  const vfN<N> f = fsubN<N>(t, aie::to_float<float>(n, 0));
  vbN<N> fh, fl;
  splitN<N>(f, fh, fl);
#if ATTN_EXPA >= 2
  vfN<N> p = aie::broadcast<float, N>(9.68571144e-3f);   // degree 4 minimax of 2^f on [-0.5, 0.5], 3.7e-6 relative
  constexpr float c[4] = {5.59220257e-2f, 2.40218655e-1f, 6.93121036e-1f, 1.00000015f};
  constexpr unsigned kDeg = 4;
#else
  vfN<N> p = aie::broadcast<float, N>(1.54035304e-4f);
  constexpr float c[6] = {1.33335581e-3f, 9.61812911e-3f, 5.55041087e-2f, 2.40226507e-1f, 6.93147181e-1f, 1.0f};
  constexpr unsigned kDeg = 6;
#endif
  AIE_LOOP_UNROLL_FULL
  for (unsigned i = 0; i < kDeg; ++i) {
    vbN<N> ph, pl;
    splitN<N>(p, ph, pl);
    accN<N> acc;
    acc.from_vector(aie::broadcast<float, N>(c[i]));
    acc = aie::mac(acc, ph, fh);
    acc = aie::mac(acc, ph, fl);
    acc = aie::mac(acc, pl, fh);
    p = acc.template to_vector<float>();
  }
  // p in [0.7, 1.5] is normal: adding n to its exponent field is the exact 2^n scale
  return aie::add(p.template cast_to<int32_t>(), aie::upshift(n, 23)).template cast_to<float>();
}
#define ATTN_EXPN attn_expa
#else
#define ATTN_EXPN vexpN
#endif
#if ATTN_EXP32
static constexpr unsigned kEW = ATTN_RB >= 8 ? 64 : 32;     // the one exponential routine the narrow ones ride on
template <unsigned N>
static inline vfN<N> attn_vexp(vfN<N> x) {
  if constexpr (N < kEW) return ATTN_EXPN<kEW>(x.template grow<kEW>()).template extract<N>(0);
  else return ATTN_EXPN<N>(x);
}
#endif
static constexpr unsigned kRB = ATTN_RB;      // cached rows per call
// The block kernel's per-head vectors: kNHL lanes when that is a whole fp32 vector, else
// padded to 8, the narrowest one (a core owning 2 or 4 heads: Gemma3-4B, the 35B, the
// Qwen3.5 sizes). The padding lanes carry -1e30 like attn_row_impl's kMLU ones. At 8+
// heads per core kNL == kNHL and the kernel is byte for byte what it was.
static constexpr unsigned kNL = kNHL >= 8 ? kNHL : 8;
// The head-dim loops of the vector-softmax paths (kHD / 32 iterations: 2, 4, 8) unroll
// fully at HD <= 128. At HD 256 the fully unrolled score and V loops overflowed the core's
// 16 KB of program memory (Gemma3-4B, 2026-09-08: "Overflow of program memory", at RB 4
// and at RB 2), so there they unroll by four. HD 64 / 128 compile what they compiled.
#if ATTN_HD <= 128
#define ATTN_UNROLL_HD AIE_LOOP_UNROLL_FULL
#else
#define ATTN_UNROLL_HD _Pragma("clang loop unroll_count(4)")
#endif
static constexpr unsigned kPV = kRB * kNL;    // the block's score vector: one exp covers it all
// Heads in one og element. Until attention could be split more finely than the og
// element, ACORES was the largest divisor of NH/HPO, so NHL was ALWAYS exactly HPO and
// this was kHPO by construction. A core may now own fewer heads than an og element
// holds; it then writes just its own, and the drain -- already sized NHL * HD * 2 --
// takes exactly those bytes. At kNHL >= kHPO this is kHPO and every family that had
// NHL == HPO compiles what it compiled.
static constexpr unsigned kOGH = kNHL < kHPO ? kNHL : kHPO;
static constexpr bool kSplit = (kNHL != kNH);   // compile-time: no h0 arithmetic on the single-core path
// h / (NH / KVH); ATTN_KVH_MUL swaps the 64-bit multiply the compiler emits for a non-power-of-two group (__muldi3, once per head per block) for a 32-bit one.
#ifndef ATTN_KVH_MUL
#define ATTN_KVH_MUL 0
#endif
#ifndef ATTN_KVS
#define ATTN_KVS 0       // > 0: the cached rows arrive on this core's own fifo as kv heads [kvb, kvb + ATTN_KVS) of each row, kRB rows an element (dx.py KVSLICE)
#endif
#if ATTN_KVH_MUL || ATTN_TREE8 || ATTN_KVS
static constexpr unsigned kGrp = kNH / kKVH;
static inline unsigned attn_kvh(unsigned h) {
#if ATTN_KVH_MUL
  if constexpr ((kGrp & (kGrp - 1)) != 0) return (h * ((65536u + kGrp - 1) / kGrp)) >> 16;
#endif
  return h / kGrp;
}
#endif
#if ATTN_KVS
#if !ATTN_VEXP || ATTN_RB < 2 || ATTN_BLOCK_ONLY
#error "attn.h: ATTN_KVS is the blocked vector-softmax path (ATTN_VEXP, ATTN_RB > 1) without ATTN_BLOCK_ONLY"
#endif
static_assert(ATTN_KVS <= kKVH && ATTN_NHL != ATTN_NH, "attn.h ATTN_KVS: a slice of the kv heads, on split attention");
#ifndef ATTN_KVB_ALIGN
#define ATTN_KVB_ALIGN 0     // 1: slices start at multiples of ATTN_KVS, so the cores of one slice share its stream
#endif
// The first kv head of this core's window slice; dx.py derives each fill's offset by the same rule (attnknobs.kv_slices).
static inline unsigned attn_kvb(int h0) {
  const unsigned k = attn_kvh((unsigned)h0);
#if ATTN_KVB_ALIGN
  return k - k % ATTN_KVS;
#else
  return k + ATTN_KVS > kKVH ? kKVH - ATTN_KVS : k;
#endif
}
#endif
#if ATTN_KVS_BLOCK_ONLY && !ATTN_KVS
#error "attn.h: ATTN_KVS_BLOCK_ONLY is the KVSLICE walk's (ATTN_KVS)"
#endif
#ifndef ATTN_G5
#define ATTN_G5 0            // 1: the block kernel for 5 heads a core on ONE kv head (Granite at 8 cores): K and V rows shared
#endif
#if ATTN_G5 && !(ATTN_KVS && ATTN_NHL <= 5 && ATTN_NHL <= ATTN_NH / ATTN_KVH && ATTN_EXP32 && !ATTN_TREE8)
#error "attn.h ATTN_G5: up to 5 heads a core, all on one kv head of a KVSLICE window, with ATTN_EXP32 and without ATTN_TREE8"
#endif
// phlegm: the ATTN_TREE8 block scorer postdates ATTN_QLOCAL's upstream base and still indexes q by global head
#if ATTN_QLOCAL && ATTN_TREE8
#error "attn.h ATTN_QLOCAL: the ATTN_TREE8 scorer indexes q by global head"
#endif
// The head offset is a kernel ARGUMENT only when attention is actually split.
// Leaving an unused one in the signature is not free: it perturbs codegen, and
// the single-core families must keep compiling byte-for-byte what they did.
#if ATTN_NHL == ATTN_NH
#define ATTN_H0_PARM
#define ATTN_H0_DECL const int h0 = 0; (void)h0;
#define ATTN_H0_ARG
#else
#define ATTN_H0_PARM , int h0
#define ATTN_H0_DECL
#define ATTN_H0_ARG , h0
#endif
// The second half of the position record is an argument only where the record needs one.
#if ATTN_PTAB_SPLIT
#define ATTN_PTAB2_PARM , const uint8_t *__restrict m2
#define ATTN_PTAB2_ARG , m2
#else
#define ATTN_PTAB2_PARM
#define ATTN_PTAB2_ARG
#endif

// The bias element is a kernel ARGUMENT only for a family that has one, for the same
// reason h0 is: an unused parameter changes the generated code.
#if ATTN_QKV_BIAS
#define ATTN_BIAS_PARM , const bfloat16 *__restrict be
#define ATTN_BIAS_ARG , be
#else
#define ATTN_BIAS_PARM
#define ATTN_BIAS_ARG
#endif

// The sinks are one bf16 per head for the WHOLE layer -- 128 bytes at 64 heads -- where the
// q/k/v bias is one per channel. So they ride in the meta element's spare room after qn | kn
// rather than on a fifo of their own; attn_meta widens its own f32 copy into `sk` and
// attn_init seeds the running max from it. Only meta needs the head offset, and only when a
// family has sinks AND splits attention, so h0 arrives under this guard rather than the
// general one -- an unused parameter changes the generated code (ATTN_H0_PARM).
#if ATTN_SINK
static_assert(4 * kHD + 2 * kNH <= kEA,
              "attn.h: qn | kn | sinks must fit one meta element (NH <= HD * (KVH - 2))");
#define ATTN_SINK_OUT_PARM , float *__restrict sk
#define ATTN_SINK_IN_PARM , const float *__restrict sk
#define ATTN_SINK_ARG , sk
#define ATTN_SINK_H0_PARM ATTN_H0_PARM
#define ATTN_SINK_H0_ARG ATTN_H0_ARG
#define ATTN_SINK_H0_DECL ATTN_H0_DECL
#else
#define ATTN_SINK_OUT_PARM
#define ATTN_SINK_IN_PARM
#define ATTN_SINK_ARG
#define ATTN_SINK_H0_PARM
#define ATTN_SINK_H0_ARG
#define ATTN_SINK_H0_DECL
#endif

// kNHL % kHPO was required while a core had to own WHOLE og elements. It now owns
// kOGH = min(kNHL, kHPO) heads per element, so the requirement is the weaker one that
// its heads tile the element evenly -- which holds trivially when kOGH == kNHL.
#if ATTN_G5
static_assert(kNHL % kOGH == 0, "attn.h: a whole number of og elements");   // G5 may split a kv head's heads 3 + 2
#else
static_assert(kNH % kNHL == 0 && kNHL % kOGH == 0,
              "attn.h: the local head count must divide NH and be a whole number of og elements");
#endif

static inline void attn_meta_impl(const uint8_t *__restrict m0, const uint8_t *__restrict m1 ATTN_PTAB2_PARM,
                                  bfloat16 *__restrict qn, bfloat16 *__restrict kn,
                                  float *__restrict cs, int32_t *__restrict pb
                                  ATTN_SINK_OUT_PARM ATTN_SINK_H0_PARM) {
  const bfloat16 *q = (const bfloat16 *)m0;
  for (unsigned j = 0; j < kHD; j += kV) aie::store_v(qn + j, aie::load_v<kV>(q + j));
  const bfloat16 *k = (const bfloat16 *)(m0 + kHD * 2);
  for (unsigned j = 0; j < kHD; j += kV) aie::store_v(kn + j, aie::load_v<kV>(k + j));
#if ATTN_SINK
  ATTN_SINK_H0_DECL
  // NH bf16 sinks follow kn in the same element; this core keeps only its own heads, so
  // attn_init indexes sk locally and needs no head offset of its own. Widened to f32
  // because it seeds the running max, which is f32. One scalar per head: a loop, not a
  // vector pass, and it runs once per layer per token.
  const bfloat16 *sn = (const bfloat16 *)(m0 + 4 * kHD);
  for (unsigned hl = 0; hl < kNHL; ++hl) sk[hl] = (float)sn[kSplit ? ((unsigned)h0 + hl) : hl];
#endif
  // cos[ROT/2] then sin[ROT/2], one contiguous 4 * ROT block at record offset 512. On a
  // family whose element is narrower than the record that block sits in a later element,
  // which the design hands over as m2 (the recipe checks it does not straddle two) -- except
  // with one kv head, where the block runs from m1 into m2.
#if ATTN_PTAB_SPLIT && ATTN_KVH == 1
  static_assert(kEA % 128 == 0 && 512 + 4 * kRot <= 2 * kEA, "attn.h: the record is two elements");
  for (unsigned j = 0; j < kRot; j += kV) {
    const unsigned o = 512 + 4 * j;    // a 32-lane vector never crosses the element boundary
    aie::store_v(cs + j, aie::load_v<kV>((const float *)(o < kEA ? m1 + o : m2 + (o - kEA))));
  }
#else
#if ATTN_PTAB_SPLIT
  const float *c = (const float *)(m2 + ATTN_PTAB_CS_OFF % kEA);
#else
  const float *c = (const float *)(m1 + ATTN_PTAB_CS_OFF);
#endif
  for (unsigned j = 0; j < kRot; j += kV) aie::store_v(cs + j, aie::load_v<kV>(c + j));
#endif
  const int32_t *p = (const int32_t *)m1;
  pb[0] = p[0];
  pb[1] = p[1];
  pb[2] = 0;
  pb[3] = 0;
#if ATTN_BLOCK_ONLY
  // The FULL blocks taken off the fifo. The walk covers pos + 1 rows (pb[0] cached and
  // the new one) in ceil((pb[0] + 1) / kRB) blocks, the last of which is peeled because
  // its final slot is the new row; so the fifo runs that count minus one, which is
  // pb[0] / kRB. The host streams kRB * (pb[0] / kRB + 1) - 1 cached rows to match
  // (stream_patch::attn_apply). Unsigned so a power-of-two kRB is a shift, not a signed
  // divide with its sign correction -- pb[0] is a row count and never negative.
  // pb[1] (the unpadded nf) and pb[5] are unused here: nothing counts single rows.
  pb[4] = (int32_t)((uint32_t)p[0] / kRB);
#elif ATTN_BLOCK_WIN
  // The window's blocks: ceil(pos / kRB), and one all-padding block at position 0 (a fill
  // cannot be empty). The host streams exactly kRB times this many rows.
  const uint32_t nb = ((uint32_t)p[0] + kRB - 1u) / kRB;
  pb[4] = (int32_t)(nb ? nb : 1u);
#elif ATTN_RB > 1
  // How the nf streamed rows divide into whole blocks and a remainder. When the
  // window carries a dummy row -- only at position 0, where nf is 1 and pos is 0 --
  // every row goes down the one-at-a-time path, which is the only one that masks.
  const int32_t real = (p[0] >= p[1]) ? p[1] : 0;
  pb[4] = real / (int32_t)kRB;
  pb[5] = p[1] - pb[4] * (int32_t)kRB;
#if ATTN_KVS
  pb[6] = pb[5] > 0;           // the window is padded to whole blocks, so the remainder rows share one more element
#if ATTN_KVS_FUSE
  pb[7] = pb[6] ? 0 : 1;       // no tail element: the new row's block runs on its own
#endif
#endif
#endif
}

#if ATTN_NORM_SHARED
// 1 / rms over one head, norm_rope's arithmetic step for step: the q/k norms and the v norm
// share this one copy, which is what keeps Gemma 4's E-series attention cores inside program memory
__attribute__((noinline)) inline float head_rms_inv(const float *__restrict x) {
  accf32 ss = aie::zeros<accfloat, kV>();
  for (unsigned j = 0; j < kHD; j += kV) {
    v32b h, l;
    split32(aie::load_v<kV>(x + j), h, l);
    ss = aie::mac(ss, h, h);
    ss = aie::mac(ss, h, l);
    ss = aie::mac(ss, h, l);
  }
#if ATTN_INTFP
  const float ms = smul_rn(aie::reduce_add(ss.template to_vector<float>()), 1.0f / kHD) + ATTN_EPS;
  const float hx = smul_rn(0.5f, ms);
  float inv = aie::invsqrt(ms);
  inv = smul_rn(inv, 1.5f - smul_rn(smul_rn(hx, inv), inv));
  inv = smul_rn(inv, 1.5f - smul_rn(smul_rn(hx, inv), inv));
  return inv;
#else
  return srsqrt(aie::reduce_add(ss.template to_vector<float>()) * (1.0f / kHD) + ATTN_EPS);
#endif
}
#endif

// x (fp32[HD]) -> [rms_HD * w] -> rope over [0, ROT) -> dst (fp32[HD]); with ATTN_QKNORM_POST
// the * w moves after the rotation.
__attribute__((noinline)) inline void norm_rope(const float *__restrict x, const bfloat16 *__restrict w,
                             const float *__restrict cs, float *__restrict dst) {
#if !ATTN_QKNORM
  for (unsigned j = 0; j < kHD; j += kV) aie::store_v(dst + j, aie::load_v<kV>(x + j));
#elif ATTN_NORM_SHARED
  const float inv = head_rms_inv(x);
  const bfloat16 ih = (bfloat16)inv;
  const bfloat16 il = (bfloat16)(inv - (float)ih);
  for (unsigned j = 0; j < kHD; j += kV) {
    accf32 t = aie::zeros<accfloat, kV>();
    t = mac_vs(t, aie::load_v<kV>(x + j), ih, il);
#if ATTN_QKNORM_POST
    aie::store_v(dst + j, t.template to_vector<float>());
#else
    accf32 u = aie::zeros<accfloat, kV>();
    u = mac_vv(u, t.template to_vector<float>(), aie::load_v<kV>(w + j));
    aie::store_v(dst + j, u.template to_vector<float>());
#endif
  }
#else
  accf32 ss = aie::zeros<accfloat, kV>();
  for (unsigned j = 0; j < kHD; j += kV) {
    v32b h, l;
    split32(aie::load_v<kV>(x + j), h, l);
    ss = aie::mac(ss, h, h);
    ss = aie::mac(ss, h, l);
    ss = aie::mac(ss, h, l);
  }
#if ATTN_INTFP
  // vecmath.h's srsqrt, step for step, with each product through smul_rn
  const float ms = smul_rn(aie::reduce_add(ss.template to_vector<float>()), 1.0f / kHD) + ATTN_EPS;
  const float hx = smul_rn(0.5f, ms);
  float inv = aie::invsqrt(ms);
  inv = smul_rn(inv, 1.5f - smul_rn(smul_rn(hx, inv), inv));
  inv = smul_rn(inv, 1.5f - smul_rn(smul_rn(hx, inv), inv));
#else
  const float inv = srsqrt(aie::reduce_add(ss.template to_vector<float>()) * (1.0f / kHD) + ATTN_EPS);
#endif
  const bfloat16 ih = (bfloat16)inv;
  const bfloat16 il = (bfloat16)(inv - (float)ih);
  for (unsigned j = 0; j < kHD; j += kV) {
    accf32 t = aie::zeros<accfloat, kV>();
    t = mac_vs(t, aie::load_v<kV>(x + j), ih, il);
#if ATTN_QKNORM_POST
    aie::store_v(dst + j, t.template to_vector<float>());
#else
    accf32 u = aie::zeros<accfloat, kV>();
    u = mac_vv(u, t.template to_vector<float>(), aie::load_v<kV>(w + j));
    aie::store_v(dst + j, u.template to_vector<float>());
#endif
  }
#endif
  // rope on dims [0, ROT): pairs (a = dst[j], b = dst[j + ROT/2]); cs = [cos ROT/2 | sin ROT/2].
  // 32 pairs a step, then a 16-lane tail when ROT/2 is not a multiple of 32 (Phi-3 rotates
  // 96 of 128 dims: 48 pairs).
  // ATTN_ROPE_PAIR moves the PARTNER, not the count: Gemma 4's proportional RoPE turns only
  // ROT/2 = 64 pairs of a 512-dim head, but pairs dim j with j + HD/2 = 256, because HF
  // rotates the whole head with inv_freq zero past the first 64 (identity there). So ROT/2
  // pairs are rotated, kPair apart, and the record still holds only ROT/2 cos / sin.
  constexpr unsigned kHalf = kRot / 2, kHalfV = kHalf - kHalf % kV;
#ifdef ATTN_ROPE_PAIR
  constexpr unsigned kPair = ATTN_ROPE_PAIR;
  static_assert(kPair >= kHalf && kPair + kHalf <= kHD && kPair % kV == 0,
                "attn.h: ATTN_ROPE_PAIR must leave the rotated pairs disjoint and inside the head");
#else
  constexpr unsigned kPair = kHalf;
#endif
  for (unsigned j = 0; j < kHalfV; j += kV) {
    const v32f c = aie::load_v<kV>(cs + j);
    const v32f s = aie::load_v<kV>(cs + kHalf + j);
    const v32f a = aie::load_v<kV>(dst + j);
    const v32f b = aie::load_v<kV>(dst + kPair + j);
    aie::store_v(dst + j, fsub32(fmul32(a, c), fmul32(b, s)));
    aie::store_v(dst + kPair + j, fadd32(fmul32(b, c), fmul32(a, s)));
  }
#if (ATTN_ROT / 2) % 32
  {
    const v16f c = aie::load_v<16>(cs + kHalfV);
    const v16f s = aie::load_v<16>(cs + kHalf + kHalfV);
    const v16f a = aie::load_v<16>(dst + kHalfV);
    const v16f b = aie::load_v<16>(dst + kPair + kHalfV);
    aie::store_v(dst + kHalfV, fsubN<16>(fmulN<16>(a, c), fmulN<16>(b, s)));
    aie::store_v(dst + kPair + kHalfV, faddN<16>(fmulN<16>(b, c), fmulN<16>(a, s)));
  }
#endif
#if ATTN_QKNORM_POST
  // the whole head, not just [0, ROT): the unrotated tail is scaled too
  for (unsigned j = 0; j < kHD; j += kV) {
    accf32 u = aie::zeros<accfloat, kV>();
    u = mac_vv(u, aie::load_v<kV>(dst + j), aie::load_v<kV>(w + j));
    aie::store_v(dst + j, u.template to_vector<float>());
  }
#endif
}

#if ATTN_QKV_BIAS
// One element's worth of channels: d = x + b. The projection's bias is per-channel and
// sits in the same order the GEMV wrote its rows, so the element boundary is the same on
// both sides and there is no head arithmetic here. b is bf16 -- the container's own dtype
// for it, as for the q/k norms -- widened into the fp32 accumulator, so the add is exact.
static constexpr unsigned kEL = kHPE * kHD;
static inline void add_bias_e(const float *__restrict x, const bfloat16 *__restrict b,
                              float *__restrict d) {
  for (unsigned j = 0; j < kEL; j += kV) {
    accN<kV> a;
    a.from_vector(aie::load_v<kV>(x + j));
    aie::store_v(d + j, aie::add(a, aie::load_v<kV>(b + j)).template to_vector<float>());
  }
}
#endif

static inline void to_bf16_hd(const float *__restrict src, bfloat16 *__restrict dst) {
  for (unsigned j = 0; j < kHD; j += kV) {
    accf32 a;
    a.from_vector(aie::load_v<kV>(src + j));
    aie::store_v(dst + j, a.template to_vector<bfloat16>());
  }
}

// q element e (kHPE heads) -> qs[e*kHPE ..], as the bf16 (hi, lo) pair the scores want.
//
// The dot product is q(fp32) . k(bf16), and mac_vv's way to do that is to split q into two
// bf16 halves and mac twice. q does not change over the context, so that split was being
// recomputed for every cached row: NH * P times per token instead of NH. Hoisting it here
// leaves the inner loop two macs and no split, and the arithmetic is bit-identical.
static inline void attn_q_impl(const float *__restrict qe ATTN_BIAS_PARM, const bfloat16 *__restrict qn,
                               const float *__restrict cs, ATTN_QT *__restrict qs, int e) {
  aie::set_rounding(aie::rounding_mode::conv_even);
#if ATTN_QKV_BIAS
  alignas(128) float qb[kEL];
  add_bias_e(qe, be, qb);
  const float *__restrict qsrc = qb;
#else
  const float *__restrict qsrc = qe;
#endif
#if ATTN_QLOCAL && ATTN_NHL < ATTN_KVH / 2
  // A core owns fewer heads than one q element carries (Gemma 4's local layers on 8 cores: 2 of
  // 4): e is the first of them inside the element, and they land at local heads 0 .. kNHL.
  static_assert(kHPE % kNHL == 0, "attn.h ATTN_QLOCAL: a core's heads must tile a q element");
#define ATTN_QN kNHL
#define ATTN_QSRC(i) ((unsigned)e + (i))
#define ATTN_QDST(i) (i)
#else
#define ATTN_QN kHPE
#define ATTN_QSRC(i) (i)
#define ATTN_QDST(i) ((unsigned)e * kHPE + (i))
#endif
#if !ATTN_VEXP
  for (unsigned i = 0; i < ATTN_QN; ++i) norm_rope(qsrc + ATTN_QSRC(i) * kHD, qn, cs, qs + ATTN_QDST(i) * kHD);
#else
  alignas(128) float t[kHD];
  for (unsigned i = 0; i < ATTN_QN; ++i) {
    norm_rope(qsrc + ATTN_QSRC(i) * kHD, qn, cs, t);
    bfloat16 *qh = qs + ATTN_QDST(i) * kHD;
    for (unsigned j = 0; j < kHD; j += kV) {
      vbN<kV> h, l;
      splitN<kV>(aie::load_v<kV>(t + j), h, l);
#if ATTN_SCALE_IN_Q
      // ...and carry 1/sqrt(HD) here too. It used to be a scalar float multiply on
      // every head's score at every position, and scalar float on this core is a
      // software call: that one operation measured 25 ms of a 185 ms decode step at
      // position 2048. kScale is a power of two at this head dim, so scaling each
      // bf16 half is a pure exponent shift and the scores come out bit-identical.
      // (At HD 128 it is not, and the scores are scaled instead: ATTN_SCALE_IN_Q.)
      h = aie::mul(h, (bfloat16)kScale).template to_vector<bfloat16>();
      l = aie::mul(l, (bfloat16)kScale).template to_vector<bfloat16>();
#endif
      aie::store_v(qh + j, h);
      aie::store_v(qh + kQW + j, l);
    }
  }
#endif
#if ATTN_HI_ONLY == 1
  // a zero lo half makes every scorer's hi + lo sum the hi product alone, so dx and dxl stay bit-identical
  for (unsigned i = 0; i < ATTN_QN; ++i)
    for (unsigned j = 0; j < kHD; j += kV) aie::store_v(qs + ATTN_QDST(i) * kHD + kQW + j, aie::zeros<bfloat16, kV>());
#endif
#undef ATTN_QN
#undef ATTN_QSRC
#undef ATTN_QDST
}
// k element e -> bf16 kout (the cache row half); v element e -> bf16 vout
static inline void attn_k_impl(const float *__restrict ke ATTN_BIAS_PARM, const bfloat16 *__restrict kn,
                               const float *__restrict cs, float *__restrict tmp,
                               bfloat16 *__restrict kout, int e) {
  aie::set_rounding(aie::rounding_mode::conv_even);
#if ATTN_QKV_BIAS
  alignas(128) float kb[kEL];
  add_bias_e(ke, be, kb);
  const float *__restrict ksrc = kb;
#else
  const float *__restrict ksrc = ke;
#endif
  for (unsigned i = 0; i < kHPE; ++i) {
    norm_rope(ksrc + i * kHD, kn, cs, tmp);
    to_bf16_hd(tmp, kout + (e * kHPE + i) * kHD);
  }
}
#if ATTN_VNORM
// Gemma 4's v_norm: an RMSNorm over the head with NO weight (HF Gemma4RMSNorm(with_scale=False)),
// straight into the bf16 cache row. The same reduction and reciprocal norm_rope uses, so the
// v row and the k row of one head are normalised by identical arithmetic.
static inline void rms_to_bf16_hd(const float *__restrict x, bfloat16 *__restrict dst) {
#if ATTN_NORM_SHARED
  const float inv = head_rms_inv(x);
#else
  accf32 ss = aie::zeros<accfloat, kV>();
  for (unsigned j = 0; j < kHD; j += kV) {
    v32b h, l;
    split32(aie::load_v<kV>(x + j), h, l);
    ss = aie::mac(ss, h, h);
    ss = aie::mac(ss, h, l);
    ss = aie::mac(ss, h, l);
  }
#if ATTN_INTFP
  const float ms = smul_rn(aie::reduce_add(ss.template to_vector<float>()), 1.0f / kHD) + ATTN_EPS;
  const float hx = smul_rn(0.5f, ms);
  float inv = aie::invsqrt(ms);
  inv = smul_rn(inv, 1.5f - smul_rn(smul_rn(hx, inv), inv));
  inv = smul_rn(inv, 1.5f - smul_rn(smul_rn(hx, inv), inv));
#else
  const float inv = srsqrt(aie::reduce_add(ss.template to_vector<float>()) * (1.0f / kHD) + ATTN_EPS);
#endif
#endif
  const bfloat16 ih = (bfloat16)inv;
  const bfloat16 il = (bfloat16)(inv - (float)ih);
  for (unsigned j = 0; j < kHD; j += kV) {
    accf32 t = aie::zeros<accfloat, kV>();
    t = mac_vs(t, aie::load_v<kV>(x + j), ih, il);
    aie::store_v(dst + j, t.template to_vector<bfloat16>());
  }
}
#endif
static inline void attn_v_impl(const float *__restrict ve ATTN_BIAS_PARM, bfloat16 *__restrict vout, int e) {
  aie::set_rounding(aie::rounding_mode::conv_even);
#if ATTN_QKV_BIAS
  alignas(128) float vb[kEL];
  add_bias_e(ve, be, vb);
  const float *__restrict vsrc = vb;
#else
  const float *__restrict vsrc = ve;
#endif
#if ATTN_VNORM
  for (unsigned i = 0; i < kHPE; ++i) rms_to_bf16_hd(vsrc + i * kHD, vout + (e * kHPE + i) * kHD);
#else
  for (unsigned i = 0; i < kHPE; ++i) to_bf16_hd(vsrc + i * kHD, vout + (e * kHPE + i) * kHD);
#endif
}

static inline void attn_init_impl(float *__restrict oacc, float *__restrict ml ATTN_SINK_IN_PARM) {
#if ATTN_VEXP
  aie::set_rounding(aie::rounding_mode::conv_even);   // for every row of this token; the
#endif                                                // non-VEXP row kernel still sets its own
  for (unsigned j = 0; j < kNHL * kHD; j += kV) aie::store_v(oacc + j, aie::zeros<float, kV>());
#if ATTN_SINK
  // A sink is one more row of the softmax whose value vector is zero, so it is entirely a
  // starting state: m = the learned logit, l = exp(sink - sink) = 1, o still zero. Nothing
  // in the row loop or the finish moves - attn_fin_impl already divides by ml[kMLS + h],
  // which now carries the sink's 1.
  for (unsigned h = 0; h < kNHL; ++h) { ml[h] = sk[h]; ml[kMLS + h] = 1.f; }
#else
  for (unsigned h = 0; h < kNHL; ++h) { ml[h] = -1e30f; ml[kMLS + h] = 0.f; }
#endif
#if ATTN_VEXP
  // The padding lanes are exponentiated with the rest; -1e30 keeps them at
  // exp(-inf) = 0 rather than whatever the stack held.
  for (unsigned h = kNHL; h < kMLS; ++h) { ml[h] = -1e30f; ml[kMLS + h] = 0.f; }
#endif
}

#if ATTN_VEXP
// one position, heads batched through the vector unit.
//
// The straight loop below spends two sexp() per head per position, and sexp is
// SOFTWARE FLOAT ON THE SCALAR UNIT -- vecmath.h says so where it is defined
// ("slow, use for a few dozen values per call"). At NH heads over a context of
// P positions that is 2 * NH * P of them per layer per token: 6.5 million for
// Granite at position 2048 over 40 layers, and it dominates the step.
//
// Same arithmetic, three phases: score every head, do the online-softmax
// update for all of them in one vector pass (vexpN, ~1e-7 relative, the same
// accuracy class as sexp), then accumulate the outputs. Two exponentials per
// vector of 32 heads instead of two per head.
//
// ml is [m: kMLS][l: kMLS] with kMLS the head count rounded up to a vector, so
// both halves stay aligned for a 32-float load: at NH 40 the l half would
// otherwise start 160 bytes in, and attn.h's own trap catalogue has that
// mistake in it already.
__attribute__((noinline)) inline void attn_row_impl(const bfloat16 *__restrict Kt, const bfloat16 *__restrict Vt,
                                  const ATTN_QT *__restrict qs, float *__restrict oacc,
                                  float *__restrict ml ATTN_H0_PARM) {
  ATTN_H0_DECL
  // No set_rounding here: it is core-wide state, attn_init_impl sets it once per
  // token, and nothing between that and the last row touches it. It was being
  // written once per position per layer -- 82k times a token, for one value.
  alignas(128) float sv[kMLS];
  // The rescale factors leave phase 2 already split into the bf16 (hi, lo) pairs the
  // macs want, and with an INTEGER flag saying which of the two is one. Doing that
  // per head in phase 3 meant a scalar float subtract and a scalar float compare per
  // head per position, and scalar float on this core is a software call.
  alignas(128) bfloat16 ah[kMLS], al[kMLS], bh[kMLS], bl[kMLS];
  alignas(128) int32_t grew_i[kMLS];

  // Unrolled only when this is the hot path. With ATTN_RB > 1 it runs for the
  // handful of rows that do not fill a block, and the 8x of code it costs is
  // 8x of the core's 16 KB of program memory that the block kernel needs.
#if ATTN_RB == 1 && ATTN_HD <= 128
  AIE_LOOP_UNROLL_FULL      // at HD 256 four heads unrolled over eight head-dim steps overflow
#endif                      // program memory (the 35B's ax, 2026-09-08); the loop stays a loop there
  for (unsigned hl = 0; hl < kNHL; ++hl) {
    const unsigned h = kSplit ? ((unsigned)h0 + hl) : hl;   // folds away when this core owns them all                 // global head: q and the kv mapping
#if ATTN_KVS
    const unsigned kvh = h / (kNH / kKVH) - attn_kvb(h0);   // Kt is the slice; attn_step_new offsets the full new row to match
#else
    const unsigned kvh = h / (kNH / kKVH);
#endif
    const bfloat16 *q = qs + ATTN_QH(h, hl) * kHD;
    const bfloat16 *k = Kt + kvh * kHD;
    // Two accumulators, not one: the hi and lo terms are independent, so this is
    // twice the distance between dependent macs for the scheduler to fill.
    // (aie::reduce_add_v reduces four of these in one call, which is strictly less
    // arithmetic and measured 116.6 -> 141.2 ms: holding four heads' vectors live
    // to feed it spills, and the spill costs more than the reduction saves.)
    accf32 d0 = aie::zeros<accfloat, kV>(), d1 = aie::zeros<accfloat, kV>();
    ATTN_UNROLL_HD
    for (unsigned j = 0; j < kHD; j += kV) {
      const vbN<kV> kj = aie::load_v<kV>(k + j);
      d0 = aie::mac(d0, aie::load_v<kV>(q + j), kj);          // hi
      d1 = aie::mac(d1, aie::load_v<kV>(q + kQW + j), kj);    // lo
    }
    sv[hl] = aie::reduce_add(aie::add(d0, d1).template to_vector<float>());   // 1/sqrt(HD) is in q
  }
  for (unsigned h = kNHL; h < kMLU; ++h) sv[h] = -1e30f;
#if ATTN_ABL < 2
  for (unsigned h = 0; h < kNHL; ++h) ml[h] = sv[h];   // sink, so the scores are not dead code
  return;
#endif

  for (unsigned v = 0; v < kMLU; v += kVE) {
#if ATTN_SCALE_IN_Q
    const vfN<kVE> s = aie::load_v<kVE>(sv + v);
#else
    // q carries no 1/sqrt(HD) at this head dim (ATTN_SCALE_IN_Q): the scores take it here
    const vfN<kVE> s = fmulN<kVE>(aie::load_v<kVE>(sv + v), aie::broadcast<float, kVE>(kScale));
#endif
    const vfN<kVE> m = aie::load_v<kVE>(ml + v);
    const vfN<kVE> mn = aie::max(m, s);
    // mn is m or s, so exactly one of (m - mn), (s - mn) is zero and its exp is
    // exactly 1. One exponential of their SUM therefore carries both: the sum is
    // m - s when s wins and s - m when m does, and the loser's 1.0 is a select
    // rather than a second polynomial.
#if ATTN_EXP32
    const vfN<kVE> e = attn_vexp<kVE>(faddN<kVE>(fsubN<kVE>(m, mn), fsubN<kVE>(s, mn)));
#else
    const vfN<kVE> e = vexpN<kVE>(faddN<kVE>(fsubN<kVE>(m, mn), fsubN<kVE>(s, mn)));
#endif
    const vfN<kVE> one = aie::broadcast<float, kVE>(1.0f);
    const auto grew = aie::gt(s, m);
    const vfN<kVE> a = aie::select(one, e, grew);
    const vfN<kVE> b = aie::select(e, one, grew);
    const vfN<kVE> l = aie::load_v<kVE>(ml + kMLS + v);
    aie::store_v(ml + v, mn);
    aie::store_v(ml + kMLS + v, faddN<kVE>(fmulN<kVE>(l, a), b));
    vbN<kVE> t0, t1;
    splitN<kVE>(a, t0, t1);
    aie::store_v(ah + v, t0);
    aie::store_v(al + v, t1);
    splitN<kVE>(b, t0, t1);
    aie::store_v(bh + v, t0);
#if ATTN_HI_ONLY
    aie::store_v(bl + v, aie::zeros<bfloat16, kVE>());
#else
    aie::store_v(bl + v, t1);
#endif
    aie::store_v(grew_i + v, aie::select(aie::zeros<int32_t, kVE>(),
                                         aie::broadcast<int32_t, kVE>(1), grew));
  }

#if ATTN_ABL < 3
  return;
#endif
  // Unrolled only when this is the hot path. With ATTN_RB > 1 it runs for the
  // handful of rows that do not fill a block, and the 8x of code it costs is
  // 8x of the core's 16 KB of program memory that the block kernel needs.
#if ATTN_RB == 1 && ATTN_HD <= 128
  AIE_LOOP_UNROLL_FULL      // at HD 256 four heads unrolled over eight head-dim steps overflow
#endif                      // program memory (the 35B's ax, 2026-09-08); the loop stays a loop there
  for (unsigned hl = 0; hl < kNHL; ++hl) {
#if ATTN_KVS
    const unsigned kvh = ((unsigned)h0 + hl) / (kNH / kKVH) - attn_kvb(h0);
#else
    const unsigned kvh = (kSplit ? ((unsigned)h0 + hl) : hl) / (kNH / kKVH);
#endif
    const bfloat16 *v = Vt + kvh * kHD;
    const bfloat16 bhh = bh[hl], bll = bl[hl];
    float *o = oacc + hl * kHD;
    // a is exp(m_old - m_new), so it is exactly 1 unless THIS position raised the
    // head's running max -- which over a long context happens O(log P) times, not
    // P. The rescale is not merely a multiply by one either: fscaleN splits o into
    // a bf16 pair and remultiplies, so skipping it is both faster and closer to the
    // fp32 accumulator it is meant to leave alone.
    if (grew_i[hl] == 0) {
      // a is exactly 1: this position did not raise the head's running max, which
      // over a long context is the overwhelming majority. Skipping the rescale is
      // not just a multiply by one saved -- it also leaves the fp32 accumulator
      // alone instead of round-tripping it through a bf16 pair.
      ATTN_UNROLL_HD
      for (unsigned j = 0; j < kHD; j += kV) {
        accf32 acc;
        acc.from_vector(aie::load_v<kV>(o + j));
        const vbN<kV> vj = aie::load_v<kV>(v + j);
        acc = aie::mac(acc, vj, bhh);
        acc = aie::mac(acc, vj, bll);
        aie::store_v(o + j, acc.template to_vector<float>());
      }
    } else {
      const bfloat16 ahh = ah[hl], all = al[hl];
      ATTN_UNROLL_HD
      for (unsigned j = 0; j < kHD; j += kV) {
        accf32 acc = aie::zeros<accfloat, kV>();
        acc = mac_vs<kV>(acc, aie::load_v<kV>(o + j), ahh, all);
        const vbN<kV> vj = aie::load_v<kV>(v + j);
        acc = aie::mac(acc, vj, bhh);
        acc = aie::mac(acc, vj, bll);
        aie::store_v(o + j, acc.template to_vector<float>());
      }
    }
  }
}
#else
// one position: K_t, V_t bf16[KVH * HD]
__attribute__((noinline)) inline void attn_row_impl(const bfloat16 *__restrict Kt, const bfloat16 *__restrict Vt,
                                  const ATTN_QT *__restrict qs, float *__restrict oacc,
                                  float *__restrict ml ATTN_H0_PARM) {
  ATTN_H0_DECL
  aie::set_rounding(aie::rounding_mode::conv_even);
  for (unsigned hl = 0; hl < kNHL; ++hl) {
    const unsigned h = kSplit ? ((unsigned)h0 + hl) : hl;   // folds away when this core owns them all
    const unsigned kvh = h / (kNH / kKVH);
    const float *q = qs + ATTN_QH(h, hl) * kHD;
    const bfloat16 *k = Kt + kvh * kHD;
    const bfloat16 *v = Vt + kvh * kHD;
    accf32 d = aie::zeros<accfloat, kV>();
    for (unsigned j = 0; j < kHD; j += kV)
      d = mac_vv(d, aie::load_v<kV>(q + j), aie::load_v<kV>(k + j));
    const float s = aie::reduce_add(d.template to_vector<float>()) * kScale;   // / sqrt(HD)
    const float m_old = ml[hl];
    const float m_new = (s > m_old) ? s : m_old;
    const float a = sexp(m_old - m_new);
    const float b = sexp(s - m_new);
    ml[hl] = m_new;
    ml[kMLS + hl] = ml[kMLS + hl] * a + b;
    const bfloat16 bh = (bfloat16)b;
    const bfloat16 bl = (bfloat16)(b - (float)bh);
    float *o = oacc + hl * kHD;
    for (unsigned j = 0; j < kHD; j += kV) {
      accf32 acc;
      acc.from_vector(fscaleN<32>(aie::load_v<kV>(o + j), a));
      acc = aie::mac(acc, aie::load_v<kV>(v + j), bh);
      acc = aie::mac(acc, aie::load_v<kV>(v + j), bl);
      aie::store_v(o + j, acc.template to_vector<float>());
    }
  }
}
#endif

#if ATTN_VEXP && ATTN_RB > 1
// kRB cached rows in one call. Same arithmetic as attn_row_impl repeated kRB times,
// with the three things that do not depend on the row hoisted out of it:
//
//   * q is loaded once per head for the whole block, not once per row.
//   * the output accumulator is loaded, rescaled and stored once per block. The
//     rescale factor a is one per block, not one per row -- and it is still exactly
//     1 unless the block raised the head's max.
//   * ONE exponential covers the block. The scores are laid out [row][head], so
//     kRB * kNHL of them are a single vector; vector WIDTH turned out to be nearly
//     free on this core (narrowing the exp from 32 lanes to 8 was worth ~1%), so
//     four rows' exponentials cost about what one row's did.
//
// Every row in a block is real, EXCEPT on the block-only path (ATTN_BLOCK_ONLY), where
// the peeled last block may carry padding rows between `pos` and the new position's row.
// `nv` is then the number of leading slots that are real and slots [nv, kRB - 1) are
// masked; the final slot is the new row and is never masked, and the full-block call
// passes nv = kRB so the loop is empty. Without the flag attn_meta_impl sends any window
// containing the position-0 dummy down the one-row path instead and there is no `nv`.
#if ATTN_BLOCK_ONLY
#define ATTN_NV_PARM , unsigned nv
#define ATTN_NV_ARG , nv
#elif ATTN_KVS_BLOCK_ONLY
// slots [m_lo, kRB) of the block are padding: a tail element's rows past `pos`, or every slot after the new row
#define ATTN_NV_PARM , unsigned m_lo
#define ATTN_NV_ARG , m_lo
#elif ATTN_BLOCK_WIN
// slots [m_lo, m_hi) of the block are padding: a window block's tail past `pos` (m_hi = kRB),
// or every slot before the new row in its own block (m_lo = 0, m_hi = kRB - 1)
#define ATTN_NV_PARM , unsigned m_lo, unsigned m_hi
#define ATTN_NV_ARG , m_lo, m_hi
#else
#define ATTN_NV_PARM
#define ATTN_NV_ARG
#endif
#if ATTN_TREE || ATTN_TREE8 || ATTN_G5
// One level of the tree over two vectors that each hold whole items of 2 * step lanes:
// every item's lanes i and i + step are added, a's items first. reduce_add's own order.
static inline __attribute__((always_inline)) v32f attn_tree2(const v32f &a, const v32f &b, unsigned step) {
  accf32 x;
  x.from_vector(aie::concat(aie::filter_even(a, step), aie::filter_even(b, step)));
  return aie::add(x, aie::concat(aie::filter_odd(a, step), aie::filter_odd(b, step))).template to_vector<float>();
}
template <unsigned N>
static inline __attribute__((always_inline)) vfN<N / 2> attn_tree1(const vfN<N> &a, unsigned step) {
  accN<N / 2> x;
  x.from_vector(aie::filter_even(a, step));
  return aie::add(x, aie::filter_odd(a, step)).template to_vector<float>();
}
// One cached K row against two heads that share its kv head: the (hi, lo) dot products
// of each, summed lane-wise, then the FIRST level of reduce_add's halving tree for both
// at once -- lanes i and i + 16 of each head's 32 -- packed into one vector, head a in
// lanes [0, 16) and head b in [16, 32). The parameters are restrict so the scheduler
// knows these loads cannot alias anything the caller stores.
static inline __attribute__((always_inline)) v32f attn_score2(const bfloat16 *__restrict k,
                                                                const bfloat16 *__restrict qa,
                                                                const bfloat16 *__restrict qb) {
  accf32 a0 = aie::zeros<accfloat, kV>(), a1 = aie::zeros<accfloat, kV>();
  accf32 b0 = aie::zeros<accfloat, kV>(), b1 = aie::zeros<accfloat, kV>();
  ATTN_UNROLL_HD
  for (unsigned j = 0; j < kHD; j += kV) {
    const vbN<kV> kj = aie::load_v<kV>(k + j);
#if ATTN_HI_ONLY == 1
    a0 = aie::mac(a0, aie::load_v<kV>(qa + j), kj);
    b0 = aie::mac(b0, aie::load_v<kV>(qb + j), kj);
#else
    a0 = aie::mac(a0, aie::load_v<kV>(qa + j), kj);
    a1 = aie::mac(a1, aie::load_v<kV>(qa + kQW + j), kj);
    b0 = aie::mac(b0, aie::load_v<kV>(qb + j), kj);
    b1 = aie::mac(b1, aie::load_v<kV>(qb + kQW + j), kj);
#endif
  }
#if ATTN_HI_ONLY == 1
  return attn_tree2(a0.template to_vector<float>(), b0.template to_vector<float>(), 16);
#else
  return attn_tree2(aie::add(a0, a1).template to_vector<float>(), aie::add(b0, b1).template to_vector<float>(), 16);
#endif
}
#ifndef ATTN_T8_MMUL_U
#define ATTN_T8_MMUL_U 1     // PROBE: dxl's mmul chunk loop unroll count
#endif
#ifndef ATTN_T8_MMUL_FIX2
#define ATTN_T8_MMUL_FIX2 0  // PROBE: two mmul sets a group always, a fixed trip count
#endif
#if ATTN_TREE8 && ATTN_G5_MMUL
static_assert(kRB == 8 && kNHL == 8 && ATTN_HI_ONLY == 1, "attn.h ATTN_G5_MMUL on TREE8: 8-row blocks, 8 heads, bf16 q");
// Q^T by [group of 4 heads][kv head set][8-dim chunk][dim][4 heads]; a set's columns of the other kv head are zero
alignas(64) static bfloat16 attn_qt8[2 * 2 * 8 * 32];
static unsigned attn_t8_ko[2][2], attn_t8_two[2];
static inline void attn_t8_qt(const bfloat16 *__restrict q0, const unsigned *t8ko) {
  for (unsigned g = 0; g < 2; ++g) {
    const unsigned k0 = t8ko[4 * g];
    unsigned k1 = k0;
    for (unsigned j = 1; j < 4; ++j)
      if (t8ko[4 * g + j] != k0) k1 = t8ko[4 * g + j];
    attn_t8_ko[g][0] = k0;
    attn_t8_ko[g][1] = k1;
    attn_t8_two[g] = k1 != k0;
    for (unsigned s = 0; s < 2; ++s)
      for (unsigned c = 0; c < 8; ++c)
        for (unsigned d = 0; d < 8; ++d)
          for (unsigned j = 0; j < 4; ++j) {
            const unsigned h = 4 * g + j;
            const bool in = t8ko[h] == attn_t8_ko[g][s] && (s == 0 || attn_t8_two[g]);
            attn_qt8[((g * 2 + s) * 8 + c) * 32 + d * 4 + j] = in ? q0[h * kHD + c * 8 + d] : (bfloat16)0.0f;
          }
  }
}
#endif
#if ATTN_TREE8
// attn_score2 for two heads that may sit on different kv heads: each takes its own K row.
static inline __attribute__((always_inline)) v32f attn_score2g(const bfloat16 *__restrict ka, const bfloat16 *__restrict kb,
                                                                 const bfloat16 *__restrict qa, const bfloat16 *__restrict qb) {
  accf32 a0 = aie::zeros<accfloat, kV>(), a1 = aie::zeros<accfloat, kV>();
  accf32 b0 = aie::zeros<accfloat, kV>(), b1 = aie::zeros<accfloat, kV>();
  ATTN_UNROLL_HD
  for (unsigned j = 0; j < kHD; j += kV) {
    const vbN<kV> kja = aie::load_v<kV>(ka + j);
    const vbN<kV> kjb = aie::load_v<kV>(kb + j);
    a0 = aie::mac(a0, aie::load_v<kV>(qa + j), kja);
#if ATTN_HI_ONLY != 1
    a1 = aie::mac(a1, aie::load_v<kV>(qa + kQW + j), kja);
#endif
    b0 = aie::mac(b0, aie::load_v<kV>(qb + j), kjb);
#if ATTN_HI_ONLY != 1
    b1 = aie::mac(b1, aie::load_v<kV>(qb + kQW + j), kjb);
#endif
  }
  return attn_tree2(aie::add(a0, a1).template to_vector<float>(), aie::add(b0, b1).template to_vector<float>(), 16);
}
#endif
#if ATTN_TREE
// o += sum_r V_r * p_r for one head, rows in order and each p as its (hi, lo) bf16 pair --
// attn_rowb_impl's accumulation exactly, with the V rows and o as restrict parameters.
static inline __attribute__((always_inline)) void attn_pv(float *__restrict o,
    const bfloat16 *__restrict v0, const bfloat16 *__restrict v1,
    const bfloat16 *__restrict v2, const bfloat16 *__restrict v3,
    const bfloat16 *__restrict ph, const bfloat16 *__restrict pl) {
  bfloat16 h[kRB], l[kRB];
  AIE_LOOP_UNROLL_FULL
  for (unsigned r = 0; r < kRB; ++r) { h[r] = ph[r * kNL]; l[r] = pl[r * kNL]; }
  const bfloat16 *vr[4] = {v0, v1, v2, v3};
  // Four head-dim slices at a time, as four accumulators written in one block: the
  // compiler cannot prove o + j and o + j + 32 apart across a store (20-bit pointers, a
  // 32-bit index), so a loop over single slices ran every slice's eight macs as one
  // serial chain after the last slice's store. Each slice still accumulates its rows in
  // order, hi then lo -- the same sums as before.
  static_assert(kHD % (4 * kV) == 0, "attn_pv: four slices a block");
  for (unsigned jb = 0; jb < kHD; jb += 4 * kV) {
    accf32 c[4];
    AIE_LOOP_UNROLL_FULL
    for (unsigned u = 0; u < 4; ++u) c[u].from_vector(aie::load_v<kV>(o + jb + u * kV));
    AIE_LOOP_UNROLL_FULL
    for (unsigned r = 0; r < kRB; ++r) {
      AIE_LOOP_UNROLL_FULL
      for (unsigned u = 0; u < 4; ++u) {
        const vbN<kV> vj = aie::load_v<kV>(vr[r] + jb + u * kV);
        c[u] = aie::mac(c[u], vj, h[r]);
        c[u] = aie::mac(c[u], vj, l[r]);
      }
    }
    AIE_LOOP_UNROLL_FULL
    for (unsigned u = 0; u < 4; ++u) aie::store_v(o + jb + u * kV, c[u].template to_vector<float>());
  }
}
#endif
#endif
#if ATTN_G5
// TREE8's tree over head pairs of one K row (a missing head repeats the last): each sum pairs lanes as reduce_add does
static constexpr unsigned attn_g5_h(unsigned i) { return i < kNHL ? i : kNHL - 1; }
#ifndef ATTN_G5_JT
// 1 (2 heads a core: MiniCPM5-2B on 4 cores a kv head): the block's scores as ONE tree across its rows. Each
// row's loop iteration is only its dot products and the tree's first level (lanes i and i + 16, attn_score2m); the
// levels after it pair two ROWS' vectors instead of a row with itself, so the block runs 2 + 1 + 1 + 1 of them
// (RB 4) rather than 4 a row. Every (row, head) is still summed i + 16, i + 8, i + 4, i + 2, i + 1: the same
// scores to the bit (decode logits byte-identical to the unrolled G5 scorer at P=4352). The row loop is not
// unrolled: at RB 4 the unrolled one kept 16 accumulators live and spilled ~180 of them a block (attn_rowb_impl,
// 2026-11-17 disassembly). ATTN_G5_JT_U unrolls it by that many rows (same scores; MiniCPM5-2B takes 4 at RB 8,
// attnknobs G5_RB8_DEFAULTS).
#define ATTN_G5_JT 0
#endif
#if ATTN_G5_JT
static_assert(kNHL == 2 && kNL == 8 && (kRB == 4 || kRB == 8), "attn.h ATTN_G5_JT: 2 heads a core, RB 4 or 8");
// attn_score2 with each chain STARTED by a multiply rather than a mac into zeros (0 + x is x exactly, so the
// same sums). In a rolled row loop llvm-aie (Peano 21.0.0.2026080301) miscompiles the mac-into-zeros form: the
// scores came out wrong (decode gate cos 0.37 at P=4352) whether or not q was hoisted, the loop was a zero-overhead
// one or the K rows were indexed or strided; the fully unrolled loop and this form are right, byte for byte.
static inline __attribute__((always_inline)) v32f attn_score2m(const bfloat16 *__restrict k,
                                                                const bfloat16 *__restrict qa,
                                                                const bfloat16 *__restrict qb) {
  const vbN<kV> k0 = aie::load_v<kV>(k);
  accf32 a0 = aie::mul(aie::load_v<kV>(qa), k0), a1 = aie::mul(aie::load_v<kV>(qa + kQW), k0);
  accf32 b0 = aie::mul(aie::load_v<kV>(qb), k0), b1 = aie::mul(aie::load_v<kV>(qb + kQW), k0);
  ATTN_UNROLL_HD
  for (unsigned j = kV; j < kHD; j += kV) {
    const vbN<kV> kj = aie::load_v<kV>(k + j);
    a0 = aie::mac(a0, aie::load_v<kV>(qa + j), kj);
    a1 = aie::mac(a1, aie::load_v<kV>(qa + kQW + j), kj);
    b0 = aie::mac(b0, aie::load_v<kV>(qb + j), kj);
    b1 = aie::mac(b1, aie::load_v<kV>(qb + kQW + j), kj);
  }
  return attn_tree2(aie::add(a0, a1).template to_vector<float>(), aie::add(b0, b1).template to_vector<float>(), 16);
}
// [row][head] dense, 2 * kRB lanes -> sv's [row][kNL = 8], the padding lanes -1e30 (what the select below writes)
static inline __attribute__((always_inline)) void attn_g5_spread(const vfN<2 * kRB> &s, float *__restrict sv) {
  constexpr unsigned N = 2 * kRB;
  const vfN<N> pad = aie::broadcast<float, N>(-1e30f);
  const auto [a0, a1] = aie::interleave_zip(s, pad, 2);    // 4 lanes a row
  const auto [b0, b1] = aie::interleave_zip(a0, pad, 4);   // 8 lanes a row
  const auto [b2, b3] = aie::interleave_zip(a1, pad, 4);
  aie::store_v(sv, b0);
  aie::store_v(sv + N, b1);
  aie::store_v(sv + 2 * N, b2);
  aie::store_v(sv + 3 * N, b3);
}
#endif
#if ATTN_G5_MMUL
static_assert(kRB == 8 && kNHL <= 4 && ATTN_HI_ONLY == 1, "attn.h ATTN_G5_MMUL: 8-row blocks, up to 4 heads, bf16 q");
alignas(64) static bfloat16 attn_qt[8 * 32];     // Q^T by 8-dim chunk: [dim][4 head slots], rebuilt at a token's first block
static inline void attn_g5_qt(const bfloat16 *__restrict q0) {
  for (unsigned c = 0; c < 8; ++c)
    for (unsigned d = 0; d < 8; ++d)
      for (unsigned j = 0; j < 4; ++j)
        attn_qt[c * 32 + d * 4 + j] = j < kNHL ? q0[j * kHD + c * 8 + d] : (bfloat16)0.0f;
}
#endif
static inline __attribute__((always_inline)) void attn_g5_score(const bfloat16 *const *__restrict Kb, const bfloat16 *__restrict q0,
                                                               unsigned kvl, float *__restrict sv) {
#if ATTN_G5_MMUL
  aie::mmul<8, 8, 4, bfloat16, bfloat16> mm;
  const unsigned ko = kvl * kHD;
  AIE_LOOP_UNROLL_FULL
  for (unsigned c = 0; c < 8; ++c) {
    const unsigned o = ko + c * 8;
    const vbN<64> a = aie::concat(aie::load_v<8>(Kb[0] + o), aie::load_v<8>(Kb[1] + o), aie::load_v<8>(Kb[2] + o),
                                  aie::load_v<8>(Kb[3] + o), aie::load_v<8>(Kb[4] + o), aie::load_v<8>(Kb[5] + o),
                                  aie::load_v<8>(Kb[6] + o), aie::load_v<8>(Kb[7] + o));
    if (c == 0) mm.mul(a, aie::load_v<32>(attn_qt));
    else mm.mac(a, aie::load_v<32>(attn_qt + c * 32));
  }
  const v32f s = mm.template to_vector<float>();   // [row][head slot]
  const v32f neg = aie::broadcast<float, 32>(-1e30f);
  const auto [lo, hi] = aie::interleave_zip(s, neg, 4);  // [row][8 lanes], slots 4.. padding
  constexpr uint32_t kRow = 0xffu & ~((1u << kNHL) - 1u);
  const auto pad = aie::mask<32>::from_uint32(kRow | kRow << 8 | kRow << 16 | kRow << 24);
  aie::store_v(sv, aie::select(lo, neg, pad));
  aie::store_v(sv + 32, aie::select(hi, neg, pad));
#elif ATTN_G5_JT
  alignas(128) float z[kRB * 32];                // level 1 a row: [head 0: 16 | head 1: 16]
#ifdef ATTN_G5_JT_U
  ATTN_PRAGMA(clang loop unroll_count(ATTN_G5_JT_U))
#else
  _Pragma("clang loop unroll(disable)")
#endif
  for (unsigned r = 0; r < kRB; ++r)
    aie::store_v(z + r * 32, attn_score2m(Kb[r] + kvl * kHD, q0, q0 + kHD));
  v32f w[kRB / 2];                               // level 2: [row 2i: h0, h1 | row 2i + 1: h0, h1], 8 lanes each
  AIE_LOOP_UNROLL_FULL
  for (unsigned i = 0; i < kRB / 2; ++i)
    w[i] = attn_tree2(aie::load_v<32>(z + 2 * i * 32), aie::load_v<32>(z + (2 * i + 1) * 32), 8);
#if ATTN_RB == 4
  attn_g5_spread(attn_tree1<16>(attn_tree1<32>(attn_tree2(w[0], w[1], 4), 2), 1), sv);
#else
  attn_g5_spread(attn_tree1<32>(attn_tree2(attn_tree2(w[0], w[1], 4), attn_tree2(w[2], w[3], 4), 2), 1), sv);
#endif
#else
  const auto pad = aie::mask<kNL>::from_uint32(0xffu & ~((1u << kNHL) - 1u));
#if ATTN_T8_UNROLL == 2
  _Pragma("clang loop unroll_count(2)")
#elif ATTN_T8_UNROLL == 4
  AIE_LOOP_UNROLL_FULL
#endif
  for (unsigned r = 0; r < kRB; ++r) {
    const bfloat16 *k = Kb[r] + kvl * kHD;
    const v32f z0 = attn_score2(k, q0, q0 + attn_g5_h(1) * kHD);
    v32f w0, w1;
    if constexpr (kNHL > 2) {
      const v32f z1 = attn_score2(k, q0 + 2 * kHD, q0 + attn_g5_h(3) * kHD);
      w0 = attn_tree2(z0, z1, 8);                // heads 0..3, 8 lanes each
    } else {
      w0 = attn_tree2(z0, z0, 8);
    }
    if constexpr (kNHL > 4) {
      const v32f z2 = attn_score2(k, q0 + 4 * kHD, q0 + 4 * kHD);
      w1 = attn_tree2(z2, z2, 8);                // head 4 in every item
    } else {
      w1 = w0;
    }
    const vfN<kNL> s = attn_tree1<16>(attn_tree1<32>(attn_tree2(w0, w1, 4), 2), 1);
    aie::store_v(sv + r * kNL, aie::select(s, aie::broadcast<float, kNL>(-1e30f), pad));
  }
#endif
}
#ifndef ATTN_G5_PVROLL
#define ATTN_G5_PVROLL 1     // one head-dim slice at a time: five accumulators live, not ten (the unrolled pair spills)
#endif
// each head's chain keeps its row order; sharing the V loads lets the heads' independent chains interleave
static inline __attribute__((always_inline)) void attn_g5_pv(const bfloat16 *const *__restrict Vb, float *__restrict oacc,
                                                            const bfloat16 *__restrict ph, const bfloat16 *__restrict pl,
                                                            const bfloat16 *__restrict ah, const bfloat16 *__restrict al,
                                                            const int32_t *__restrict grew_i, unsigned kvl, bool any) {
  // a block rarely raises any head's max; one test skips the five per-head tests (each a load and a branch)
  for (unsigned hl = 0; any && hl < kNHL; ++hl) {
    if (grew_i[hl] != 0) {
      float *o = oacc + hl * kHD;
      const bfloat16 ahh = ah[hl], all = al[hl];
      ATTN_UNROLL_HD
      for (unsigned j = 0; j < kHD; j += kV) {
        accf32 acc = aie::zeros<accfloat, kV>();
        acc = mac_vs<kV>(acc, aie::load_v<kV>(o + j), ahh, all);
        aie::store_v(o + j, acc.template to_vector<float>());
      }
    }
  }
#if ATTN_G5_PVROLL == 2
  _Pragma("clang loop unroll_count(2)")   // two head-dim slices an iteration: 2 * kNHL chains (MiniCPM5: 4)
#elif ATTN_G5_PVROLL
  _Pragma("clang loop unroll(disable)")
#else
  ATTN_UNROLL_HD
#endif
  for (unsigned j = 0; j < kHD; j += kV) {
    accf32 acc[kNHL];
    AIE_LOOP_UNROLL_FULL
    for (unsigned hl = 0; hl < kNHL; ++hl) acc[hl].from_vector(aie::load_v<kV>(oacc + hl * kHD + j));
    AIE_LOOP_UNROLL_FULL
    for (unsigned r = 0; r < kRB; ++r) {
      const vbN<kV> vj = aie::load_v<kV>(Vb[r] + kvl * kHD + j);
      AIE_LOOP_UNROLL_FULL
      for (unsigned hl = 0; hl < kNHL; ++hl) {
        acc[hl] = aie::mac(acc[hl], vj, ph[r * kNL + hl]);
#if !ATTN_HI_ONLY
        acc[hl] = aie::mac(acc[hl], vj, pl[r * kNL + hl]);
#endif
      }
    }
    AIE_LOOP_UNROLL_FULL
    for (unsigned hl = 0; hl < kNHL; ++hl) aie::store_v(oacc + hl * kHD + j, acc[hl].template to_vector<float>());
  }
}
#endif
__attribute__((noinline)) inline void attn_rowb_impl(const bfloat16 *const *__restrict Kb,
                                   const bfloat16 *const *__restrict Vb,
                                   const ATTN_QT *__restrict qs, float *__restrict oacc,
                                   float *__restrict ml ATTN_NV_PARM ATTN_H0_PARM) {
  ATTN_H0_DECL
  alignas(128) float sv[kPV], mnv[kPV];
  alignas(128) bfloat16 ph[kPV], pl[kPV];
  alignas(128) bfloat16 ah[kMLS], al[kMLS];
  alignas(128) int32_t grew_i[kMLS];
#if ATTN_TREE
  // Scores as one reduction tree across the block. The tree's leaves are the kRB * kNHL
  // (row, head) dot products in ROW-MAJOR order, so level 1 pairs two heads of one row
  // (attn_score2) and the root comes out as sv's rows. Every level adds lanes i and
  // i + step within an item, halving, which is what aie::reduce_add does inside one
  // vector: the same additions in the same order, so the same scores to the bit. One
  // vector add per level per pair instead of five serial steps per (row, head).
  // Each level-1 pair (heads 2hp, 2hp + 1 of the core) shares ONE kv head: the core's first
  // head is a multiple of kNHL = 4 and a kv head spans an even number of q heads, so a pair
  // never straddles two. When a kv head spans a multiple of 4 (the 35B: 8) the whole core
  // shares one; Ternary Bonsai 2 (6 q heads a kv head) has cores whose two pairs read
  // different ones, so the kv head is taken per pair there.
  static_assert(kNHL == 4 && kNL == 8 && (kRB == 2 || kRB == 4) && (kNH / kKVH) % 2 == 0,
                "attn.h ATTN_TREE: written for 4 heads a core, pairs sharing a kv head, RB 2 or 4");
  {
    const unsigned hb = kSplit ? (unsigned)h0 : 0u;
#if (ATTN_NH / ATTN_KVH) % ATTN_NHL == 0
#if ATTN_KVS
    const unsigned kvh = hb / (kNH / kKVH) - attn_kvb(h0);   // the core's own slice of the window
#else
    const unsigned kvh = hb / (kNH / kKVH);         // one kv head for all of the core's heads
#endif
#endif
    const bfloat16 *q0 = qs + ATTN_QH(hb, 0u) * kHD;
    v32f z[2 * kRB];                                // level 1: [row r: heads 0,1 | heads 2,3]
    for (unsigned hp = 0; hp < 2; ++hp) {
#if (ATTN_NH / ATTN_KVH) % ATTN_NHL != 0
#if ATTN_KVS
      const unsigned kvh = (hb + 2 * hp) / (kNH / kKVH) - attn_kvb(h0);
#else
      const unsigned kvh = (hb + 2 * hp) / (kNH / kKVH);   // this pair's kv head
#endif
#endif
      AIE_LOOP_UNROLL_FULL
      for (unsigned r = 0; r < kRB; ++r)
        z[2 * r + hp] = attn_score2(Kb[r] + kvh * kHD, q0 + 2 * hp * kHD, q0 + (2 * hp + 1) * kHD);
    }
    v32f w[kRB];                                    // level 2: one row's four heads, 8 lanes each
    AIE_LOOP_UNROLL_FULL
    for (unsigned r = 0; r < kRB; ++r) w[r] = attn_tree2(z[2 * r], z[2 * r + 1], 8);
    vfN<kNHL * kRB> root;                           // levels 3.. : 4 lanes, 2, 1
#if ATTN_RB == 4
    root = attn_tree1<32>(attn_tree2(attn_tree2(w[0], w[1], 4), attn_tree2(w[2], w[3], 4), 2), 1);
#else
    root = attn_tree1<16>(attn_tree1<32>(attn_tree2(w[0], w[1], 4), 2), 1);
#endif
    // [row][head] at 4 heads a row -> sv's [row][kNL = 8], the padding lanes -1e30
    const auto zz = aie::interleave_zip(root, aie::broadcast<float, kNHL * kRB>(-1e30f), 4);
    aie::store_v(sv, zz.first);
    aie::store_v(sv + kNHL * kRB, zz.second);
  }
#elif ATTN_TREE8
  {
    static_assert(kNHL == 8 && kNL == 8, "attn.h ATTN_TREE8: written for 8 heads a core");
    const unsigned hb = kSplit ? (unsigned)h0 : 0u;
    const bfloat16 *q0 = qs + hb * kHD;
#if ATTN_KVS
    const unsigned kv0 = attn_kvb(h0);
#define ATTN_T8_KV(h) (attn_kvh(h) - kv0)
#else
#define ATTN_T8_KV(h) attn_kvh(h)
#endif
    unsigned t8ko[8];                               // each head's K slice offset in a window row, the same for every row
    AIE_LOOP_UNROLL_FULL
    for (unsigned h = 0; h < 8; ++h) t8ko[h] = ATTN_T8_KV(hb + h) * kHD;
#if ATTN_G5_MMUL
    // one mmul set per kv head, other columns zero: each head gets dx's exact sums, which keeps dxl bit-identical to dx
    if (reinterpret_cast<const int32_t *>(ml)[0] == static_cast<int32_t>(0xF149F2CAu)) attn_t8_qt(q0, t8ko);
    v32f sg[2];
    AIE_LOOP_UNROLL_FULL
    for (unsigned g = 0; g < 2; ++g) {
      aie::mmul<8, 8, 4, bfloat16, bfloat16> mm;
#if ATTN_T8_MMUL_FIX2
      constexpr unsigned two = 1;                   // a one-kv-head group's second set has zero Q^T: it adds exact zeros
#else
      const unsigned two = attn_t8_two[g];
#endif
#if ATTN_T8_MMUL_U > 1
      ATTN_PRAGMA(clang loop unroll_count(ATTN_T8_MMUL_U))
#else
      _Pragma("clang loop unroll(disable)")         // unrolled, dxl's core overflows its 16 KB of program memory
#endif
      for (unsigned c = 0; c < 8; ++c)
        for (unsigned s = 0; s < 1 + two; ++s) {
          const unsigned o = attn_t8_ko[g][s] + c * 8;
          const vbN<64> a = aie::concat(aie::load_v<8>(Kb[0] + o), aie::load_v<8>(Kb[1] + o), aie::load_v<8>(Kb[2] + o),
                                        aie::load_v<8>(Kb[3] + o), aie::load_v<8>(Kb[4] + o), aie::load_v<8>(Kb[5] + o),
                                        aie::load_v<8>(Kb[6] + o), aie::load_v<8>(Kb[7] + o));
          const vbN<32> b = aie::load_v<32>(attn_qt8 + ((g * 2 + s) * 8 + c) * 32);
          if (c == 0 && s == 0) mm.mul(a, b);
          else mm.mac(a, b);
        }
      sg[g] = mm.template to_vector<float>();       // [row][4 heads of the group]
    }
    const auto [lo, hi] = aie::interleave_zip(sg[0], sg[1], 4);   // [row][heads 0..7]
    aie::store_v(sv, lo);
    aie::store_v(sv + 32, hi);
#elif ATTN_T8_SPLIT
    // few live values per pass lets the compiler unroll rows: 4,000 B of program for the one-pass loop, 5,056 B here
    alignas(128) static float t8z[kRB * 4 * 32];
    ATTN_PRAGMA(clang loop unroll_count(ATTN_T8_SPLIT_U1))
    for (unsigned r = 0; r < kRB; ++r) {
      AIE_LOOP_UNROLL_FULL
      for (unsigned hp = 0; hp < 4; ++hp)
        aie::store_v(t8z + (r * 4 + hp) * 32, attn_score2g(Kb[r] + t8ko[2 * hp], Kb[r] + t8ko[2 * hp + 1],
                                                           q0 + 2 * hp * kHD, q0 + (2 * hp + 1) * kHD));
    }
    ATTN_PRAGMA(clang loop unroll_count(ATTN_T8_SPLIT_U2))
    for (unsigned r = 0; r < kRB; ++r) {
      const v32f w0 = attn_tree2(aie::load_v<32>(t8z + r * 128), aie::load_v<32>(t8z + r * 128 + 32), 8);
      const v32f w1 = attn_tree2(aie::load_v<32>(t8z + r * 128 + 64), aie::load_v<32>(t8z + r * 128 + 96), 8);
      aie::store_v(sv + r * kNL, attn_tree1<16>(attn_tree1<32>(attn_tree2(w0, w1, 4), 2), 1));
    }
#else
#if ATTN_T8_UNROLL == 2
    _Pragma("clang loop unroll_count(2)")
#elif ATTN_T8_UNROLL == 4
    AIE_LOOP_UNROLL_FULL
#endif
    for (unsigned r = 0; r < kRB; ++r) {
      v32f z[4];                                    // level 1: heads (0,1) (2,3) (4,5) (6,7), 16 lanes each
      AIE_LOOP_UNROLL_FULL
      for (unsigned hp = 0; hp < 4; ++hp)
        z[hp] = attn_score2g(Kb[r] + t8ko[2 * hp], Kb[r] + t8ko[2 * hp + 1],
                             q0 + 2 * hp * kHD, q0 + (2 * hp + 1) * kHD);
      const v32f w0 = attn_tree2(z[0], z[1], 8);   // heads 0..3, 8 lanes each
      const v32f w1 = attn_tree2(z[2], z[3], 8);   // heads 4..7
      aie::store_v(sv + r * kNL, attn_tree1<16>(attn_tree1<32>(attn_tree2(w0, w1, 4), 2), 1));
    }
#endif
#undef ATTN_T8_KV
  }
#elif ATTN_G5
#if ATTN_G5_MMUL
  // the token's first block: m is still attn_init's -1e30 (compared as bits: scalar float is a software call here)
  if (reinterpret_cast<const int32_t *>(ml)[0] == static_cast<int32_t>(0xF149F2CAu)) attn_g5_qt(qs + ATTN_QH((unsigned)h0, 0u) * kHD);
#endif
  attn_g5_score(Kb, qs + ATTN_QH((unsigned)h0, 0u) * kHD, attn_kvh((unsigned)h0) - attn_kvb(h0), sv);
#else
#if ATTN_NHL < 8
  // the padding lanes [kNHL, kNL) of every row: -1e30 never wins a max and exponentiates to 0
  AIE_LOOP_UNROLL_FULL
  for (unsigned r = 0; r < kRB; ++r) aie::store_v(sv + r * kNL, aie::broadcast<float, kNL>(-1e30f));
#endif

#if ATTN_RB <= 2 && ATTN_HD <= 128
  AIE_LOOP_UNROLL_FULL      // at RB 4 the fully-unrolled body crashes clang (and does not fit);
#endif                      // at HD 256 it overflows program memory even at RB 2 (Gemma3-4B)
  for (unsigned hl = 0; hl < kNHL; ++hl) {
    const unsigned h = kSplit ? ((unsigned)h0 + hl) : hl;
#if ATTN_KVS
    const unsigned kvh = attn_kvh(h) - attn_kvb(h0);
#elif ATTN_KVH_MUL
    const unsigned kvh = attn_kvh(h);
#else
    const unsigned kvh = h / (kNH / kKVH);
#endif
    const bfloat16 *q = qs + ATTN_QH(h, hl) * kHD;
    AIE_LOOP_UNROLL_FULL
    for (unsigned r = 0; r < kRB; ++r) {
      const bfloat16 *k = Kb[r] + kvh * kHD;
      accf32 d0 = aie::zeros<accfloat, kV>(), d1 = aie::zeros<accfloat, kV>();
      ATTN_UNROLL_HD
      for (unsigned j = 0; j < kHD; j += kV) {
        const vbN<kV> kj = aie::load_v<kV>(k + j);
        d0 = aie::mac(d0, aie::load_v<kV>(q + j), kj);
        d1 = aie::mac(d1, aie::load_v<kV>(q + kQW + j), kj);
      }
      sv[r * kNL + hl] = aie::reduce_add(aie::add(d0, d1).template to_vector<float>());
    }
  }
#endif
#if !ATTN_SCALE_IN_Q
  // q carries no 1/sqrt(HD) at this head dim (ATTN_SCALE_IN_Q): one vector multiply
  // scales the whole block's scores
  aie::store_v(sv, fmulN<kPV>(aie::load_v<kPV>(sv), aie::broadcast<float, kPV>(kScale)));
#endif
#if ATTN_BLOCK_ONLY
  // The padding ROWS of a peeled last block, masked exactly as the padding LANES are:
  // -1e30 never wins the max below and exponentiates to zero, so the row contributes
  // nothing to l and nothing to o. Its K and V are read and multiplied by that zero --
  // they are cache rows at or past `pos`, written by an earlier token or zeroed at
  // allocation (Core::alloc), never uninitialised, so the product is a real zero and
  // not a NaN. The loop stops one short of kRB: the last slot is the new position's
  // row. Taken only on the last call of a token, and at kRB 2 it is one compare.
  for (unsigned r = nv; r + 1 < kRB; ++r)
    aie::store_v(sv + r * kNL, aie::broadcast<float, kNL>(-1e30f));
#elif ATTN_KVS_BLOCK_ONLY
  // The padding slots [m_lo, kRB), -1e30 as the padding lanes are, by one select over the block's scores
  // (ATTN_BLOCK_WIN's store loop below crashed llvm-aie in copyPhysReg on this kernel, 2026-11-17).
#if ATTN_KVS_FUSE
  // bit 8 of m_lo: the new row sits in the last slot, so only slots [m_lo, kRB - 1) are padding
  if (m_lo & 0x100u) {
    const unsigned b = (m_lo & 0xffu) * kNL, e = (kRB - 1u) * kNL;
    aie::mask<kPV> mk;
#if ATTN_RB * (ATTN_NHL >= 8 ? ATTN_NHL : 8) <= 32      // kPV
    mk = aie::mask<kPV>::from_uint32((uint32_t)(((1ull << e) - 1ull) & ~((1ull << b) - 1ull)));
#else
    mk = aie::mask<kPV>::from_uint64(((1ull << e) - 1ull) & ~((1ull << b) - 1ull));
#endif
    aie::store_v(sv, aie::select(aie::load_v<kPV>(sv), aie::broadcast<float, kPV>(-1e30f), mk));
  } else
#endif
  if (m_lo < kRB) {
    const unsigned b = m_lo * kNL;
    aie::mask<kPV> mk;
#if ATTN_RB * (ATTN_NHL >= 8 ? ATTN_NHL : 8) <= 32      // kPV
    mk = aie::mask<kPV>::from_uint32((uint32_t)(~((1ull << b) - 1ull)));
#else
    mk = aie::mask<kPV>::from_uint64(~((1ull << b) - 1ull));
#endif
    aie::store_v(sv, aie::select(aie::load_v<kPV>(sv), aie::broadcast<float, kPV>(-1e30f), mk));
  }
#elif ATTN_BLOCK_WIN
  // The padding slots, masked as above (ATTN_BLOCK_ONLY): -1e30 never wins the max and
  // exponentiates to zero. Every block that reaches here holds at least one real row (the
  // all-padding window block at position 0 is skipped by attn_stepb), so the max is real and
  // a padding slot's weight is an exact zero; its K / V are cache rows at or past `pos`
  // (written by an earlier token or zeroed at allocation) or the new row itself, never NaN.
  for (unsigned r = m_lo; r < m_hi; ++r)
    aie::store_v(sv + r * kNL, aie::broadcast<float, kNL>(-1e30f));
#endif

#if ATTN_ABL < 2
  aie::store_v(ml, aie::load_v<kNL>(sv));    // PROBE ONLY: score phase alone, kept live
  return;
#endif
  // the block's max per head, then one update of (m, l) for the whole block
#if ATTN_G5_JT
  // the same maximum as a tree over the rows (max is exact, so the order does not change it)
  vfN<kNL> mx[kRB];
  AIE_LOOP_UNROLL_FULL
  for (unsigned r = 0; r < kRB; ++r) mx[r] = aie::load_v<kNL>(sv + r * kNL);
  AIE_LOOP_UNROLL_FULL
  for (unsigned w = 1; w < kRB; w *= 2) {
    AIE_LOOP_UNROLL_FULL
    for (unsigned r = 0; r + w < kRB; r += 2 * w) mx[r] = aie::max(mx[r], mx[r + w]);
  }
  vfN<kNL> smax = mx[0];
#else
  vfN<kNL> smax = aie::load_v<kNL>(sv);
  AIE_LOOP_UNROLL_FULL
  for (unsigned r = 1; r < kRB; ++r) smax = aie::max(smax, aie::load_v<kNL>(sv + r * kNL));
#endif
  const vfN<kNL> m = aie::load_v<kNL>(ml);
  const vfN<kNL> mn = aie::max(m, smax);
  AIE_LOOP_UNROLL_FULL
  for (unsigned r = 0; r < kRB; ++r) aie::store_v(mnv + r * kNL, mn);

  alignas(128) float pvf[kPV];
#if ATTN_TREE
  // ONE exponential for the block's scores and the rescale factor. vexpN is lane-wise, so
  // where a lane sits does not change its result: the four real lanes of a's argument ride
  // in row 0's padding lanes [4, 8) (whatever lands there is never read -- ph / pl / lsum
  // only use a row's first kNHL lanes) and come back out with one shuffle. The 8-lane
  // exponential, ~240 bundles a block and 960 bytes of program, is gone.
  const vfN<kNL> earg = faddN<kNL>(fsubN<kNL>(m, mn), fsubN<kNL>(smax, mn));
  const vfN<kPV> eup = aie::shuffle_up(earg.template grow<kPV>(), kNHL);
  const vfN<kPV> pv = ATTN_EXPN<kPV>(aie::select(fsubN<kPV>(aie::load_v<kPV>(sv), aie::load_v<kPV>(mnv)), eup,
                                             aie::mask<kPV>::from_uint32(((1u << kNHL) - 1u) << kNHL)));
  const vfN<kNL> e = aie::shuffle_down(pv, kNHL).template extract<kNL>(0);
#elif ATTN_EXP32
  // a block narrower than the one routine (Gemma 4 at 2 heads a core, RB 2: 16 lanes) rides on it too
  const vfN<kPV> pv = attn_vexp<kPV>(fsubN<kPV>(aie::load_v<kPV>(sv), aie::load_v<kPV>(mnv)));
#else
  const vfN<kPV> pv = ATTN_EXPN<kPV>(fsubN<kPV>(aie::load_v<kPV>(sv), aie::load_v<kPV>(mnv)));
#endif
  aie::store_v(pvf, pv);
  vbN<kPV> t0, t1;
  splitN<kPV>(pv, t0, t1);
  aie::store_v(ph, t0);
#if ATTN_HI_ONLY
  aie::store_v(pl, aie::zeros<bfloat16, kPV>());
#else
  aie::store_v(pl, t1);
#endif

  // a = exp(m - mn): one of (m - mn) and (smax - mn) is zero, so one exp gives both
#if !ATTN_TREE && !ATTN_TREE8 && !ATTN_G5
#if ATTN_EXP32
  const vfN<kNL> e = attn_vexp<kNL>(faddN<kNL>(fsubN<kNL>(m, mn), fsubN<kNL>(smax, mn)));
#else
  const vfN<kNL> e = vexpN<kNL>(faddN<kNL>(fsubN<kNL>(m, mn), fsubN<kNL>(smax, mn)));
#endif
#endif
  const auto grew = aie::gt(smax, m);
#if ATTN_TREE8 || ATTN_G5
  // a is 1 in every lane the block did not raise the max of, so the exponential runs only when one did
  vfN<kNL> a = aie::broadcast<float, kNL>(1.0f);
  if (grew.to_uint32() != 0)
    a = aie::select(a, attn_vexp<kNL>(faddN<kNL>(fsubN<kNL>(m, mn), fsubN<kNL>(smax, mn))), grew);
#else
  const vfN<kNL> a = aie::select(aie::broadcast<float, kNL>(1.0f), e, grew);
#endif
  vfN<kNL> lsum = aie::load_v<kNL>(pvf);
  AIE_LOOP_UNROLL_FULL
  for (unsigned r = 1; r < kRB; ++r) lsum = faddN<kNL>(lsum, aie::load_v<kNL>(pvf + r * kNL));
  aie::store_v(ml, mn);
  aie::store_v(ml + kMLS, faddN<kNL>(fmulN<kNL>(aie::load_v<kNL>(ml + kMLS), a), lsum));
  vbN<kNL> u0, u1;
  splitN<kNL>(a, u0, u1);
  aie::store_v(ah, u0);
  aie::store_v(al, u1);
  aie::store_v(grew_i, aie::select(aie::zeros<int32_t, kNL>(),
                                   aie::broadcast<int32_t, kNL>(1), grew));
#if ATTN_ABL < 3
  return;                                    // PROBE ONLY: score + softmax, no value accumulation
#endif

#if ATTN_G5
  attn_g5_pv(Vb, oacc, ph, pl, ah, al, grew_i, attn_kvh((unsigned)h0) - attn_kvb(h0), grew.to_uint32() != 0);
#else
#if ATTN_RB <= 2 && ATTN_HD <= 128
  AIE_LOOP_UNROLL_FULL      // at RB 4 the fully-unrolled body crashes clang (and does not fit);
#endif                      // at HD 256 it overflows program memory even at RB 2 (Gemma3-4B)
  for (unsigned hl = 0; hl < kNHL; ++hl) {
#if ATTN_KVS
    const unsigned kvh = attn_kvh((unsigned)h0 + hl) - attn_kvb(h0);
#elif ATTN_KVH_MUL
    const unsigned kvh = attn_kvh(kSplit ? ((unsigned)h0 + hl) : hl);
#else
    const unsigned kvh = (kSplit ? ((unsigned)h0 + hl) : hl) / (kNH / kKVH);
#endif
    float *o = oacc + hl * kHD;
    const bfloat16 ahh = ah[hl], all = al[hl];
    // The rescale is its own two-iteration loop rather than a second copy of the
    // accumulation: at RB rows unrolled over RB * kNHL heads, duplicating the
    // accumulation overflowed the core's 16 KB of program memory.
    if (grew_i[hl] != 0) {
      ATTN_UNROLL_HD
      for (unsigned j = 0; j < kHD; j += kV) {
        accf32 acc = aie::zeros<accfloat, kV>();
        acc = mac_vs<kV>(acc, aie::load_v<kV>(o + j), ahh, all);
        aie::store_v(o + j, acc.template to_vector<float>());
      }
    }
#if ATTN_TREE
    attn_pv(o, Vb[0] + kvh * kHD, Vb[1] + kvh * kHD, Vb[kRB > 2 ? 2 : 0] + kvh * kHD,
            Vb[kRB > 2 ? 3 : 0] + kvh * kHD, ph + hl, pl + hl);
#else
    ATTN_UNROLL_HD
    for (unsigned j = 0; j < kHD; j += kV) {
      accf32 acc;
      acc.from_vector(aie::load_v<kV>(o + j));
      AIE_LOOP_UNROLL_FULL
      for (unsigned r = 0; r < kRB; ++r) {
        const vbN<kV> vj = aie::load_v<kV>(Vb[r] + kvh * kHD + j);
        acc = aie::mac(acc, vj, ph[r * kNL + hl]);
#if !ATTN_HI_ONLY
        acc = aie::mac(acc, vj, pl[r * kNL + hl]);
#endif
      }
      aie::store_v(o + j, acc.template to_vector<float>());
    }
#endif
  }
#endif
}
#endif

// cached row number pb[2] of the nf streamed: rows t >= pos are the position-0 dummy
static inline void attn_step_impl(const bfloat16 *__restrict Kt, const bfloat16 *__restrict Vt,
                                  const ATTN_QT *__restrict qs, float *__restrict oacc,
                                  float *__restrict ml, int32_t *__restrict pb ATTN_H0_PARM) {
  const int32_t t = pb[2];
  pb[2] = t + 1;
  if (t >= pb[0]) return;
#if !ATTN_NULL
  attn_row_impl(Kt, Vt, qs, oacc, ml ATTN_H0_ARG);
#else
  (void)Kt; (void)Vt; (void)qs; (void)oacc; (void)ml;
#endif
}

// kHPO heads -> one output element: og = o/l [* sigmoid(gate)]; with the gate, g0 holds the
// first kHPE of those heads' gates and g1 the next kHPE (kHPO == 2 * kHPE).
__attribute__((noinline)) inline void attn_fin_impl(const float *__restrict oacc, const float *__restrict ml,
                                 const float *__restrict g0, const float *__restrict g1,
                                 bfloat16 *__restrict og, int hp) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  for (unsigned i = 0; i < kOGH; ++i) {
    const unsigned h = kOGH * hp + i;
#if ATTN_INTFP
    const float inv = srecip_rn(ml[kMLS + h]);   // l >= 1: normal, and so is 1/l
#else
    const float inv = 1.0f / ml[kMLS + h];
#endif
    const float *o = oacc + h * kHD;
#if ATTN_GATE
    const float *g = (i < kHPE) ? (g0 + i * kHD) : (g1 + (i - kHPE) * kHD);
#endif
    for (unsigned j = 0; j < kHD; j += kV) {
      const v32f on = fscaleN<32>(aie::load_v<kV>(o + j), inv);
#if ATTN_GATE
      const v32f r = fmul32(on, vsigmoidN<32>(aie::load_v<kV>(g + j)));
#else
      const v32f r = on;
#endif
      accf32 a;
      a.from_vector(r);
      aie::store_v(og + i * kHD + j, a.template to_vector<bfloat16>());
    }
  }
}
